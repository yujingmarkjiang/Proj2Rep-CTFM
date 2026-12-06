#!/usr/bin/env python3
'Acquire and validate full official OSIC data; remove ZIP only after success.'

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import math
import os
import shutil
import stat
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
COMPETITION = "osic-pulmonary-fibrosis-progression"
RAW = ROOT / "data/raw/public/osic_fibrosis"
WORK = ROOT / "data/interim/osic_download"
RESULT = ROOT / "results/osic_download"
MANIFEST = ROOT / "data/manifests/osic_files.jsonl"


def stamp():
    return datetime.now(UTC).isoformat()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".tmp")
    partial.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    partial.replace(path)


def digest(path):
    sha, crc, size = hashlib.sha256(), 0, 0
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024**2):
            sha.update(block)
            crc = zlib.crc32(block, crc)
            size += len(block)
    return {"sha256": sha.hexdigest(), "crc32": crc & 0xFFFFFFFF, "bytes": size}


def member_path(name):
    value = PurePosixPath(name)
    if not name or "\\" in name or value.is_absolute() or ".." in value.parts:
        raise ValueError("Unsafe ZIP member path")
    if ":" in value.parts[0] or str(value) != name.rstrip("/"):
        raise ValueError("Noncanonical ZIP member path")
    return value


def inspect_archive(archive, expected=None, expected_complete=True):
    """Reject traversal, links, duplicate members and provider-list differences."""
    with zipfile.ZipFile(archive) as bundle:
        records = {}
        for info in bundle.infolist():
            relative = str(member_path(info.filename))
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode) or (
                stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR)
            ):
                raise ValueError("Archive links/special files are unsupported")
            if info.is_dir():
                continue
            if relative in records:
                raise ValueError("Duplicate ZIP member")
            records[relative] = {"bytes": info.file_size, "crc32": info.CRC}
        if not records:
            raise ValueError("Empty source ZIP")
        if expected is not None:
            if expected_complete and set(records) != set(expected):
                raise ValueError("ZIP members differ from complete provider listing")
            if not set(expected).issubset(records):
                raise ValueError("ZIP is missing known provider-listed members")
            if any(records[name]["bytes"] != size for name, size in expected.items()):
                raise ValueError("ZIP member size differs from provider listing")
        bad = bundle.testzip()
        if bad is not None:
            raise ValueError("Source ZIP CRC failure")
    return records


def extract_verified(archive, stage, expected=None, expected_complete=True):
    members = inspect_archive(archive, expected, expected_complete)
    stage.mkdir(parents=True, exist_ok=True)
    if stage.is_symlink():
        raise ValueError("Extraction stage cannot be a symlink")
    records = []
    with zipfile.ZipFile(archive) as bundle:
        for index, (name, expected_record) in enumerate(members.items(), 1):
            target = stage.joinpath(*PurePosixPath(name).parts)
            if not target.resolve().is_relative_to(stage.resolve()):
                raise ValueError("Extraction path leaves stage")
            for parent in target.parents:
                if parent == stage.parent:
                    break
                if parent.is_symlink():
                    raise ValueError("Extraction path contains a symlink")
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_symlink():
                raise ValueError("Extraction destination is a symlink")
            checked = digest(target) if target.is_file() else None
            valid = checked is not None and all(
                checked[key] == expected_record[key] for key in ("bytes", "crc32")
            )
            partial = target.with_suffix(target.suffix + ".part")
            if partial.is_symlink():
                raise ValueError("Extraction partial destination is a symlink")
            if not valid:
                with bundle.open(name) as source, partial.open("wb") as destination:
                    shutil.copyfileobj(source, destination, length=8 * 1024**2)
                checked = digest(partial)
                if any(
                    checked[key] != expected_record[key] for key in ("bytes", "crc32")
                ):
                    raise ValueError(
                        "Extracted member CRC/size failure; archive retained"
                    )
                partial.replace(target)
            checked = digest(target)
            if any(checked[key] != expected_record[key] for key in ("bytes", "crc32")):
                raise ValueError("Extracted member failed independent reread")
            
            
            partial.unlink(missing_ok=True)
            records.append({"path": name, **checked})
            if index % 2000 == 0:
                print(
                    json.dumps(
                        {
                            "event": "extraction_progress",
                            "files": index,
                            "total": len(members),
                            "utc": stamp(),
                        }
                    ),
                    flush=True,
                )
    actual = {str(p.relative_to(stage)) for p in stage.rglob("*") if p.is_file()}
    if actual != set(members):
        raise ValueError("Unmanifested files remain in extraction stage")
    return records


def inspect_dicom(path):
    import numpy as np
    import pydicom

    ds = pydicom.dcmread(path)
    pixels = ds.pixel_array
    expected = (
        (int(ds.NumberOfFrames),) if int(getattr(ds, "NumberOfFrames", 1)) > 1 else ()
    )
    expected += (int(ds.Rows), int(ds.Columns))
    if pixels.shape != expected or not np.isfinite(pixels).all():
        raise ValueError("Invalid decoded DICOM pixel dimensions/values")
    if str(getattr(ds, "Modality", "CT")) != "CT":
        raise ValueError("Non-CT DICOM in OSIC image tree")
    slope, intercept = (
        float(ds.get("RescaleSlope", 1)),
        float(ds.get("RescaleIntercept", 0)),
    )
    extrema = [
        float(pixels.min()) * slope + intercept,
        float(pixels.max()) * slope + intercept,
    ]
    if slope == 0 or not np.isfinite([slope, intercept, *extrema]).all():
        raise ValueError("Invalid DICOM rescale or nonfinite HU extrema")
    return {"voxels": int(pixels.size), "bytes": path.stat().st_size}


def validate_dataset(folder, records, workers=8):
    """Independently reread extracted files, CSV linkage and every decoded CT."""
    expected = {r["path"]: r for r in records}
    actual = {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()}
    if actual != set(expected):
        raise ValueError("Extracted file set differs from recorded manifest")
    dicoms = []
    for name, record in expected.items():
        path = folder / name
        current = digest(path)
        if any(current[key] != record[key] for key in ("bytes", "crc32", "sha256")):
            raise ValueError("Extracted file hash/CRC/size mismatch")
        if path.suffix.lower() == ".dcm":
            dicoms.append(path)
    patients = {}
    tables = {}
    for split in ("train", "test"):
        path = folder / (split + ".csv")
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
            required = {
                "Patient",
                "Weeks",
                "FVC",
                "Percent",
                "Age",
                "Sex",
                "SmokingStatus",
            }
            if not required.issubset(reader.fieldnames or []) or not rows:
                raise ValueError("Missing or invalid OSIC clinical CSV schema")
        for row in rows:
            if not all(
                math.isfinite(float(row[key]))
                for key in ("Weeks", "FVC", "Age", "Percent")
            ):
                raise ValueError("Nonfinite OSIC clinical measurement")
        patients[split] = {row["Patient"] for row in rows}
        image_patients = {
            p.parent.name for p in dicoms if p.relative_to(folder).parts[0] == split
        }
        if image_patients != patients[split]:
            raise ValueError("CT folders and clinical CSV patient sets differ")
        tables[split] = {"rows": len(rows), "patients": len(patients[split])}
    total_voxels = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, result in enumerate(pool.map(inspect_dicom, dicoms), 1):
            total_voxels += result["voxels"]
            if index % 2000 == 0:
                print(
                    json.dumps(
                        {
                            "event": "pixel_validation_progress",
                            "files": index,
                            "total": len(dicoms),
                            "utc": stamp(),
                        }
                    ),
                    flush=True,
                )
    return {
        "status": "passed",
        "files": len(records),
        "bytes": sum(r["bytes"] for r in records),
        "dicom_files": len(dicoms),
        "decoded_voxels": total_voxels,
        "clinical": tables,
        "sample_test_patients_overlap_training": len(
            patients["train"] & patients["test"]
        ),
        "limitations": [
            "Competition test files are a sample copied from training; not an independent test cohort.",
            "Integrity, decoding and linkage are not expert clinical-label adjudication.",
        ],
    }


def retry_call(action):
    """Respect provider rate limits without changing credentials or endpoints."""
    import requests

    for attempt in range(8):
        try:
            return action()
        except requests.HTTPError as exc:
            response = exc.response
            code = getattr(response, "status_code", None)
            if code not in (429, 500, 502, 503, 504) or attempt == 7:
                raise
            retry_after = response.headers.get("Retry-After", "")
            try:
                delay = max(1, float(retry_after))
            except ValueError:
                delay = min(60, 30 * 2**attempt)
            print(
                json.dumps(
                    {
                        "event": "provider_retry",
                        "http_status": code,
                        "delay_seconds": delay,
                        "attempt": attempt + 1,
                        "utc": stamp(),
                    }
                ),
                flush=True,
            )
            while delay > 0:
                interval = min(30, delay)
                time.sleep(interval)
                delay -= interval


def listing(client):
    from kagglesdk.competitions.types.competition_api_service import (
        ApiListDataFilesRequest,
    )

    checkpoint = WORK / "listing_checkpoint.json"
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text())
        files, token = state["files"], state["next_page_token"]
        if state.get("complete"):
            return files
    else:
        files, token = {}, ""
    while True:
        request = ApiListDataFilesRequest()
        request.competition_name, request.page_size, request.page_token = (
            COMPETITION,
            200,
            token,
        )
        response = retry_call(
            lambda page=request: (
                client.competitions.competition_api_client.list_data_files(page)
            )
        )
        for entry in response.files:
            member_path(entry.name)
            if entry.name in files:
                raise ValueError("Duplicate provider filename")
            files[entry.name] = entry.total_bytes
        token = response.next_page_token
        save(
            checkpoint,
            {"files": files, "next_page_token": token, "complete": not token},
        )
        if len(files) % 2000 == 0 or not token:
            print(
                json.dumps(
                    {
                        "event": "provider_listing_progress",
                        "files": len(files),
                        "complete": not token,
                        "utc": stamp(),
                    }
                ),
                flush=True,
            )
        if not token:
            return files
        
        time.sleep(1.2)


def download_archive(client, archive):
    """Range-resume one source archive, checking response status and offsets."""
    import requests
    from kagglehub.integrity import get_md5_checksum_from_response
    from kagglesdk.competitions.types.competition_api_service import (
        ApiDownloadDataFilesRequest,
    )

    partial = archive.with_suffix(".zip.part")
    request = ApiDownloadDataFilesRequest()
    request.competition_name = COMPETITION
    response = retry_call(
        lambda: client.competitions.competition_api_client.download_data_files(request)
    )
    response.raise_for_status()
    total = int(response.headers.get("Content-Length", 0))
    expected_md5 = get_md5_checksum_from_response(response)
    remote = {
        "bytes": total,
        "provider_md5_base64": expected_md5,
        "etag": response.headers.get("ETag"),
        "last_modified": response.headers.get("Last-Modified"),
    }
    remote_path = archive.with_suffix(".remote.json")
    if (
        partial.exists()
        and remote_path.exists()
        and json.loads(remote_path.read_text()) != remote
    ):
        
        partial.unlink()
    save(remote_path, remote)
    offset = partial.stat().st_size if partial.exists() else 0
    if total and offset > total:
        partial.rename(partial.with_name(partial.name + f".rejected.{time.time_ns()}"))
        offset = 0
    if total and offset == total:
        try:
            verify_archive_identity(partial, remote)
        except ValueError:
            partial.rename(
                partial.with_name(partial.name + f".rejected.{time.time_ns()}")
            )
            offset = 0
    if offset and (not total or offset < total):
        url = response.url
        response.close()
        response = requests.get(
            url, stream=True, timeout=(15, 120), headers={"Range": f"bytes={offset}-"}
        )
        response.raise_for_status()
        if response.status_code == 206:
            if not response.headers.get("Content-Range", "").startswith(
                f"bytes {offset}-"
            ):
                raise ValueError("Server resumed from an unexpected byte offset")
        elif response.status_code == 200:
            offset = 0
        else:
            raise ValueError("Unexpected range-download response")
    count, milestone, start = offset, offset, time.monotonic()
    if not total or offset < total:
        with response, partial.open("ab" if offset else "wb") as stream:
            for block in response.iter_content(8 * 1024**2):
                if not block:
                    continue
                stream.write(block)
                count += len(block)
                if total and count > total:
                    raise ValueError("Archive download exceeded advertised size")
                if count - milestone >= 256 * 1024**2:
                    print(
                        json.dumps(
                            {
                                "event": "download_progress",
                                "bytes": count,
                                "expected": total,
                                "elapsed_seconds": time.monotonic() - start,
                                "utc": stamp(),
                            }
                        ),
                        flush=True,
                    )
                    milestone = count
    else:
        response.close()
    if total and partial.stat().st_size != total:
        raise ValueError("Incomplete archive; partial retained for resume")
    if expected_md5:
        with partial.open("rb") as stream:
            actual = base64.b64encode(
                hashlib.file_digest(stream, "md5").digest()
            ).decode()
        if actual != expected_md5:
            partial.rename(
                partial.with_name(partial.name + f".rejected.{time.time_ns()}")
            )
            raise ValueError(
                "Provider archive MD5 mismatch; rejected partial quarantined"
            )
    partial.replace(archive)
    return remote


def verify_archive_identity(archive, remote):
    """A retained archive must still match the original provider identity."""
    if remote.get("bytes") and archive.stat().st_size != remote["bytes"]:
        raise ValueError("Retained archive differs from provider byte count")
    expected = remote.get("provider_md5_base64")
    if expected:
        with archive.open("rb") as stream:
            actual = base64.b64encode(
                hashlib.file_digest(stream, "md5").digest()
            ).decode()
        if actual != expected:
            raise ValueError("Retained archive differs from provider MD5")


def check_existing_provenance(provenance, manifest_sha256):
    if (
        provenance.exists()
        and json.loads(provenance.read_text())["manifest_sha256"] != manifest_sha256
    ):
        raise ValueError("Refusing changed original acquisition provenance")


def remove_completed_archive(archive, validation):
    accepted = validation.get("status") == "passed"
    if validation.get("status") == "completed_with_source_quality_warning":
        receipt_path = Path(validation.get("source_quality_receipt", ""))
        if (
            validation.get("integrity_status") == "passed"
            and validation.get("all_raw_files_retained") is True
            and receipt_path.is_file()
            and digest(receipt_path)["sha256"]
            == validation.get("source_quality_receipt_sha256")
        ):
            receipt = json.loads(receipt_path.read_text())
            accepted = (
                receipt.get("origin") == "publisher_source"
                and receipt.get("raw_source_fully_retained") is True
                and bool(receipt.get("issues"))
            )
            if not accepted or "raw_root" not in receipt:
                raise ValueError("Incomplete publisher source-quality receipt")
            raw_root = Path(receipt["raw_root"])
            for issue in receipt["issues"]:
                path = raw_root.joinpath(*member_path(issue["path"]).parts)
                accepted = (
                    accepted
                    and path.is_file()
                    and digest(path)["sha256"] == issue["sha256"]
                    and issue.get("official_individual_download_matches_archive")
                    is True
                )
    if not accepted:
        raise ValueError(
            "Refusing archive deletion before successful dataset validation"
        )
    removed = archive.stat().st_size if archive.exists() else 0
    archive.unlink(missing_ok=True)
    return removed


def error_record(exc):
    response = getattr(exc, "response", None)
    record = {
        "type": type(exc).__name__,
        "http_status": getattr(response, "status_code", None),
    }
    if response is not None:
        try:
            error = response.json().get("error", {})
            record["message"] = error.get("message", "")[:300]
            record["reason"] = next(
                (d.get("reason") for d in error.get("details", []) if d.get("reason")),
                None,
            )
        except ValueError:
            record["message"] = "Provider returned a non-JSON HTTP error"
    else:
        
        record["message"] = (
            "Local validation/download failure; archive and partials retained"
        )
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--full-listing",
        action="store_true",
        help="Also obtain all paginated provider file sizes; can be rate-limited",
    )
    args = parser.parse_args()
    if not 1 <= args.workers <= 8 or not (args.download or args.verify_only):
        parser.error("Choose --download or --verify-only; workers must be 1..8")
    RESULT.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "running",
        "competition": COMPETITION,
        "started_utc": stamp(),
        "full_competition_authorized": True,
        "rules_auto_accepted": False,
        "archive_deleted": False,
        "source": "official Kaggle SDK used by kagglehub",
    }
    save(RESULT / "summary.json", report)
    archive = WORK / (COMPETITION + ".zip")
    stage = WORK / "extracted"
    try:
        if RAW.exists():
            if not MANIFEST.exists():
                raise ValueError("Existing OSIC directory has no validated manifest")
            records = [json.loads(line) for line in MANIFEST.read_text().splitlines()]
            report["validation"] = validate_dataset(RAW, records, args.workers)
        else:
            if args.verify_only:
                raise ValueError("No completed OSIC dataset exists")
            WORK.mkdir(parents=True, exist_ok=True)
            
            os.environ["KAGGLEHUB_CACHE"] = str(WORK / "unused_hub_cache")
            from kagglehub.clients import build_kaggle_client
            from kagglesdk.competitions.types.competition_api_service import (
                ApiDownloadDataFileRequest,
            )

            with build_kaggle_client() as client:
                
                probe = ApiDownloadDataFileRequest()
                probe.competition_name, probe.file_name = COMPETITION, "train.csv"
                response = retry_call(
                    lambda: (
                        client.competitions.competition_api_client.download_data_file(
                            probe
                        )
                    )
                )
                response.raise_for_status()
                response.close()
                expected_path = WORK / "provider_files.json"
                expected_complete = False
                if expected_path.exists():
                    expected = json.loads(expected_path.read_text())
                    expected_complete = True
                elif args.full_listing:
                    expected = listing(client)
                    save(expected_path, expected)
                    expected_complete = True
                elif (WORK / "listing_checkpoint.json").exists():
                    checkpoint = json.loads(
                        (WORK / "listing_checkpoint.json").read_text()
                    )
                    expected = checkpoint["files"]
                    expected_complete = checkpoint["complete"]
                else:
                    expected = {}
                report["provider_listed_files"] = len(expected)
                report["provider_listing_complete"] = expected_complete
                report["member_inventory_source"] = "official_archive_central_directory"
                report["independent_provider_sizes_checked"] = len(expected)
                provider_manifest = (
                    ROOT
                    / "data/manifests"
                    / (
                        "osic_provider_files.json"
                        if expected_complete
                        else "osic_partial_provider_files.json"
                    )
                )
                if provider_manifest.exists():
                    if json.loads(provider_manifest.read_text()) != expected:
                        raise ValueError(
                            "Refusing changed original provider file listing"
                        )
                else:
                    save(provider_manifest, expected)
                report["provider_manifest_sha256"] = digest(provider_manifest)["sha256"]
                report["provider_manifest"] = str(provider_manifest.relative_to(ROOT))
                if shutil.disk_usage(WORK).free < max(
                    60 * 1024**3, 2 * sum(expected.values())
                ):
                    raise ValueError(
                        "Insufficient free space for source ZIP plus extraction"
                    )
                save(RESULT / "summary.json", report)
                if not archive.exists():
                    report["remote_archive"] = download_archive(client, archive)
                else:
                    remote_path = archive.with_suffix(".remote.json")
                    if not remote_path.is_file():
                        raise ValueError(
                            "Retained archive has no trusted provider identity metadata"
                        )
                    report["remote_archive"] = json.loads(remote_path.read_text())
                    verify_archive_identity(archive, report["remote_archive"])
            report["archive"] = digest(archive)
            report["archive"]["path"] = str(archive.relative_to(ROOT))
            records = extract_verified(archive, stage, expected, expected_complete)
            validation = validate_dataset(stage, records, args.workers)
            MANIFEST.parent.mkdir(parents=True, exist_ok=True)
            serialized = "".join(
                json.dumps(r) + "\n" for r in sorted(records, key=lambda r: r["path"])
            )
            if MANIFEST.exists() and MANIFEST.read_text() != serialized:
                raise ValueError("Refusing to replace a changed original file manifest")
            MANIFEST.write_text(serialized)
            
            RAW.parent.mkdir(parents=True, exist_ok=True)
            stage.rename(RAW)
            report["validation"] = validation
        manifest_sha256 = digest(MANIFEST)["sha256"]
        provenance = ROOT / "data/manifests/osic_provenance.json"
        check_existing_provenance(provenance, manifest_sha256)
        report["cleanup_freed_bytes"] = remove_completed_archive(
            archive, report["validation"]
        )
        report["archive_deleted"] = not archive.exists()
        report.update(
            status="passed",
            completed_utc=stamp(),
            data_path=str(RAW.relative_to(ROOT)),
            manifest=str(MANIFEST.relative_to(ROOT)),
            manifest_sha256=manifest_sha256,
        )
        
        for path in (
            archive.with_suffix(".remote.json"),
            WORK / "provider_files.json",
            WORK / "listing_checkpoint.json",
        ):
            path.unlink(missing_ok=True)
        for path in WORK.glob(archive.name + ".part.rejected.*"):
            if path.is_file() and not path.is_symlink():
                report["cleanup_freed_bytes"] += path.stat().st_size
                path.unlink()
        if WORK.exists() and not any(WORK.iterdir()):
            WORK.rmdir()
        if provenance.exists():
            check_existing_provenance(provenance, report["manifest_sha256"])
        else:
            save(provenance, report)
    except Exception as exc:  # noqa: BLE001 -- serialize sanitized network/validation errors
        report.update(
            status="blocked"
            if getattr(getattr(exc, "response", None), "status_code", None)
            in (401, 403)
            else "failed",
            completed_utc=stamp(),
            error=error_record(exc),
            archive_retained=archive.exists(),
        )
    save(RESULT / "summary.json", report)
    print(json.dumps(report, indent=2), flush=True)
    raise SystemExit(0 if report["status"] == "passed" else 1)


if __name__ == "__main__":
    main()
