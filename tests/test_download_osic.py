"""Archive safety and cleanup guards for the full OSIC downloader."""

from __future__ import annotations

import base64
import hashlib
import json
import stat
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from download_osic import (
    check_existing_provenance,
    digest,
    download_archive,
    extract_verified,
    inspect_archive,
    remove_completed_archive,
    verify_archive_identity,
)


def test_verified_extraction_matches_provider_and_is_resumable(tmp_path):
    source = tmp_path / "source.zip"
    payload = b"Patient,FVC\nexample,1000\n"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("train.csv", payload)
    stage = tmp_path / "stage"
    records = extract_verified(source, stage, {"train.csv": len(payload)})
    assert records[0]["bytes"] == len(payload)
    assert (stage / "train.csv").read_bytes() == payload
    assert extract_verified(source, stage, {"train.csv": len(payload)}) == records
    assert source.exists()


@pytest.mark.parametrize(
    "name",
    ["../escape", "/absolute", "train/../../escape", "C:/escape", "train\\escape"],
)
def test_unsafe_archive_members_rejected(tmp_path, name):
    source = tmp_path / "source.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr(name, b"bad")
    with pytest.raises(ValueError):
        inspect_archive(source)
    assert source.exists()


def test_symlink_archive_rejected(tmp_path):
    source = tmp_path / "source.zip"
    info = zipfile.ZipInfo("train/link")
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr(info, "/etc/passwd")
    with pytest.raises(ValueError, match="links"):
        inspect_archive(source)


def test_duplicate_and_provider_mismatch_rejected(tmp_path):
    source = tmp_path / "source.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("train.csv", b"good")
    with pytest.raises(ValueError, match="provider"):
        inspect_archive(source, {"train.csv": 999})
    with zipfile.ZipFile(source, "a") as archive, pytest.warns(UserWarning):
        archive.writestr("train.csv", b"duplicate")
    with pytest.raises(ValueError, match="Duplicate"):
        inspect_archive(source)


def test_partial_provider_listing_checks_known_entries_without_claiming_complete(
    tmp_path,
):
    source = tmp_path / "source.zip"
    with zipfile.ZipFile(source, "w") as archive:
        archive.writestr("train.csv", b"known")
        archive.writestr("test.csv", b"also present")
    assert len(inspect_archive(source, {"train.csv": 5}, expected_complete=False)) == 2
    with pytest.raises(ValueError, match="known"):
        inspect_archive(source, {"missing.csv": 5}, expected_complete=False)


def test_crc_corruption_rejected_and_source_retained(tmp_path):
    source = tmp_path / "source.zip"
    payload = b"unique stored member payload"
    with zipfile.ZipFile(source, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("train.csv", payload)
    raw = source.read_bytes()
    source.write_bytes(raw.replace(payload, b"X" + payload[1:]))
    with pytest.raises(ValueError, match="CRC"):
        inspect_archive(source)
    assert source.exists()


def test_cleanup_requires_successful_validation(tmp_path):
    source = tmp_path / "source.zip"
    source.write_bytes(b"keep until validated")
    with pytest.raises(ValueError):
        remove_completed_archive(source, {"status": "failed"})
    assert source.exists()
    assert remove_completed_archive(source, {"status": "passed"}) == 20
    assert not source.exists()


def test_retained_archive_rechecks_provider_md5(tmp_path):
    archive = tmp_path / "source.zip"
    archive.write_bytes(b"changed")
    remote = {
        "bytes": 7,
        "provider_md5_base64": base64.b64encode(
            hashlib.md5(b"correct").digest()
        ).decode(),
    }
    with pytest.raises(ValueError, match="MD5"):
        verify_archive_identity(archive, remote)
    assert archive.exists()


def test_complete_corrupt_partial_is_quarantined_then_restarted(tmp_path):
    payload = b"correct"

    class Response:
        headers: ClassVar[dict[str, str]] = {
            "Content-Length": str(len(payload)),
            "x-goog-hash": "md5="
            + base64.b64encode(hashlib.md5(payload).digest()).decode(),
        }

        def raise_for_status(self):
            pass

        def close(self):
            pass

        def iter_content(self, _size):
            yield payload

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

    client = SimpleNamespace(
        competitions=SimpleNamespace(
            competition_api_client=SimpleNamespace(
                download_data_files=lambda _request: Response()
            )
        )
    )
    archive = tmp_path / "source.zip"
    archive.with_suffix(".zip.part").write_bytes(b"corrupt")
    download_archive(client, archive)
    assert archive.read_bytes() == payload
    rejected = list(tmp_path.glob("*.part.rejected.*"))
    assert len(rejected) == 1 and rejected[0].read_bytes() == b"corrupt"


def test_existing_provenance_mismatch_blocks_cleanup_before_deletion(tmp_path):
    archive = tmp_path / "source.zip"
    archive.write_bytes(b"retain")
    provenance = tmp_path / "provenance.json"
    provenance.write_text(json.dumps({"manifest_sha256": "original"}))
    with pytest.raises(ValueError, match="provenance"):
        check_existing_provenance(provenance, "changed")
        remove_completed_archive(archive, {"status": "passed"})
    assert archive.exists()


def test_quality_warning_cleanup_requires_preserved_publisher_bytes_and_receipt(
    tmp_path,
):
    archive = tmp_path / "source.zip"
    archive.write_bytes(b"source archive")
    raw = tmp_path / "raw"
    raw.mkdir()
    issue = raw / "bad.dcm"
    issue.write_bytes(b"publisher-corrupt-compressed-pixel-data")
    receipt = tmp_path / "quality.json"
    receipt.write_text(
        json.dumps(
            {
                "origin": "publisher_source",
                "raw_source_fully_retained": True,
                "raw_root": str(raw),
                "issues": [
                    {
                        "path": "bad.dcm",
                        "sha256": digest(issue)["sha256"],
                        "official_individual_download_matches_archive": True,
                    }
                ],
            }
        )
    )
    validation = {
        "status": "completed_with_source_quality_warning",
        "integrity_status": "passed",
        "all_raw_files_retained": True,
        "source_quality_receipt": str(receipt),
        "source_quality_receipt_sha256": digest(receipt)["sha256"],
    }
    with pytest.raises(ValueError):
        remove_completed_archive(
            archive, {**validation, "all_raw_files_retained": False}
        )
    assert archive.exists() and issue.exists()
    remove_completed_archive(archive, validation)
    assert (
        not archive.exists()
        and issue.read_bytes() == b"publisher-corrupt-compressed-pixel-data"
    )
