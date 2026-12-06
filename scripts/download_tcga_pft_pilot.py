#!/usr/bin/env python3
"""Bounded public TCGA CT/PFT linkage pilot; no source training rows are edited."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from idc_index import IDCClient
from prepare_ct_pet_ventilation import pixel_record, sha

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/raw/public/tcga_pft_ct_pilot"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--max-mib", type=float, default=512)
    args = parser.parse_args()
    source = ROOT / "data/processed/tcga_pft_clinical/pft_records.jsonl"
    source_hash = sha(source)
    records = [json.loads(s) for s in source.read_text().splitlines()]
    by_id = {r["patient_id"]: r for r in records if r["has_native_ct_candidate"]}
    patients = sorted(by_id)[:3]
    if len(patients) != 3 or {by_id[p]["label"] for p in patients} != {0, 1}:
        raise ValueError(
            "Predeclared first-three pilot lacks both label classes; review selection"
        )
    client = IDCClient()
    index = client.index
    candidates = index[
        index.PatientID.isin(patients)
        & (index.Modality == "CT")
        & index.analysis_result_id.isna()
        & (index.instanceCount >= 40)
    ].copy()
    candidates = candidates[
        ~candidates.SeriesDescription.str.contains(
            r"COR|SAG|MPR|ABD/PEL", case=False, regex=True, na=False
        )
    ]
    selected = candidates.sort_values(
        ["PatientID", "instanceCount", "SeriesInstanceUID"],
        ascending=[True, False, True],
    ).drop_duplicates("PatientID")
    if set(selected.PatientID) != set(patients):
        raise ValueError("Missing a native axial-appearing CT candidate")
    expected_bytes = round(selected.series_size_MB.sum() * 1e6)
    if expected_bytes > args.max_mib * 1024**2:
        raise ValueError("TCGA CT pilot exceeds hard512MiB budget")
    manifest = ROOT / "data/manifests/tcga_pft_ct_pilot_selection.csv"
    text = selected.to_csv(index=False)
    if manifest.exists() and manifest.read_text() != text:
        raise ValueError("Refusing to change existing TCGA pilot selection")
    manifest.write_text(text)
    if args.download:
        client.download_from_selection(
            downloadDir=str(OUT),
            seriesInstanceUID=selected.SeriesInstanceUID.tolist(),
            analysis_results="exclude",
            quiet=True,
            show_progress_bar=False,
            use_s5cmd_sync=True,
        )
    files, expected = [], {}
    for _, row in selected.iterrows():
        directory = (
            OUT
            / row.collection_id
            / row.PatientID
            / row.StudyInstanceUID
            / ("CT_" + row.SeriesInstanceUID)
        )
        series_files = sorted(p for p in directory.rglob("*") if p.is_file())
        if len(series_files) != int(row.instanceCount) or sum(
            p.stat().st_size for p in series_files
        ) != round(float(row.series_size_MB) * 1e6):
            raise ValueError("Downloaded TCGA instance count/bytes differ from IDC")
        files.extend(series_files)
        expected[row.SeriesInstanceUID] = row.PatientID
    with ThreadPoolExecutor(max_workers=16) as pool:
        decoded = list(pool.map(pixel_record, files))
    if len({r["sop_uid"] for r in decoded}) != len(decoded):
        raise ValueError("Duplicate SOP instances")
    geometries = []
    for uid, patient in expected.items():
        rows = [r for r in decoded if r["series_uid"] == uid]
        if len(rows) == 0 or {r["patient_id"] for r in rows} != {patient}:
            raise ValueError("DICOM patient/series mismatch")
        orientation = np.asarray([r["orientation"] for r in rows])
        normal = np.cross(orientation[0, :3], orientation[0, 3:])
        positions = np.sort(np.asarray([r["position"] for r in rows]) @ normal)
        steps = np.diff(positions)
        if (
            not np.allclose(orientation, orientation[0], atol=1e-5)
            or (steps <= 0).any()
            or abs(normal[2]) < 0.95
        ):
            raise ValueError(
                "Non-axial/variable orientation or duplicate slice positions"
            )
        geometries.append(
            {
                "patient_id": patient,
                "series_uid": uid,
                "slices": len(rows),
                "median_slice_spacing_mm": float(np.median(steps)),
                "spacing_regular": bool(
                    np.allclose(steps, np.median(steps), atol=0.01)
                ),
            }
        )
    per_file = ROOT / "data/manifests/tcga_pft_ct_pilot_files.jsonl"
    per_file.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in decoded))
    if source_hash != sha(source):
        raise ValueError("Source179training candidate rows unexpectedly changed")
    report = {
        "status": "passed",
        "created_utc": datetime.now(UTC).isoformat(),
        "patients": patients,
        "labels_for_engineering_pilot_only": {p: by_id[p]["label"] for p in patients},
        "series": len(selected),
        "instances": len(decoded),
        "bytes": sum(r["bytes"] for r in decoded),
        "selection_rule": "First3 lexicographic post-ratio-eligible CT-linked IDs; largest instance-count CT perpatient after excludingCOR/SAG/MPR/ABD-PEL descriptions; bothclassesrequired forengineering, notprevalence",
        "ct_pft_timing_verified": False,
        "all_pixels_decoded": True,
        "all_hu_finite": True,
        "IDC_counts_and_byte_totals_match": True,
        "per_instance_sha256_manifest": str(per_file.relative_to(ROOT)),
        "per_instance_manifest_sha256": sha(per_file),
        "source179records_sha256_unchanged": source_hash,
        "selection_path": str(manifest.relative_to(ROOT)),
        "selection_sha256": sha(manifest),
        "geometry": geometries,
        "limits": [
            "Cancer-selected cohort; patient linkage does not prove CT/PFTsamevisit orpretreatmenttiming",
            "Originalscansmaycontaincontrast; axial-appearancefilterisengineeringselection, notclinicalprotocoladjudication",
            "Localhashesarenotprovidercryptographicvalidation",
            "Noactive570traininginputsorlabelsmodified",
        ],
    }
    output = ROOT / "results/data_expansion/tcga_ct_pilot_validation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    (ROOT / "data/manifests/tcga_pft_ct_pilot.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
