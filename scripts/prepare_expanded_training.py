#!/usr/bin/env python3
"""Add verified clinical-only COMET FVC patients to an exploratory fitting cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lungct.expanded_inputs import comet_prompt, tcga_prompt


def read(path):
    return [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tcga-records", type=Path)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/processed/shared_lung_expanded")
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/manifests/shared_lung_expanded.json"),
    )
    args = parser.parse_args()
    output = (ROOT / args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "previous_train": ROOT / "data/processed/shared_lung_v1/train.jsonl",
        "previous_validation": ROOT / "data/processed/shared_lung_v1/validation.jsonl",
        "new_comet": ROOT
        / "data/processed/geo_fibrosis_clinical/comet_longitudinal_fvc.jsonl",
    }
    train, validation, comet = (
        read(paths[k]) for k in ["previous_train", "previous_validation", "new_comet"]
    )
    new = []
    for source in comet:
        row = {
            **source,
            "split": "train",
            "prompt": comet_prompt(source),
            "features_path": None,
        }
        if (
            row["ct_available"]
            or row["ct_week"] is not None
            or row["baseline_week"] != 0
            or row["landmark_week"] != 0
        ):
            raise ValueError("Clinical baseline cannot invent a CT acquisition")
        new.append(row)
    train += new
    tcga = []
    if args.tcga_records is not None:
        if output == ROOT / "data/processed/shared_lung_expanded":
            raise ValueError(
                "Preserve the earlier COMET-only expansion; choose a new output directory"
            )
        paths["new_tcga"] = (ROOT / args.tcga_records).resolve()
        for source in read(paths["new_tcga"]):
            if (
                source.get("source") != "TCGA_PFT"
                or source.get("task") != "copd"
                or source.get("label") not in (0, 1)
            ):
                raise ValueError(
                    "TCGA input must be validated canonical obstruction candidates only"
                )
            target_ratio = source["target"]["post_fev1_fvc"]
            if target_ratio is None or int(target_ratio < 0.70) != source["label"]:
                raise ValueError(
                    "TCGA target label inconsistent with recorded post-BD ratio"
                )
            tcga.append(
                {
                    **source,
                    "split": "train",
                    "features_path": None,
                    "ct_available": False,
                    "prompt": tcga_prompt(source),
                }
            )
        train += tcga
    ids = {
        "train": [r["patient_id"] for r in train],
        "validation": [r["patient_id"] for r in validation],
    }
    if any(len(values) != len(set(values)) for values in ids.values()) or set(
        ids["train"]
    ) & set(ids["validation"]):
        raise ValueError("Patient identities overlap across fitting and selection")
    files = {}
    for split, rows in [("train", train), ("validation", validation)]:
        path = output / f"{split}.jsonl"
        path.write_text(
            "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows)
        )
        files[split] = {
            "path": str(path.relative_to(ROOT)),
            "sha256": sha(path),
            "patients": len(rows),
            "task_counts": dict(Counter(r["task"] for r in rows)),
            "patient_ids": ids[split],
        }
    manifest = {
        "status": "ready_for_exploratory_training",
        "prepared_utc": datetime.now(UTC).isoformat(),
        "source_files": {
            key: {"path": str(p.relative_to(ROOT)), "sha256": sha(p)}
            for key, p in paths.items()
        },
        "files": files,
        "new_COMET_patients": len(new),
        "new_COMET_future_FVC_targets": sum(len(r["targets"]) for r in new),
        "new_TCGA_post_BD_label_patients": len(tcga),
        "new_TCGA_pre_post_ratio_patients": sum(
            r["features"].get("pre_fev1_fvc") is not None for r in tcga
        ),
        "old_calibration_test_stress_records_read": False,
        "original_partitions_modified": False,
        "numeric_state_policy": "Keep source checkpoint's fitted32D numeric state; COMET current/former smoking unknown is imputed with explicit missing flags. No false former/current category.",
        "time_policy": "COMET clinical baseline is week0; no CT exists. Future nominal months converted by52/12weeks/month explicitly.",
        "evaluation_policy": "All additional COMET/TCGA candidates used for exploratory fitting under user's overfit preference; no independent new-source test created or claimed.",
        "TCGA_scope": "Recorded post-BD obstruction labels in lung-cancer sources; absolute pre-BD volumes and A/B quality grades unavailable. Missing features are imputed/flagged, not fabricated. Not a general-population COPD diagnosis cohort.",
        "cohort_identity_limit": "GEO/OSIC cross-source globally linkable identities unavailable; new source identifiers do not prove complete identity independence.",
        "script_sha256": sha(__file__),
        "input_code_sha256": sha(ROOT / "src/lungct/expanded_inputs.py"),
    }
    (ROOT / args.manifest).write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {
                "train": files["train"]["task_counts"],
                "validation": files["validation"]["task_counts"],
                "new_COMET_patients": len(new),
                "new_TCGA_patients": len(tcga),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
