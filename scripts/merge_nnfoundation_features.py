#!/usr/bin/env python3
"""Validate all94 frozen nnFoundation extractions and form a joined manifest."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from encoder_nnfoundation import CHECKPOINT_SHA, MODEL, REVISION, ROOT, save, sha256


def merge(output, native_manifest, shards=7):
    native = json.loads(native_manifest.read_text())
    expected = {r["patient_id"] for r in native["records"]}
    records, receipts = [], []
    for shard in range(shards):
        path = output / "shards" / f"shard_{shard}.json"
        a = json.loads(path.read_text())
        if (
            a["status"] != "passed_frozen_native_extraction"
            or not a["frozen_state_unchanged"]
            or a["frozen_before"] != a["frozen_after"]
            or a["revision"] != REVISION
            or a["checkpoint_sha256"] != CHECKPOINT_SHA
            or a["source_manifest_sha256"] != sha256(native_manifest)
        ):
            raise ValueError("A shard failed frozen-source or extraction identity")
        for r in a["records"]:
            array_path = ROOT / r["features_path"]
            global_path = ROOT / r["global_features_path"]
            if (
                sha256(array_path) != r["features_sha256"]
                or sha256(global_path) != r["global_features_sha256"]
            ):
                raise ValueError("A completed feature array changed")
            features = np.load(array_path, allow_pickle=False)
            global_features = np.load(global_path, allow_pickle=False)
            if features.shape != (9504,) or global_features.shape != (1056,):
                raise ValueError("Unexpected pooled visual feature dimension")
            if (
                not np.isfinite(features).all()
                or not np.isfinite(global_features).all()
            ):
                raise ValueError("A feature bank contains nonfinite values")
            if not np.array_equal(features[:1056], global_features):
                raise ValueError("Global feature does not match the pooled bank prefix")
            records.append(r)
        receipts.append(
            {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha256(path),
                "gpu": a["device"],
                "frozen_digest": a["frozen_after"]["sha256"],
                "peak_gpu_bytes": a["peak_allocated_gpu_bytes"],
            }
        )
    ids = [r["patient_id"] for r in records]
    if len(ids) != len(set(ids)) or set(ids) != expected:
        raise ValueError(
            "Feature bank does not match the selected94 imaging identities"
        )
    if len({r["frozen_digest"] for r in receipts}) != 1:
        raise AssertionError("Frozen image weights differ across extraction workers")
    if sha256(MODEL / "checkpoint_final.pth") != CHECKPOINT_SHA:
        raise ValueError("Original checkpoint changed during extraction")
    records.sort(key=lambda r: r["patient_id"])
    features = np.stack(
        [np.load(ROOT / r["features_path"], allow_pickle=False) for r in records]
    )
    a = json.loads((output / "shards/shard_0.json").read_text())
    artifact = {
        "status": "passed_frozen_native_extraction",
        "repo": "MIC-DKFZ/nnFoundationViT",
        "revision": REVISION,
        "checkpoint_sha256": CHECKPOINT_SHA,
        "visual_parameters": a["visual_parameters"],
        "checkpoint_tensor_elements": a["checkpoint_tensor_elements"],
        "buffer_elements": a["buffer_elements"],
        "features_dim": 9504,
        "global_features_dim": 1056,
        "feature_layout": "global1056 then eight fixed LPS source-octant means1056each",
        "pooling": a["pooling"],
        "preprocessing": "noninterpolating LPS reorientation, native-full-volume z-score, all-source192cubed coverage tiles; no spacing resampling",
        "selected_vision_tensors": a["selected_vision_tensors"],
        "strict_image_tensor_load": True,
        "frozen_state_unchanged": True,
        "encoder_trainable_parameters": 0,
        "frozen_state_digest": receipts[0]["frozen_digest"],
        "source_manifest_sha256": sha256(native_manifest),
        "native_manifest_path": str(native_manifest.relative_to(ROOT)),
        "encoder_script_sha256": a["script_sha256"],
        "merge_script_sha256": sha256(__file__),
        "all_feature_arrays_validated": True,
        "patients": len(records),
        "tile_count": sum(r["preprocessing"]["tile_count"] for r in records),
        "all_source_voxels_covered": all(
            r["preprocessing"]["all_source_voxels_covered"] for r in records
        ),
        "mean_feature_variance_across_patients": float(features.var(0).mean()),
        "constant_feature_columns": int((features.var(0) == 0).sum()),
        "patient_ids_as_numeric_features": False,
        "reports_or_clinical_outcomes_as_features": False,
        "selection": "only current65fitting and29reused-validationOSIC patients",
        "independent_clinical_validation": False,
        "shard_receipts": receipts,
        "records": records,
        "created_utc": datetime.now(UTC).isoformat(),
    }
    save(output / "manifest.json", artifact)
    return artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results/encoder_benchmark/features/nnfoundation_vit",
    )
    parser.add_argument(
        "--native-manifest",
        type=Path,
        default=ROOT / "results/nnfoundation_encoder/native_manifest.json",
    )
    parser.add_argument("--num-shards", type=int, default=7)
    args = parser.parse_args()
    result = merge(args.output_dir, args.native_manifest, args.num_shards)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in {"records", "shard_receipts"}}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
