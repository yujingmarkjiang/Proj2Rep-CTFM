"""Re-run the unpacked release against held-out study projections and archives."""

import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FOLDS = {"GE": 10, "Siemens": 11}
CASES = {
    "C001": ("GE", "chest"),
    "L030": ("GE", "abdomen"),
    "C002": ("Siemens", "chest"),
    "L004": ("Siemens", "abdomen"),
}
SCANS = [
    ("C001", "adapter", 0, "routine", 8),
    ("C002", "refined", 1, "supplied", 1),
    ("L030", "refined", 0, "routine", 1),
    ("C002", "adapter", 1, "routine", 1),
    ("C001", "refined", 1, "supplied", 1),
    ("C002", "refined", 0, "routine", 1),
    ("L030", "adapter", 0, "supplied", 1),
    ("L004", "adapter", 1, "routine", 4),
    ("C001", "adapter", 0, "routine-bank", 1),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle", type=Path, required=True, help="directory with extracted ZIP"
    )
    parser.add_argument(
        "--scratch", type=Path, required=True, help="new directory for test outputs"
    )
    parser.add_argument("--devices", nargs="+", default=["0"])
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=False)
    m = json.loads((args.bundle / "manifest.json").read_text())
    cli = [sys.executable, str(args.bundle / "infer.py")]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2")

    def archived(case, draw, k):
        vendor, region = CASES[case]
        group = m["manufacturers"][vendor]
        base = m["sha256"][group["base"]]
        path = ROOT / f"results/raw_encoder_lomo12_stress/patients/{case}.npz"
        key = "raw_dose_1" if k == 1 else f"raw_views_{k}"
        output = args.scratch / f"archived_{case}_{draw}_{k}.npz"
        subprocess.run(
            cli
            + [
                "features",
                "--input",
                path,
                "--key",
                key,
                "--output",
                output,
                "--manufacturer",
                vendor,
                "--region",
                region,
                "--draw",
                str(draw),
                "--view-stride",
                str(k),
                "--base-sha256",
                base,
            ],
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        with (
            np.load(path) as a,
            np.load(output) as b,
            np.load(args.bundle / group["heads"][region][str(draw)]) as h,
        ):
            x = a[key]
            i = h["view_strides"].tolist().index(k)
            expected = x + h["bias"][i] + (x - h["input_mean"][i]) @ h["matrix"][i]
            np.testing.assert_array_equal(b["z0"], a["z0"])
            np.testing.assert_array_equal(b["base_slab"], x)
            diff = b["slab"] - expected
            np.testing.assert_allclose(b["slab"], expected, rtol=2e-6, atol=1e-5)
            return (
                "features",
                case,
                region,
                "adapter",
                draw,
                key,
                k,
                len(x),
                float(np.abs(diff).max()),
                float(np.sqrt(np.mean(diff**2) / np.mean(expected**2))),
            )

    def scan(param, device):
        case, model, draw, source, k = param
        vendor, region = CASES[case]
        fold = FOLDS[vendor]
        output = args.scratch / f"scan_{case}_{model}_{draw}_{source}_{k}.npz"
        subprocess.run(
            cli
            + [
                "scan",
                "--case",
                ROOT / "data/processed/proj2rep_release_check/data" / case,
                "--model",
                model,
                "--source",
                source,
                "--region",
                region,
                "--draw",
                str(draw),
                "--view-stride",
                str(k),
                "--output",
                output,
            ],
            env=dict(env, CUDA_VISIBLE_DEVICES=device),
            check=True,
        )
        if model == "refined":
            folder = ROOT / "results/backbone_refinement_v1" / ("draw1" if draw else "")
            path = folder / f"fold{fold}_full_grid_held_out.npz"
            key = "refined_low" if source == "supplied" else "refined_full"
        elif source in ("supplied", "routine-bank"):
            path = ROOT / f"results/raw_encoder_lomo12/fold{fold}.npz"
            key = "raw_low" if source == "supplied" else "raw_full"
        else:
            path = ROOT / f"results/raw_encoder_lomo12_stress/patients/{case}.npz"
            key = f"raw_views_{k}" if k > 1 else "raw_dose_1"
        with np.load(path) as a, np.load(output) as b:
            mask = a["patient"] == case if "patient" in a.files else slice(None)
            np.testing.assert_array_equal(a["z0"][mask], b["z0"])
            ref = a[key][mask]
            actual = b["slab" if model == "refined" else "base_slab"]
            diff = actual - ref
            maxabs = float(np.abs(diff).max())
            relative = float(np.sqrt(np.mean(diff**2) / np.mean(ref**2)))
            if relative >= 0.001:
                raise ValueError(f"{output}: excessive relative RMSE {relative}")
            if model == "adapter":
                group = m["manufacturers"][vendor]
                with np.load(args.bundle / group["heads"][region][str(draw)]) as h:
                    i = h["view_strides"].tolist().index(k)
                    expected = (
                        actual
                        + h["bias"][i]
                        + (actual - h["input_mean"][i]) @ h["matrix"][i]
                    )
                    np.testing.assert_allclose(
                        b["slab"], expected, rtol=2e-6, atol=1e-5
                    )
            return (
                "scan",
                case,
                region,
                model,
                draw,
                source,
                k,
                len(ref),
                maxabs,
                relative,
            )

    with ThreadPoolExecutor(8) as pool:
        rows = list(
            pool.map(
                lambda p: archived(*p),
                [(c, d, k) for c in CASES for d in (0, 1) for k in (1, 2, 4, 8)],
            )
        )

    def run_device(index):
        return [
            scan(task, args.devices[index])
            for task in SCANS[index :: len(args.devices)]
        ]

    with ThreadPoolExecutor(len(args.devices)) as pool:
        for records in pool.map(run_device, range(len(args.devices))):
            rows.extend(records)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "mode",
                "case",
                "region",
                "model",
                "draw",
                "source",
                "stride",
                "slabs",
                "max_abs_error",
                "relative_rmse",
            ]
        )
        writer.writerows(rows)


if __name__ == "__main__":
    main()
