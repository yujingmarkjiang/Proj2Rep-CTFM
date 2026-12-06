'Patient-cluster uncertainty in the mean R² gain across the four reported v12 seeds.'

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
VERSIONS = ["v12", "v12_seed2", "v12_seed3", "v12_seed4"]
CONDITIONS = ["dose_0.025", "views_8"]


def read_patient(patient):
    errors = []
    target = grid = None
    for version in VERSIONS:
        for route in ["raw", "plain"]:
            file = RES / f"{route}_encoder_{version}_stress/patients/{patient}.npz"
            with np.load(file) as z:
                if target is None:
                    target, grid = z["image_full"].astype(float), z["z0"]
                else:
                    np.testing.assert_array_equal(grid, z["z0"])
                    np.testing.assert_array_equal(target, z["image_full"])
                for c in CONDITIONS:
                    pred = z["raw_" + c]
                    if pred.shape != target.shape or not np.isfinite(pred).all():
                        raise ValueError(f"{file}: invalid prediction for {c}")
                    errors.append(np.square(target - pred).sum(axis=0))
    errors = np.stack(errors).reshape(len(VERSIONS), 2, len(CONDITIONS), -1)
    return len(target), target.sum(axis=0), np.square(target).sum(axis=0), errors[:, 1] - errors[:, 0]


def main():
    ids = set()
    for f in range(5):
        with np.load(RES / f"raw_encoder_v12/fold{f}.npz") as z:
            patients = set(z["patient"])
        if ids & patients:
            raise ValueError("Duplicate patient across held-out folds")
        ids |= patients
    groups = {"chest": [], "abdomen GE": [], "abdomen Siemens": []}
    for patient in sorted(ids):
        hdr = ROOT / f"data/processed/ctpd_pairs_v1/{patient}/full_dose_projections.json"
        vendor = json.loads(hdr.read_text())["manufacturer"].upper()
        group = (
            "chest"
            if patient.startswith("C")
            else "abdomen " + ("Siemens" if vendor.startswith("SIEMENS") else "GE")
        )
        groups[group].append(patient)
    refs = [json.loads((RES / f"measurement_vs_image_{v}.json").read_text()) for v in VERSIONS]
    rng = np.random.default_rng(20261202)
    rows = []
    for group, patients in groups.items():
        with ThreadPoolExecutor(max_workers=24) as pool:
            n, sums, squares, errors = map(np.stack, zip(*pool.map(read_patient, patients), strict=True))
        count = len(patients)
        draws = np.vstack([np.ones(count), rng.multinomial(count, np.full(count, 1 / count), size=2000)])
        estimates = []
        for weights in np.array_split(draws, 32):
            variance = weights @ squares - (weights @ sums) ** 2 / (weights @ n)[:, None]
            if not (variance > 0).all():
                raise ValueError("Nonpositive target variance")
            summed = (weights @ errors.reshape(count, -1)).reshape(len(weights), *errors.shape[1:])
            estimates.append((summed / variance[:, None, None, :]).mean(-1))
        estimates = np.concatenate(estimates)
        for i, cond in enumerate(CONDITIONS):
            per_seed = estimates[0, :, i]
            expected = []
            for ref in refs:
                if int(ref[group]["patients"]) != count:
                    raise ValueError(f"{group}: patient count mismatch")
                expected.append(ref[group]["conditions"][cond]["difference"])
            np.testing.assert_allclose(per_seed, expected, atol=3e-6, rtol=0)
            lo, hi = np.quantile(estimates[1:, :, i].mean(1), [0.025, 0.975])
            rows.append(
                {
                    "group": group,
                    "patients": count,
                    "condition": cond,
                    "mean_difference": per_seed.mean(),
                    "low": lo,
                    "high": hi,
                    "min_seed": per_seed.min(),
                    "max_seed": per_seed.max(),
                }
            )
    frame = pd.DataFrame(rows)
    dest = RES / "seed_paired_sensitivity_v12.csv"
    frame.to_csv(dest.with_suffix(".csv.tmp"), index=False)
    dest.with_suffix(".csv.tmp").replace(dest)
    print(frame.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
