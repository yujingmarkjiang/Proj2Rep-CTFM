"""Average complete-grid draw-specific R² on matched patient-cluster resamples."""

import csv

import numpy as np
from refine import OUT, r2s, sums
from threadpoolctl import threadpool_limits


def rows_for_fold(fold):
    records = []
    for path in (OUT, OUT / "draw1"):
        with np.load(path / f"fold{fold}_full_grid_held_out.npz") as archive:
            records.append({key: archive[key] for key in archive.files})
    first, second = records
    for key in ("patient", "z0", "reference_row", "image_full"):
        np.testing.assert_array_equal(first[key], second[key])
    who, truth = first["patient"], first["image_full"]
    rows = []
    for letter, region in (("C", "chest"), ("L", "abdomen")):
        ids = sorted(p for p in set(who) if p.startswith(letter))
        rng = np.random.default_rng(20261202 + fold + ord(letter))
        draws = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=2000)
        weights = np.vstack([np.ones(len(ids)), draws])
        for dose in ("full", "low"):
            row = {
                "fold": fold,
                "vendor": {10: "GE", 11: "Siemens"}[fold],
                "region": region,
                "dose": dose,
                "patients": len(ids),
                "slabs": int(np.isin(who, ids).sum()),
            }
            point_estimates, changes = [], []
            for d, rec in enumerate(records):
                scores = []
                for which in ("parent", "refined"):
                    arr = rec[f"{which}_{dose}"]
                    stats = [sums(arr[who == p], truth[who == p]) for p in ids]
                    scores.append(r2s(stats, weights)[0])
                point_estimates.append([scores[0][0], scores[1][0]])
                delta = scores[1] - scores[0]
                changes.append(delta)
                lo, hi = np.quantile(delta[1:], [0.025, 0.975])
                row.update(
                    {
                        f"draw{d}_parent_r2": scores[0][0],
                        f"draw{d}_refined_r2": scores[1][0],
                        f"draw{d}_delta_r2": delta[0],
                        f"draw{d}_ci_low": lo,
                        f"draw{d}_ci_high": hi,
                    }
                )
            mean_parent, mean_refined = np.mean(point_estimates, axis=0)
            combined = np.mean(changes, axis=0)
            ci_low, ci_high = np.quantile(combined[1:], [0.025, 0.975])
            row.update(
                parent_r2=mean_parent,
                refined_r2=mean_refined,
                delta_r2=combined[0],
                ci_low=ci_low,
                ci_high=ci_high,
            )
            rows.append(row)
    return rows


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        data = rows_for_fold(10) + rows_for_fold(11)
    with (OUT / "two_draw_full_grid_metrics.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
