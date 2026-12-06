'Leave one manufacturer out against five-fold cross-validation, on the same test patients.'

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_raw_vs_image as base  # noqa: E402

ROOT = base.ROOT
SOURCES = {"lomo_measurement": "raw_encoder_lomo_stress", "lomo_image": "plain_encoder_lomo_stress",
           "cv_measurement": "raw_encoder_v10_stress", "cv_image": "plain_encoder_v10_stress"}  # fmt: skip
DIFFERENCES = {"lomo_difference": ("lomo_measurement", "lomo_image"), "cv_difference": ("cv_measurement", "cv_image"),
               "cost_measurement": ("cv_measurement", "lomo_measurement"), "cost_image": ("cv_image", "lomo_image")}  # fmt: skip
ORDER = ["lomo_measurement", "lomo_image", "lomo_difference", "cv_measurement", "cv_image", "cv_difference", "cost_measurement", "cost_image"]
CONDITIONS = ["dose_1", "dose_0.25", "dose_0.1", "dose_0.05", "dose_0.025", "views_2", "views_4", "views_8"]
DRAWS = 2000
OUT = ROOT / "results" / "lomo_summary.csv"


def path(source, p):
    return ROOT / "results" / SOURCES[source] / "patients" / f"{p}.npz"


def sums(x, t):
    """Per-patient sums from which R² of any weighted set of patients follows: squared error, target, target², slabs."""
    x, t = x.astype(np.float64), t.astype(np.float64)
    return ((x - t) ** 2).sum(0), t.sum(0), (t**2).sum(0), np.full(t.shape[1], len(t), np.float64)


def r2w(S, w):
    """R² (mean over features) of the pooled slabs of the patients in S, patient i counted w[.., i] times."""
    sse, st, st2, n = (np.stack([s[i] for s in S]) for i in range(4))
    w = np.atleast_2d(w).astype(np.float64)
    return np.mean(1 - (w @ sse) / (w @ st2 - (w @ st) ** 2 / (w @ n)), 1)


def main(partial=False):
    frame = pd.concat([base.patients(body=b)[0] for b in "CL"], ignore_index=True)
    rng = np.random.default_rng(20261126)
    rows = []
    for fold, trained in base.LOMO.items():
        tested = "GE" if trained == "SIEMENS" else "SIEMENS"
        split = base.split(frame, fold)
        test = split[split.fold == fold]
        assert set(test.siemens) == {int(tested == "SIEMENS")}
        for region, letter in (("chest", "C"), ("abdomen", "L")):
            expected = [p for p in test.patient if p[0] == letter]
            ids = [p for p in expected if all(path(s, p).exists() for s in SOURCES)]
            if len(ids) < len(expected):
                missing = {s: sum(not path(s, p).exists() for p in expected) for s in SOURCES}
                msg = f"train {trained}, test {tested} {region}: {len(ids)} of {len(expected)} patients complete; missing files {missing}"
                if not partial:
                    sys.exit(msg + " (use --partial for an interim table)")
                print("INCOMPLETE", msg)
            if len(ids) < 2:
                continue
            data = {s: {p: dict(np.load(path(s, p))) for p in ids} for s in SOURCES}
            for p in ids:  
                ref = data["lomo_measurement"][p]
                for s in SOURCES:
                    assert np.allclose(data[s][p]["z0"], ref["z0"]) and np.allclose(data[s][p]["image_full"], ref["image_full"], atol=0.1), (s, p)  
            w = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), DRAWS)  
            one = np.ones(len(ids))
            for c in CONDITIONS:
                S = {s: [sums(data[s][p][f"raw_{c}"], data[s][p]["image_full"]) for p in ids] for s in SOURCES}
                point = {s: r2w(S[s], one)[0] for s in SOURCES}
                boot = {s: r2w(S[s], w) for s in SOURCES}
                for d, (a, b) in DIFFERENCES.items():
                    point[d], boot[d] = point[a] - point[b], boot[a] - boot[b]
                row = {"fold_id": fold, "train_manufacturer": trained, "test_manufacturer": tested, "region": region,
                       "patients": len(ids), "patients_expected": len(expected), "condition": c}  # fmt: skip
                for q in ORDER:
                    row[q], row[f"{q}_low"], row[f"{q}_high"] = point[q], *np.quantile(boot[q], [0.025, 0.975])
                rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    cell = lambda r, q: f"{r[q]:+.3f} ({r[q + '_low']:+.3f}, {r[q + '_high']:+.3f})"  # noqa: E731
    for (tr, te, region, n), g in out.groupby(["train_manufacturer", "test_manufacturer", "region", "patients"], sort=False):
        print(f"\ntrain {tr} -> test {te}, {region} ({n} patients)")
        print(f"  {'condition':11s} {'LOMO meas':>9s} {'LOMO image':>10s} {'meas - image (LOMO)':>26s} {'CV meas':>8s} {'CV image':>8s} "
              f"{'CV - LOMO, measurement':>26s} {'CV - LOMO, image':>26s}")  # fmt: skip
        for r in g.to_dict("records"):
            print(f"  {r['condition']:11s} {r['lomo_measurement']:9.3f} {r['lomo_image']:10.3f} {cell(r, 'lomo_difference'):>26s} "
                  f"{r['cv_measurement']:8.3f} {r['cv_image']:8.3f} {cell(r, 'cost_measurement'):>26s} {cell(r, 'cost_image'):>26s}")  # fmt: skip
    print("\nwritten", OUT)


if __name__ == "__main__":
    for v in ("11", "12"):  
        if f"--v{v}" in sys.argv[1:]:
            SOURCES = {"lomo_measurement": f"raw_encoder_lomo{v}_stress", "lomo_image": f"plain_encoder_lomo{v}_stress",
                       "cv_measurement": f"raw_encoder_v{v}_stress", "cv_image": f"plain_encoder_v{v}_stress"}  # fmt: skip
            OUT = ROOT / "results" / f"lomo_summary_v{v}.csv"
    for seed in ("2", "3"):  
        if f"--seed{seed}" in sys.argv[1:]:
            SOURCES = {"lomo_measurement": f"raw_encoder_lomo12_seed{seed}_stress", "lomo_image": f"plain_encoder_lomo12_seed{seed}_stress",
                       "cv_measurement": f"raw_encoder_v12_seed{seed}_stress", "cv_image": f"plain_encoder_v12_seed{seed}_stress"}  # fmt: skip
            OUT = ROOT / "results" / f"lomo_summary_v12_seed{seed}.csv"
    main("--partial" in sys.argv[1:])
