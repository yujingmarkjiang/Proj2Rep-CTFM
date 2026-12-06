'Version 12 (16,000 steps) against version 11 (8,000 steps): measurement route, equal-training image route and their paired difference, per group and condition.'

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_fold0 import ROOT, vendor  # noqa: E402
from measurement_vs_image import CONDS, r2  # noqa: E402

RUNS = {"measurement_v11": "raw_encoder_v11_stress", "image_v11": "plain_encoder_v11_stress",
        "measurement_v12": "raw_encoder_v12_stress", "image_v12": "plain_encoder_v12_stress"}  # fmt: skip
DIFFS = {"difference_v11": ("measurement_v11", "image_v11"), "difference_v12": ("measurement_v12", "image_v12"),
         "measurement_v12_minus_v11": ("measurement_v12", "measurement_v11"), "image_v12_minus_v11": ("image_v12", "image_v11"),
         "difference_v12_minus_v11": ("difference_v12", "difference_v11")}  # fmt: skip


def main():
    rng = np.random.default_rng(20261125)
    ids = sorted(f.stem for f in (ROOT / "results" / RUNS["image_v11"] / "patients").glob("*.npz"))
    assert all((ROOT / "results" / r / "patients" / f"{p}.npz").exists() for r in RUNS.values() for p in ids if p != "L035")
    groups = {"chest": lambda p: p[0] == "C", "abdomen GE": lambda p: p[0] == "L" and vendor(p) == "GE",
              "abdomen Siemens": lambda p: p[0] == "L" and vendor(p) == "SI"}  # fmt: skip
    stored = {v: json.loads((ROOT / "results" / f).read_text()) for v, f in (("v11", "measurement_vs_image_v11.json"), ("v12", "measurement_vs_image_v12.json"))}
    rows = []
    for name, sel in groups.items():
        g = [p for p in ids if sel(p) and p != "L035"]
        data = {k: {p: dict(np.load(ROOT / "results" / r / "patients" / f"{p}.npz")) for p in g} for k, r in RUNS.items()}
        for c in CONDS:
            def stat(who, d, c=c):
                return r2(np.concatenate([d[p]["raw_" + c] for p in who]), np.concatenate([d[p]["image_full"] for p in who]))
            draws = [rng.choice(g, len(g)) for _ in range(500)]  
            point = {k: stat(g, d) for k, d in data.items()}
            boot = {k: np.array([stat(w, d) for w in draws]) for k, d in data.items()}
            for k, (a, b) in DIFFS.items():
                point[k], boot[k] = point[a] - point[b], boot[a] - boot[b]
            for v in ("v11", "v12"):
                s = stored[v][name]["conditions"][c]
                assert stored[v][name]["patients"] == len(g)
                assert abs(s["difference"] - point[f"difference_{v}"]) < 1e-9 and abs(s["low"] - np.quantile(boot[f"difference_{v}"], 0.025)) < 1e-9, (v, name, c)
            row = {"group": name, "patients": len(g), "condition": c}
            for k in [*RUNS, *DIFFS]:
                row[k], row[f"{k}_low"], row[f"{k}_high"] = point[k], *np.quantile(boot[k], [0.025, 0.975])
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "v12_vs_v11.csv", index=False)
    pd.set_option("display.width", 250)
    cell = lambda r, k: f"{r[k]:+.3f} ({r[k + '_low']:+.3f}, {r[k + '_high']:+.3f})"  # noqa: E731
    for r in out.to_dict("records"):
        print(f"{r['group']:16s} {r['condition']:11s} meas v11 {r['measurement_v11']:.3f} v12 {r['measurement_v12']:.3f} | image v11 {r['image_v11']:.3f} v12 {r['image_v12']:.3f}"
              f" | diff v11 {cell(r, 'difference_v11')} v12 {cell(r, 'difference_v12')} | meas v12-v11 {cell(r, 'measurement_v12_minus_v11')}")


if __name__ == "__main__":
    main()
