'Measurement route (version 10) against the image route trained the same way (plain_encoder_v10), all folds.'

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_fold0 import ROOT, vendor  # noqa: E402

A, B = "raw_encoder_v10_stress", "plain_encoder_v10_stress"
OUT_NAME = "measurement_vs_image.json"
CONDS = ["dose_1", "dose_0.25", "dose_0.1", "dose_0.05", "dose_0.025", "views_2", "views_4", "views_8"]


def r2(x, t):
    return float(np.mean(1 - ((x - t) ** 2).sum(0) / ((t - t.mean(0)) ** 2).sum(0)))


def main():
    rng = np.random.default_rng(20261125)
    ids = sorted(os.path.basename(f)[:-4] for f in glob.glob(str(ROOT / "results" / B / "patients" / "*.npz")))
    groups = {"chest": lambda p: p[0] == "C", "abdomen GE": lambda p: p[0] == "L" and vendor(p) == "GE",
              "abdomen Siemens": lambda p: p[0] == "L" and vendor(p) == "SI"}  # fmt: skip
    out = {}
    for name, sel in groups.items():
        g = [p for p in ids if sel(p) and p != "L035" and (ROOT / "results" / A / "patients" / f"{p}.npz").exists()]
        da = {p: dict(np.load(ROOT / "results" / A / "patients" / f"{p}.npz")) for p in g}
        db = {p: dict(np.load(ROOT / "results" / B / "patients" / f"{p}.npz")) for p in g}
        rows = {}
        for c in CONDS:
            def stat(who, d, c=c):
                return r2(np.concatenate([d[p]["raw_" + c] for p in who]), np.concatenate([d[p]["image_full"] for p in who]))
            draws = [rng.choice(g, len(g)) for _ in range(500)]
            diff = [stat(w, da) - stat(w, db) for w in draws]
            rows[c] = {"measurement": stat(g, da), "image": stat(g, db), "difference": stat(g, da) - stat(g, db),
                       "low": float(np.quantile(diff, 0.025)), "high": float(np.quantile(diff, 0.975))}  # fmt: skip
        out[name] = {"patients": len(g), "conditions": rows}
        print(f"\n{name} ({len(g)} held-out patients)")
        print(f"  {'condition':12s} {'measurement':>12s} {'image':>8s} {'difference (95% CI)':>28s}")
        for c, v in rows.items():
            print(f"  {c:12s} {v['measurement']:12.3f} {v['image']:8.3f}   {v['difference']:+.3f} ({v['low']:+.3f}, {v['high']:+.3f})")
    (ROOT / "results" / OUT_NAME).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        assert len(sys.argv) == 4 and sys.argv[3] != OUT_NAME, "usage: measurement_vs_image.py MEASUREMENT_MODEL IMAGE_MODEL OUT.json"
        A, B, OUT_NAME = f"{sys.argv[1]}_stress", f"{sys.argv[2]}_stress", sys.argv[3]
    main()
