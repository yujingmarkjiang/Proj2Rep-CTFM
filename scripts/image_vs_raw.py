'Raw route against the image control at the supplied low dose, per fold and pooled (Siemens patients with'

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_fold0 import ROOT, vendor  # noqa: E402


def r2(x, t):
    return float(1 - ((x - t) ** 2).sum() / ((t - t.mean(0)) ** 2).sum())


def main(raw="raw_encoder_v10", image="image_control_v10"):
    pooled = {}
    print(f"{'fold':>4s} {'region':8s} {'pts':>4s}  {'frozen on scanner low':>21s}  {'trained on scanner low':>22s}  {'raw (' + raw + ')':>24s}")
    for f in range(5):
        fi, fr = ROOT / "results" / image / f"fold{f}.npz", ROOT / "results" / raw / f"fold{f}.npz"
        if not (fi.exists() and fr.exists()):
            continue
        ic, rv = np.load(fi, allow_pickle=True), np.load(fr, allow_pickle=True)
        Pi, Pr = ic["patient"].astype(str), rv["patient"].astype(str)
        for reg, name in (("C", "chest"), ("L", "abdomen")):
            pats = sorted({p for p in Pi if p[0] == reg and p != "L035" and vendor(p) == "SI" and not np.isnan(ic["image_low"][Pi == p]).any()})
            si, sr = np.isin(Pi, pats), np.isin(Pr, pats)
            rows = (ic["image_low"][si], ic["raw_low"][si], rv["raw_low"][sr], ic["image_full"][si])
            for k, v in zip(("frozen", "trained", "raw", "target"), rows):
                pooled.setdefault(name, {}).setdefault(k, []).append(v)
            print(f"{f:4d} {name:8s} {len(pats):4d}  {r2(rows[0], rows[3]):21.3f}  {r2(rows[1], rows[3]):22.3f}  {r2(rows[2], rows[3]):24.3f}")
    for name, d in pooled.items():
        t = np.concatenate(d["target"])
        print(f"pool {name:8s}       {r2(np.concatenate(d['frozen']), t):21.3f}  {r2(np.concatenate(d['trained']), t):22.3f}  {r2(np.concatenate(d['raw']), t):24.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
