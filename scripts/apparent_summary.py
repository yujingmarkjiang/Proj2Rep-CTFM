'Apparent (training-set) agreement of a full-data model, by region and manufacturer.'

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_fold0 import ROOT, vendor  # noqa: E402


def stats(x, t):
    """Per-patient sums so that bootstrap R² is cheap: residual SS and target sum / sum of squares."""
    return ((x - t) ** 2).sum(), t.sum(0), (t**2).sum(0), len(t)


def r2_from(parts):
    rss = sum(p[0] for p in parts)
    s = sum(p[1] for p in parts)
    q = sum(p[2] for p in parts)
    n = sum(p[3] for p in parts)
    return 1 - rss / (q - s**2 / n).sum()


def main(models):
    rng = np.random.default_rng(0)
    for model in models:
        d = np.load(ROOT / "results" / model / "all_apparent.npz", allow_pickle=True)
        P = d["patient"].astype(str)
        V = np.array([vendor(p) for p in P])
        groups = {"chest, Siemens": (P.astype("U1") == "C") & (V == "SI"), "chest, GE": (P.astype("U1") == "C") & (V == "GE"),
                  "abdomen, Siemens": (P.astype("U1") == "L") & (V == "SI"), "abdomen, GE": (P.astype("U1") == "L") & (V == "GE"),
                  "all": np.ones(len(P), bool)}  # fmt: skip
        print(f"{model}: apparent (training-set) R², not validation")
        print(f"  {'group':18s} {'pts':>4s} {'slabs':>6s}  {'raw routine':>22s}  {'raw low':>22s}  {'scanner low image':>17s}")
        for g, s in groups.items():
            cells = []
            for key in ("raw_full", "raw_low", "image_low"):
                ok = s & ~np.isnan(d[key]).any(1)
                pats = np.unique(P[ok])
                if not len(pats):
                    cells.append("—")
                    continue
                per = {p: stats(d[key][ok & (P == p)], d["image_full"][ok & (P == p)]) for p in pats}
                est = r2_from(list(per.values()))
                if key == "image_low":
                    cells.append(f"{est:.3f} ({len(pats)} pts)")
                    continue
                boot = [r2_from([per[p] for p in rng.choice(pats, len(pats))]) for _ in range(200)]
                lo, hi = np.percentile(boot, [2.5, 97.5])
                cells.append(f"{est:.3f} ({lo:.3f}–{hi:.3f})")
            print(f"  {g:18s} {len(np.unique(P[s])):4d} {int(s.sum()):6d}  {cells[0]:>22s}  {cells[1]:>22s}  {cells[2]:>17s}")


if __name__ == "__main__":
    main(sys.argv[1:])
