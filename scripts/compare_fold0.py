'Held-out fold-0 agreement by group for several raw-encoder runs (R² against the routine-dose image embedding).'

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PAIR = ROOT / "data/processed/ctpd_full_v1"


def vendor(p):
    m = json.loads((PAIR / p / "full_dose_projections.json").read_text())
    return "SI" if m["manufacturer"].upper().startswith("SIEMENS") else "GE"


def r2(x, t):
    return float(1 - ((x - t) ** 2).sum() / ((t - t.mean(0)) ** 2).sum())


def main(names, fold=0):
    print(f"{'run':34s} {'chest':>13s} {'abd GE':>13s} {'abd SI':>13s} {'all':>13s}   (routine/low)")
    for name in names:
        f = ROOT / "results" / name / f"fold{fold}.npz"
        if not f.exists():
            print(f"{name:34s} (not finished)")
            continue
        d = np.load(f, allow_pickle=True)
        P = d["patient"].astype(str)
        keep = P != "L035"
        V = np.array([vendor(p) if p[0] == "L" else "" for p in P])
        groups = {"chest": np.char.startswith(P, "C"), "abd GE": (V == "GE"), "abd SI": (V == "SI"), "all": np.ones(len(P), bool)}
        cells = []
        for g in groups.values():
            s = g & keep
            cells.append(f"{r2(d['raw_full'][s], d['image_full'][s]):.3f}/{r2(d['raw_low'][s], d['image_full'][s]):.3f}")
        print(f"{name:34s} " + " ".join(f"{c:>13s}" for c in cells))


if __name__ == "__main__":
    args = sys.argv[1:]
    fold = 0
    if args[:1] == ["--fold"]:
        fold, args = int(args[1]), args[2:]
    main(args, fold)
