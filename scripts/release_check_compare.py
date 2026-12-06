"Check of the public package on the study data, part 2: package outputs against the study's stored results."

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
work = sys.argv[1] if len(sys.argv) > 1 else "work_study"
model = sys.argv[2] if len(sys.argv) > 2 else "raw_encoder_v11"
W = ROOT / "data/processed/proj2rep_release_check" / work / "stress"
S = ROOT / "results" / f"{model}_stress" / "patients"


def r2(x, t):
    return float(np.mean(1 - ((x - t) ** 2).sum(0) / ((t - t.mean(0)) ** 2).sum(0)))


acc, grid = {}, 0
files = sorted(W.glob("fold*/*.npz"))
for f in files:
    a, b = np.load(f), np.load(S / f.name)
    if len(a["z0"]) != len(b["z0"]) or np.abs(a["z0"] - b["z0"]).max() > 1e-6:
        grid += 1
        print("slab grid differs:", f.stem, len(a["z0"]), len(b["z0"]))
        continue
    group = ("chest" if f.stem[0] == "C" else "abdomen", )
    for k in [k for k in a.files if k.startswith(("raw_", "plain_"))] + ["teacher_full"]:
        kb = "image_full" if k == "teacher_full" else k
        if kb in b.files:
            acc.setdefault((group[0], k), []).append((a[k], b[kb], a["teacher_full"], b["image_full"]))
rows = []
for (g, k), parts in sorted(acc.items()):
    x, y, ta, tb = (np.concatenate([p[i] for p in parts]) for i in range(4))
    rows.append({"region": g, "key": k, "cases": len(parts), "rel_rmse": float(np.sqrt(((x - y) ** 2).mean()) / tb.std(0).mean()),
                 "r2_package": r2(x, ta), "r2_study": r2(y, tb)})  # fmt: skip
t = pd.DataFrame(rows)
t["r2_diff"] = t.r2_package - t.r2_study
out = ROOT / "results/release_check"
out.mkdir(parents=True, exist_ok=True)
t.to_csv(out / f"{work}_vs_{model}.csv", index=False)
pd.set_option("display.width", 200)
print(f"{len(files)} package files, {grid} with a different slab grid")
print(t.round(4).to_string(index=False))
