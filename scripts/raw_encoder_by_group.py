'Agreement of a detector-measurement encoder with the image encoder, by body region and manufacturer.'

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_raw_vs_image import ROOT, patients  # noqa: E402

OUT = ROOT / "results" / sys.argv[1]
BODY = sys.argv[2] if len(sys.argv) > 2 else "C"


def r2(x, t):
    return float(np.mean(1 - ((x - t) ** 2).sum(0) / ((t - t.mean(0)) ** 2).sum(0)))


def retrieval(x, t):
    mu, sd = t.mean(0), t.std(0)
    x, t = (x - mu) / sd, (t - mu) / sd
    d = (x**2).sum(1)[:, None] - 2 * x @ t.T + (t**2).sum(1)[None]
    return float((d.argmin(1) == np.arange(len(x))).mean())


parts = [dict(np.load(f)) for f in sorted(OUT.glob("fold*.npz"))]
a = {k: np.concatenate([p[k] for p in parts]) for k in ("patient", "image_full", "image_low", "raw_full", "raw_low")}
frame = pd.concat([patients(body=b)[0] for b in BODY], ignore_index=True).set_index("patient")
region = np.array(["chest" if p[0] == "C" else "abdomen" for p in a["patient"]])
maker = np.where(frame.siemens.reindex(a["patient"]).to_numpy() == 1, "Siemens", "GE")
has_low = ~np.isnan(a["image_low"][:, 0])
rng = np.random.default_rng(20261120)
result = {}
for name, pick in [(f"{r}, {m}", (region == r) & ((maker == m) | (m == "all"))) for r in sorted(set(region)) for m in ("all", "GE", "Siemens")]:
    ids = a["patient"][pick]
    rows = {p: np.flatnonzero(pick & (a["patient"] == p)) for p in np.unique(ids)}

    def stats(idx):
        out = {"routine": r2(a["raw_full"][idx], a["image_full"][idx]), "tenth": r2(a["raw_low"][idx], a["image_full"][idx])}
        j = idx[has_low[idx]]
        if len(j) > 50:
            out["tenth_low_subset"] = r2(a["raw_low"][j], a["image_full"][j])
            out["scanner_low_image"] = r2(a["image_low"][j], a["image_full"][j])
        return out

    idx = np.flatnonzero(pick)
    point = stats(idx)
    boot = pd.DataFrame([stats(np.concatenate([rows[p] for p in rng.choice(list(rows), len(rows))])) for _ in range(300)])
    result[name] = {"patients": len(rows), "slabs": int(pick.sum()), "retrieves_own_slab": retrieval(a["raw_full"][idx], a["image_full"][idx]),
                    **{k: {"estimate": v, "low": float(boot[k].quantile(0.025)), "high": float(boot[k].quantile(0.975))} for k, v in point.items()}}  # fmt: skip
    print(f"{name:18s} n={len(rows):3d}", " ".join(f"{k} {v:.3f}" for k, v in point.items()), f"retrieval {result[name]['retrieves_own_slab']:.2f}")
(OUT / "by_group.json").write_text(json.dumps(result, indent=2) + "\n")
