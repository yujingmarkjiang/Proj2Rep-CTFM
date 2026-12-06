'Diagnostics for the Siemens-abdomen view-reduction weakness (2026-11-27, docs/RAW_CT_STUDY_DESIGN.md).'

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_fold0 import ROOT, vendor  # noqa: E402

CONDS = ["dose_1", "dose_0.25", "dose_0.1", "dose_0.05", "dose_0.025", "views_2", "views_4", "views_8"]
GROUPS = {"chest": lambda p: p[0] == "C", "abd GE": lambda p: p[0] == "L" and vendor(p) == "GE",
          "abd SI": lambda p: p[0] == "L" and vendor(p) == "SI"}  # fmt: skip


def r2(x, t):
    return float(np.mean(1 - ((x - t) ** 2).sum(0) / ((t - t.mean(0)) ** 2).sum(0)))


def fold0():
    d = np.load(ROOT / "results/raw_encoder_v10/fold0.npz", allow_pickle=True)
    return sorted(set(d["patient"].astype(str)) - {"L035"})


def load(model, ids):
    return {p: dict(np.load(ROOT / "results" / model / "patients" / f"{p}.npz")) for p in ids
            if (ROOT / "results" / model / "patients" / f"{p}.npz").exists()}  # fmt: skip


def stress_by_group(model, ids=None, conds=CONDS, key="raw_"):
    ids = ids or fold0()
    d = load(model, ids)
    out = {}
    for g, sel in GROUPS.items():
        who = [p for p in d if sel(p)]
        if not who:
            continue
        t = np.concatenate([d[p]["image_full"] for p in who])
        out[g] = {c: r2(np.concatenate([d[p][key + c] for p in who]), t) for c in conds if key + c in d[who[0]]}
        out[g]["n"] = len(who)
    return out


def offsets(models):
    ids = fold0()
    off = {}
    for m in models:
        d = load(m, ids)
        print(f"\n{m}: R2 (feature mean) / with the group's mean error removed / share of squared error that is the group offset")
        for g, sel in GROUPS.items():
            who = [p for p in d if sel(p)]
            t = np.concatenate([d[p]["image_full"] for p in who])
            cells = []
            for c in CONDS:
                x = np.concatenate([d[p]["raw_" + c] for p in who])
                e = x - t
                off[m, g, c] = e.mean(0)
                cells.append(f"{c[5:] if c[0]=='d' else 'v'+c[6:]}: {r2(x, t):.3f}/{r2(x - e.mean(0), t):.3f}/{(e.mean(0)**2).sum()/(e**2).mean(0).sum():.2f}")
            print(f"  {g:7s} n={len(who):2d} " + "  ".join(cells))
    if len(models) > 1:
        print("\ncosine of the group offset vectors between models (abd SI)")
        for c in CONDS:
            row = []
            for i, a in enumerate(models):
                for b in models[i + 1 :]:
                    u, v = off[a, "abd SI", c], off[b, "abd SI", c]
                    row.append(f"{a[:14]}~{b[:14]} {float(u @ v / np.linalg.norm(u) / np.linalg.norm(v)):+.2f}")
            print(f"  {c:11s} " + "  ".join(row))
        for m in models:
            u = [off[m, "abd SI", c] for c in ("dose_1", "views_2", "views_4", "views_8")]
            print(f"  {m}: |offset| dose_1 {np.linalg.norm(u[0]):.3f}; views 2/4/8 {np.linalg.norm(u[1]):.3f} {np.linalg.norm(u[2]):.3f} {np.linalg.norm(u[3]):.3f};"
                  f" cos(v2,v4) {u[1]@u[2]/np.linalg.norm(u[1])/np.linalg.norm(u[2]):+.2f} cos(v4,v8) {u[2]@u[3]/np.linalg.norm(u[2])/np.linalg.norm(u[3]):+.2f}")


def table(names):
    import compare_fold0

    compare_fold0.main(names)
    print(f"\n{'stress, fold 0 (feature-mean R2)':34s} group    " + " ".join(f"{c.replace('dose_', 'd').replace('views_', 'v'):>7s}" for c in CONDS))
    for n in names:
        s = n if (ROOT / "results" / n / "patients").exists() else n + "_stress"
        if not (ROOT / "results" / s / "patients").exists():
            print(f"{n:34s} (no stress files)")
            continue
        for g, v in stress_by_group(s).items():
            print(f"{n:34s} {g:7s}{v['n']:2d} " + " ".join(f"{v.get(c, float('nan')):7.3f}" for c in CONDS))


def versus(args):
    'versus A_stress B_stress OUT.json: measurement route A against image route B on the same held-out patients, in the'
    A, B, out_name = args
    rng = np.random.default_rng(20261125)
    ids = sorted(os.path.basename(f)[:-4] for f in glob.glob(str(ROOT / "results" / B / "patients" / "*.npz")))
    groups = {"chest": GROUPS["chest"], "abdomen GE": GROUPS["abd GE"], "abdomen Siemens": GROUPS["abd SI"]}
    out = {}
    for name, sel in groups.items():
        g = [p for p in ids if sel(p) and p != "L035" and (ROOT / "results" / A / "patients" / f"{p}.npz").exists()]
        da, db = load(A, g), load(B, g)
        rows = {}
        for c in CONDS:
            def stat(who, d, c=c):
                return r2(np.concatenate([d[p]["raw_" + c] for p in who]), np.concatenate([d[p]["image_full"] for p in who]))
            draws = [rng.choice(g, len(g)) for _ in range(500)]
            diff = [stat(w, da) - stat(w, db) for w in draws]
            rows[c] = {"measurement": stat(g, da), "image": stat(g, db), "difference": stat(g, da) - stat(g, db),
                       "low": float(np.quantile(diff, 0.025)), "high": float(np.quantile(diff, 0.975))}  # fmt: skip
        out[name] = {"patients": len(g), "conditions": rows}
        print(f"\n{name} ({len(g)} held-out patients)   {A} vs {B}")
        print(f"  {'condition':12s} {'measurement':>12s} {'image':>8s} {'difference (95% CI)':>28s}")
        for c, v in rows.items():
            print(f"  {c:12s} {v['measurement']:12.3f} {v['image']:8.3f}   {v['difference']:+.3f} ({v['low']:+.3f}, {v['high']:+.3f})")
    assert "measurement_vs_image.json" != out_name, "would overwrite the version 10 result"
    (ROOT / "results" / out_name).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    {"offsets": offsets, "table": table, "versus": versus}[sys.argv[1]](sys.argv[2:])
