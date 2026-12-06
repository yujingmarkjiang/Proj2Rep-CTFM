'Supervised waveform residual for mortality on top of conventional spirometry.'

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from evaluate_spiro_mortality import (
    BANK,
    HORIZON,
    SEED,
    SETS,
    blocks,
    cindex,
    cox,  # fmt: skip
    design,
    load,
    risk,
    summarize,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from spiro_encoder import SpirometryEncoder
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/spiro_mortality_v1/supervised"
CHECKPOINT = ROOT / "checkpoints/spiro_encoder_v1/encoder.pt"
CURVES = 8
ARMS = {
    "pretrained_finetuned": {"pretrained": True, "frozen": False},
    "pretrained_frozen": {"pretrained": True, "frozen": True},
    "scratch": {"pretrained": False, "frozen": False},
}


def curve_tensor(d):
    """Up to CURVES accepted maneuvers per person, zero-padded with a mask."""
    x = np.zeros((len(d), CURVES, 3, 128), "float32")
    mask = np.zeros((len(d), CURVES), bool)
    for bank in d.bank.unique():
        with np.load(BANK / f"{bank}.npz") as z:
            ids, curves = z["ids"], z["x"]
        rows = np.flatnonzero((d.bank == bank).to_numpy())
        start = np.searchsorted(ids, d.seqn.to_numpy()[rows], "left")
        stop = np.searchsorted(ids, d.seqn.to_numpy()[rows], "right")
        for r, a, b in zip(rows, start, stop, strict=True):
            n = min(b - a, CURVES)
            x[r, :n] = curves[a : a + n]
            mask[r, :n] = True
    if not mask[:, 0].all():
        raise ValueError("Cohort member without a waveform")
    return torch.from_numpy(x), torch.from_numpy(mask)


class Residual(nn.Module):
    def __init__(self, pretrained, frozen, seed):
        super().__init__()
        state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        torch.manual_seed(seed)
        self.encoder = SpirometryEncoder(**state["config"])
        if pretrained:
            self.encoder.load_state_dict(state["state"])
        self.frozen = frozen
        self.encoder.requires_grad_(not frozen)
        self.head = nn.Sequential(
            nn.LayerNorm(192), nn.Linear(192, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1)
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, mask):
        b, k = mask.shape
        with torch.set_grad_enabled(not self.frozen and self.training):
            z = self.encoder.embed(x[mask])
        pooled = torch.zeros(b, k, 192, device=x.device, dtype=z.dtype)
        pooled[mask] = z
        pooled = pooled.sum(1) / mask.sum(1, keepdim=True)
        return self.head(pooled).squeeze(-1)


def partial_likelihood(score, t, e):
    """Negative Breslow log partial likelihood within a batch."""
    order = torch.argsort(t, descending=True)
    s, e = score[order], e[order]
    return -((s - torch.logcumsumexp(s, 0)) * e).sum() / e.sum().clamp_min(1)


@torch.inference_mode()
def predict(model, x, mask, device):
    model.eval()
    return torch.cat([
        model(x[i : i + 2048].to(device), mask[i : i + 2048].to(device)).float().cpu()
        for i in range(0, len(x), 2048)
    ]).numpy()  # fmt: skip


def fit(arm, seed, x, mask, offset, t, e, tr, va, device, epochs=40, patience=6):
    model = Residual(**ARMS[arm], seed=seed).to(device)
    groups = [{"params": model.head.parameters(), "lr": 1e-3}]
    if not model.frozen:
        groups.append({"params": model.encoder.parameters(), "lr": 5e-5 if ARMS[arm]["pretrained"] else 3e-4})
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    rng = np.random.default_rng(seed)
    off = torch.from_numpy(offset).float()
    tt, ee = torch.from_numpy(t).float(), torch.from_numpy(e).float()
    best, best_state, wait = -np.inf, None, 0
    history = []
    for epoch in range(epochs):
        model.train()
        if model.frozen:
            model.encoder.eval()
        for idx in np.array_split(rng.permutation(tr), max(1, len(tr) // 1024)):
            r = model(x[idx].to(device), mask[idx].to(device)).float()
            loss = partial_likelihood(r + off[idx].to(device), tt[idx].to(device), ee[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        r = predict(model, x[va], mask[va], device)
        c = cindex(t[va], e[va], offset[va] + r, horizon=np.inf)
        history.append(c)
        if c > best + 1e-5:
            best, wait = c, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, {"best_validation_c": best, "offset_validation_c": cindex(t[va], e[va], offset[va], horizon=np.inf),
                   "epochs": len(history), "history": history}  # fmt: skip


def run(arm, seeds, device, reference):
    OUT.mkdir(parents=True, exist_ok=True)
    d, wave = load()
    parts = blocks(d, wave)
    old = (d.cohort == "nhanes3").to_numpy()
    x, mask = curve_tensor(d)
    t = np.minimum(d.months.to_numpy(float), HORIZON)
    e = (d.died.to_numpy() * (d.months.to_numpy() <= HORIZON)).astype(float)
    penalty = json.loads((OUT.parent / "summary.json").read_text())["penalties"][reference]["selected"]
    names = SETS[reference]
    old_idx = np.flatnonzero(old)
    y_old = e[old]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(y_old, y_old))
    full_x = design(parts, names, old_idx)
    full_offset = risk(cox(full_x[old], d.months.to_numpy()[old], d.died.to_numpy()[old], penalty), full_x)
    internal = np.zeros((len(seeds), old.sum()))
    internal_offset = np.zeros(old.sum())
    external = np.zeros((len(seeds), (~old).sum()))
    logs = []
    for f, (tr, te) in enumerate(folds):
        tr_g, te_g = old_idx[tr], old_idx[te]
        fx = design(parts, names, tr_g)
        m = cox(fx[tr_g], d.months.to_numpy()[tr_g], d.died.to_numpy()[tr_g], penalty)
        offset = risk(m, fx)
        internal_offset[te] = offset[te_g]
        for s, seed in enumerate(seeds):
            fit_idx, val_idx = train_test_split(tr_g, test_size=0.15, random_state=seed + f, stratify=e[tr_g])
            model, log = fit(arm, seed + f, x, mask, offset, t, e, fit_idx, val_idx, device)
            internal[s, te] = predict(model, x[te_g], mask[te_g], device)
            external[s] += predict(model, x[~old], mask[~old], device) / len(folds)
            logs.append({"fold": f, "seed": seed} | log)
            print(arm, f, seed, round(log["offset_validation_c"], 4), round(log["best_validation_c"], 4), log["epochs"], flush=True)
    new, hist = d[~old].reset_index(drop=True), d[old].reset_index(drop=True)
    ext = {reference: full_offset[~old], f"{reference}+{arm}": full_offset[~old] + external.mean(0)}
    inn = {reference: internal_offset, f"{reference}+{arm}": internal_offset + internal.mean(0)}
    pairs = [(f"{reference}+{arm}", reference)]
    result = {
        "arm": arm, "reference": reference, "seeds": seeds, "curves_per_person": CURVES,
        "external": summarize(new, ext, pairs, 60, 1000, 64),
        "internal_crossfit": summarize(hist, inn, pairs, 120, 1000, 64),
        "external_residual_sd": float(external.mean(0).std()),
        "training": logs,
    }
    (OUT / f"{arm}.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
    pd.DataFrame({"cohort": new.cohort, "seqn": new.seqn, "offset": ext[reference], "residual": external.mean(0)}).to_csv(
        OUT / f"{arm}_external.csv", index=False
    )
    pd.DataFrame({"seqn": hist.seqn, "offset": internal_offset, "residual": internal.mean(0)}).to_csv(
        OUT / f"{arm}_internal.csv", index=False
    )
    for scope in ("external", "internal_crossfit"):
        for k, v in result[scope].items():
            print(scope, k, f"{v['estimate']:+.4f} [{v['low']:+.4f}, {v['high']:+.4f}]", v.get("p_two_sided", ""))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=list(ARMS), required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--reference", default="conventional")
    a = p.parse_args()
    run(a.arm, a.seeds, a.device, a.reference)
