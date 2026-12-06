"""Refine and evaluate the final CT-FM residual block using a fixed target support split."""

import argparse
import copy
import csv
import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import train_raw_encoder_v2 as v2
from fewshot_adaptation import r2s, sums

OUT = ROOT / "results/backbone_refinement_v1"
STEPS = 96
BATCH = 16


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def indices(who, patients, count):
    selected = []
    for patient in sorted(patients):
        where = np.flatnonzero(who == patient)
        if not len(where):
            raise ValueError(f"No physical-grid slabs for {patient}")
        selected.extend(
            where[
                np.linspace(0, len(where) - 1, min(len(where), count))
                .round()
                .astype(int)
            ]
        )
    return np.array(selected)


class Slabs(Dataset):
    def __init__(self, fold, who, z):
        self.who = who
        self.z = z
        self.fold = fold
        self.banks = {}

    def __len__(self):
        return 2 * len(self.who)

    def __getitem__(self, index):
        i, dose = divmod(index, 2)
        patient = self.who[i]
        if patient not in self.banks:
            self.banks[patient] = v2.Bank(patient, f"lomo_{self.fold}", False)
        return self.banks[patient].slab(self.z[i], False, dose)


def prefix(net, x):
    x = net.conv_init(x)
    for layer in net.layers[:-1]:
        x = layer["downsample"](layer["blocks"](x))
    for block in net.layers[-1]["blocks"][:-1]:
        x = block(x)
    return x


def embeddings(block, hidden):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = block(hidden).float()
    return h.mean((2, 3, 4)), F.adaptive_avg_pool3d(h, (1, v2.GRID, v2.GRID)).flatten(
        2
    ).transpose(1, 2)


def batches(fold, who, z, workers):
    return DataLoader(
        Slabs(fold, who, z),
        batch_size=6,
        num_workers=workers,
        pin_memory=True,
        prefetch_factor=2 if workers else None,
    )


def cache(model, fold, who, z, device, workers):
    pieces = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x in batches(fold, who, z, workers):
            x = x.to(device, non_blocking=True, memory_format=torch.channels_last_3d)
            hidden = prefix(model.net, x)
            if not pieces:
                
                g, r = embeddings(model.net.layers[-1]["blocks"][-1], hidden)
                old_g, old_r = model(x)
                torch.testing.assert_close(g, old_g, atol=0, rtol=0)
                torch.testing.assert_close(r, old_r, atol=0, rtol=0)
            pieces.append(hidden.detach())
    return torch.cat(pieces)


def train(model, hidden, target, regions, who, fold, device):
    block = model.net.layers[-1]["blocks"][-1].requires_grad_(True)
    baseline = copy.deepcopy(block).requires_grad_(False)
    opt = torch.optim.AdamW(block.parameters(), lr=5e-6, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=5e-7)
    sd = target.std(0).clamp_min(1e-4)
    region_sd = regions.flatten(0, 1).std(0).clamp_min(1e-4)
    rng = np.random.default_rng(20261202 + fold)
    exam_indices = [np.flatnonzero(who == p) for p in np.unique(who)]
    losses = []
    for step in range(STEPS):
        exams = rng.integers(len(exam_indices), size=BATCH)
        rows = np.array([rng.choice(exam_indices[i]) for i in exams])
        examples = 2 * rows + rng.integers(2, size=BATCH)
        ix = torch.as_tensor(rows, device=device)
        ex = torch.as_tensor(examples, device=device)
        global_pred, regional_pred = embeddings(
            block, hidden[ex].contiguous(memory_format=torch.channels_last_3d)
        )
        loss = ((global_pred - target[ix]) / sd).square().mean() + (
            (regional_pred - regions[ix]) / region_sd
        ).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(block.parameters(), 5.0)
        opt.step()
        schedule.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 24 == 0:
            print(
                f"fold {fold} step {step + 1}/{STEPS} loss {np.mean(losses[-24:]):.5f}",
                flush=True,
            )
    changes = {
        name: float((v.detach() - dict(baseline.named_parameters())[name]).norm())
        for name, v in block.named_parameters()
    }
    assert changes["conv1.weight"] > 0 and changes["conv2.weight"] > 0
    return baseline, changes, losses


def bootstrap_metrics(fold, who, target, predictions):
    rows = []
    for letter, region in (("C", "chest"), ("L", "abdomen")):
        ids = sorted(p for p in np.unique(who) if p.startswith(letter))
        rng = np.random.default_rng(20261202 + fold + ord(letter))
        w = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=2000)
        weights = np.vstack([np.ones(len(ids)), w])
        for dose in ("full", "low"):
            scores = []
            for name in ("parent", "refined"):
                pred = predictions[f"{name}_{dose}"]
                stats = [sums(pred[who == p], target[who == p]) for p in ids]
                scores.append(r2s(stats, weights)[0])
            change = scores[1] - scores[0]
            lo, hi = np.quantile(change[1:], [0.025, 0.975])
            rows.append(
                {
                    "fold": fold,
                    "vendor": {10: "GE", 11: "Siemens"}[fold],
                    "region": region,
                    "dose": dose,
                    "patients": len(ids),
                    "slabs": int(np.isin(who, ids).sum()),
                    "parent_r2": scores[0][0],
                    "refined_r2": scores[1][0],
                    "delta_r2": change[0],
                    "ci_low": lo,
                    "ci_high": hi,
                }
            )
    return rows


def run(fold, workers, draw_index=0):
    out_dir = OUT if draw_index == 0 else OUT / f"draw{draw_index}"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    device = torch.device("cuda")
    torch.manual_seed(20261202 + fold)
    torch.cuda.manual_seed_all(20261202 + fold)
    draw_file = ROOT / "results/fewshot/draws.json"
    draw = json.loads(draw_file.read_text())[str(fold)]
    support = sorted(draw["adapt"][f"10_{draw_index}"])
    held_out = sorted(draw["common"]["C"] + draw["common"]["L"])
    assert len(support) == 20 and not set(support) & set(held_out)
    parent = (
        ROOT / f"checkpoints/fewshot_v12/raw_{fold}_n10_d{draw_index}/fold{fold}.pt"
    )
    targets = ROOT / f"results/raw_encoder_lomo12/fold{fold}.npz"
    with np.load(targets) as a:
        all_ids, all_z = a["patient"], a["z0"]
        tr = indices(all_ids, support, 12)
        teacher = torch.from_numpy(a["image_full"][tr]).to(device)
        regions = torch.from_numpy(a["image_full_regions"][tr]).to(
            device, dtype=torch.float32
        )
    assert torch.isfinite(teacher).all() and torch.isfinite(regions).all()
    model = (
        v2.Encoder(device)
        .to(memory_format=torch.channels_last_3d)
        .eval()
        .requires_grad_(False)
    )
    model.load_state_dict(torch.load(parent, map_location=device, weights_only=True))
    print(
        f"fold {fold} caching {len(tr)} support slab pairs; {workers} workers",
        flush=True,
    )
    hidden = cache(model, fold, all_ids[tr], all_z[tr], device, workers)
    baseline, changes, losses = train(
        model, hidden, teacher, regions, all_ids[tr], fold, device
    )
    del hidden, teacher, regions
    out = out_dir / f"fold{fold}.pt"
    torch.save(model.state_dict(), out.with_suffix(".tmp"))
    out.with_suffix(".tmp").replace(out)
    block = model.net.layers[-1]["blocks"][-1]
    info = {
        "fold": fold,
        "support_draw": draw_index,
        "parent": str(parent.relative_to(ROOT)),
        "parent_sha256": sha(parent),
        "checkpoint_sha256": sha(out),
        "protocol_sha256": sha(Path(__file__).with_name("protocol.md")),
        "split_sha256": sha(draw_file),
        "seed": 20261202 + fold,
        "support": support,
        "held_out": held_out,
        "support_slabs": len(tr),
        "support_rows": tr.tolist(),
        "update_l2_by_parameter": changes,
        "trainable_parameters": sum(p.numel() for p in block.parameters()),
        "losses": losses,
        "reference": str(targets.relative_to(ROOT)),
    }
    if draw_index:
        info["replication_protocol_sha256"] = sha(
            Path(__file__).with_name("replication_protocol.md")
        )
    (out_dir / f"fold{fold}_training.json").write_text(
        json.dumps(info, indent=2) + "\n"
    )
    if draw_index:
        return  
    
    test = indices(all_ids, held_out, 8)
    with np.load(targets) as a:
        truth = a["image_full"][test]
    print(f"fold {fold} scoring {len(test)} held-out slab pairs", flush=True)
    predictions = {"parent": [], "refined": []}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x in batches(fold, all_ids[test], all_z[test], workers):
            hidden = prefix(
                model.net,
                x.to(device, non_blocking=True, memory_format=torch.channels_last_3d),
            )
            for name, last in (("parent", baseline), ("refined", block)):
                predictions[name].append(embeddings(last, hidden)[0].cpu().numpy())
    by_dose = {}
    for name, parts in predictions.items():
        data = np.concatenate(parts)
        for dose, idx in (("full", 0), ("low", 1)):
            by_dose[f"{name}_{dose}"] = data[idx::2]
    assert all(np.isfinite(arr).all() for arr in [truth, *by_dose.values()])
    np.savez_compressed(
        out_dir / f"fold{fold}_held_out.npz",
        patient=all_ids[test],
        z0=all_z[test],
        reference_row=test,
        image_full=truth,
        **by_dose,
    )
    metrics = bootstrap_metrics(fold, all_ids[test], truth, by_dose)
    with (out_dir / f"fold{fold}_metrics.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    for r in metrics:
        print(r, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, required=True, choices=[10, 11])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--draw", type=int, default=0, choices=[0, 1])
    args = parser.parse_args()
    warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
    OUT.mkdir(parents=True, exist_ok=True)
    run(args.fold, args.workers, args.draw)
