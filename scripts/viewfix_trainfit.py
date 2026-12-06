'Does an encoder fit its own Siemens-abdomen training slabs, in training mode and in inference mode? (2026-11-27)'

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_raw_encoder as v1  # noqa: E402
import train_raw_encoder_v2 as v2  # noqa: E402
import train_raw_vs_image as base  # noqa: E402
from compare_fold0 import vendor  # noqa: E402

ROOT = base.ROOT


class WithK(v2.Pairs):
    def __getitem__(self, i):
        x, t, i, c = super().__getitem__(i)
        r = self.table.iloc[int(i)]
        return x, t, i, self.student[r.patient].last_k


@torch.inference_mode()
def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", required=True)
    a.add_argument("--batches", type=int, default=80)
    a.add_argument("--max-dose-level", type=float, default=1.0)
    a.add_argument("--device", default="cuda:0")
    a.add_argument("--fold", type=int, default=0)
    a.add_argument("--test", action="store_true", help="held-out patients instead of training patients")
    a.add_argument("--no-aug", action="store_true", help="no field-of-view augmentation")
    a.add_argument("--save", default="", help="write per-sample arrays to results/viewfix_diag/<save>.npz")
    a = a.parse_args()
    v2.BANK_MAX_U = a.max_dose_level
    from ct_pilot import load_model

    frame = base.split(pd.concat([base.patients(body=b)[0] for b in "CL"], ignore_index=True), a.fold)
    train = frame[frame.fold == a.fold] if a.test else frame[frame.fold != a.fold]
    teacher = load_model(a.device).requires_grad_(False).eval()
    state = torch.load(ROOT / "checkpoints" / a.model / f"fold{a.fold}.pt", map_location=a.device, weights_only=True)
    enc = v2.Encoder(a.device).to(memory_format=torch.channels_last_3d)
    enc.load_state_dict({k: v for k, v in state.items() if not k.startswith("film.")})
    modes = {"train": copy.deepcopy(enc).train(), "eval": enc.eval()}
    images = {p: base.Scan(p, "image", "full") for p in train.patient}
    student = {p: v2.Bank(p, f"dn3_{a.fold}", True) for p in train.patient}
    rng = np.random.default_rng(777)
    gen = torch.Generator().manual_seed(777)
    table = v2.draw(images, train, a.batches * 16, rng, 1.3)
    out = {m: [] for m in modes}
    T, K, G, PP, Z = [], [], [], [], []
    for x, image, i, k in DataLoader(WithK(images, student, table), 16, num_workers=12, drop_last=True):
        x, image = (x.to(a.device), image.to(a.device)) if a.no_aug else v2.field_of_view(x.to(a.device), image.to(a.device), gen)
        T.append(v1.teach(teacher, image)[0].cpu().numpy())
        for m, net in modes.items():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out[m].append(net(x)[0].float().cpu().numpy())
        K.append(k.numpy())
        P = table.patient.iloc[i.numpy()]
        PP += list(P)
        Z += list(table.z0.iloc[i.numpy()])
        G += ["chest" if p[0] == "C" else "abd GE" if vendor(p) == "GE" else "abd SI" for p in P]
    T, K, G = np.concatenate(T), np.concatenate(K), np.array(G)
    if a.save:
        (ROOT / "results/viewfix_diag").mkdir(exist_ok=True)
        np.savez_compressed(ROOT / "results/viewfix_diag" / f"{a.save}.npz", target=T, k=K, group=G, patient=np.array(PP), z0=np.array(Z),
                            **{m: np.concatenate(out[m]) for m in modes})  # fmt: skip
    print(f"{a.model}: {'held-out' if a.test else 'training'} patients, training-style batches; pooled R2 / with group offset removed / |offset|  (n)")
    for m in modes:
        o = np.concatenate(out[m])
        for g in ("chest", "abd GE", "abd SI"):
            cells = []
            for k in (1, 2, 4, 8):
                s = (G == g) & (K == k)
                e = o[s] - T[s]
                den = ((T[G == g] - T[G == g].mean(0)) ** 2).mean(0).sum()  
                cells.append(f"v{k}: {1 - (e**2).mean(0).sum() / den:.3f}/{1 - ((e - e.mean(0))**2).mean(0).sum() / den:.3f}/{np.linalg.norm(e.mean(0)):.0f} ({s.sum()})")
            print(f"  BatchNorm {m:5s} {g:7s} " + "  ".join(cells))


if __name__ == "__main__":
    main()
