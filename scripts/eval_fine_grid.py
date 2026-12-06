'Held-out regional embeddings on a finer in-plane grid (default 8 x 8), from already trained encoders.'

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_raw_encoder as v1  # noqa: E402
import train_raw_encoder_v2 as v2  # noqa: E402
import train_raw_vs_image as base  # noqa: E402

ROOT = base.ROOT


def pooled(net, x, grid):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = net(x)[-1].float()
    return F.adaptive_avg_pool3d(h, (1, grid, grid)).flatten(2).transpose(1, 2)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--grid", type=int, default=8)
    p.add_argument("--bank", default="dn3_")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    out = ROOT / "results" / f"{a.model}_grid{a.grid}"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"fold{a.fold}.npz"
    if path.exists():
        return
    from ct_pilot import load_model

    dev = a.device
    teacher = load_model(dev).requires_grad_(False).eval()
    enc = v2.Encoder(dev).to(memory_format=torch.channels_last_3d)
    enc.load_state_dict(torch.load(ROOT / "checkpoints" / a.model / f"fold{a.fold}.pt", map_location=dev, weights_only=True))
    enc.eval()
    frame = v2.pd.concat([base.patients(body=b)[0] for b in "CL"], ignore_index=True)
    test = frame[frame.fold == a.fold]
    images = {q: base.Scan(q, "image", "full") for q in test.patient}
    has_low = lambda q: (base.FULL / q / "low_dose_images.json").exists()  # noqa: E731
    low = {q: base.Scan(q, "image", "low") for q in test.patient if has_low(q)}
    t = v1.grid(images, test).assign(noise=0.0)
    n, g2 = len(t), a.grid * a.grid
    res = {"patient": t.patient.to_numpy().astype(str), "z0": t.z0.to_numpy(),
           "fraction": np.concatenate([np.linspace(0, 1, k) for k in t.groupby("patient", sort=False).size()])}  # fmt: skip
    for k in ("image_full", "raw_full", "raw_low", "image_low"):
        res[f"{k}_regions"] = np.full((n, g2, 512), np.nan, np.float16)
    rows = t.index.to_numpy()
    for dose, noise in (("full", 0.0), ("low", 1.0)):
        student = {q: v2.Bank(q, f"{a.bank}{a.fold}", False) for q in test.patient}
        for x, image, i, _ in DataLoader(v2.Pairs(images, student, t.assign(noise=noise)), 16, num_workers=a.workers):
            idx = rows[i.numpy()]
            res[f"raw_{dose}_regions"][idx] = pooled(enc.net, x.to(dev).contiguous(memory_format=torch.channels_last_3d), a.grid).cpu().numpy()
            if dose == "full":
                res["image_full_regions"][idx] = pooled(teacher, image.to(dev), a.grid).cpu().numpy()
    tl = t[t.patient.isin(low)]
    for image, i in DataLoader(v1.ImagesOnly(low, tl), 16, num_workers=a.workers):
        res["image_low_regions"][tl.index.to_numpy()[i.numpy()]] = pooled(teacher, image.to(dev), a.grid).cpu().numpy()
    np.savez_compressed(path.with_suffix(".tmp.npz"), **res)
    path.with_suffix(".tmp.npz").replace(path)
    print("wrote", path, n, "slabs", flush=True)


if __name__ == "__main__":
    main()
