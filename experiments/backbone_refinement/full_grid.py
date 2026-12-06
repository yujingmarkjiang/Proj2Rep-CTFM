"""Score frozen parent and refined models over every common-set physical slab."""

import argparse
import copy
import csv
import json
import warnings
from pathlib import Path

import numpy as np
import torch
from refine import OUT, ROOT, batches, bootstrap_metrics, embeddings, prefix, sha, v2


def run(fold, workers, draw_index=0):
    out_dir = OUT if draw_index == 0 else OUT / f"draw{draw_index}"
    torch.set_num_threads(2)
    device = torch.device("cuda")
    info = json.loads((out_dir / f"fold{fold}_training.json").read_text())
    parent_path, refined_path = ROOT / info["parent"], out_dir / f"fold{fold}.pt"
    assert (
        sha(parent_path) == info["parent_sha256"]
        and sha(refined_path) == info["checkpoint_sha256"]
    )
    parent, refined = [
        torch.load(path, weights_only=True, map_location="cpu")
        for path in (parent_path, refined_path)
    ]
    changed = [key for key, w in refined.items() if not torch.equal(w, parent[key])]
    assert {
        f"net.layers.4.blocks.3.{key}" for key in info["update_l2_by_parameter"]
    } == set(changed)
    model = (
        v2.Encoder(device)
        .to(memory_format=torch.channels_last_3d)
        .eval()
        .requires_grad_(False)
    )
    model.load_state_dict(parent)
    old = copy.deepcopy(model.net.layers[-1]["blocks"][-1])
    model.load_state_dict(refined)
    del parent, refined
    last = model.net.layers[-1]["blocks"][-1]
    with np.load(ROOT / info["reference"]) as a:
        ids = a["patient"]
        rows = np.flatnonzero(np.isin(ids, info["held_out"]))
        who, z, truth = ids[rows], a["z0"][rows], a["image_full"][rows]
    assert set(who) == set(info["held_out"]) and not set(who) & set(info["support"])
    predictions = {"parent": [], "refined": []}
    print(f"fold {fold} evaluating {len(rows)} slab pairs", flush=True)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i, x in enumerate(batches(fold, who, z, workers)):
            x = x.to(device, non_blocking=True, memory_format=torch.channels_last_3d)
            hidden = prefix(model.net, x)
            if i == 0:
                torch.testing.assert_close(
                    embeddings(last, hidden)[0], model(x)[0], atol=0, rtol=0
                )
            for name, block in (("parent", old), ("refined", last)):
                predictions[name].append(embeddings(block, hidden)[0].cpu().numpy())
            if i and i % 200 == 0:
                print(f"fold {fold} {i} batches scored", flush=True)
    by_dose = {}
    for model_name, parts in predictions.items():
        data = np.concatenate(parts)
        for dose, idx in (("full", 0), ("low", 1)):
            by_dose[f"{model_name}_{dose}"] = data[idx::2]
    assert all(np.isfinite(arr).all() for arr in [truth, *by_dose.values()])
    np.savez_compressed(
        out_dir / f"fold{fold}_full_grid_held_out.npz",
        patient=who,
        z0=z,
        reference_row=rows,
        image_full=truth,
        **by_dose,
    )
    scores = bootstrap_metrics(fold, who, truth, by_dose)
    archived_file = (
        ROOT / f"results/fewshot_v12/raw_{fold}_n10_d{draw_index}/fold{fold}.npz"
    )
    with np.load(archived_file) as a:
        keys = list(zip(a["patient"], a["z0"]))
        mapping = {k: i for i, k in enumerate(keys)}
        assert len(mapping) == len(keys)
        matched = [mapping[k] for k in zip(who, z)]
        assert set(matched) == set(
            np.flatnonzero(np.isin(a["patient"], info["held_out"]))
        )
        archived = {k: a[k][matched] for k in ("image_full", "raw_full", "raw_low")}
    report = {
        "sensitivity_protocol_sha256": sha(
            Path(__file__).with_name("full_grid_protocol.md")
        ),
        "parent_checkpoint_sha256": info["parent_sha256"],
        "refined_checkpoint_sha256": info["checkpoint_sha256"],
        "changed_state_keys": changed,
        "patients": len(set(who)),
        "slabs": len(rows),
        "archived_file": str(archived_file.relative_to(ROOT)),
        "archived_matched_slabs": len(matched),
    }
    for k, arr in [
        ("image_full", truth),
        ("raw_full", by_dose["parent_full"]),
        ("raw_low", by_dose["parent_low"]),
    ]:
        diff = archived[k] - arr
        report[f"archived_{k}_rmse"] = float(np.sqrt(np.mean(diff**2)))
        report[f"archived_{k}_max_abs_difference"] = float(np.max(np.abs(diff)))
    for row in scores:
        mask = np.array(
            [p.startswith("C" if row["region"] == "chest" else "L") for p in who]
        )
        t = archived["image_full"][mask].astype("float64")
        e = archived["raw_" + row["dose"]][mask] - t
        row["archived_parent_r2"] = (1 - (e**2).mean(0) / t.var(0)).mean()
    with (out_dir / f"fold{fold}_full_grid_metrics.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    (out_dir / f"fold{fold}_full_grid_verification.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(f"fold {fold} complete", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fold", required=True, choices=[10, 11], type=int)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--draw", type=int, default=0, choices=[0, 1])
    args = p.parse_args()
    warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
    run(args.fold, args.workers, args.draw)
