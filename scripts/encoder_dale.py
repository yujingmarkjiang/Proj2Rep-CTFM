#!/usr/bin/env python3
"""Pinned DALE native-HU frozen encoder extraction, without clinical outcomes."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "dale_ct_0": (
        "DALE-CT-0",
        "d04a7391ce2d5bccec93a0ddaea4dee2e8ed55df",
        "1e17bbc0a1b2b29092f500157332cbe10403d950cdc5ae3cc3194bc38813fec2",
        1214729760,
    ),
    "dale_ct_1s": (
        "DALE-CT-1S",
        "3907b9921d3bf472ed902e54d189cbab1697d607",
        "9c78c0d8f94bf9257d568ee36e5a79681f5385ca4996b7f81991ff7d040b84e2",
        1215897120,
    ),
    "dale_ct_2s": (
        "DALE-CT-2S",
        "a29a028d88b0e6b20c9681290adfa0da1a8ab27c",
        "352cf445807754c8b5e86f3be40237255f1dc4ca56cb64316ee89882ce05d510",
        1214729760,
    ),
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_array(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("wb") as stream:
        np.save(stream, value, allow_pickle=False)
    if path.exists() and sha(path) != sha(temporary):
        raise ValueError("Refusing to overwrite a changed feature artifact")
    temporary.replace(path)


def download_model(key):
    import torch
    from huggingface_hub import HfApi, hf_hub_download
    from safetensors import safe_open

    torch.set_num_threads(2)
    name, revision, weight_sha, weight_bytes = MODELS[key]
    repo = "Kentucky-Open-Science/" + name
    directory = ROOT / "models/pretrained" / key
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    expected = {entry.rfilename: entry for entry in info.siblings}
    files = []
    for filename in ("README.md", "config.json", "model.safetensors"):
        path = Path(
            hf_hub_download(repo, filename, revision=revision, local_dir=directory)
        )
        digest = sha(path)
        if path.stat().st_size != expected[filename].size:
            raise ValueError("Provider file-size mismatch")
        if filename == "model.safetensors":
            if digest != weight_sha or path.stat().st_size != weight_bytes:
                raise ValueError("Pinned provider weight SHA/size mismatch")
        else:
            contents = path.read_bytes()
            blob = hashlib.sha1(
                b"blob " + str(len(contents)).encode() + b"\0" + contents
            ).hexdigest()
            if blob != expected[filename].blob_id:
                raise ValueError("Provider Git-blob mismatch")
        files.append(
            {
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
                "sha256": digest,
            }
        )
    count = elements = 0
    with safe_open(
        directory / "model.safetensors", framework="pt", device="cpu"
    ) as bundle:
        for tensor_name in bundle.keys():  # noqa: SIM118 -- safetensors handle is not an iterable dict
            tensor = bundle.get_tensor(tensor_name)
            if not torch.isfinite(tensor).all():
                raise ValueError("Nonfinite pretrained tensor")
            count += 1
            elements += tensor.numel()
    provenance = {
        "status": "passed",
        "repo_id": repo,
        "revision": revision,
        "files": files,
        "weight_sha256": weight_sha,
        "finite_tensors": count,
        "tensor_elements": elements,
        "license": "CC-BY-NC-SA-4.0",
        "checked_utc": datetime.now(UTC).isoformat(),
        "source_card": f"https://huggingface.co/{repo}/blob/{revision}/README.md",
        "pretraining": "CT-RATE training split; ReXGroundingCT/TotalSegmentator supervision for1S/2S; OSIC overlap not independently proven absent",
    }
    save(directory / "provenance.json", provenance)
    print(
        json.dumps(
            {
                "event": "weights_verified",
                "encoder": key,
                "bytes": weight_bytes,
                "sha256": weight_sha,
            }
        ),
        flush=True,
    )
    return provenance


def slice_indices(depth, count=32):
    if depth < 2 or count < 3:
        raise ValueError("Need at least two native slices and a sampling budget >=3")
    return np.unique(np.rint(np.linspace(0, depth - 1, min(depth, count))).astype(int))


def load_slices(path, count=32):
    import nibabel as nib

    image = nib.load(path)
    if len(image.shape) != 3 or not np.isfinite(image.affine).all():
        raise ValueError("Invalid native3D image/affine")
    transform = nib.orientations.ornt_transform(
        nib.orientations.io_orientation(image.affine),
        nib.orientations.axcodes2ornt(("L", "P", "S")),
    )
    original = np.asanyarray(image.dataobj)
    volume = nib.orientations.apply_orientation(original, transform)
    affine = image.affine @ nib.orientations.inv_ornt_aff(transform, original.shape)
    if nib.aff2axcodes(affine) != ("L", "P", "S"):
        raise ValueError("Could not establish positive superior axial order")
    indices = slice_indices(volume.shape[2], count)
    
    
    slices = np.stack([volume[:, :, index].T for index in indices]).astype(np.float32)
    if not np.isfinite(slices).all():
        raise ValueError("Nonfinite native HU slices")
    centers = (
        np.asarray(
            [
                [0.5 * (volume.shape[0] - 1), 0.5 * (volume.shape[1] - 1), int(z), 1]
                for z in indices
            ]
        )
        @ affine.T
    )
    if not (np.diff(centers[:, 2]) > 0).all():
        raise ValueError("Selected physical superior coordinates are not increasing")
    return slices, {
        "source_axis_codes": list(nib.aff2axcodes(image.affine)),
        "source_shape": list(original.shape),
        "in_plane_convention": "rows posterior+, columns left+; slice order inferior-to-superior",
        "selected_indices_lps_axis2": indices.tolist(),
        "selected_superior_mm": centers[:, 2].tolist(),
        "sampled_slices": len(indices),
        "sampling": "uniform distinct slices across full supplied chestCT FOV",
        "anatomic_segmentation": False,
        "zone_definition": "relative-depth thirds, not anatomical lobes",
    }


def native_transform(slices, key):
    import torch
    from torch.nn import functional

    if slices.ndim != 3 or not np.isfinite(slices).all():
        raise ValueError("Expected finite[N,H,W] HU slices")
    x = torch.from_numpy(np.ascontiguousarray(slices)).float()[:, None]
    x = (x.clamp(-997.0, 888.0) + 142.39) / 360.97
    if key == "dale_ct_1s":
        size = tuple((n // 14) * 14 for n in x.shape[-2:])
        if min(size) < 14:
            raise ValueError("Input smaller than a DALE1S patch")
    else:
        size = (512, 512)
    if tuple(x.shape[-2:]) != size:
        x = functional.interpolate(x, size=size, mode="nearest")
    return x


def aggregate(features):
    if features.ndim != 2 or features.shape[0] < 3 or not np.isfinite(features).all():
        raise ValueError("Need at least three finite slice features")
    global_features = np.concatenate(
        [features.mean(0), features.std(0, ddof=0)]
    ).astype(np.float32)
    thirds = np.array_split(np.arange(len(features)), 3)
    regional = np.concatenate(
        [global_features, *(features[indices].mean(0) for indices in thirds)]
    ).astype(np.float32)
    return global_features, regional


def state_hash(model):
    import torch

    result = hashlib.sha256()
    with torch.no_grad():
        for key, value in sorted(model.state_dict().items()):
            result.update(key.encode())
            result.update(str((tuple(value.shape), value.dtype)).encode())
            result.update(
                value.detach()
                .contiguous()
                .reshape(-1)
                .view(torch.uint8)
                .cpu()
                .numpy()
                .tobytes()
            )
    return result.hexdigest()


def extract(key, records, manifest_path, args, provenance):
    import timm
    import torch
    from safetensors.torch import load_file

    torch.set_num_threads(2)
    directory = ROOT / "models/pretrained" / key
    output = args.output_root.resolve() / key
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((directory / "config.json").read_text())
    policy = {
        "model": key,
        "native_manifest_sha256": sha(manifest_path),
        "slices": args.slices,
        "intensity": "clipHU[-997,888], then(HU+142.39)/360.97; algebraically exact card transform",
        "resolution": "1S: floor each dimension to multiple14 nearest,512->504;0/2S:512nearest",
        "pooling": "globalmean+populationstd, plus inferior/middle/superior-third means",
        "feature_layout": [
            "global_mean1024",
            "global_std1024",
            "inferior_mean1024",
            "middle_mean1024",
            "superior_mean1024",
        ],
        "sample_selection": "up to32distinct uniformly spaced axial slices over chestCT FOV; no segmentation",
        "outcomes_read": False,
        "script_sha256": sha(Path(__file__)),
        "device": args.device,
    }
    if (output / "config.json").exists() and json.loads(
        (output / "config.json").read_text()
    ) != policy:
        raise ValueError(
            "Output already belongs to a different extraction configuration"
        )
    save(output / "config.json", policy)
    model = timm.create_model(
        config["architecture"], pretrained=False, **config["model_args"]
    )
    model.load_state_dict(load_file(directory / "model.safetensors"), strict=True)
    model = model.requires_grad_(False).eval().to(args.device)
    before = state_hash(model)
    torch.cuda.reset_peak_memory_stats(args.device)
    partial_path = output / "partial_records.json"
    completed = json.loads(partial_path.read_text()) if partial_path.exists() else []
    complete = {record["patient_id"]: record for record in completed}
    errors = []
    started = time.monotonic()

    def prepare_source(source):
        path = ROOT / source["nifti_path"]
        previous = path.stat()
        slices, geometry = load_slices(path, args.slices)
        return source, native_transform(slices, key), geometry, previous

    try:
        pending = []
        for source in records:
            patient = source["patient_id"]
            if patient in complete:
                if all(
                    sha(ROOT / complete[patient][field])
                    == complete[patient][field.replace("_path", "_sha256")]
                    for field in (
                        "features_path",
                        "global_features_path",
                        "slice_features_path",
                    )
                ):
                    continue
                raise ValueError("Existing feature cache changed")
            pending.append(source)
        
        with ThreadPoolExecutor(max_workers=2) as prefetch:
            for source, x, geometry, stat_before in prefetch.map(
                prepare_source, pending
            ):
                patient = source["patient_id"]
                features = []
                with (
                    torch.inference_mode(),
                    torch.autocast("cuda", dtype=torch.bfloat16),
                ):
                    for start in range(0, len(x), args.batch_size):
                        z = model(x[start : start + args.batch_size].to(args.device))
                        features.append(z.float().cpu().numpy())
                features = np.concatenate(features)
                if features.shape != (len(x), 1024) or not np.isfinite(features).all():
                    raise ValueError("Unexpected/nonfinite nativeDALE output")
                after_stat = (ROOT / source["nifti_path"]).stat()
                if (stat_before.st_size, stat_before.st_mtime_ns) != (
                    after_stat.st_size,
                    after_stat.st_mtime_ns,
                ):
                    raise ValueError("Native HU cache changed during inference")
                global_features, regional = aggregate(features)
                record = {
                    "patient_id": patient,
                    "native_nifti_path": source["nifti_path"],
                    "native_nifti_sha256": source["nifti_sha256"],
                    "geometry": geometry,
                    "input_shape": list(x.shape),
                    "feature_dim": len(regional),
                    "global_feature_dim": len(global_features),
                }
                for label, value in (
                    ("features", regional),
                    ("global_features", global_features),
                    ("slice_features", features),
                ):
                    destination = output / label / (patient + ".npy")
                    save_array(destination, value.astype(np.float32))
                    record[label + "_path"] = str(destination.relative_to(ROOT))
                    record[label + "_sha256"] = sha(destination)
                completed.append(record)
                save(partial_path, completed)
                print(
                    json.dumps(
                        {
                            "event": "patient_features",
                            "encoder": key,
                            "completed": len(completed),
                            "total": len(records),
                            "seconds": time.monotonic() - started,
                        }
                    ),
                    flush=True,
                )
    except Exception as exc:
        errors.append(
            {
                "patient_id": locals().get("patient"),
                "type": type(exc).__name__,
                "message": str(exc)[:1000],
            }
        )
        raise
    finally:
        after = state_hash(model)
        checkpoint_unchanged = (
            sha(directory / "model.safetensors") == provenance["weight_sha256"]
        )
        report = {
            "status": "passed"
            if not errors and before == after and checkpoint_unchanged
            else "failed",
            "encoder_id": key,
            "provenance": provenance,
            "config": policy,
            "records": completed,
            "exclusions": errors,
            "patients": len(completed),
            "encoder_trainable_parameters": sum(
                p.numel() for p in model.parameters() if p.requires_grad
            ),
            "encoder_parameters_and_buffers_unchanged": before == after,
            "state_sha256_before": before,
            "state_sha256_after": after,
            "checkpoint_unchanged": checkpoint_unchanged,
            "elapsed_seconds": time.monotonic() - started,
            "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(args.device),
            "completed_utc": datetime.now(UTC).isoformat(),
            "torch": str(torch.__version__),
            "timm": timm.__version__,
        }
        save(output / "manifest.json", report)
    del model
    torch.cuda.empty_cache()
    if report["status"] != "passed":
        raise ValueError("Frozen DALE state/checkpoint audit failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("download", "extract"))
    parser.add_argument(
        "--models", nargs="+", choices=tuple(MODELS), default=list(MODELS)
    )
    parser.add_argument(
        "--native-manifest",
        type=Path,
        default=ROOT / "results/osic_native_20261114/manifest.json",
    )
    parser.add_argument(
        "--output-root", type=Path, default=ROOT / "results/encoder_benchmark/features"
    )
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--slices", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1 or args.slices < 3:
        parser.error("Positive batch size and at least3slices required")
    if args.device not in {"cuda:0", "cuda:2", "cuda:5"}:
        parser.error("This encoder task is allocated GPU0,2,5")
    provenance = {key: download_model(key) for key in args.models}
    if args.command == "download":
        return
    source = json.loads(args.native_manifest.read_text())
    if source["status"] != "passed":
        raise ValueError("Native cache is incomplete/unverified")
    records = source["records"]
    if len({r["patient_id"] for r in records}) != len(records):
        raise ValueError("Duplicate native patients")
    with ThreadPoolExecutor(max_workers=2) as pool:
        verified = list(
            pool.map(
                lambda r: sha(ROOT / r["nifti_path"]) == r["nifti_sha256"], records
            )
        )
    if not all(verified):
        raise ValueError("Native NIfTI source hash mismatch")
    for key in args.models:
        extract(key, records, args.native_manifest, args, provenance[key])


if __name__ == "__main__":
    main()
