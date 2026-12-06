"""Build the independent adapted inference archive from study artifacts. Requires Python 3.11+."""

import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PUBLIC = ROOT / "release/proj2rep"
ADAPTER = ROOT / "results/acquisition_adapter_v1"
REFINED = ROOT / "results/backbone_refinement_v1"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def assets():
    src = {
        "README.md": HERE / "README.md",
        "infer.py": HERE / "infer.py",
        "LICENSE": PUBLIC / "LICENSE",
        "readout.py": ROOT / "experiments/acquisition_adapter/predict.py",
        "requirements.txt": HERE / "requirements.txt",
        "convention.json": ROOT / "release/proj2rep_weights/convention.json",
    }
    for module in ("__init__", "data", "models", "geometry"):
        src[f"proj2rep/{module}.py"] = PUBLIC / f"proj2rep/{module}.py"
    ma = {}
    study = json.loads(
        (ROOT / "data/processed/ctpd_backprojected_v1/convention.json").read_text()
    )
    assert json.loads(src["convention.json"].read_text()) == {
        "GE": study["GE"],
        "SIEMENS": study["SI"],
    }
    for m, fold in (("GE", 10), ("Siemens", 11)):
        folder = f"models/{m}"
        base, denoiser = f"{folder}/base.pt", f"{folder}/denoiser.pt"
        src[base] = ROOT / f"checkpoints/raw_encoder_lomo12/fold{fold}.pt"
        src[denoiser] = ROOT / f"checkpoints/sinogram_denoiser_lomo/fold{fold}.pt"
        base_hash = sha(src[base])
        group = {
            "fold": fold,
            "base": base,
            "denoiser": denoiser,
            "refined": {},
            "heads": {"chest": {}, "abdomen": {}},
        }
        for draw in (0, 1):
            folder_refined = REFINED / ("draw1" if draw else "")
            name = f"{folder}/refined_draw{draw}.pt"
            src[name] = folder_refined / f"fold{fold}.pt"
            train = folder_refined / f"fold{fold}_training.json"
            info = json.loads(train.read_text())
            assert (
                info["fold"] == fold
                and info.get("support_draw", 0) == draw
                and sha(src[name]) == info["checkpoint_sha256"]
            )
            group["refined"][str(draw)] = name
            src[f"{folder}/refined_draw{draw}_training.json"] = train
            for region in ("chest", "abdomen"):
                head = f"{folder}/{region}_draw{draw}.npz"
                src[head] = ADAPTER / f"heads/{m}_{region}_draw{draw}.npz"
                with np.load(src[head]) as h:
                    meta = json.loads(h["metadata"].item())
                    assert (
                        meta["manufacturer"],
                        meta["region"],
                        meta["draw"],
                        meta["sha256"],
                    ) == (m, region, draw, base_hash)
                    assert np.array_equal(h["view_strides"], [1, 2, 4, 8])
                group["heads"][region][str(draw)] = head
        ma[m] = group
    return src, {
        "format": 1,
        "manufacturers": ma,
        "sha256": {k: sha(v) for k, v in sorted(src.items())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "release/proj2rep_adapted_v1.zip"
    )
    args = parser.parse_args()
    src, manifest = assets()
    manifest_json = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        tmp = Path(temp) / args.output.name
        with zipfile.ZipFile(tmp, "w", allowZip64=True) as archive:
            for name, path in sorted(src.items()):
                entry = zipfile.ZipInfo(name)
                entry.external_attr = 0o100644 << 16
                entry.compress_type = (
                    zipfile.ZIP_STORED
                    if path.suffix in (".pt", ".npz")
                    else zipfile.ZIP_DEFLATED
                )
                with path.open("rb") as source, archive.open(entry, "w") as target:
                    shutil.copyfileobj(source, target, 2**20)
            archive.writestr(zipfile.ZipInfo("manifest.json"), manifest_json)
        with zipfile.ZipFile(tmp) as archive:
            for name, digest in manifest["sha256"].items():
                with archive.open(name) as stream:
                    assert (
                        hashlib.file_digest(stream, "sha256").hexdigest() == digest
                    ), name
        tmp.replace(args.output)
    digest = sha(args.output)
    sidecar = args.output.with_suffix(args.output.suffix + ".sha256")
    sidecar.write_text(f"{digest}  {args.output.name}\n")
    print(f"{args.output} {args.output.stat().st_size} bytes, SHA-256 {digest}")


if __name__ == "__main__":
    main()
