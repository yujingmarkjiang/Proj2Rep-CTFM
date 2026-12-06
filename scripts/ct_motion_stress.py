"""Compare rigid and slice-dependent shifts of a single reconstructed CT for encoder sensitivity."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from ingest_ct_device import sha, volume_embedding


def shift_columns(image, displacement):
    """Whole-column translation with nearest-edge fill; no interpolation or wrap."""
    w = image.shape[-1]
    columns = np.clip(np.arange(w)[None, :] - displacement[:, None], 0, w - 1)
    return np.take_along_axis(image, columns[:, None, :], axis=2)


def compare(bundle, device):
    doc = json.loads((bundle / "manifest.json").read_text())
    if doc["input_domain"] != "reconstructed_ct" or doc["affine_lps"] is None:
        raise ValueError("Requires a reconstructed series on a physical grid")
    path = bundle / doc["stored_array"]
    if sha(path) != doc["array_sha256"]:
        raise ValueError("Stored sample checksum mismatch")
    image = np.load(path, mmap_mode="r", allow_pickle=False)
    spec = doc["image_embedding"]
    if sha(bundle / spec["file"]) != spec["sha256"]:
        raise ValueError("Reference embedding checksum mismatch")
    original = np.load(bundle / spec["file"]).astype(float).reshape(-1)
    aff = np.array(doc["affine_lps"])
    runs = {}
    
    for name, d in {
        "rigid": np.full(len(image), 4),
        "alternating_blocks": np.where(np.arange(len(image)) // 4 % 2, -4, 4),
    }.items():
        with tempfile.TemporaryDirectory() as temp:
            stage = Path(temp)
            s = volume_embedding(
                shift_columns(image, d), doc["planes"], aff, stage, device
            )
            if s["weights_sha256"] != spec["weights_sha256"]:
                raise ValueError("Encoder weights changed")
            y = np.load(stage / s["file"]).astype(float).reshape(-1)
            runs[name] = {
                "cosine_distance": float(
                    1 - original @ y / (np.linalg.norm(original) * np.linalg.norm(y))
                ),
                "relative_l2": float(
                    np.linalg.norm(original - y) / np.linalg.norm(original)
                ),
            }
    normal = np.cross(aff[:3, 1], aff[:3, 2])
    dz = abs(aff[:3, 0] @ normal) / np.linalg.norm(normal)
    return {
        "participants": 1,
        "domain": "reconstructed CT perturbation",
        "absolute_shift_mm": 4 * float(np.linalg.norm(aff[:3, 2])),
        "block_thickness_mm": 4 * float(dz),
        "embedding_sha256": spec["sha256"],
        "sample_array_sha256": doc["array_sha256"],
        "results": runs,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    metrics = compare(a.bundle, a.device)
    with a.output.open("x") as f:
        f.write(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
