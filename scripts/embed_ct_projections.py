"""Apply the frozen projection encoder to an as-exported DICOM-CT-PD bundle."""

from pathlib import Path

import numpy as np
import torch
from ingest_ct_device import sha
from projection_encoder import HEIGHT, WIDTH, SCALE, ProjectionEncoder, bare_input

DEFAULT = (
    Path(__file__).resolve().parents[1] / "checkpoints/ctpd_pretrain_v1/encoder.pt"
)


@torch.inference_mode()
def embed_projections(samples, planes, stage, device, checkpoint=DEFAULT):
    if not len(planes) or len(samples) != len(planes):
        raise ValueError("Projection samples and metadata must align")
    model = ProjectionEncoder().to(device).eval()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["state"], strict=True)
    vectors = []
    for start in range(0, len(planes), 16):
        info = planes[start : start + 16]
        x = torch.zeros((len(info), HEIGHT, WIDTH), device=device)
        heights = []
        widths = []
        for i, row in enumerate(info):
            a = samples[start + i]
            h = row["detector_rows"]
            w = row["detector_columns"]
            if (
                a.shape != (w, h)
                or (h, w) not in {(32, 888), (64, 736), (64, 888)}
                or a.dtype != np.uint16
            ):
                raise ValueError(
                    "Expected a supported native GE or Siemens CT-PD layout"
                )
            slope = row["rescale_slope"]
            offset = row["rescale_intercept"]
            if (
                slope is None
                or offset is None
                or not np.isfinite([slope, offset]).all()
                or slope <= 0
            ):
                raise ValueError("Missing finite projection calibration")
            if row["source_corrections"].get("log_transform") != "YES":
                raise ValueError(
                    "Encoder fitted on documented log-transformed projections"
                )
            x[i, :h, :w] = (
                torch.from_numpy(a.T.astype(np.float32))
                .to(device)
                .mul_(slope)
                .add_(offset)
                .div_(SCALE)
            )
            heights.append(h)
            widths.append(w)
        inp = bare_input(
            x, torch.tensor(heights, device=device), torch.tensor(widths, device=device)
        )
        with torch.autocast(
            "cuda", enabled=torch.device(device).type == "cuda", dtype=torch.bfloat16
        ):
            _, z, _ = model(inp)
        vectors.append(z.float().cpu().numpy())
    array = np.concatenate(vectors)
    if array.shape != (len(planes), 128) or not np.isfinite(array).all():
        raise ValueError("Invalid projection embedding")
    path = stage / "projection_embeddings.npy"
    with path.open("xb") as f:
        np.save(f, array, allow_pickle=False)
    return {
        "file": path.name,
        "shape": list(array.shape),
        "sha256": sha(path),
        "weights_sha256": sha(checkpoint),
        "representation": "128 features per input view in manifest order",
        "input": "Stored values on a separate linearly rescaled, padded tensor; no spatial correction",
    }
