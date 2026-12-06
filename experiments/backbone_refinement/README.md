# Manufacturer-specific CT-FM backbone refinement

Each continued encoder takes one denoised back-projected slab and returns 512 global features and a 4 × 4 grid of regional 512-feature embeddings. Training updates the final residual block's two 3D convolutions and two batch-normalization affine transformations. Each fold starts from its corresponding v12 measurement encoder adapted on ten chest and ten abdominal target-manufacturer patients. Continuation uses those same patients.

## Restore an encoder

Run this from the repository root in the project environment. The fold-10 checkpoint targets GE and the fold-11 checkpoint targets Siemens. Draw 0 is the designated checkpoint for each manufacturer. Draw 1 is the support-draw replication. These are research models of agreement with the image CT-FM representation.

```python
from pathlib import Path
import sys
import torch

sys.path.insert(0, "scripts")
from train_raw_encoder_v2 import Bank, Encoder

fold = 10
device = torch.device("cuda")
directory = Path("results/backbone_refinement_v1")
weights = directory / f"fold{fold}.pt"
model = Encoder(device).eval().to(memory_format=torch.channels_last_3d)
model.load_state_dict(
    torch.load(weights, map_location=device, weights_only=True), strict=True
)

# Choose a patient and a valid z0 from the saved coordinates for that manufacturer.
import numpy as np

with np.load(directory / f"fold{fold}_full_grid_held_out.npz") as result:
    patient, z0 = str(result["patient"][0]), float(result["z0"][0])
bank = Bank(patient, f"lomo_{fold}", train=False)
x = bank.slab(z0, mirror=False, noise=1).unsqueeze(0).to(device)
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    global_features, regional_features = model(x)
```

The example requires the local CT-FM architecture assets and project back-projection banks. Set `noise=0` for routine dose and `noise=1` for the supplied noise-inserted reduced-dose projections.

## Reproduce training and evaluation

The commands below show fold 10. Run them with `--fold 11` for Siemens. Set `CUDA_VISIBLE_DEVICES` per process for parallel execution. Each training command writes the full encoder state and records the parent, checkpoint digest, patient identifiers, sampled row indices and parameter changes.

```bash
.venv/bin/python experiments/backbone_refinement/refine.py --fold 10
.venv/bin/python experiments/backbone_refinement/full_grid.py --fold 10
.venv/bin/python experiments/backbone_refinement/refine.py --fold 10 --draw 1
.venv/bin/python experiments/backbone_refinement/full_grid.py --fold 10 --draw 1
.venv/bin/python experiments/backbone_refinement/combine_draws.py
```

The original evaluation used eight distributed slab centres per common-set patient. The full-grid sensitivity and second support-draw replication were specified after the first result and scored without further training decisions. The original protocol's two dose labels were subsequently corrected to identify provider noise insertion. The original and corrected digests are recorded in the draw-0 training JSON files.

- [Original training and eight-slab evaluation protocol](protocol.md)
- [Complete-grid sensitivity protocol](full_grid_protocol.md)
- [Second support-draw replication protocol](replication_protocol.md)
- Results and saved artifacts
