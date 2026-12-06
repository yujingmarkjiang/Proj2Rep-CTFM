"""Exit zero only when every expected patient in one fixed stress partition exists."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def complete(model, part):
    reference = sorted(
        p.stem for p in (ROOT / "results/raw_encoder_v12_stress/patients").glob("*.npz")
        if not p.name.endswith(".tmp.npz") and p.stat().st_size > 0
    )
    if len(reference) != 197 or part not in range(4):
        raise ValueError("Invalid reference cohort or partition")
    expected = set(reference[part::4])
    actual = {
        p.stem for p in (ROOT / f"results/{model}_stress/patients").glob("*.npz")
        if not p.name.endswith(".tmp.npz") and p.stat().st_size > 0
    }
    return expected <= actual


if __name__ == "__main__":
    sys.exit(0 if complete(sys.argv[1], int(sys.argv[2])) else 1)
