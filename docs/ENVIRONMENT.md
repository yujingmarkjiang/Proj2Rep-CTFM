# B200 Python environment

Location: `/data/llm_hosting/general-llms-home/.bme_test/COPD/.venv`.

## Installed and verified

| Component | Version / hardware |
|---|---|
| Python | 3.12.3 |
| PyTorch | 2.14.1+cu130 |
| torchvision | 0.29.1+cu130 |
| Wheel CUDA runtime | 13.0 |
| System NVIDIA driver | 580.173.02 |
| GPUs | Eight NVIDIA B200; 183,359 MiB each |
| CUDA architecture | B200 compute capability 10.0; wheel includes sm_100 |
| MONAI | 1.6.1 |
| Transformers / Accelerate | 5.23.0 / 1.15.0 |
| PEFT | 0.21.3 |
| Imaging support | pydicom, pylibjpeg decoders, nibabel, SimpleITK |
| Analysis support | NumPy, SciPy, pandas, scikit-learn, statsmodels, lifelines |
| Development support | JupyterLab, ipykernel, tensorboard, pytest, ruff |

Exact transitive versions are in `requirements-lock.txt`. Packages are isolated from the system interpreter. CUDA runtime dependencies were installed with official PyTorch cu130 wheels; the driver was not modified. Kernel/system CUDA toolkits were not replaced.

## Executed checks

- `pip check`: no broken requirements.
- Real BF16 Conv3d forward/backward and scaled-dot-product-attention forward/backward on each of the eight GPUs, with finite gradients.
- Eight-rank NCCL all-reduce and DistributedDataParallel training: five AdamW steps per rank on a small synthetic 3D network; weights changed and final parameters matched exactly across all ranks.
- Actual Qwen3-1.7B plus the trained LoRA adapter on eight ranks: two BF16/AdamW updates per rank on16 public training examples, finite gradients,112 LoRA tensors updated per rank and exact agreement of parameters across all ranks. These temporary in-memory updates were discarded; the selected saved adapter was preserved.
- Main imaging/training package imports passed in this venv.
- A native MONAI CT-FM encoder strictly loaded the actual downloaded checkpoint and produced a finite 512-value embedding from a real CT patch. See `metadata/model_ctfm_smoke.json` for the scope and preprocessing.

Evidence: `results/environment/gpu_smoke.json`, `nccl_smoke.json`, `qwen_8gpu_training.json`, `pip_check.txt`, and corresponding log files. These checks establish CUDA/DDP execution, not maximum-memory scaling, representative throughput, scientific correctness, clinical accuracy or readiness for patient care.

## Use

```bash
cd /data/llm_hosting/general-llms-home/.bme_test/COPD
source .venv/bin/activate
python -m pip check
```

Run a fresh eight-GPU engineering check only when those GPUs are available:

```bash
OMP_NUM_THREADS=2 torchrun --standalone --nnodes=1 --nproc_per_node=8 \
  scripts/verify_gpu.py --distributed --output results/environment/nccl_smoke.json
```

The public CT and text-model pilots use disjoint GPU sets when running concurrently: CT adaptation on physical GPUs0–3 and LLM LoRA on GPUs4–7. This is separate from the completed eight-rank engineering smoke test. Do not start another full-node job while those pilots are active.

## Rebuild

`bash scripts/setup_env.sh` installs the official pinned CUDA wheels before the project libraries and runs basic checks. `requirements-lock.txt` is the exact package snapshot from the verified environment; retain the official cu130 index when reproducing its CUDA-specific torch/torchvision versions. Do not run concurrent package installs into the same venv. Model repositories with incompatible historical dependencies should receive their own documented environment rather than silently downgrading this one.

## Cleanup

Removed 1,520,929,043 bytes of pip-cache entries modified during this setup and completed task temporary files, preserving older cache entries and unrelated temporary files. The dataset agent separately removed two completed IDC manifests (201,245 bytes). Detailed records: `results/environment/cleanup_report.json` and `metadata/dataset_temp_cleanup.json`.

Raw datasets, model weights, source licenses and integrity manifests were preserved. Setup now disables pip's download cache and uses a project-local temporary directory. Future training checkpoints and preprocessing caches are useful artifacts and must not be confused with disposable package/download duplicates.

## Official compatibility references

- PyTorch CUDA wheel versions: https://pytorch.org/get-started/previous-versions/
- PyTorch CUDA13/driver compatibility: https://pytorch.org/blog/pytorch-2-12-release-blog/
- MONAI installation: https://monai.readthedocs.io/en/stable/installation.html
