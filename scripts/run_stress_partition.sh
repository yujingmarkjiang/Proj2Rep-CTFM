#!/usr/bin/env bash

set -euo pipefail
cd "$(dirname "$0")/.."
model=${1:?model}; part=${2:?partition}; gpu=${3:?physical GPU}
py=.venv/bin/python
[[ $model =~ ^(raw|plain)_encoder_v12_seed[0-9]+$ && $part =~ ^[0-3]$ && $gpu =~ ^[0-9]+$ ]]
if "$py" scripts/stress_partition_complete.py "$model" "$part"; then exit 0; fi
exec 5>"logs/v12/${model}_part${part}.lock"
flock 5
if "$py" scripts/stress_partition_complete.py "$model" "$part"; then exit 0; fi
exec 6>"logs/v12/gpu${gpu}.stress.lock"
flock 6
if "$py" scripts/stress_partition_complete.py "$model" "$part"; then exit 0; fi
export CUDA_VISIBLE_DEVICES=$gpu OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
extra=()
[[ $model == plain_* ]] && extra+=(--plain-input)
exec "$py" -u scripts/raw_encoder_stress.py run --model "$model" --denoiser sinogram_denoiser_v3 \
  --part "$part" --parts 4 --device cuda:0 --reuse-v12-frozen "${extra[@]}"
