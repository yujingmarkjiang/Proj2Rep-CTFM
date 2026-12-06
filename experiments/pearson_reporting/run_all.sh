#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p results/pearson_reporting_v1/logs
exec 9>results/pearson_reporting_v1/study.lock
flock -n 9 || exit 1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
pids=()
for gpu in 0 1 2 3; do
  (
    export CUDA_VISIBLE_DEVICES=$gpu
    for study in cv adaptation; do
      .venv/bin/python -u experiments/pearson_reporting/evaluate.py --study "$study" --group "$gpu"
    done
  ) > "results/pearson_reporting_v1/logs/group${gpu}.log" 2>&1 &
  pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
