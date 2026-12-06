#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out=results/refined_stress_v1
mkdir -p "$out/logs"
exec 9>"$out/study.lock"
flock -n 9 || { echo 'Study already running'; exit 1; }
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
if [[ -f "$out/evaluation_complete.json" ]]; then echo 'Study complete'; exit 0; fi
pids=()
for gpu in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -u experiments/refined_stress/run.py --part "$gpu" >> "$out/logs/part${gpu}.log" 2>&1 &
  pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
if (( rc )); then date -u > "$out/FAILED"; exit 1; fi
if ! .venv/bin/python -u experiments/refined_stress/summarise.py > "$out/logs/summary.log" 2>&1; then
  date -u > "$out/FAILED"; exit 1
fi
echo 'Frozen refined stress study complete'
