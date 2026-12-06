#!/usr/bin/env bash

set -euo pipefail
cd "$(dirname "$0")/../.."
py=.venv/bin/python
out=results/nonlinear_readout_v1
mkdir -p "$out/logs"
exec 9>"$out/study.lock"
flock -n 9 || { echo 'Nonlinear study is already running'; exit 1; }
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
fail() {
  local rc=$?
  if (( rc != 0 )); then
    "$py" -c 'import json,sys; from pathlib import Path; from datetime import datetime,timezone; Path(sys.argv[1]).write_text(json.dumps({"status":"failed","exit_code":int(sys.argv[2]),"utc":datetime.now(timezone.utc).isoformat()},indent=2)+"\n")' "$out/failed.json" "$rc"
  fi
  exit "$rc"
}
trap fail EXIT
"$py" -c 'import sys; sys.path.insert(0,"experiments/nonlinear_readout"); from train import ready; ready()'
[[ -f logs/v12/finalize_series.complete ]] || { echo 'Existing twelve-seed finalizer has not completed'; exit 1; }
if [[ -f "$out/evaluation_complete.json" ]]; then echo 'Study already complete'; exit 0; fi
pids=()
gpu=0
for fold in 10 11; do
  for region in C L; do
    for draw in 0 1; do
      CUDA_VISIBLE_DEVICES="$gpu" "$py" -u experiments/nonlinear_readout/train.py "$fold" "$region" "$draw" --device cuda:0 > "$out/logs/task_${fold}_${region}_${draw}.log" 2>&1 &
      pids+=("$!")
      gpu=$((gpu+1))
    done
  done
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
(( rc == 0 )) || exit "$rc"
"$py" -c 'import json; from pathlib import Path; from datetime import datetime,timezone; Path("results/nonlinear_readout_v1/training_complete.json").write_text(json.dumps({"status":"complete","tasks":8,"utc":datetime.now(timezone.utc).isoformat()},indent=2)+"\n")'
"$py" -u experiments/nonlinear_readout/evaluate.py > "$out/logs/evaluation.log" 2>&1
rm -f "$out/failed.json"
