#!/usr/bin/env bash



set -u
cd "$(dirname "$0")/.."
D=$PWD/data/processed/proj2rep_release_check
T=$PWD/models/pretrained/ct_fm/model.safetensors
mkdir -p logs/release_check
f=0
for gpus in "2,3,0" "2,3,1" "2,3,0" "2,3,1" "2,3"; do
  n=$(echo "$gpus" | tr ',' ' ' | wc -w)
  tmux has-session -t "relchk_stress_$f" 2>/dev/null ||
    tmux new-session -d -s "relchk_stress_$f" "cd $PWD/release/proj2rep && CUDA_VISIBLE_DEVICES=$gpus OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 $PWD/.venv/bin/torchrun --standalone --nproc_per_node $n -m proj2rep stress --data $D/data --work $D/work_study --fold $f --teacher $T >> $PWD/logs/release_check/stress_study_fold$f.log 2>&1"
  f=$((f + 1))
done
tmux ls | grep relchk_
