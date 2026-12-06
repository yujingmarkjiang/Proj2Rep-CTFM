#!/usr/bin/env bash



set -u
cd "$(dirname "$0")/.."
NAME=$1
G=${2:-0}
LOG=logs/raw_to_image/$NAME
mkdir -p "$LOG"
M=results/$NAME/encoder_manifest.json
O=results/$NAME/features

.venv/bin/python scripts/raw_to_image_encoders.py ctfm --name "$NAME" --device cuda:$G > "$LOG/ctfm.log" 2>&1 &
ctfm=$!
.venv/bin/python scripts/raw_to_image_encoders.py export --name "$NAME" --workers 24 > "$LOG/export.log" 2>&1
rm -rf "$O"; mkdir -p "$O"
.venv_glint/bin/python scripts/encoder_glint.py --manifest "$M" --output-dir "$O/glint" --device cuda:$((G + 1)) > "$LOG/glint.log" 2>&1 &
.venv_radfinder/bin/python scripts/encoder_radfinder.py --manifest "$M" --output-dir "$O/radfinder" --device cuda:$((G + 1)) > "$LOG/radfinder.log" 2>&1 &
.venv_nv_reason/bin/python scripts/encoder_nv_reason.py --manifest "$M" --output-dir "$O/nv_reason" --device cuda:$((G + 2)) > "$LOG/nv_reason.log" 2>&1 &
.venv/bin/python scripts/encoder_dale.py extract --native-manifest "$M" --output-root "$O" --device cuda:5 > "$LOG/dale.log" 2>&1 &
wait
(cd scripts && for n in "${NAME}_ctfm" "${NAME}_plain_ctfm"; do ../.venv/bin/python evaluate_raw_encoder.py "$n" > "../$LOG/evaluate_$n.log" 2>&1; done)
.venv/bin/python scripts/raw_to_image_encoders.py compare --name "$NAME" > "$LOG/compare.log" 2>&1
rm -rf "data/interim/${NAME}_nifti"  # temporary copies for the encoder scripts
echo finished "$NAME"
