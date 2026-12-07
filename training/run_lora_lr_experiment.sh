#!/usr/bin/env bash
# Controlled follow-up: ONLY change learning rate from 1e-5 to 1e-4.
# Keep rank=8, alpha=16, 2 epochs, images, prompt and split unchanged.
set -euo pipefail
PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$PROJECT_ROOT"
source .venv-sft/bin/activate
export PROJECT_ROOT
export MODEL_PATH="$(dirname "$PROJECT_ROOT")/models/Qwen2.5-VL-3B-Instruct"
export OUTPUT_DIR="$PROJECT_ROOT/training_outputs/cabin_behavior_lora_lr1e4_e2"
if [ -e "$OUTPUT_DIR" ]; then
  echo "Refusing to overwrite/resume an existing experiment: $OUTPUT_DIR" >&2
  exit 1
fi
python training/check_sft_inputs.py
python -c 'import torch; assert torch.cuda.is_available(), "GPU required; do not run in no-card mode"'
mkdir -p training_outputs/logs
bash training/run_cabin_behavior_lora.sh --learning_rate 1e-4 \
  2>&1 | tee training_outputs/logs/lora_lr1e4_e2.log
python training/evaluate_sft_model.py \
  --base-model "$MODEL_PATH" --adapter "$OUTPUT_DIR" \
  --dataset data/processed/cabin_behavior_sft/val.jsonl \
  --output training_outputs/lora_lr1e4_e2_val.json
python training/audit_saved_predictions.py \
  --base training_outputs/base_val_v2.json \
  --lora training_outputs/lora_lr1e4_e2_val.json \
  --output training_outputs/audit_lr1e4_e2_val.json
# Do not evaluate the held-out test set during hyperparameter selection.
