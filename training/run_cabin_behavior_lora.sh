#!/usr/bin/env bash
set -euo pipefail

# Run on one Linux cloud GPU with at least 24 GB VRAM.
# Override these paths when the cloud workspace uses a different location.
PROJECT_ROOT=${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
FRAMEWORK_ROOT=${FRAMEWORK_ROOT:-$PROJECT_ROOT/vendor/Qwen3-VL/qwen-vl-finetune}
MODEL_PATH=${MODEL_PATH:-$(dirname "$PROJECT_ROOT")/models/Qwen2.5-VL-3B-Instruct}
OUTPUT_DIR=${OUTPUT_DIR:-$PROJECT_ROOT/training_outputs/cabin_behavior_qwen25vl3b_lora}

cd "$FRAMEWORK_ROOT"

torchrun --nproc_per_node=1 qwenvl/train/train_qwen.py \
  --model_name_or_path "$MODEL_PATH" \
  --tune_mm_llm True \
  --tune_mm_vision False \
  --tune_mm_mlp False \
  --dataset_use cabinmind_behavior_sft%100 \
  --output_dir "$OUTPUT_DIR" \
  --bf16 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --gradient_checkpointing True \
  --gradient_checkpointing_kwargs '{"use_reentrant": false}' \
  --ddp_find_unused_parameters False \
  --learning_rate 1e-5 \
  --model_max_length 2048 \
  --max_pixels $((384*28*28)) \
  --min_pixels $((16*28*28)) \
  --num_train_epochs 2 \
  --warmup_ratio 0.03 \
  --lr_scheduler_type cosine \
  --weight_decay 0.01 \
  --logging_steps 5 \
  --save_strategy epoch \
  --save_total_limit 2 \
  --dataloader_num_workers 4 \
  --report_to none \
  --lora_enable True \
  --lora_r 8 \
  --lora_alpha 16 \
  --lora_dropout 0.05 \
  "$@"
