#!/usr/bin/env bash
set -euo pipefail

# Run this only on a Linux cloud GPU after editing the three paths below.
PROJECT_ROOT="/workspace/CabinMind"
FRAMEWORK_ROOT="$PROJECT_ROOT/vendor/Qwen3-VL/qwen-vl-finetune"
MODEL_PATH="/workspace/models/Qwen2.5-VL-3B-Instruct"
OUTPUT_DIR="$PROJECT_ROOT/training_outputs/qwen25vl3b_lora"

cd "$FRAMEWORK_ROOT"

# Register cabinmind_train in qwenvl/data/__init__.py before running:
# CABINMIND_TRAIN = {
#   "annotation_path": "/workspace/CabinMind/training/cabinmind_train_official.json",
#   "data_path": "/workspace/CabinMind",
# }
# data_dict["cabinmind_train"] = CABINMIND_TRAIN

torchrun --nproc_per_node=1 qwenvl/train/train_qwen.py \
  --model_name_or_path "$MODEL_PATH" \
  --tune_mm_llm True \
  --tune_mm_vision False \
  --tune_mm_mlp False \
  --dataset_use cabinmind_train%100 \
  --output_dir "$OUTPUT_DIR" \
  --bf16 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --learning_rate 1e-6 \
  --model_max_length 2048 \
  --max_pixels $((576*28*28)) \
  --min_pixels $((16*28*28)) \
  --num_train_epochs 2 \
  --warmup_ratio 0.03 \
  --lr_scheduler_type cosine \
  --weight_decay 0.01 \
  --logging_steps 10 \
  --save_steps 100 \
  --save_total_limit 2 \
  --lora_enable True \
  --lora_r 8 \
  --lora_alpha 16 \
  --lora_dropout 0.05
