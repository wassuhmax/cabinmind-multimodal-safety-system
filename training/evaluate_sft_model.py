"""Evaluate the base Qwen-VL model or a LoRA adapter on the fixed SFT test set."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import torch
from peft import PeftModel
from qwen_vl_utils import process_vision_info
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForImageTextToText, AutoProcessor
from sft_task import PROTOCOL_VERSION, PROMPT_HASH, build_question, parse_object, schema_valid, field


ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def extract_json(text: str) -> dict | None:
    return parse_object(text)


def build_messages(row: dict) -> list[dict]:
    image_path = Path(row["image"])
    if not image_path.is_absolute():
        image_path = ROOT / image_path
    question = build_question(row)
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(image_path), "min_pixels": 16 * 28 * 28, "max_pixels": 384 * 28 * 28},
                {"type": "text", "text": question},
            ],
        }
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter")
    parser.add_argument(
        "--dataset",
        default=str(ROOT / "data" / "processed" / "cabin_behavior_sft" / "test.jsonl"),
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("该评测脚本需要CUDA GPU，请在云端GPU环境运行。")

    rows = load_jsonl(Path(args.dataset))
    if args.limit > 0:
        rows = rows[: args.limit]
    if not rows:
        raise ValueError("Evaluation dataset is empty")

    processor = AutoProcessor.from_pretrained(args.base_model, min_pixels=16 * 28 * 28, max_pixels=384 * 28 * 28, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="flash_attention_2",
        local_files_only=True,
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    predictions = []
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prediction_path = output_path.with_name(output_path.stem + "_predictions.jsonl")
    if output_path.exists() or prediction_path.exists():
        raise FileExistsError("Output exists; choose a new --output name to preserve results")
    for index, row in enumerate(rows, start=1):
        messages = build_messages(row)
        prompt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[prompt],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(model.device)

        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
            )
        torch.cuda.synchronize()
        latency = time.perf_counter() - started
        generated_trimmed = [
            output_ids[len(input_ids) :]
            for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
        ]
        text = processor.batch_decode(
            generated_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        parsed = extract_json(text)
        predictions.append(
            {
                "id": row["id"],
                "truth": row["answer"],
                "prediction": parsed,
                "schema_valid": schema_valid(parsed),
                "raw_output": text,
                "latency_seconds": latency,
            }
        )
        with prediction_path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(predictions[-1], ensure_ascii=False) + "\n")
        print(f"[{index}/{len(rows)}] valid_json={parsed is not None} schema_valid={schema_valid(parsed)} latency={latency:.2f}s", flush=True)

    valid = [item for item in predictions if item["prediction"] is not None]
    truths_behavior = [field(item["truth"], "behavior") for item in predictions]
    preds_behavior = [field(item["prediction"], "behavior") for item in predictions]
    truths_state = [field(item["truth"], "driver_state") for item in predictions]
    preds_state = [field(item["prediction"], "driver_state") for item in predictions]
    truths_risk = [field(item["truth"], "risk_level") for item in predictions]
    preds_risk = [field(item["prediction"], "risk_level") for item in predictions]
    truths_tool = [field(item["truth"], "tool_name") for item in predictions]
    preds_tool = [field(item["prediction"], "tool_name") for item in predictions]

    metrics = {
        "n": len(predictions),
        "valid_json_rate": len(valid) / len(predictions) if predictions else 0.0,
        "schema_valid_rate": sum(item["schema_valid"] for item in predictions) / len(predictions),
        "behavior_accuracy": accuracy_score(truths_behavior, preds_behavior),
        "driver_state_accuracy": accuracy_score(truths_state, preds_state),
        "risk_macro_f1": f1_score(truths_risk, preds_risk, labels=["medium", "high"], average="macro", zero_division=0),
        "tool_name_accuracy": accuracy_score(truths_tool, preds_tool),
        "task_success_rate": sum(item["schema_valid"] and all(field(item["truth"], key) == field(item["prediction"], key) for key in ("behavior", "driver_state", "risk_level", "tool_name")) for item in predictions) / len(predictions),
        "protocol_version": PROTOCOL_VERSION,
        "prompt_hash": PROMPT_HASH,
        "dataset_sha256": hashlib.sha256(Path(args.dataset).read_bytes()).hexdigest(),
        "sample_ids": [item["id"] for item in predictions],
        "max_new_tokens": args.max_new_tokens,
        "max_pixels": 384 * 28 * 28,
        "mean_latency_seconds": (
            sum(item["latency_seconds"] for item in predictions) / len(predictions)
            if predictions
            else 0.0
        ),
        "base_model": args.base_model,
        "adapter": args.adapter,
    }

    output_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
