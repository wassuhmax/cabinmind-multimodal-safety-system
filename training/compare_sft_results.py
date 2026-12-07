"""Compare base-model and LoRA metrics without overstating improvements."""

import argparse
import json
from pathlib import Path


METRICS = (
    "valid_json_rate",
    "schema_valid_rate",
    "task_success_rate",
    "behavior_accuracy",
    "driver_state_accuracy",
    "risk_macro_f1",
    "tool_name_accuracy",
    "mean_latency_seconds",
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--lora", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    base = json.loads(Path(args.base).read_text(encoding="utf-8"))
    lora = json.loads(Path(args.lora).read_text(encoding="utf-8"))
    for key in ("protocol_version", "prompt_hash", "dataset_sha256", "sample_ids", "max_new_tokens", "max_pixels", "base_model"):
        if key not in base or key not in lora or base[key] != lora[key]:
            raise ValueError(f"Cannot compare runs with missing or different {key}")
    comparison = {
        metric: {
            "base": base.get(metric),
            "lora": lora.get(metric),
            "delta": (
                lora[metric] - base[metric]
                if metric in base and metric in lora
                else None
            ),
        }
        for metric in METRICS
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(comparison, ensure_ascii=False, indent=2))
