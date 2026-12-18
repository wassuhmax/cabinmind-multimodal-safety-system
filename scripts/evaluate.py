import argparse
import json
from pathlib import Path
import sys
import time

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cabinmind.schemas import VehicleState
from cabinmind.service import CabinMindService
from cabinmind.model_provider import parse_decision_with_status
from cabinmind.config import settings


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def stratified_limit(rows: list[dict], limit: int) -> list[dict]:
    if limit >= len(rows):
        return rows
    # Cabin behavior data contains calling/texting under the same phone_use state.
    # Prefer the source behavior when present so both subtypes stay represented.
    def stratum(row: dict) -> str:
        return row.get("source_behavior", row["answer"]["driver_state"])

    labels = sorted({stratum(row) for row in rows})
    base, remainder = divmod(limit, len(labels))
    quotas = {label: base + int(index < remainder) for index, label in enumerate(labels)}
    balanced = []
    for label in labels:
        candidates = [row for row in rows if stratum(row) == label]
        balanced.extend(candidates[: quotas[label]])
    return balanced


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument(
        "--dataset-file",
        type=Path,
        default=None,
        help="可选JSONL；不填写时使用旧版balanced/<split>.jsonl",
    )
    parser.add_argument("--output-name", default=None)
    parser.add_argument(
        "--compare-baseline",
        action="store_true",
        help="同一批样本额外跑一次单轮基线；API调用和费用约增加一倍",
    )
    args = parser.parse_args()
    dataset_path = args.dataset_file or (
        ROOT / "data" / "processed" / "balanced" / f"{args.split}.jsonl"
    )
    rows = stratified_limit(
        load_jsonl(dataset_path),
        args.limit,
    )
    service = CabinMindService()
    true_state, pred_state, true_risk, pred_risk, latencies = [], [], [], [], []
    valid_json = 0
    tool_correct = 0
    errors = []
    predictions = []
    request_errors = 0
    prompt_tokens = 0
    completion_tokens = 0
    task_completed_values = []
    task_safely_terminated_values = []
    agent_tool_calls = []
    unused_tool_ratios = []
    unsupported_evidence_counts = []
    reviewer_pass_values = []
    reviewer_issue_counts = []
    baseline_state_predictions = []
    baseline_risk_predictions = []
    baseline_latencies = []
    baseline_request_errors = 0
    baseline_prompt_tokens = 0
    baseline_completion_tokens = 0
    verification_warnings = 0
    for row in rows:
        started = time.perf_counter()
        expected_state = row["answer"]["driver_state"]
        expected_risk = row["answer"]["risk_level"]
        expected_tool = row["answer"]["tool_call"]["name"]
        error_message = None
        baseline_state = baseline_risk = None
        baseline_latency = None
        try:
            result = service.analyze(
                Path(row["image"]),
                row["instruction"],
                VehicleState.model_validate(row["vehicle_state"]),
                str(row.get("session_id", row["id"])),
            )
            predicted_state = result.decision.driver_state
            predicted_risk = result.decision.risk_level
            pending = result.tool_result.get("pending_action")
            predicted_tool = pending.get("name") if pending else next(
                (
                    call.get("tool", "none")
                    for call in result.tool_result.get("calls", [])
                    if call.get("tool") in {
                        "alert_driver", "navigate_to_rest_area", "set_temperature",
                        "play_music", "adjust_window",
                    }
                ),
                "none",
            )
            raw_output = result.raw_model_output
            usage = result.model_usage or {}
            final_turn_output = (raw_output or "").rsplit("\n--- next agent turn ---\n", 1)[-1]
            _, is_valid = parse_decision_with_status(final_turn_output)
            agent_metrics = result.agent_metrics
            review = result.review.model_dump() if result.review else {}
        except Exception as error:
            request_errors += 1
            predicted_state = "unknown"
            predicted_risk = "unknown"
            predicted_tool = "none"
            raw_output = None
            usage = {}
            is_valid = False
            agent_metrics = {}
            review = {}
            error_message = f"{type(error).__name__}: {error}"

        agent_latency_ms = (time.perf_counter() - started) * 1000

        if args.compare_baseline:
            baseline_started = time.perf_counter()
            try:
                baseline_result = service.analyze_baseline(
                    Path(row["image"]),
                    row["instruction"],
                    VehicleState.model_validate(row["vehicle_state"]),
                )
                baseline_state = baseline_result.decision.driver_state
                baseline_risk = baseline_result.decision.risk_level
                baseline_usage = baseline_result.model_usage or {}
                baseline_prompt_tokens += int(baseline_usage.get("prompt_tokens", baseline_usage.get("input_tokens", 0)) or 0)
                baseline_completion_tokens += int(baseline_usage.get("completion_tokens", baseline_usage.get("output_tokens", 0)) or 0)
            except Exception:
                baseline_request_errors += 1
                baseline_state, baseline_risk = "unknown", "unknown"
            baseline_latency = (time.perf_counter() - baseline_started) * 1000
            baseline_state_predictions.append(baseline_state)
            baseline_risk_predictions.append(baseline_risk)
            baseline_latencies.append(baseline_latency)

        latency_ms = agent_latency_ms
        latencies.append(latency_ms)
        true_state.append(expected_state)
        pred_state.append(predicted_state)
        true_risk.append(expected_risk)
        pred_risk.append(predicted_risk)
        valid_json += int(is_valid)
        tool_correct += int(expected_tool == predicted_tool)
        prompt_tokens += int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
        completion_tokens += int(
            usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0
        )
        task_completed_values.append(bool(agent_metrics.get("task_completed", False)))
        task_safely_terminated_values.append(bool(agent_metrics.get("task_safely_terminated", False)))
        agent_tool_calls.append(int(agent_metrics.get("tool_calls", 0) or 0))
        unused_tool_ratios.append(float(agent_metrics.get("unreferenced_tool_result_ratio", 0) or 0))
        unsupported_evidence_counts.append(int(agent_metrics.get("unsupported_evidence_references", 0) or 0))
        reviewer_pass_values.append(bool(review.get("passed", False)))
        reviewer_issue_counts.append(len(review.get("issues", [])))
        verification_warnings += int(agent_metrics.get("verification_status", "passed") != "passed")
        record = {
            "id": row["id"],
            "image": row["image"],
            "source_behavior": row.get("source_behavior"),
            "camera_view": row.get("camera_view"),
            "true_state": expected_state,
            "pred_state": predicted_state,
            "true_risk": expected_risk,
            "pred_risk": predicted_risk,
            "true_tool": expected_tool,
            "pred_tool": predicted_tool,
            "state_correct": expected_state == predicted_state,
            "risk_correct": expected_risk == predicted_risk,
            "tool_correct": expected_tool == predicted_tool,
            "json_valid": is_valid,
            "latency_ms": latency_ms,
            "model_usage": usage,
            "agent_metrics": agent_metrics,
            "review": review,
            "request_error": error_message,
            "baseline_state": baseline_state,
            "baseline_risk": baseline_risk,
            "baseline_latency_ms": baseline_latency,
            "raw_model_output": raw_output,
        }
        predictions.append(record)
        if not (record["state_correct"] and record["risk_correct"] and record["tool_correct"]):
            errors.append(record)

    metrics = {
        "n": len(rows),
        "driver_state_accuracy": accuracy_score(true_state, pred_state),
        "risk_macro_f1": f1_score(true_risk, pred_risk, average="macro"),
        "high_risk_recall": recall_score(
            [label == "high" for label in true_risk],
            [label == "high" for label in pred_risk],
            zero_division=0,
        ),
        "json_valid_rate": valid_json / max(1, len(rows)),
        "tool_name_accuracy": tool_correct / max(1, len(rows)),
        "mean_latency_ms": sum(latencies) / max(1, len(latencies)),
        "agent_task_completion_rate": sum(task_completed_values) / max(1, len(task_completed_values)),
        "agent_safe_termination_rate": sum(task_safely_terminated_values) / max(1, len(task_safely_terminated_values)),
        "agent_mean_tool_calls": sum(agent_tool_calls) / max(1, len(agent_tool_calls)),
        "agent_unreferenced_tool_result_ratio": sum(unused_tool_ratios) / max(1, len(unused_tool_ratios)),
        "agent_unsupported_evidence_references": sum(unsupported_evidence_counts),
        "reviewer_pass_rate": sum(reviewer_pass_values) / max(1, len(reviewer_pass_values)),
        "reviewer_mean_issue_count": sum(reviewer_issue_counts) / max(1, len(reviewer_issue_counts)),
        "agent_verification_warning_rate": verification_warnings / max(1, len(rows)),
        "driver_state_confusion_matrix": confusion_matrix(
            true_state, pred_state, labels=["normal", "drowsy", "phone_use", "distracted", "unknown"]
        ).tolist(),
        "driver_state_classification_report": classification_report(
            true_state, pred_state, output_dict=True, zero_division=0
        ),
        "error_count": len(errors),
        "state_error_count": sum(not item["state_correct"] for item in predictions),
        "risk_error_count": sum(not item["risk_correct"] for item in predictions),
        "tool_error_count": sum(not item["tool_correct"] for item in predictions),
        "request_error_count": request_errors,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "estimated_cost_cny": (
            prompt_tokens * 1.0 / 1_000_000
            + completion_tokens * 10.0 / 1_000_000
            if settings.api_model == "qwen3-vl-plus"
            else None
        ),
        "cost_note": "估算使用qwen3-vl-plus北京地域32K以内公开原价，未扣除免费额度或优惠。",
        "warning": "MODEL_MODE=mock会从路径提示读取标签，不能作为模型成绩。正式报告必须使用api或local模式。",
    }
    if args.compare_baseline:
        baseline_state_accuracy = accuracy_score(true_state, baseline_state_predictions)
        baseline_risk_f1 = f1_score(true_risk, baseline_risk_predictions, average="macro")
        baseline_high_recall = recall_score(
            [label == "high" for label in true_risk],
            [label == "high" for label in baseline_risk_predictions],
            zero_division=0,
        )
        metrics["same_split_baseline_comparison"] = {
            "baseline_driver_state_accuracy": baseline_state_accuracy,
            "agent_minus_baseline_state_accuracy": metrics["driver_state_accuracy"] - baseline_state_accuracy,
            "baseline_risk_macro_f1": baseline_risk_f1,
            "agent_minus_baseline_risk_macro_f1": metrics["risk_macro_f1"] - baseline_risk_f1,
            "baseline_high_risk_recall": baseline_high_recall,
            "agent_minus_baseline_high_risk_recall": metrics["high_risk_recall"] - baseline_high_recall,
            "baseline_mean_latency_ms": sum(baseline_latencies) / max(1, len(baseline_latencies)),
            "baseline_request_error_count": baseline_request_errors,
            "baseline_total_tokens": baseline_prompt_tokens + baseline_completion_tokens,
            "baseline_estimated_cost_cny": (
                baseline_prompt_tokens * 1.0 / 1_000_000
                + baseline_completion_tokens * 10.0 / 1_000_000
                if settings.api_model == "qwen3-vl-plus"
                else None
            ),
            "agent_total_tokens": prompt_tokens + completion_tokens,
            "agent_estimated_cost_cny": metrics["estimated_cost_cny"],
            "comparison_note": "同一数据和同一模型配置；Agent规划最多4轮模型调用，开启多模态复核时最多再加1轮，单轮基线每样本1轮。",
        }
    output_name = args.output_name or args.split
    output = ROOT / "outputs" / f"metrics_{output_name}.json"
    output.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    error_output = ROOT / "outputs" / f"errors_{output_name}.jsonl"
    error_output.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in errors),
        encoding="utf-8",
    )
    prediction_output = ROOT / "outputs" / f"predictions_{output_name}.jsonl"
    prediction_output.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in predictions),
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

