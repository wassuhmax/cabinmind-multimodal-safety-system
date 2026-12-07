"""CPU-only audit of saved outputs. Never repairs labels or rewrites raw runs.

Reports strict scores AND separately labelled single-Markdown-fence scores.
The latter are a post-hoc diagnostic, not compliance with the original prompt.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from sft_task import field, parse_object, schema_valid

SCORER_VERSION = "strict_plus_single_fence_v1"
KEYS = ("behavior", "driver_state", "risk_level", "tool_name")
RUN_KEYS = ("protocol_version", "prompt_hash", "dataset_sha256", "sample_ids",
            "max_new_tokens", "max_pixels", "base_model")


def parse_fenced(text):
    """Accept only plain JSON or one complete fence, with no extra commentary."""
    value = parse_object(text)
    if value is not None:
        return value, "plain_json"
    match = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", text.strip(), re.S | re.I)
    if match:
        value = parse_object(match.group(1))
        if value is not None:
            return value, "single_fence"
    return None, "invalid"


def risk_macro_f1(truths, predictions):
    scores = []
    for label in ("medium", "high"):
        tp = sum(t == p == label for t, p in zip(truths, predictions))
        fp = sum(t != label and p == label for t, p in zip(truths, predictions))
        fn = sum(t == label and p != label for t, p in zip(truths, predictions))
        scores.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
    return sum(scores) / 2


def metrics(rows, parsed):
    n = len(rows)
    if not n:
        raise ValueError("Empty prediction file")
    counts = {key: sum(field(r["truth"], key) == field(p, key)
                       for r, p in zip(rows, parsed)) for key in KEYS}
    counts["valid_json"] = sum(p is not None for p in parsed)
    counts["schema_valid"] = sum(schema_valid(p) for p in parsed)
    counts["task_success"] = sum(schema_valid(p) and all(
        field(r["truth"], key) == field(p, key) for key in KEYS)
        for r, p in zip(rows, parsed))
    result = {key + "_accuracy": counts[key] / n for key in KEYS}
    result.update({key + "_rate": counts[key] / n
                   for key in ("valid_json", "schema_valid", "task_success")})
    result["risk_macro_f1"] = risk_macro_f1(
        [field(r["truth"], "risk_level") for r in rows],
        [field(p, "risk_level") for p in parsed])
    result.update(n=n, correct_counts=counts)
    return result


def read_run(path):
    metadata = json.loads(path.read_text(encoding="utf-8"))
    predictions_path = path.with_name(path.stem + "_predictions.jsonl")
    rows = [json.loads(s) for s in predictions_path.read_text(encoding="utf-8").splitlines() if s.strip()]
    ids = [r["id"] for r in rows]
    if ids != metadata["sample_ids"] or len(ids) != len(set(ids)) or len(ids) != metadata["n"]:
        raise ValueError("Prediction IDs/count do not match run metadata")
    for r in rows:
        if not schema_valid(r["truth"]) or not isinstance(r["raw_output"], str):
            raise ValueError("Invalid reference or raw output")
    strict = [parse_object(r["raw_output"]) for r in rows]
    tolerant = [parse_fenced(r["raw_output"]) for r in rows]
    strict_metrics = metrics(rows, strict)
    for key in ("valid_json_rate", "schema_valid_rate", "behavior_accuracy",
                "driver_state_accuracy", "risk_macro_f1", "tool_name_accuracy", "task_success_rate"):
        if abs(strict_metrics[key] - metadata[key]) > 1e-9:
            raise ValueError(f"Saved strict metric is not reproducible: {key}")
    counts = Counter(kind for _, kind in tolerant)
    confusion = Counter((field(r["truth"], "behavior"), field(p, "behavior"))
                        for r, (p, _) in zip(rows, tolerant))
    errors = []
    for r, (p, kind) in zip(rows, tolerant):
        wrong = [k for k in KEYS if field(r["truth"], k) != field(p, k)]
        if wrong or not schema_valid(p):
            errors.append(dict(id=r["id"], wrong_fields=wrong, schema_valid=schema_valid(p),
                               parse_mode=kind, truth=r["truth"], prediction=p))
    result = dict(strict=strict_metrics, fence_tolerant=metrics(rows, [p for p, _ in tolerant]),
                  output_formats=dict(counts), errors=errors,
                  behavior_confusion=[dict(truth=t, prediction=p, count=c) for (t, p), c in sorted(confusion.items())],
                  mean_latency_seconds=metadata["mean_latency_seconds"],
                  prediction_sha256=hashlib.sha256(predictions_path.read_bytes()).hexdigest(),
                  metadata_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), adapter=metadata.get("adapter"))
    return metadata, rows, result


def audit(base_path, lora_path):
    bm, br, base = read_run(base_path)
    lm, lr, lora = read_run(lora_path)
    for key in RUN_KEYS:
        if key not in bm or key not in lm or bm[key] != lm[key]:
            raise ValueError(f"Incompatible runs: {key}")
    if [r["truth"] for r in br] != [r["truth"] for r in lr]:
        raise ValueError("Reference labels differ")
    majority = {}
    for key in KEYS:
        value, count = Counter(field(r["truth"], key) for r in br).most_common(1)[0]
        majority[key] = dict(label=value, count=count, accuracy=count / len(br))
    return dict(scorer_version=SCORER_VERSION,
                note="Post-hoc validation diagnostic. Original strict scores remain unchanged. No new inference. No test-set evaluation.",
                schema_scope="Existing v2 type/enum checks; does not judge Chinese-language compliance or reason quality.",
                protocol={k: bm[k] for k in RUN_KEYS}, base=base, lora=lora,
                validation_majority_reference=majority,
                delta_fence_tolerant={k: lora["fence_tolerant"][k] - base["fence_tolerant"][k]
                                     for k in base["fence_tolerant"] if k.endswith(("_rate", "_accuracy", "_f1"))})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--lora", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = audit(args.base, args.lora)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    for name in ("base", "lora"):
        print(name, json.dumps({k: report[name][k] for k in ("strict", "fence_tolerant", "output_formats")}, ensure_ascii=True))
    print("Report saved:", args.output)


if __name__ == "__main__":
    main()
