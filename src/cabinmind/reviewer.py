from __future__ import annotations

import json
import re
from pathlib import Path

from .model_provider import VisionLanguageProvider
from .schemas import CabinDecision, DecisionReview, ModelReviewJudgment, ToolCall, VehicleState


class ModelDecisionReviewer:
    """Optional second VLM pass that critiques a proposed decision."""

    def __init__(self, provider: VisionLanguageProvider) -> None:
        self.provider = provider

    def review(
        self,
        image_path: Path,
        state: VehicleState,
        decision: CabinDecision,
        observations: list[dict],
        risk_result: dict | None,
        instruction: str = "",
    ) -> ModelReviewJudgment:
        prompt = (
            "你是独立的智能座舱安全复核 Agent。请重新检查附带图片、车辆状态、工具观察和主 Agent 结论。"
            "重点检查视觉结论是否有图片依据、E# 引用是否对应真实工具结果、风险等级是否和规则评分明显矛盾，"
            "以及建议动作是否安全。不要自行调用工具，也不要因意见不同而编造证据。"
            "verdict=accept 表示原结论可保留；revise 表示给出完整修正后的 CabinDecision；"
            "reject 表示证据不足，应人工复核。最终动作仍由程序安全门控制。\n"
            f"Vehicle state: {state.model_dump_json()}\n"
            f"User instruction: {instruction}\n"
            f"Tool observations: {json.dumps(observations, ensure_ascii=False)}\n"
            f"Deterministic risk result: {json.dumps(risk_result, ensure_ascii=False)}\n"
            f"Proposed decision: {decision.model_dump_json()}\n"
            'Output exactly JSON with keys verdict, issues, revised_decision. '
            'Example accept: {"verdict":"accept","issues":[],"revised_decision":null}. '
            'For revise, revised_decision must be a complete JSON object with the same fields as Proposed decision. '
            'For reject, set revised_decision to null.'
        )
        raw = self.provider.generate(image_path, prompt, state).strip()
        decoder = json.JSONDecoder()
        for index, char in enumerate(raw):
            if char != "{":
                continue
            try:
                obj, _ = decoder.raw_decode(raw[index:])
                return ModelReviewJudgment.model_validate(obj)
            except Exception:
                continue
        raise ValueError("模型复核输出不是有效的 ReviewJudgment JSON")


class DecisionReviewer:
    """Independent deterministic gate for citation integrity and score conflicts.

    This component checks whether cited IDs exist and point to useful tool
    results. It cannot prove that a visual claim is true; that still requires
    model evaluation and human review of labeled examples.
    """

    name = "rule_based_evidence_gate_v1"

    def review(
        self,
        decision: CabinDecision,
        observations: list[dict],
        risk_result: dict | None,
    ) -> tuple[CabinDecision, DecisionReview]:
        by_id = {
            str(item.get("evidence_id")): item
            for item in observations
            if item.get("evidence_id")
        }
        issues: list[str] = []
        warnings: list[str] = []
        valid_refs: list[str] = []
        image_refs: set[str] = set()

        for citation in decision.evidence:
            text = citation.strip()
            match = re.match(r"^(E\d+|V\d+)\s*:\s*(\S.*)$", text)
            if not match:
                issues.append("malformed_evidence_citation")
                continue
            ref, description = match.group(1), match.group(2).strip()
            if ref.startswith("V"):
                if ref != "V1":
                    issues.append("unknown_image_evidence_id")
                    continue
                image_refs.add(ref)
                if "演示文件名" in description or "文件名标记" in description:
                    issues.append("mock_filename_hint_is_not_visual_evidence")
                else:
                    valid_refs.append(ref)
                continue

            observation = by_id.get(ref)
            if observation is None:
                issues.append("unknown_tool_evidence_id")
                continue
            status = observation.get("status")
            has_payload = True
            tool_name = observation.get("tool")
            if tool_name == "search_safety_knowledge":
                has_payload = bool(observation.get("sources"))
            elif tool_name == "query_driver_alert_history":
                has_payload = int(observation.get("count", 0) or 0) > 0
            elif tool_name == "get_session_risk_trend":
                has_payload = bool(observation.get("events"))
            if status not in {"completed", "simulated"} or not has_payload:
                issues.append("tool_evidence_not_informative")
                continue
            valid_refs.append(ref)

        if decision.driver_state != "unknown" and not image_refs:
            issues.append("missing_visual_evidence")

        score_level = (risk_result or {}).get("risk_level")
        levels = {"low": 0, "medium": 1, "high": 2}
        if score_level in levels and decision.risk_level in levels:
            distance = abs(levels[score_level] - levels[decision.risk_level])
            if distance >= 2:
                issues.append("model_and_rule_risk_conflict")
            elif distance == 1:
                warnings.append("model_and_rule_risk_differ_by_one_level")

        denominator = max(1, len(decision.evidence))
        report = DecisionReview(
            passed=not issues,
            reviewer=self.name,
            issues=sorted(set(issues)),
            warnings=sorted(set(warnings)),
            evidence_checked=sorted(set(valid_refs)),
            evidence_coverage=round(len(set(valid_refs)) / denominator, 3),
            risk_score_level=score_level,
        )

        if issues:
            decision = decision.model_copy(update={
                "driver_state": "unknown",
                "risk_level": "unknown",
                "reason": "独立复核发现证据引用或风险结论存在问题：" + ", ".join(report.issues),
                "suggested_action": "停止自动判断，请人工复核图像与车辆状态",
                "confidence": min(decision.confidence if decision.confidence is not None else 0.0, 0.2),
                "tool_call": ToolCall(),
            })
        return decision, report
