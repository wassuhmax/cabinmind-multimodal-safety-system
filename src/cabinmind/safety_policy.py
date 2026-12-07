from .schemas import CabinDecision, ToolCall, VehicleState


def apply_confidence_policy(
    decision: CabinDecision,
    state: VehicleState,
    threshold: float = 0.55,
) -> tuple[CabinDecision, bool, str | None]:
    """Turn an explicitly low-confidence model answer into a safe abstention.

    Confidence is optional for backward compatibility with existing adapters.
    When an older model omits it, this policy does not invent a score. When a
    model provides a score below the threshold, the system refuses to make a
    precise visual claim and keeps only an obvious vehicle-state safety alert.
    """
    if decision.confidence is None or decision.confidence >= threshold:
        return decision, False, None

    keep_high_risk = decision.risk_level == "high" or not state.seatbelt_fastened
    safe_risk = "high" if keep_high_risk else "unknown"
    safe_tool = (
        ToolCall(name="alert_driver", arguments={"level": "high"})
        if keep_high_risk and state.speed_kmh > 0
        else ToolCall()
    )
    safe_action = (
        "已触发安全提醒；视觉判断置信度不足，请在安全位置人工复核"
        if keep_high_risk
        else "视觉判断置信度不足，请在安全位置人工复核，不执行非必要操作"
    )
    revised = decision.model_copy(
        update={
            "driver_state": "unknown",
            "risk_level": safe_risk,
            "scene": "低置信度，未对驾驶员行为做确定判断",
            "reason": f"模型置信度{decision.confidence:.2f}低于阈值{threshold:.2f}",
            "suggested_action": safe_action,
            "tool_call": safe_tool,
        }
    )
    return revised, True, "low_confidence_abstention"
