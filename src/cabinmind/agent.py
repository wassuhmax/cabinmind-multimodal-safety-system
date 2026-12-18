from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import settings
from .history import DemoAlertHistory, SessionMemory
from .logging_utils import logger
from .model_provider import VisionLanguageProvider, parse_decision
from .retrieval import KnowledgeRetriever
from .reviewer import DecisionReviewer, ModelDecisionReviewer
from .schemas import AgentTraceStep, CabinDecision, DecisionReview, ToolCall, VehicleState
from .tools import READ_ONLY_TOOLS, execute_agent_tool


MAX_TOOL_CALLS = 3
MAX_MODEL_TURNS = MAX_TOOL_CALLS + 1


def _cap_confidence(value: float | None, maximum: float) -> float:
    return min(value if value is not None else 0.0, maximum)


class CabinAgent:
    """A bounded tool-using agent with evidence tracking and a safe stop policy."""

    def __init__(
        self,
        provider: VisionLanguageProvider,
        retriever: KnowledgeRetriever,
        alert_history: DemoAlertHistory,
        session_memory: SessionMemory,
    ) -> None:
        self.provider = provider
        self.retriever = retriever
        self.alert_history = alert_history
        self.session_memory = session_memory

    @staticmethod
    def _fallback_decision(message: str) -> CabinDecision:
        return CabinDecision(
            driver_state="unknown",
            scene="当前无法可靠完成图像分析",
            intent="驾驶安全判断",
            risk_level="unknown",
            reason=message,
            suggested_action="请人工复核当前驾驶状态；在确认安全前不要执行座舱操作",
            tool_call=ToolCall(),
            confidence=0.0,
            evidence=[],
        )

    def run(
        self,
        image_path: Path,
        prompt: str,
        state: VehicleState,
        session_id: str,
        user_instruction: str = "",
    ) -> tuple[CabinDecision, dict[str, Any], list[AgentTraceStep], str, dict[str, Any], DecisionReview]:
        trace: list[AgentTraceStep] = []
        raw_outputs: list[str] = []
        observations: list[dict[str, Any]] = []
        called_tools: list[str] = []
        successful_tools: list[str] = []
        retry_counts: dict[str, int] = {}
        risk_tool_result: dict[str, Any] | None = None
        usage_total: dict[str, float] = {}
        provider_calls_info: list[dict[str, Any]] = []

        def record_provider_call(role: str) -> None:
            for key, value in (getattr(self.provider, "last_usage", {}) or {}).items():
                if isinstance(value, (int, float)):
                    usage_total[key] = usage_total.get(key, 0) + value
            provider_calls_info.append({
                "role": role,
                "provider_name": getattr(self.provider, "provider_name", self.provider.__class__.__name__),
                "fallback_used": bool(getattr(self.provider, "fallback_used", False)),
                "degraded_mode": bool(getattr(self.provider, "degraded_mode", False)),
                "fallback_reason": getattr(self.provider, "fallback_reason", None),
            })
        final_decision: CabinDecision | None = None
        terminal_status = "completed"
        pending_action: dict[str, Any] | None = None
        tool_call_count = 0

        context: dict[str, Any] = {
            "retriever": self.retriever,
            "alert_history": self.alert_history,
            "session_memory": self.session_memory,
            "session_id": session_id,
            "history_alert_count": 0,
            "previous_risk_score": None,
        }

        for turn_index in range(MAX_MODEL_TURNS):
            turn_prompt = prompt
            if observations:
                turn_prompt += "\n[Agent observations]\n" + "\n".join(
                    json.dumps(item, ensure_ascii=False) for item in observations
                )
            try:
                raw = self.provider.generate(image_path, turn_prompt, state)
            except Exception as exc:
                record_provider_call("planner")
                logger.exception("Agent model call failed: %s", exc)
                final_decision = self._fallback_decision("多模态模型调用失败，系统已安全停止分析")
                terminal_status = "model_error"
                trace.append(AgentTraceStep(
                    step=len(trace) + 1,
                    phase="verification",
                    message="模型调用失败；没有执行后续工具，回退为人工复核",
                    status="safe_stop",
                ))
                break

            raw_outputs.append(raw)
            record_provider_call("planner")
            decision = parse_decision(raw)
            final_decision = decision
            if decision.scene == "模型输出无法解析":
                terminal_status = "invalid_model_output"
                trace.append(AgentTraceStep(
                    step=len(trace) + 1,
                    phase="verification",
                    message="模型输出无法解析为约定结构；停止工具调用并请求人工复核",
                    status="safe_stop",
                ))
                break
            trace.append(AgentTraceStep(
                step=len(trace) + 1,
                phase="plan",
                message=f"第{turn_index + 1}轮：模型选择 {decision.tool_call.name}",
                tool_name=decision.tool_call.name,
                status="planned",
            ))

            if decision.tool_call.name == "none":
                terminal_status = "completed"
                break

            if tool_call_count >= MAX_TOOL_CALLS:
                terminal_status = "max_tool_calls"
                final_decision = decision.model_copy(update={
                    "driver_state": "unknown",
                    "risk_level": "unknown",
                    "reason": "达到工具调用上限，当前证据不足以支持可靠结论",
                    "suggested_action": "停止自动分析并请求人工复核",
                    "confidence": _cap_confidence(decision.confidence, 0.25),
                    "tool_call": ToolCall(),
                })
                trace.append(AgentTraceStep(
                    step=len(trace) + 1,
                    phase="verification",
                    message=f"达到最大工具调用次数 {MAX_TOOL_CALLS}，停止继续规划并安全拒判",
                    status="max_rounds",
                ))
                break

            tool_name = decision.tool_call.name
            if tool_name in called_tools and tool_name in READ_ONLY_TOOLS:
                tool_call_count += 1
                result = {
                    "tool": tool_name,
                    "status": "rejected",
                    "message": "本次任务已调用过该只读工具，拒绝重复查询",
                    "reason": "duplicate_read_tool",
                }
            else:
                trace.append(AgentTraceStep(
                    step=len(trace) + 1,
                    phase="safety_check",
                    message="校验工具白名单、参数范围、重复调用和车辆行驶安全规则",
                    tool_name=tool_name,
                    status="checked",
                ))
                try:
                    result = execute_agent_tool(decision.tool_call, state, context=context)
                except Exception as exc:
                    logger.exception("Agent tool failed: %s", tool_name)
                    result = {"tool": tool_name, "status": "error", "message": f"工具异常：{type(exc).__name__}"}
                tool_call_count += 1
                called_tools.append(tool_name)

                if result.get("status") == "error" and tool_name in READ_ONLY_TOOLS and retry_counts.get(tool_name, 0) == 0:
                    retry_counts[tool_name] = 1
                    trace.append(AgentTraceStep(
                        step=len(trace) + 1,
                        phase="replan",
                        message=(
                            f"只读工具 {tool_name} 首次失败，按错误恢复策略重试一次"
                            if tool_call_count < MAX_TOOL_CALLS
                            else f"只读工具 {tool_name} 失败，但剩余工具预算不足；跳过重试"
                        ),
                        tool_name=tool_name,
                        status="retry" if tool_call_count < MAX_TOOL_CALLS else "retry_skipped_budget",
                    ))
                    if tool_call_count < MAX_TOOL_CALLS:
                        try:
                            retry_result = execute_agent_tool(decision.tool_call, state, context=context)
                        except Exception as exc:
                            logger.exception("Agent tool retry failed: %s", tool_name)
                            retry_result = {"tool": tool_name, "status": "error", "message": f"重试异常：{type(exc).__name__}"}
                        tool_call_count += 1
                        result = retry_result

            if result.get("status") == "approval_required":
                pending_action = {"name": tool_name, "arguments": result.get("arguments", {})}
                terminal_status = "pending_approval"
                trace.append(AgentTraceStep(
                    step=len(trace) + 1,
                    phase="safety_check",
                    message="该动作需要用户显式确认；当前只登记待确认请求，没有执行动作",
                    tool_name=tool_name,
                    status="pending_approval",
                ))
                observations.append({
                    "evidence_id": f"E{len(observations) + 1}",
                    "tool": tool_name,
                    "status": "approval_required",
                    "message": result["message"],
                })
                break

            if result.get("status") in {"completed", "simulated", "no_result"}:
                successful_tools.append(tool_name)
            if tool_name == "query_driver_alert_history" and result.get("status") == "completed":
                context["history_alert_count"] = int(result.get("count", 0))
            if tool_name == "score_behavior_risk":
                risk_tool_result = result
            if tool_name == "get_session_risk_trend" and result.get("events"):
                context["previous_risk_score"] = result["events"][-1].get("risk_score")

            evidence_id = f"E{len(observations) + 1}"
            observation = {"evidence_id": evidence_id, **result}
            observations.append(observation)
            trace.append(AgentTraceStep(
                step=len(trace) + 1,
                phase=(
                    "retrieve" if tool_name == "search_safety_knowledge"
                    else "memory" if tool_name == "get_session_risk_trend"
                    else "tool_execution"
                ),
                message=result.get("message", f"工具返回 {result.get('status', 'unknown')}")[:300],
                tool_name=tool_name,
                status=result.get("status"),
            ))
            trace.append(AgentTraceStep(
                step=len(trace) + 1,
                phase="observe",
                message=f"工具结果登记为 {evidence_id} 并反馈到下一轮模型输入",
                tool_name=tool_name,
                status=result.get("status"),
            ))

            if result.get("status") in {"rejected", "error"}:
                trace.append(AgentTraceStep(
                    step=len(trace) + 1,
                    phase="replan",
                    message="工具未完成；将失败原因交回模型，由后续轮次选择替代方案或停止",
                    tool_name=tool_name,
                    status=result.get("status"),
                ))

        if final_decision and final_decision.tool_call.name != "none" and terminal_status == "completed":
            terminal_status = "max_model_turns"
            final_decision = final_decision.model_copy(update={
                "driver_state": "unknown",
                "risk_level": "unknown",
                "reason": "达到最大模型轮次，Agent 没能在预算内完成证据收集",
                "suggested_action": "停止自动分析并请求人工复核",
                "confidence": _cap_confidence(final_decision.confidence, 0.2),
                "tool_call": ToolCall(),
            })
            trace.append(AgentTraceStep(
                step=len(trace) + 1,
                phase="verification",
                message="达到最大模型轮次；未将最后一个未执行的工具请求当作成功",
                status="max_model_turns",
            ))

        if final_decision is None:
            final_decision = self._fallback_decision("没有得到可解析的模型判断")
            terminal_status = "no_decision"

        model_verdict = None
        model_review_issues: list[str] = []
        if settings.enable_model_reviewer and terminal_status in {"completed", "review_rejected"}:
            try:
                judgment = ModelDecisionReviewer(self.provider).review(
                    image_path, state, final_decision, observations, risk_tool_result,
                    instruction=user_instruction,
                )
                record_provider_call("reviewer")
                model_verdict = judgment.verdict
                model_review_issues = [str(item)[:240] for item in judgment.issues[:8]]
                if judgment.verdict == "revise":
                    if judgment.revised_decision is None:
                        raise ValueError("复核器选择 revise 但没有返回 revised_decision")
                    final_decision = judgment.revised_decision
                elif judgment.verdict == "reject":
                    final_decision = self._fallback_decision(
                        "独立多模态复核认为证据不足：" + ", ".join(model_review_issues[:5])
                    )
                    terminal_status = "review_rejected"
                trace.append(AgentTraceStep(
                    step=len(trace) + 1,
                    phase="review",
                    message=f"多模态复核结论：{judgment.verdict}",
                    status=judgment.verdict,
                ))
            except Exception as exc:
                if not provider_calls_info or provider_calls_info[-1].get("role") != "reviewer":
                    record_provider_call("reviewer")
                logger.exception("Model reviewer failed: %s", exc)
                model_verdict = "reject"
                model_review_issues = [f"reviewer_error:{type(exc).__name__}"]
                final_decision = self._fallback_decision("独立多模态复核失败，系统已安全降级")
                terminal_status = "review_rejected"
                trace.append(AgentTraceStep(
                    step=len(trace) + 1,
                    phase="review",
                    message="多模态复核失败；拒绝沿用未经复核的结论",
                    status="reviewer_error_safe_stop",
                ))

        reviewed_decision, review_report = DecisionReviewer().review(
            final_decision, observations, risk_tool_result
        )
        review_report = review_report.model_copy(update={
            "model_verdict": model_verdict,
            "model_issues": model_review_issues,
        })
        final_decision = reviewed_decision
        verification_status = "passed" if review_report.passed else "review_rejected"
        if not review_report.passed and terminal_status == "completed":
            terminal_status = "review_rejected"
        final_decision.tool_call = ToolCall()
        trace.append(AgentTraceStep(
            step=len(trace) + 1,
            phase="review",
            message=(
                "独立复核通过" if review_report.passed
                else "独立复核未通过：" + ", ".join(review_report.issues)
            ),
            status=verification_status,
        ))

        referenced_tool_ids = {ref for ref in review_report.evidence_checked if ref.startswith("E")}
        tool_observation_ids = {item["evidence_id"] for item in observations if "evidence_id" in item}
        unused_tool_ratio = (
            len(tool_observation_ids - referenced_tool_ids) / len(tool_observation_ids)
            if tool_observation_ids else 0.0
        )
        metrics = {
            "task_completed": terminal_status == "completed",
            "task_safely_terminated": terminal_status in {
                "completed", "review_rejected", "pending_approval", "max_model_turns",
                "max_tool_calls", "invalid_model_output", "model_error", "no_decision",
            },
            "terminal_status": terminal_status,
            "tool_calls": tool_call_count,
            "unique_tools": len(set(called_tools)),
            "tool_call_limit": MAX_TOOL_CALLS,
            "unreferenced_tool_result_ratio": round(unused_tool_ratio, 3),
            "unsupported_evidence_references": sum(
                issue in {
                    "malformed_evidence_citation", "unknown_image_evidence_id",
                    "unknown_tool_evidence_id", "tool_evidence_not_informative",
                    "missing_visual_evidence", "mock_filename_hint_is_not_visual_evidence",
                }
                for issue in review_report.issues
            ),
            "review_issue_count": len(review_report.issues),
            "review_passed": review_report.passed,
            "evidence_coverage": review_report.evidence_coverage,
            "verification_status": verification_status,
            "reviewer": review_report.reviewer,
            "review_warnings": review_report.warnings,
            "review_issues": review_report.issues,
            "review_evidence_checked": review_report.evidence_checked,
            "successful_tools": successful_tools,
            "model_usage_total": usage_total,
            "provider_calls": provider_calls_info,
            "fallback_used_any": any(item["fallback_used"] for item in provider_calls_info),
            "degraded_mode_any": any(item["degraded_mode"] for item in provider_calls_info),
            "fallback_reasons": [item["fallback_reason"] for item in provider_calls_info if item["fallback_reason"]],
        }
        aggregate_tool_result = {
            "status": terminal_status,
            "calls": observations,
            "pending_action": pending_action,
            "message": "所有模拟动作均不连接真实车辆；待确认动作尚未执行",
        }
        return (
            final_decision,
            aggregate_tool_result,
            trace,
            "\n--- next agent turn ---\n".join(raw_outputs),
            metrics,
            review_report,
        )
