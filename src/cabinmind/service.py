from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time
import uuid

from .agent import CabinAgent
from .config import settings
from .history import DemoAlertHistory, SessionMemory
from .logging_utils import logger
from .model_provider import create_provider, parse_decision
from .prompting import build_agent_prompt, build_prompt
from .retrieval import KnowledgeRetriever
from .safety_policy import apply_confidence_policy
from .schemas import AgentTraceStep, AnalysisResult, CabinDecision, ToolCall, VehicleState
from .tools import execute_agent_tool, execute_tool_with_fallback


class CabinMindService:
    def __init__(self) -> None:
        self.retriever = KnowledgeRetriever()
        self.provider = create_provider()
        self.alert_history = DemoAlertHistory()
        self.session_memory = SessionMemory()
        self.agent = CabinAgent(self.provider, self.retriever, self.alert_history, self.session_memory)
        self.pending_actions: dict[str, dict] = {}

    def analyze(
        self,
        image_path: Path,
        instruction: str,
        state: VehicleState,
        session_id: str = "",
    ) -> AnalysisResult:
        request_id = uuid.uuid4().hex[:24]
        session_id = (session_id or request_id)[:80]
        started = time.perf_counter()
        now = datetime.now(timezone.utc)
        self.pending_actions = {
            key: value for key, value in self.pending_actions.items()
            if datetime.fromisoformat(value["expires_at"]) > now
        }
        logger.info("request=%s start image=%s mode=%s", request_id, image_path.name, settings.model_mode)
        if not image_path.exists():
            raise FileNotFoundError(f"图片不存在：{image_path}")

        prompt = build_agent_prompt(instruction, state, session_id)
        decision, tool_result, trace, raw_output, metrics, review = self.agent.run(
            image_path, prompt, state, session_id, user_instruction=instruction
        )
        decision, abstained, policy_recovery = apply_confidence_policy(decision, state)
        if abstained:
            metrics["confidence_policy"] = "abstained"
            trace.append(AgentTraceStep(
                step=len(trace) + 1,
                phase="verification",
                message="置信度低于阈值，安全策略改为拒绝确定性视觉判断",
                status="low_confidence_abstention",
            ))
            if decision.tool_call.name != "none":
                safe_result = execute_agent_tool(
                    decision.tool_call, state, context={"risk_level": decision.risk_level}
                )
                tool_result.setdefault("calls", []).append({"evidence_id": "E_policy", **safe_result})
                decision.tool_call = ToolCall()

        pending_action = tool_result.get("pending_action")
        if pending_action:
            created_at = datetime.now(timezone.utc)
            self.pending_actions[request_id] = {
                "session_id": session_id,
                "name": pending_action["name"],
                "arguments": pending_action.get("arguments", {}),
                "created_at": created_at.isoformat(),
                "expires_at": (created_at + timedelta(minutes=5)).isoformat(),
            }

        calls = tool_result.get("calls", [])
        for item in calls:
            if item.get("tool") == "score_behavior_risk" and item.get("status") == "completed":
                self.session_memory.append(
                    session_id,
                    driver_state=decision.driver_state,
                    risk_level=item.get("risk_level", decision.risk_level),
                    risk_score=float(item.get("score", 0.0)),
                    summary=decision.reason,
                )
                break

        sources = []
        seen_sources: set[tuple[str, str]] = set()
        for call in calls:
            for source in call.get("sources", []):
                key = (str(source.get("title", "")), str(source.get("text", "")))
                if key not in seen_sources:
                    seen_sources.add(key)
                    sources.append(source)

        latency_ms = (time.perf_counter() - started) * 1000
        self._write_audit(request_id, session_id, decision, tool_result, metrics, latency_ms)
        provider_calls = metrics.get("provider_calls", [])
        provider_name = (
            provider_calls[-1].get("provider_name")
            if provider_calls else getattr(self.provider, "provider_name", self.provider.__class__.__name__)
        )
        tool_recovery = policy_recovery or next(
            (item.get("recovery") for item in calls if item.get("recovery")), None
        )
        logger.info(
            "request=%s done state=%s risk=%s latency_ms=%.1f terminal=%s",
            request_id, decision.driver_state, decision.risk_level, latency_ms, metrics.get("terminal_status"),
        )
        return AnalysisResult(
            request_id=request_id,
            decision=decision,
            tool_result=tool_result,
            sources=sources,
            latency_ms=latency_ms,
            model_mode=settings.model_mode,
            raw_model_output=raw_output,
            model_usage=metrics.get("model_usage_total", getattr(self.provider, "last_usage", {})),
            provider_name=provider_name,
            fallback_used=metrics.get("fallback_used_any", getattr(self.provider, "fallback_used", False)),
            degraded_mode=metrics.get("degraded_mode_any", getattr(self.provider, "degraded_mode", False)),
            fallback_reason=";".join(metrics.get("fallback_reasons", [])) or getattr(self.provider, "fallback_reason", None),
            tool_recovery=tool_recovery,
            abstained=abstained,
            agent_trace=trace,
            agent_metrics=metrics,
            review=review,
            session_id=session_id,
        )

    def analyze_baseline(self, image_path: Path, instruction: str, state: VehicleState) -> AnalysisResult:
        """One-pass pre-Agent baseline, used only for same-split comparison."""
        request_id = uuid.uuid4().hex[:24]
        started = time.perf_counter()
        if not image_path.exists():
            raise FileNotFoundError(f"图片不存在：{image_path}")
        query = f"{instruction} 车速{state.speed_kmh}km/h 驾驶安全 座舱服务"
        sources = self.retriever.search(query)
        prompt = build_prompt(instruction, state, sources)
        raw = self.provider.generate(image_path, prompt, state)
        decision = parse_decision(raw)
        decision, abstained, policy_recovery = apply_confidence_policy(decision, state)
        tool_result, tool_recovery = execute_tool_with_fallback(
            decision.tool_call, state, risk_level=decision.risk_level
        )
        return AnalysisResult(
            request_id=request_id,
            decision=decision,
            tool_result=tool_result,
            sources=sources,
            latency_ms=(time.perf_counter() - started) * 1000,
            model_mode=settings.model_mode,
            raw_model_output=raw,
            model_usage=getattr(self.provider, "last_usage", {}),
            provider_name=getattr(self.provider, "provider_name", self.provider.__class__.__name__),
            fallback_used=getattr(self.provider, "fallback_used", False),
            degraded_mode=getattr(self.provider, "degraded_mode", False),
            fallback_reason=getattr(self.provider, "fallback_reason", None),
            tool_recovery=tool_recovery or policy_recovery,
            abstained=abstained,
        )

    def confirm_action(self, request_id: str, state: VehicleState) -> dict:
        pending = self.pending_actions.pop(request_id, None)
        if pending is None:
            return {"status": "not_found", "message": "待确认动作不存在、已确认或已过期"}
        if datetime.now(timezone.utc) >= datetime.fromisoformat(pending["expires_at"]):
            return {"status": "not_found", "message": "待确认动作已过期，请重新分析后再确认"}
        call = ToolCall(name=pending["name"], arguments=pending["arguments"])
        result = execute_agent_tool(
            call,
            state,
            context={"risk_level": "unknown"},
            approved=True,
        )
        result["request_id"] = request_id
        result["session_id"] = pending["session_id"]
        result["message"] = "已根据用户确认执行模拟动作；不会连接真实车辆"
        self._write_confirmation_audit(request_id, pending["session_id"], call.name, result.get("status"))
        return result

    @staticmethod
    def _write_audit(request_id, session_id, decision, tool_result, metrics, latency_ms) -> None:
        audit_path = settings.project_root / "logs" / "agent_audit.jsonl"
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "request_id": request_id,
            "session_id": session_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "driver_state": decision.driver_state,
            "risk_level": decision.risk_level,
            "terminal_status": metrics.get("terminal_status"),
            "agent_metrics": metrics,
            "tool_statuses": [
                {"tool": item.get("tool"), "status": item.get("status")}
                for item in tool_result.get("calls", [])
            ],
            "latency_ms": round(latency_ms, 2),
        }
        with audit_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    @staticmethod
    def _write_confirmation_audit(request_id: str, session_id: str, tool_name: str, status: str) -> None:
        audit_path = settings.project_root / "logs" / "agent_audit.jsonl"
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "event": "action_confirmation",
            "request_id": request_id,
            "session_id": session_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "tool": tool_name,
            "status": status,
        }
        with audit_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
