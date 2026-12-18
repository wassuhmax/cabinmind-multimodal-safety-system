import math
from typing import Any, Callable

from .schemas import ToolCall, VehicleState


def _none(arguments: dict, state: VehicleState) -> dict:
    return {"status": "skipped", "message": "无需调用工具"}


def _alert(arguments: dict, state: VehicleState) -> dict:
    return {"status": "simulated", "message": f"已模拟发出{arguments.get('level', 'high')}级驾驶提醒"}


def _navigate(arguments: dict, state: VehicleState) -> dict:
    return {
        "status": "simulated",
        "message": f"已模拟搜索{arguments.get('max_distance_km', 20)}公里内服务区",
    }


def _set_temperature(arguments: dict, state: VehicleState) -> dict:
    target = float(arguments.get("temperature_c", 24))
    target = max(18, min(28, target))
    return {"status": "simulated", "message": f"已模拟设置空调为{target:.1f}℃"}


def _play_music(arguments: dict, state: VehicleState) -> dict:
    return {"status": "simulated", "message": "已模拟播放音乐"}


def _adjust_window(arguments: dict, state: VehicleState) -> dict:
    percent = max(0, min(100, int(arguments.get("open_percent", 20))))
    return {"status": "simulated", "message": f"已模拟将车窗打开{percent}%"}


TOOLS: dict[str, Callable[[dict, VehicleState], dict]] = {
    "none": _none,
    "alert_driver": _alert,
    "navigate_to_rest_area": _navigate,
    "set_temperature": _set_temperature,
    "play_music": _play_music,
    "adjust_window": _adjust_window,
}


def execute_tool(call: ToolCall, state: VehicleState) -> dict:
    tool = TOOLS.get(call.name)
    if tool is None:
        return {"status": "rejected", "message": f"工具不在允许列表：{call.name}"}
    if call.name in {"play_music", "adjust_window"} and state.speed_kmh > 0:
        return {"status": "rejected", "message": "车辆行驶中拒绝可能分散注意力的非必要操作"}
    return tool(call.arguments, state)


def execute_tool_with_fallback(
    call: ToolCall,
    state: VehicleState,
    risk_level: str = "unknown",
) -> tuple[dict, str | None]:
    """Execute a tool defensively and return (result, recovery_description).

    Tool calls come from a generative model, so they are treated as untrusted
    requests.  A bad name, malformed argument, or unsafe action must never
    crash the request and must never bypass the driving-safety policy.
    """
    try:
        result = execute_tool(call, state)
    except (TypeError, ValueError, KeyError) as exc:
        result = {
            "status": "fallback",
            "requested_tool": call.name,
            "executed_tool": "none",
            "message": "工具参数不合法，已取消执行并转人工复核",
            "error_type": type(exc).__name__,
        }
        return result, "invalid_arguments_to_manual_review"

    if result.get("status") != "rejected":
        return result, None

    # For a medium/high-risk scene, an invalid tool request degrades to the
    # only safe action that is allowed while driving: an alert.
    if risk_level in {"medium", "high"} and state.speed_kmh > 0:
        safe_call = ToolCall(name="alert_driver", arguments={"level": risk_level})
        try:
            safe_result = execute_tool(safe_call, state)
        except (TypeError, ValueError, KeyError) as exc:
            return {
                "status": "fallback",
                "requested_tool": call.name,
                "executed_tool": "none",
                "message": "安全提醒工具异常，已取消执行并转人工复核",
                "error_type": type(exc).__name__,
            }, "alert_failed_to_manual_review"
        safe_result.update(
            {
                "requested_tool": call.name,
                "executed_tool": "alert_driver",
                "fallback": True,
            }
        )
        return safe_result, f"{call.name}_rejected_to_alert_driver"

    return {
        "status": "fallback",
        "requested_tool": call.name,
        "executed_tool": "none",
        "message": "工具请求被安全策略拒绝，未执行任何动作",
        "original_message": result.get("message", "工具被拒绝"),
    }, f"{call.name}_rejected_to_noop"


TOOL_DESCRIPTIONS = [
    {"name": "search_safety_knowledge", "purpose": "按需检索座舱安全规则", "arguments": {"query": "检索问题", "top_k": "1-5"}, "risk": "read_only"},
    {"name": "query_driver_alert_history", "purpose": "查询当前演示驾驶会话历史告警", "arguments": {"limit": "1-10"}, "risk": "read_only"},
    {"name": "get_session_risk_trend", "purpose": "查询同一会话先前风险摘要", "arguments": {"limit": "1-8"}, "risk": "read_only"},
    {"name": "score_behavior_risk", "purpose": "按固定可解释规则合并视觉状态、车速、安全带和历史告警", "arguments": {"driver_state": "normal|drowsy|phone_use|distracted|unknown"}, "risk": "read_only_deterministic"},
    {"name": "alert_driver", "purpose": "模拟生成驾驶安全提醒", "arguments": {"level": "low|medium|high"}, "risk": "simulated"},
    {"name": "navigate_to_rest_area", "purpose": "模拟搜索附近服务区；需人工确认", "arguments": {"max_distance_km": "1-100"}, "risk": "human_confirmation"},
    {"name": "set_temperature", "purpose": "模拟设置空调；需人工确认", "arguments": {"temperature_c": "18-28"}, "risk": "human_confirmation"},
    {"name": "play_music", "purpose": "模拟播放音乐；行驶中拒绝，且需人工确认", "arguments": {}, "risk": "human_confirmation"},
    {"name": "adjust_window", "purpose": "模拟调节车窗；行驶中拒绝，且需人工确认", "arguments": {"open_percent": "0-100"}, "risk": "human_confirmation"},
    {"name": "none", "purpose": "证据足够时结束任务", "arguments": {}, "risk": "none"},
]

ACTION_TOOLS = {"navigate_to_rest_area", "set_temperature", "play_music", "adjust_window"}
READ_ONLY_TOOLS = {
    "search_safety_knowledge", "query_driver_alert_history",
    "get_session_risk_trend", "score_behavior_risk",
}


def _bounded_number(value: object, name: str, minimum: float, maximum: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"参数{name}必须是数字") from exc
    if not math.isfinite(number) or not minimum <= number <= maximum:
        raise ValueError(f"参数{name}必须在{minimum:g}到{maximum:g}之间")
    return number


def _validate_agent_arguments(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    args = dict(arguments)
    if name == "search_safety_knowledge":
        query = str(args.get("query", "")).strip()
        if not query:
            raise ValueError("知识检索必须提供 query")
        args["query"] = query[:500]
        args["top_k"] = int(_bounded_number(args.get("top_k", 3), "top_k", 1, 5))
    elif name == "query_driver_alert_history":
        args["limit"] = int(_bounded_number(args.get("limit", 5), "limit", 1, 10))
    elif name == "get_session_risk_trend":
        args["limit"] = int(_bounded_number(args.get("limit", 5), "limit", 1, 8))
    elif name == "score_behavior_risk":
        if args.get("driver_state", "unknown") not in {"normal", "drowsy", "phone_use", "distracted", "unknown"}:
            raise ValueError("driver_state 不在允许值中")
    elif name == "alert_driver":
        if args.get("level", "high") not in {"low", "medium", "high"}:
            raise ValueError("提醒等级只能为 low、medium 或 high")
    elif name == "navigate_to_rest_area":
        args["max_distance_km"] = _bounded_number(args.get("max_distance_km", 20), "max_distance_km", 1, 100)
    elif name == "set_temperature":
        args["temperature_c"] = _bounded_number(args.get("temperature_c", 24), "temperature_c", 18, 28)
    elif name == "adjust_window":
        args["open_percent"] = int(_bounded_number(args.get("open_percent", 20), "open_percent", 0, 100))
    return args


def _risk_score(
    driver_state: str,
    state: VehicleState,
    history_count: int,
    previous_risk_score: float | None,
) -> dict[str, Any]:
    components: dict[str, float] = {
        "visual_behavior": {"normal": 0.0, "drowsy": 0.48, "phone_use": 0.58, "distracted": 0.38, "unknown": 0.12}[driver_state],
        "speed": 0.22 if state.speed_kmh >= 100 else 0.12 if state.speed_kmh >= 60 else 0.0,
        "seatbelt": 0.12 if not state.seatbelt_fastened else 0.0,
        "history": min(0.18, 0.06 * history_count),
    }
    score = min(1.0, sum(components.values()))
    if previous_risk_score is not None:
        prior_adjusted = min(1.0, 0.85 * score + 0.15 * max(0.0, previous_risk_score))
        components["session_trend_adjustment"] = round(prior_adjusted - score, 3)
        score = prior_adjusted
    level = "high" if score >= 0.65 else "medium" if score >= 0.3 else "low"
    return {
        "status": "completed", "score": round(score, 3), "risk_level": level,
        "components": {key: round(value, 3) for key, value in components.items()},
        "history_alert_count": history_count,
        "method": "deterministic_demo_rule_v1; not a validated automotive risk model",
    }


def execute_agent_tool(
    call: ToolCall,
    state: VehicleState,
    *,
    context: dict[str, Any],
    approved: bool = False,
) -> dict[str, Any]:
    """Execute a read-only Agent tool or return a human-approval gate for actions."""
    known = set(TOOLS) | READ_ONLY_TOOLS
    if call.name not in known:
        return {"tool": call.name, "status": "rejected", "message": f"工具不在白名单：{call.name}"}
    if call.name in {"play_music", "adjust_window"} and state.speed_kmh > 0:
        return {"tool": call.name, "status": "rejected", "message": "车辆行驶中拒绝可能分散注意力的操作"}
    try:
        args = _validate_agent_arguments(call.name, call.arguments)
    except (TypeError, ValueError) as exc:
        return {"tool": call.name, "status": "rejected", "message": str(exc), "reason": "invalid_arguments"}

    if call.name == "search_safety_knowledge":
        retriever = context.get("retriever")
        if retriever is None:
            return {"tool": call.name, "status": "error", "message": "知识检索器不可用"}
        docs = retriever.search(
            args["query"], top_k=args["top_k"], min_score=0.02, diversity_lambda=0.75
        )
        return {"tool": call.name, "status": "completed" if docs else "no_result", "query": args["query"], "sources": [doc.model_dump() for doc in docs], "message": f"检索到{len(docs)}条安全规则"}
    if call.name == "query_driver_alert_history":
        return {"tool": call.name, "status": "completed", **context["alert_history"].query(context["session_id"], args["limit"])}
    if call.name == "get_session_risk_trend":
        return {"tool": call.name, "status": "completed", **context["session_memory"].trend(context["session_id"], args["limit"])}
    if call.name == "score_behavior_risk":
        return {"tool": call.name, **_risk_score(args.get("driver_state", "unknown"), state, int(context.get("history_alert_count", 0)), context.get("previous_risk_score"))}
    if call.name == "none":
        return {"tool": "none", "status": "skipped", "message": "Agent 结束本轮"}

    call = ToolCall(name=call.name, arguments=args)
    if call.name in ACTION_TOOLS and not approved:
        return {"tool": call.name, "status": "approval_required", "message": "该动作需要人工确认；尚未执行", "arguments": args}
    result, recovery = execute_tool_with_fallback(call, state, risk_level=context.get("risk_level", "unknown"))
    return {"tool": call.name, **result, "recovery": recovery}

