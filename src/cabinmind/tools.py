from typing import Callable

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

