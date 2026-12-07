"""演示 CabinMind 的模型降级和工具安全兜底。

运行：
    $env:PYTHONPATH = "src"
    python scripts/demo_reliability.py
"""

import json
from pathlib import Path

from cabinmind.model_provider import ResilientProvider, parse_decision
from cabinmind.schemas import VehicleState
from cabinmind.tools import execute_tool_with_fallback


class BrokenPrimary:
    """模拟 API 超时，验证模型故障不会直接击穿请求。"""

    def generate(self, image_path, prompt, vehicle_state):
        raise TimeoutError("simulated_api_timeout")


def main() -> None:
    state = VehicleState(speed_kmh=90, seatbelt_fastened=False)
    provider = ResilientProvider(BrokenPrimary())
    raw = provider.generate(Path("demo.jpg"), "判断驾驶风险", state)
    decision = parse_decision(raw)

    unsafe_call = parse_decision(
        json.dumps(
            {
                "driver_state": "drowsy",
                "scene": "困倦",
                "intent": "安全提醒",
                "risk_level": "high",
                "reason": "演示非法工具",
                "suggested_action": "提醒",
                "tool_call": {"name": "delete_vehicle", "arguments": {}},
            },
            ensure_ascii=False,
        )
    ).tool_call
    tool_result, recovery = execute_tool_with_fallback(
        unsafe_call, state, risk_level="high"
    )

    print(json.dumps({
        "model_fallback": {
            "provider_name": provider.provider_name,
            "fallback_used": provider.fallback_used,
            "degraded_mode": provider.degraded_mode,
            "fallback_reason": provider.fallback_reason,
            "risk_level": decision.risk_level,
            "tool": decision.tool_call.name,
        },
        "tool_fallback": {
            "result": tool_result,
            "recovery": recovery,
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
