from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cabinmind.model_provider import (
    ResilientProvider,
    SafetyFallbackProvider,
    parse_decision,
    parse_decision_with_status,
)
from cabinmind.schemas import VehicleState
from cabinmind.safety_policy import apply_confidence_policy
from cabinmind.tools import execute_tool, execute_tool_with_fallback


def test_parse_decision() -> None:
    raw = '{"driver_state":"normal","scene":"正常驾驶","intent":"安全监测","risk_level":"low","reason":"视线正常","suggested_action":"继续监测","tool_call":{"name":"none","arguments":{}}}'
    assert parse_decision(raw).driver_state == "normal"


def test_reject_distraction_tool_while_driving() -> None:
    decision = parse_decision('{"driver_state":"normal","scene":"正常","intent":"播放音乐","risk_level":"low","reason":"用户请求","suggested_action":"无","tool_call":{"name":"play_music","arguments":{}}}')
    result = execute_tool(decision.tool_call, VehicleState(speed_kmh=80, gear="D"))
    assert result["status"] == "rejected"


def test_invalid_model_output_falls_back_to_unknown() -> None:
    decision, is_valid = parse_decision_with_status("这不是JSON")
    assert is_valid is False
    assert decision.driver_state == "unknown"


def test_allow_alert_tool_while_driving() -> None:
    decision = parse_decision('{"driver_state":"drowsy","scene":"困倦","intent":"安全监测","risk_level":"high","reason":"闭眼","suggested_action":"提醒","tool_call":{"name":"alert_driver","arguments":{"level":"high"}}}')
    result = execute_tool(decision.tool_call, VehicleState(speed_kmh=80, gear="D"))
    assert result["status"] == "simulated"


def test_invalid_tool_falls_back_to_alert_for_high_risk() -> None:
    result, recovery = execute_tool_with_fallback(
        parse_decision(
            '{"driver_state":"drowsy","scene":"困倦","intent":"安全","risk_level":"high","reason":"闭眼","suggested_action":"提醒","tool_call":{"name":"delete_vehicle","arguments":{}}}'
        ).tool_call,
        VehicleState(speed_kmh=80, gear="D"),
        risk_level="high",
    )
    assert result["status"] == "simulated"
    assert result["executed_tool"] == "alert_driver"
    assert recovery == "delete_vehicle_rejected_to_alert_driver"


def test_model_failure_uses_deterministic_safety_fallback() -> None:
    class BrokenProvider:
        def generate(self, image_path, prompt, vehicle_state):
            raise TimeoutError("simulated timeout")

    provider = ResilientProvider(BrokenProvider())
    raw = provider.generate(
        Path("missing.jpg"),
        "test",
        VehicleState(speed_kmh=90, seatbelt_fastened=False),
    )
    decision = parse_decision(raw)
    assert provider.fallback_used is True
    assert provider.degraded_mode is True
    assert provider.provider_name == "safety_rules"
    assert decision.risk_level == "high"


def test_low_confidence_answer_abstains_safely() -> None:
    decision = parse_decision(
        '{"driver_state":"phone_use","scene":"疑似看手机","intent":"安全","risk_level":"high","reason":"不确定","suggested_action":"提醒","confidence":0.2,"tool_call":{"name":"none","arguments":{}}}'
    )
    revised, abstained, recovery = apply_confidence_policy(
        decision, VehicleState(speed_kmh=80, seatbelt_fastened=True)
    )
    assert abstained is True
    assert recovery == "low_confidence_abstention"
    assert revised.driver_state == "unknown"
    assert revised.tool_call.name == "alert_driver"

