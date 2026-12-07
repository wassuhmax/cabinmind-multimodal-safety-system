import json

from .schemas import KnowledgeSource, VehicleState


SYSTEM_PROMPT = """You are a vehicle-cabin safety assistant. Inspect the cabin image and combine it with the user instruction, vehicle-state JSON, and retrieved knowledge.
Return exactly ONE valid JSON object. Do not use Markdown and do not add text outside JSON.
Allowed driver_state values: normal, drowsy, phone_use, distracted, unknown.
Behavior mapping: yawning or sleeping -> drowsy; calling, texting, holding or using a phone -> phone_use; drinking, eating or looking away -> distracted.
Allowed risk_level values: low, medium, high, unknown.
Allowed tools: none, alert_driver, navigate_to_rest_area, set_temperature, play_music, adjust_window.
If the image is unclear, return unknown instead of guessing. Safety has priority over entertainment.
你是智能座舱安全助手；只能输出一个合法JSON，信息不足时必须返回unknown。"""


def build_prompt(
    instruction: str,
    vehicle_state: VehicleState,
    sources: list[KnowledgeSource],
) -> str:
    knowledge = "\n\n".join(
        f"[{i}] {source.title}\n{source.text}"
        for i, source in enumerate(sources, start=1)
    )
    schema = {
        "driver_state": "normal|drowsy|phone_use|distracted|unknown",
        "scene": "场景概括",
        "intent": "用户意图",
        "risk_level": "low|medium|high|unknown",
        "reason": "判断依据",
        "suggested_action": "安全建议",
        "tool_call": {"name": "工具名", "arguments": {}},
        "confidence": "0到1之间的数字；无法可靠判断时给0到0.5",
    }
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"User instruction / 用户指令: {instruction}\n"
        f"Vehicle state JSON / 车辆状态: {vehicle_state.model_dump_json()}\n\n"
        f"Retrieved knowledge / 检索资料:\n{knowledge}\n\n"
        f"Required output schema / 输出结构: {json.dumps(schema, ensure_ascii=False)}\n"
        "Now inspect the image and output only the JSON object."
    )

