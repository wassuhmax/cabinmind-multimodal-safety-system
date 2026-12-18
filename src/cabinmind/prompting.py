import json

from .schemas import KnowledgeSource, VehicleState
from .tools import TOOL_DESCRIPTIONS


SYSTEM_PROMPT = """You are a vehicle-cabin safety assistant. Inspect the cabin image and combine it with the user instruction, vehicle-state JSON, and retrieved knowledge.
Return exactly ONE valid JSON object. Do not use Markdown and do not add text outside JSON.
Allowed driver_state values: normal, drowsy, phone_use, distracted, unknown.
Behavior mapping: yawning or sleeping -> drowsy; calling, texting, holding or using a phone -> phone_use; drinking, eating or looking away -> distracted.
Allowed risk_level values: low, medium, high, unknown.
Allowed tools are provided per turn as a whitelist and include read-only safety knowledge/history/trend/score tools and simulated actions. You may request only one tool per turn.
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


def build_agent_prompt(instruction: str, vehicle_state: VehicleState, session_id: str) -> str:
    """Prompt for one bounded plan/act/observe turn of the cabin Agent."""
    schema = {
        "driver_state": "normal|drowsy|phone_use|distracted|unknown",
        "scene": "简短场景描述",
        "intent": "任务意图",
        "risk_level": "low|medium|high|unknown",
        "reason": "结合图像和已返回工具证据说明判断",
        "suggested_action": "安全建议",
        "tool_call": {"name": "工具名", "arguments": {}},
        "confidence": "0到1的数字",
        "evidence": ["V1:图像中可直接观察到的线索", "E1:本轮工具结果支持的结论"],
    }
    return (
        f"{SYSTEM_PROMPT}\n\n"
        "你现在是一个有限步数的座舱安全 Agent。先看图像，按需调用白名单工具；每次只选择一个工具。"
        "收到工具结果后必须结合结果继续判断。只读工具可用；座舱动作只可提出并等待人工确认，"
        "不得声称尚未确认的动作已经执行。证据不足时选择 none 并返回 unknown。"
        "最终结论的 evidence 必须引用真实观察：V1: 后面写图像可见线索；E1、E2 等必须对应已给出的工具结果。"
        "不要编造工具返回、历史记录或图像细节。\n"
        f"Allowed tool schemas: {json.dumps(TOOL_DESCRIPTIONS, ensure_ascii=False)}\n"
        f"User instruction: {instruction}\n"
        f"Vehicle state JSON: {vehicle_state.model_dump_json()}\n"
        f"Session ID: {session_id}\n"
        f"Required output schema: {json.dumps(schema, ensure_ascii=False)}\n"
        "如果当前消息包含 [Agent observations]，必须先读完这些结果，再决定下一步。"
        "只输出一个JSON对象，不要Markdown或额外解释。"
    )

