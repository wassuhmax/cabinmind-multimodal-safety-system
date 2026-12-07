"""One explicit task contract shared by training and evaluation.

Rules below describe the existing synthetic SFT labels, not a driving standard.
"""
import hashlib
import json

PROTOCOL_VERSION = "cabin_behavior_v2"
TASK = """这是合成座舱数据上的四分类与结构化输出实验。
根据图片识别行为，behavior只能为：calling（打电话）、drinking（喝饮料）、texting（操作手机发消息）、yawning（打哈欠）。
driver_state映射：calling/texting对应phone_use，drinking对应distracted，yawning对应drowsy。
本实验风险标签规则：calling/texting/yawning均为high；drinking在speed_kmh>=80时为high，否则为medium。
工具规则：yawning且speed_kmh>=60时选navigate_to_rest_area，其余选alert_driver。
这些是本实验的模拟规则，不是经过验证的真实车辆安全决策。
只输出一个JSON对象，不加Markdown或说明。必须包含以下字段：
behavior、driver_state、scene、intent、risk_level、reason、suggested_action、tool_call。
scene、intent、reason、suggested_action都是简短中文字符串，每项尽量不超过30个字。
tool_call必须是包含name和arguments的对象；name按上面工具规则填写，arguments为{}。
图片行为未知，需要由你观察图片判断；车辆状态由下面的文字提供。
"""
PROMPT_HASH = hashlib.sha256(TASK.encode("utf-8")).hexdigest()


def build_question(row):
    # Do not include answer, source_behavior, filename, or label metadata.
    return TASK + "\n任务：" + row["instruction"] + "\n车辆状态：" + json.dumps(
        row["vehicle_state"], ensure_ascii=False
    )


def parse_object(text):
    try:
        value = json.loads(text.strip())
    except (json.JSONDecodeError, TypeError):
        return None
    return value if isinstance(value, dict) else None


def schema_valid(value):
    if not isinstance(value, dict):
        return False
    strings = ("behavior", "driver_state", "scene", "intent", "risk_level", "reason", "suggested_action")
    if not all(isinstance(value.get(key), str) and value[key].strip() for key in strings):
        return False
    tool = value.get("tool_call")
    return (
        value["behavior"] in {"calling", "drinking", "texting", "yawning"}
        and value["driver_state"] in {"phone_use", "distracted", "drowsy"}
        and value["risk_level"] in {"medium", "high"}
        and isinstance(tool, dict)
        and tool.get("name") in {"alert_driver", "navigate_to_rest_area"}
        and tool.get("arguments") == {}
    )


def field(value, key):
    if not isinstance(value, dict):
        return "__invalid__"
    if key == "tool_name":
        tool = value.get("tool_call")
        result = tool.get("name") if isinstance(tool, dict) else None
    else:
        result = value.get(key)
    return result if isinstance(result, str) else "__invalid__"
