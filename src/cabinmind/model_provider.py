import base64
import json
from pathlib import Path
import re
import time
from typing import Protocol

import requests

from .config import settings
from .logging_utils import logger
from .schemas import CabinDecision, ToolCall, VehicleState


class VisionLanguageProvider(Protocol):
    def generate(self, image_path: Path, prompt: str, vehicle_state: VehicleState) -> str:
        ...


class SafetyFallbackProvider:
    """Deterministic last-resort provider used when every model is unavailable.

    It intentionally does not guess the driver's visual behavior.  It only
    converts obvious vehicle-state hazards into a conservative action and
    otherwise asks for human review.
    """

    provider_name = "safety_rules"

    def __init__(self) -> None:
        self.last_usage: dict = {}

    def generate(self, image_path: Path, prompt: str, vehicle_state: VehicleState) -> str:
        if not vehicle_state.seatbelt_fastened:
            risk = "high"
            action = "请立即系好安全带，并人工复核座舱图像"
            tool = ToolCall(name="alert_driver", arguments={"level": "high"})
            reason = "安全降级规则检测到安全带未系"
        elif vehicle_state.speed_kmh >= 80:
            risk = "medium"
            action = "当前车速较高，建议保持注意力；图像需人工复核"
            tool = ToolCall(name="alert_driver", arguments={"level": "medium"})
            reason = "安全降级规则检测到车辆高速行驶"
        else:
            risk = "unknown"
            action = "模型暂不可用，请人工复核图像和车辆状态"
            tool = ToolCall()
            reason = "模型服务不可用，规则引擎不对驾驶员行为做视觉猜测"

        return CabinDecision(
            driver_state="unknown",
            scene="模型降级，未对图像行为做确定判断",
            intent="安全优先的降级处理",
            risk_level=risk,
            reason=reason,
            suggested_action=action,
            tool_call=tool,
        ).model_dump_json()


class ResilientProvider:
    """Primary model with lazy local-model and deterministic safety fallback."""

    def __init__(self, primary: VisionLanguageProvider, local_factory=None) -> None:
        self.primary = primary
        self.local_factory = local_factory
        self._local: VisionLanguageProvider | None = None
        self.safety = SafetyFallbackProvider()
        self.last_usage: dict = {}
        self.provider_name = getattr(primary, "provider_name", primary.__class__.__name__)
        self.fallback_used = False
        self.degraded_mode = False
        self.fallback_reason: str | None = None

    def _copy_usage(self, provider: object) -> None:
        self.last_usage = getattr(provider, "last_usage", {}) or {}

    def generate(self, image_path: Path, prompt: str, vehicle_state: VehicleState) -> str:
        self.fallback_used = False
        self.degraded_mode = False
        self.fallback_reason = None
        try:
            raw = self.primary.generate(image_path, prompt, vehicle_state)
            self.provider_name = getattr(self.primary, "provider_name", self.primary.__class__.__name__)
            self._copy_usage(self.primary)
            return raw
        except Exception as primary_error:  # noqa: BLE001 - boundary must protect the API
            self.fallback_used = True
            self.fallback_reason = f"primary_failed:{type(primary_error).__name__}"
            logger.exception("Primary model failed; entering fallback chain")

        if self.local_factory is not None:
            try:
                if self._local is None:
                    self._local = self.local_factory()
                raw = self._local.generate(image_path, prompt, vehicle_state)
                self.provider_name = "local_fallback"
                self._copy_usage(self._local)
                self.fallback_reason += ";local_model_recovered"
                return raw
            except Exception as local_error:  # noqa: BLE001 - continue to safe rules
                self.fallback_reason += f";local_failed:{type(local_error).__name__}"
                logger.exception("Local fallback failed; entering safety rules")

        raw = self.safety.generate(image_path, prompt, vehicle_state)
        self.provider_name = self.safety.provider_name
        self.degraded_mode = True
        self._copy_usage(self.safety)
        self.fallback_reason += ";safety_rules_recovery"
        return raw


def parse_decision_with_status(raw_text: str) -> tuple[CabinDecision, bool]:
    text = raw_text.strip()
    try:
        return CabinDecision.model_validate_json(text), True
    except Exception:
        decoder = json.JSONDecoder()
        for index, char in enumerate(text):
            if char != "{":
                continue
            try:
                obj, _ = decoder.raw_decode(text[index:])
                return CabinDecision.model_validate(obj), True
            except Exception:
                continue
        logger.warning("No valid CabinDecision JSON found in model output")
        return CabinDecision(
            driver_state="unknown",
            scene="模型输出无法解析",
            intent="安全状态分析",
            risk_level="unknown",
            reason="模型没有返回符合约定的JSON",
            suggested_action="请人工复核图像和车辆状态",
            tool_call=ToolCall(),
        ), False


def parse_decision(raw_text: str) -> CabinDecision:
    return parse_decision_with_status(raw_text)[0]


class MockProvider:
    """Only checks the engineering pipeline; never report its output as model accuracy."""

    def generate(self, image_path: Path, prompt: str, vehicle_state: VehicleState) -> str:
        name = str(image_path).lower()
        if "drowsy" in name:
            state = "drowsy"
            visual_cue = "V1:演示文件名标记为drowsy；这不是视觉模型识别结果"
        elif "normal" in name:
            state = "normal"
            visual_cue = "V1:演示文件名标记为normal；这不是视觉模型识别结果"
        elif "phone" in name:
            state = "phone_use"
            visual_cue = "V1:演示文件名标记为phone；这不是视觉模型识别结果"
        else:
            state = "unknown"
            visual_cue = "V1:Mock模式没有真实视觉识别能力，不能从图像确定行为"

        observations_text = prompt.split("[Agent observations]", 1)[-1] if "[Agent observations]" in prompt else ""
        observations = []
        for line in observations_text.splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict) and item.get("evidence_id"):
                observations.append(item)
        observation_count = len(observations)
        if observation_count == 0:
            tool = ToolCall(name="query_driver_alert_history", arguments={"limit": 5})
            return CabinDecision(
                driver_state=state, scene="正在核对演示告警历史", intent="收集座舱风险分析证据",
                risk_level="unknown", reason="先查询当前会话的告警记录", suggested_action="继续收集证据",
                tool_call=tool, confidence=0.7, evidence=[],
            ).model_dump_json()
        if observation_count == 1:
            tool = ToolCall(name="score_behavior_risk", arguments={"driver_state": state})
            return CabinDecision(
                driver_state=state, scene="正在综合车辆状态与历史告警", intent="收集座舱风险分析证据",
                risk_level="unknown", reason="使用可解释规则计算演示风险分数", suggested_action="继续收集证据",
                tool_call=tool, confidence=0.7, evidence=[],
            ).model_dump_json()
        if observation_count == 2 and state == "drowsy" and vehicle_state.speed_kmh < 60:
            tool = ToolCall(name="alert_driver", arguments={"level": "medium"})
            return CabinDecision(
                driver_state=state, scene="正在生成低速疲劳安全提醒", intent="收集座舱风险分析证据",
                risk_level="medium", reason="演示风险规则提示疲劳风险", suggested_action="发出疲劳提醒并建议尽快停车休息",
                tool_call=tool, confidence=0.82, evidence=[],
            ).model_dump_json()
        if observation_count == 2:
            tool = ToolCall(name="search_safety_knowledge", arguments={"query": "驾驶员疲劳或注意力分散时的安全建议", "top_k": 3})
            return CabinDecision(
                driver_state=state, scene="正在检索座舱安全规则", intent="收集座舱风险分析证据",
                risk_level="unknown", reason="需要安全规则支持建议", suggested_action="继续收集证据",
                tool_call=tool, confidence=0.7, evidence=[],
            ).model_dump_json()

        if state == "drowsy" and vehicle_state.speed_kmh >= 60:
            risk, tool = "high", ToolCall()
            action = "建议在安全位置停车休息；未执行车辆控制动作"
        elif state == "drowsy":
            risk, tool = "medium", ToolCall(name="alert_driver", arguments={"level": "medium"})
            action = "发出疲劳提醒并建议尽快停车休息"
        elif state == "normal":
            risk, tool = "low", ToolCall()
            action = "保持正常驾驶并继续监测"
        else:
            risk, tool = "unknown", ToolCall()
            action = "图像信息不足，请人工复核"

        # For unknown examples the mock stays explicitly inconclusive.
        if observation_count >= 3:
            tool = ToolCall()

        evidence = [visual_cue]
        for item in observations:
            tool_name = item.get("tool")
            if tool_name == "score_behavior_risk" and item.get("status") == "completed":
                evidence.append(f"{item['evidence_id']}:可解释规则风险评分")
            elif tool_name == "search_safety_knowledge" and item.get("sources"):
                evidence.append(f"{item['evidence_id']}:检索到的座舱安全规则")
            elif tool_name == "query_driver_alert_history" and item.get("count", 0) > 0:
                evidence.append(f"{item['evidence_id']}:当前会话历史告警")
            elif tool_name == "get_session_risk_trend" and item.get("events"):
                evidence.append(f"{item['evidence_id']}:同会话风险趋势")

        decision = CabinDecision(
            driver_state=state,
            scene=f"驾驶员状态：{state}",
            intent="判断驾驶风险并提供座舱服务",
            risk_level=risk,
            reason=f"演示模式依据文件路径提示和车速{vehicle_state.speed_kmh}km/h生成",
            suggested_action=action,
            tool_call=tool,
            confidence=0.4 if state == "unknown" else 0.82,
            evidence=evidence if state != "unknown" else [],
        )
        return decision.model_dump_json()


class APIProvider:
    def __init__(self) -> None:
        self.last_usage: dict = {}
        self.provider_name = "qwen_api"

    def generate(self, image_path: Path, prompt: str, vehicle_state: VehicleState) -> str:
        if not settings.api_key or not settings.api_base_url:
            raise RuntimeError("MODEL_MODE=api 时必须在 .env 中填写 API_KEY 和 API_BASE_URL")
        mime = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
        image_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        payload = {
            "model": settings.api_model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{image_b64}"}},
                    ],
                }
            ],
            "temperature": settings.temperature,
            "top_p": settings.top_p,
            "max_tokens": settings.max_new_tokens,
        }
        endpoint = f"{settings.api_base_url}/chat/completions"
        response = None
        for attempt in range(1, 4):
            try:
                response = requests.post(
                    endpoint,
                    headers={
                        "Authorization": f"Bearer {settings.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=settings.api_timeout_seconds,
                )
                response.raise_for_status()
                data = response.json()
                self.last_usage = data.get("usage", {})
                return data["choices"][0]["message"]["content"]
            except requests.HTTPError as exc:
                status = response.status_code if response is not None else 0
                # Authentication and invalid-request errors will not heal by retrying.
                if 400 <= status < 500 and status != 429:
                    request_id = response.headers.get("x-request-id", "unknown")
                    detail = response.text[:500]
                    raise RuntimeError(
                        f"多模态API调用失败，HTTP {status}，"
                        f"request_id={request_id}，响应={detail}"
                    ) from exc
                last_error: Exception = exc
            except requests.RequestException as exc:
                last_error = exc
            except (KeyError, ValueError) as exc:
                raise RuntimeError(f"多模态API响应格式异常：{exc}") from exc

            if attempt < 3:
                delay = 2 ** (attempt - 1)
                logger.warning(
                    "Multimodal API transient failure, retry=%s/3 delay=%ss error=%s",
                    attempt,
                    delay,
                    last_error,
                )
                time.sleep(delay)

        raise RuntimeError(f"多模态API连续3次请求失败：{last_error}") from last_error


class LocalMultimodalProvider:
    def __init__(self) -> None:
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        model_path = settings.local_model_path
        if not Path(model_path).exists():
            raise FileNotFoundError(f"本地模型不存在：{model_path}")
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = AutoModelForMultimodalLM.from_pretrained(
            model_path,
            torch_dtype="auto",
            device_map="auto",
            local_files_only=True,
            low_cpu_mem_usage=True,
        )
        self.provider_name = "local_model"

    def generate(self, image_path: Path, prompt: str, vehicle_state: VehicleState) -> str:
        from PIL import Image

        image = Image.open(image_path).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        chat_text = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        inputs = self.processor(
            text=chat_text, images=[image], return_tensors="pt"
        ).to(self.model.device)
        with self.torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=settings.max_new_tokens,
                temperature=settings.temperature,
                top_p=settings.top_p,
                do_sample=settings.temperature > 0,
            )
        trimmed = generated[:, inputs.input_ids.shape[1] :]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True)[0]


def create_provider() -> VisionLanguageProvider:
    if settings.model_mode == "local":
        return LocalMultimodalProvider()
    if settings.model_mode == "api":
        local_factory = None
        if settings.enable_local_fallback and Path(settings.local_model_path).exists():
            local_factory = LocalMultimodalProvider
        return ResilientProvider(APIProvider(), local_factory=local_factory)
    return MockProvider()

