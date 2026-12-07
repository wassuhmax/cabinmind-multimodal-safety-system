from pathlib import Path
import time
import uuid

from .config import settings
from .logging_utils import logger
from .model_provider import create_provider, parse_decision
from .prompting import build_prompt
from .retrieval import KnowledgeRetriever
from .schemas import AnalysisResult, VehicleState
from .safety_policy import apply_confidence_policy
from .tools import execute_tool_with_fallback


class CabinMindService:
    def __init__(self) -> None:
        self.retriever = KnowledgeRetriever()  #知识库检索器，就是RAG，里面放向量库、BGE 向量模型。
        self.provider = create_provider()  #大模型提供者。可以是调用 Qwen 多模态 API，也可以是本地加载多模态模型，由配置 `settings.model_mode` 决定。
    #主函数，接受三个入参，图片临时路径，用户指令，车辆状态
    def analyze(self, image_path: Path, instruction: str, state: VehicleState) -> AnalysisResult:
        request_id = uuid.uuid4().hex[:12]#随机生成一串唯一编号，日志里用来追踪这一次请求，排查问题用
        started = time.perf_counter()#开始时间，算耗时
        #打印日志，控制台能看到 “来了一个请求”
        logger.info("request=%s start image=%s mode=%s", request_id, image_path.name, settings.model_mode)
        if not image_path.exists():
            raise FileNotFoundError(f"图片不存在：{image_path}")
        #RAG召回：把用户指令 + 车速拼成检索用的 query，传给 `retriever.search()`
        query = f"{instruction} 车速{state.speed_kmh}km/h 驾驶安全 座舱服务"
        sources = self.retriever.search(query)
        #prompt提示词拼接
        prompt = build_prompt(instruction, state, sources)
        #把图片 + 上面拼好的 prompt + 车辆状态一起发给多模态模型，拿到模型的原始输出
        raw = self.provider.generate(image_path, prompt, state)
        #解析模型输出
        decision = parse_decision(raw)
        decision, abstained, policy_recovery = apply_confidence_policy(decision, state)
        #工具执行
        tool_result, tool_recovery = execute_tool_with_fallback(
            decision.tool_call,
            state,
            risk_level=decision.risk_level,
        )
        #算耗时
        latency_ms = (time.perf_counter() - started) * 1000
        logger.info(
            "request=%s done state=%s risk=%s latency_ms=%.1f",
            request_id,
            decision.driver_state,
            decision.risk_level,
            latency_ms,
        )
        return AnalysisResult(
            request_id=request_id,
            decision=decision,#核心：解析后的结构化结论。里面包含驾驶员状态、风险等级、要不要调用工具。
            tool_result=tool_result, #工具执行返回结果
            sources=sources,#RAG 召回出来的知识库片段
            latency_ms=latency_ms,#耗时
            model_mode=settings.model_mode,#当前运行模式
            raw_model_output=raw,#大模型原始返回文本，可以用来排查bug
            model_usage=getattr(self.provider, "last_usage", {}),#：模型调用的计费信息，token 消耗
            provider_name=getattr(self.provider, "provider_name", self.provider.__class__.__name__),
            fallback_used=getattr(self.provider, "fallback_used", False),
            degraded_mode=getattr(self.provider, "degraded_mode", False),
            fallback_reason=getattr(self.provider, "fallback_reason", None),
            tool_recovery=tool_recovery or policy_recovery,
            abstained=abstained,
        )#结果打包（Pydantic 定义好的返回结构），把他返回给api.py，再给到前端

