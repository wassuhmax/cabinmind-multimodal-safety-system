# CabinMind 架构

## Agent 服务链路

```mermaid
flowchart TD
    UI[Streamlit UI] -->|图片/指令/车辆状态/会话ID| API[FastAPI]
    API --> S[CabinMindService]
    S --> A[CabinAgent：最多4轮规划]
    A --> P{Resilient Provider}
    P --> Q[Qwen 视觉语言 API]
    P --> L[可选本地 VLM]
    P --> F[安全规则降级]
    A --> T[工具安全门]
    T --> K[座舱知识 RAG + MMR]
    T --> H[合成告警历史]
    T --> M[SQLite 会话风险趋势]
    T --> R[确定性风险演示评分]
    T --> C[模拟动作 + 人工确认门]
    K -->|工具结果 E#| A
    H -->|工具结果 E#| A
    M -->|工具结果 E#| A
    R -->|工具结果 E#| A
    A --> D[DecisionReviewer]
    D -->|可选| MR[多模态复核子 Agent]
    D --> SAFE[置信度/风险安全策略]
    SAFE --> OUT[结构化结论/拒判/待确认]
    S --> AUDIT[JSONL 审计与指标]
```

## 模块边界

| 层 | 文件 | 职责 |
|---|---|---|
| 前端 | `app/ui.py` | 收集图片、指令、模拟车辆状态；展示决策、Agent轨迹、复核结果和待确认动作 |
| 接口 | `app/api.py` | 图片校验；`/v1/analyze` 分析；`/v1/confirm` 确认模拟动作并提交最新车辆状态 |
| 服务 | `src/cabinmind/service.py` | 编排 Agent、历史/会话记忆、置信度安全策略、审计与基线流程 |
| Agent | `src/cabinmind/agent.py` | 有界规划—调用—观察循环、工具调用预算和证据结果回填 |
| 复核 | `src/cabinmind/reviewer.py` | 确定性引用/状态/风险复核；可选多模态二次复核 |
| 检索 | `src/cabinmind/retrieval.py` | TF-IDF/BGE 检索与 MMR 多样性重排 |
| 模型 | `src/cabinmind/model_provider.py` | Mock、本地VLM、Qwen API适配及三级故障降级 |
| 工具 | `src/cabinmind/tools.py` | 白名单、参数边界、行驶安全门、人工确认和模拟执行 |
| 记忆 | `src/cabinmind/history.py` | 合成告警查询；SQLite 只保存结构化风险摘要 |
| 结构 | `src/cabinmind/schemas.py` | Pydantic 输入、决策、轨迹、复核和响应结构 |
| 评测 | `scripts/evaluate.py` | 状态/风险/工具指标、Agent 任务和复核指标、可选同集单轮比较 |

模型只提出下一步工具意图。工具调用总数、参数、安全状态和动作确认由程序控制；多模态复核的输出仍需通过确定性复核器。所有执行器只返回模拟结果，不连接真实车辆。

## 一次请求的状态流

1. FastAPI 校验图片内容、车辆状态和会话标识。
2. `CabinMindService` 构造包含白名单工具和 JSON 结构的多模态提示。
3. `CabinAgent` 调用视觉语言模型；模型每轮选择一个只读工具/模拟动作，或输出结论。
4. 工具安全门校验名称、参数范围、重复调用和当前车速；每个结果编号为 `E1`、`E2` 等并回传下一轮。
5. Agent 最多调用3次工具、最多做4轮规划推理；只读工具异常可恢复重试一次。达到预算时安全停止。
6. `DecisionReviewer` 检查引用 ID、工具结果可用性、图像线索和规则风险冲突；可选的多模态复核最多额外一次模型调用。
7. 置信度与安全策略输出结构化结论、拒判或待人工确认结果；确认动作时重新提交最新车辆状态。
8. 服务记录请求耗时、模型用量、工具状态和复核摘要；会话记忆不保存图像或原始提示词。

## 指标与结论边界

旧版40张 Qwen3-VL-Plus 单轮 API 指标和160张 Qwen2.5-VL LoRA held-out 指标属于不同模型/配置。它们不代表多轮 Agent 成绩。Agent 的任务完成率、风险表现、工具效率和复核指标须通过固定测试集重新测量后再报告。确定性复核检查引用链，不能替代人工判断图像事实。
