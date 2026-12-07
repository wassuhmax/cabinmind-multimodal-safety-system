# CabinMind 架构

```mermaid
flowchart LR
    UI[Streamlit 网页 :8502] -->|multipart HTTP| API[FastAPI :8000]
    API --> S[CabinMindService]
    S --> R[TF-IDF / BGE 检索]
    R --> KB[(座舱安全知识库)]
    S --> P[多模态 Prompt]
    P --> M{模型 Provider}
    M --> MOCK[Mock 工程测试]
    M --> LOCAL[SmolVLM 本地推理]
    M --> QWEN[Qwen 视觉 API]
    M --> V[Pydantic JSON 校验]
    V --> SAFE[工具白名单与安全策略]
    SAFE --> T[模拟导航/提醒/空调等]
    S --> LOG[(日志、指标、错误样本)]
```

## 模块边界

| 层 | 文件 | 职责 |
|---|---|---|
| 前端 | `app/ui.py` | 收集图片、指令和车辆状态，通过HTTP调用后端 |
| 接口 | `app/api.py` | 校验上传内容和JSON，返回统一响应 |
| 服务 | `src/cabinmind/service.py` | 编排检索、模型、解析与工具调用 |
| 检索 | `src/cabinmind/retrieval.py` | TF-IDF/BGE语义检索 |
| 模型 | `src/cabinmind/model_provider.py` | Mock、本地VLM、Qwen API统一适配 |
| 约束 | `src/cabinmind/schemas.py` | Pydantic输入输出结构与字段范围 |
| Agent | `src/cabinmind/tools.py` | 工具白名单、参数裁剪和行驶安全拒绝 |
| 评测 | `scripts/evaluate.py` | 指标、混淆矩阵、延迟与错误案例 |

模型只提出“想调用什么工具”；真正的工具执行前还要经过确定性的安全规则。这是Agent项目中模型能力和业务安全边界的核心区别。
