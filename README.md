# CabinMind：面向智能座舱的多模态安全分析与主动服务系统

CabinMind 将座舱图像、用户指令、模拟车辆状态和车辆知识库组合起来，输出可校验的场景判断、风险等级、建议动作与工具调用。项目用于学习和求职演示，不连接真实车辆，也不替代真实驾驶安全系统。

**旧版单轮基线结果（Qwen3-VL-Plus，40张公开合成座舱图）**：行为状态准确率 **97.5%**、JSON合法率 **100%**、工具名准确率 **95%**、风险 Macro-F1 **0.766**，平均延迟 **7.43秒/张**。这不是多轮 Agent 的结果，也不代表真实道路或量产系统效果；评测细节与错误分析见[评测报告](docs/EVALUATION_REPORT.md)。多轮 Agent 专项评测尚未完成。

## 项目能力

- 多模态输入：图片 + 文字指令 + 车辆状态 JSON
- 视觉语言模型：Mock / OpenAI 兼容 API / 本地轻量VLM三种模式
- RAG：车辆知识检索，支持 TF-IDF 与 BGE Embedding
- 工具调用与安全策略：将模型结果映射为导航、空调、提醒、车窗等模拟工具，并经过白名单和车辆状态约束
- 工程化：FastAPI、Streamlit、Pydantic、日志、请求 ID、异常处理
- 数据：公开疲劳数据辅助集 + 车内多行为主评测集 + 去重审计 + 平衡抽样 + 合成车辆状态
- 评测：状态准确率、风险 Macro-F1、JSON 合法率、工具调用准确率、延迟
- 微调：提供 QLoRA 数据导出与云端训练脚本入口

## 目录

```text
CabinMind/
├─ app/                 # FastAPI 和 Streamlit
├─ src/cabinmind/       # 核心代码
├─ scripts/             # 下载、预处理、评测、烟雾测试
├─ training/            # 微调数据和训练说明
├─ data/knowledge/      # 自建车辆知识库
├─ data/raw/            # 下载的公开数据（不提交 Git）
├─ data/processed/balanced/ # 平衡子集、图片和 train/val/test JSONL
├─ data/processed/cabin_behavior/ # 车内四行为验证/测试JSONL
├─ models/              # 模型权重（不提交 Git）
├─ logs/                # 运行日志
└─ outputs/             # 评测结果
```

## 第一次运行（无需大模型）

```powershell
cd D:\algorithm_practice\CabinMind
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -r requirements-core.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
python scripts\smoke_test.py
```

已存在 `.env` 时请保留原文件，不要用模板覆盖 API Key 或本地配置。

启动后端：

```powershell
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000 --reload
# 或直接运行：.\start_backend.ps1
```

另开一个 VS Code 终端启动前端：

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run app\ui.py
# 或直接运行：.\start_frontend.ps1
```

CabinMind 前端默认使用 <http://127.0.0.1:8502>，避免与你原来的RAG网页8501端口冲突。

接口文档：<http://127.0.0.1:8000/docs>

## 下载数据与模型

```powershell
python scripts\download_dataset.py
python scripts\prepare_dataset.py
python scripts\prepare_cabin_behavior_dataset.py --per-class 20
python scripts\download_models.py --embedding
python scripts\download_models.py --local-vlm
# 7.52GB Qwen主模型仅在确实需要时下载：
python scripts\download_models.py --qwen-vlm
```

本地默认下载官方 SmolVLM-500M-Instruct，用于在本机真正跑通图像+文本推理。当前真实主实验通过 `MODEL_MODE=api` 调用 Qwen3-VL-Plus；Qwen2.5-VL-3B-Instruct 的完整本地权重和QLoRA建议放到24GB以上云端GPU。

## 三种模型模式

1. `MODEL_MODE=mock`：无需联网和模型，用于测试全链路，不代表真实算法效果。
2. `MODEL_MODE=api`：真实多模态 API，适合本机演示。
3. `MODEL_MODE=local`：本地轻量VLM权重，速度和显存取决于硬件。

任何 API Key 只写进 `.env`，不要发给别人，也不要提交 Git。

## 当前数据

项目保留两套数据，但用途不同：

1. 疲劳辅助集：原始公开数据 23,116 张，标签为 `drowsy/not_drowsy`；本机抽取训练2,000、验证400、测试400。审计发现其中混有眼部裁剪、普通人像和旋转图片，因此不再作为主结果依据。
2. 座舱主评测集：从1,356张公开合成车内图中按四类行为与摄像头视角做确定性均衡抽样，共80张；验证40、测试40。四类为 drinking、yawning、calling、texting，映射为 distracted、drowsy、phone_use。

两套数据的车速、挡位、舱温、电量和乘员数均由脚本使用固定随机种子合成，不能声称为真实CAN数据。

数据源：

- <https://huggingface.co/datasets/n7i5x9/driver-drowsiness-dataset>
- <https://huggingface.co/datasets/anywaylabs/synthetic-driver-monitoring-detection>（CC BY 4.0）

## 评测

```powershell
python scripts\evaluate.py --split test --limit 400
# 真实座舱主评测：
python scripts\evaluate.py --dataset-file data\processed\cabin_behavior\test.jsonl --limit 40 --output-name cabin_behavior_full
```

真实 Qwen3-VL-Plus 主评测在40张车内测试图上得到：行为状态准确率97.5%、JSON合法率100%、工具名准确率95%、风险等级Macro-F1 0.766，平均延迟7.43秒。该结果只代表小规模合成公开数据上的项目基线，不代表真实道路或量产效果。完整指标、逐样本预测和错误样本分别写入 `outputs/metrics_cabin_behavior_full.json`、`outputs/predictions_cabin_behavior_full.jsonl` 和 `outputs/errors_cabin_behavior_full.jsonl`。

## 数据合规说明

公开图像仅用于学习与评测。车辆速度、挡位、温度、乘员状态等均为程序合成，项目没有真实 CAN 总线数据，简历和面试时必须如实说明。

完整构建步骤见 `docs/STEP_BY_STEP.md`。

模块关系与面试讲解见 `docs/ARCHITECTURE.md`。

当前完成度与不能夸大的边界见 `docs/PROJECT_STATUS.md`。

简历项目描述与指标边界见 [docs/RESUME_READY.md](docs/RESUME_READY.md)。

真实评测设置与错误分析见 `docs/EVALUATION_REPORT.md`。

LoRA 微调配置、学习率消融、逐指标对照和简历表述见 `docs/SFT_EXPERIMENT_REPORT.md`。

最终项目说明、正式结果、简历表述和边界见 `docs/FINAL_VERSION.md`。

### 可靠性与安全兜底

项目现在采用“主模型 → 可选本地模型 → 安全规则”的三级推理降级链：API 超时、鉴权失败、响应格式异常或本地模型加载失败时，请求不会直接崩溃；最终规则层不猜测图像行为，只依据明显的车辆状态风险输出 `unknown`、人工复核或安全提醒。返回结果会记录 `provider_name`、`fallback_used`、`degraded_mode` 和 `fallback_reason`，方便排查线上问题。

工具调用也按不可信输入处理：未知工具、非法参数和行驶中的娱乐类操作会被拒绝；中高风险场景下，非法工具请求会降级为 `alert_driver`，否则返回安全空操作并要求人工复核。相关逻辑位于 `src/cabinmind/model_provider.py` 和 `src/cabinmind/tools.py`，测试覆盖模型超时和非法工具两类故障。

模型若返回低于阈值的 `confidence`，`safety_policy.py` 会触发选择性拒答：不强行猜测驾驶员行为；若同时存在明显高风险，则只保留安全提醒，否则转人工复核。旧模型不返回置信度时保持兼容，不伪造分数。

可用下面的命令现场演示故障路径：

```powershell
$env:PYTHONPATH = "src"
python scripts/demo_reliability.py
```

## 多轮 Agent（代码已实现，Agent 专项评测待完成）

当前 Agent 在原有模型容错、低置信度拒判和工具降级基础上，增加了有预算的“规划—调用工具—读取结果—再判断”循环。工具包含座舱安全知识检索（MMR 多样性重排）、合成告警历史、同会话风险趋势、确定性演示评分和模拟座舱动作。只读工具受参数范围和重复调用限制；需要操作的动作先生成待确认请求，确认时使用最新车辆状态再校验，且请求 5 分钟过期。独立 `DecisionReviewer` 再检查引用格式、引用是否对应成功且有内容的工具结果、风险评分是否严重冲突；它检查引用链，不代替人工判断图片真伪。项目只模拟执行，不连接真实车辆。

会话记忆保存在 `outputs/session_memory.sqlite3`，仅记录结构化风险摘要；结构化审计写入 `logs/agent_audit.jsonl`，不写图片或原始提示词。Agent 的设计、边界和验收思路见 [docs/AGENT_DESIGN.md](docs/AGENT_DESIGN.md)。

可在 `.env` 中设置 `ENABLE_MODEL_REVIEWER=true`，为最终结论再增加一次多模态复核调用；默认关闭以控制调用成本。确定性 `DecisionReviewer` 始终运行。模型复核只能补充检查，最后仍由确定性安全门决定是否接受结论。

```powershell
python scripts\evaluate.py --dataset-file data\processed\cabin_behavior\test.jsonl --limit 20 --output-name agent_cabin_test
# 可选：同一批样本加跑单轮基线，API调用数和费用约增加一倍
python scripts\evaluate.py --dataset-file data\processed\cabin_behavior\test.jsonl --limit 20 --output-name agent_vs_baseline --compare-baseline
```

该入口会记录 Agent 完成率、平均工具调用数、未被最终证据引用的工具结果比例、无效证据引用数、复核通过率、校验告警率和原有分类指标。多轮 API 评测会比单轮调用消耗更多时间和费用；Mock 根据演示文件名走预设分支，只能检查流程，不能代表视觉识别能力或准确率。Agent 专项评测尚未完成。README 前文的40张测试结果属于 Agent 之前的单轮基线，不能当作 Agent 结果；简历中可以介绍 Agent 的工程能力，但在重新评测前不要给 Agent 写准确率或效果提升数字。

