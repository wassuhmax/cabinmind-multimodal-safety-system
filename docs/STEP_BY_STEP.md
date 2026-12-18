# CabinMind 从零构建与运行说明

这份文档记录项目实际完成的步骤、每一步解决的问题，以及哪些结果可以或不可以写进简历。

## 1. 明确任务

输入包括舱内图片、用户文字和车辆状态；输出包括驾驶员状态、风险等级、解释、安全建议及一个受限工具调用。项目不直接控制车辆，只模拟执行导航、提醒、空调等动作。

## 2. 检查本机条件

本机为 RTX 2060 6GB。Qwen2.5-VL-3B 完整权重约7.5GB，直接本地加载和QLoRA都不合适，因此采用三种模式：

- `mock`：快速检查工程链路；
- `local`：SmolVLM-500M 在本地真实完成图像+文字推理；
- `api`：调用真实Qwen视觉API，作为最终展示与评测模式。

## 3. 建立目录和虚拟环境

项目根目录为 `D:\algorithm_practice\CabinMind`，Python依赖位于项目自己的 `.venv`，不会污染其他项目。

```powershell
cd D:\algorithm_practice\CabinMind
.\.venv\Scripts\Activate.ps1
```

## 4. 下载并核验数据

运行：

```powershell
python scripts\download_dataset.py
python scripts\prepare_dataset.py
python scripts\audit_dataset.py
python scripts\prepare_cabin_behavior_dataset.py --per-class 20
```

下载的是 `n7i5x9/driver-drowsiness-dataset` 的四个Parquet文件。脚本读取数据集自带标签元数据，确认 `0=drowsy`、`1=not_drowsy`，然后固定抽取平衡子集：

- train：1000 drowsy + 1000 normal；
- val：200 drowsy + 200 normal；
- test：200 drowsy + 200 normal。

图片状态是公开标注；车辆速度、挡位、温度、电量和乘员数是合成字段。风险与动作标签由图像状态和合成车速共同构造。

审计发现该疲劳数据存在跨划分重复和场景偏差。脚本增加SHA256与dHash双重去重后，跨划分重复降为0；但眼部裁剪和非车内图仍会使任务失真，因此它只保留作辅助数据。

主评测改用 `anywaylabs/synthetic-driver-monitoring-detection`。脚本不下载约2GB全量数据，而是从元数据中按drinking、yawning、calling、texting各抽20张，并轮询14种摄像头视角；转换后80张共约19MB，固定划分为验证40和测试40。

## 5. 准备知识库和检索

`data/knowledge` 保存自建座舱安全手册。`KnowledgeRetriever` 将Markdown按二级标题切块，支持：

- TF-IDF：无模型、启动快，用于全链路调试；
- BGE：把文本编码成语义向量，用于正式演示。

检索结果不会直接作为答案，而是随图片、指令和车辆状态一起送入视觉语言模型。

## 6. 约束大模型输出

`prompting.py` 明确规定只输出一个JSON对象，并限制驾驶状态、风险级别和工具名。`schemas.py` 使用Pydantic再次校验。输出不合法时不强行猜测，而是返回 `unknown` 并要求人工复核。

## 7. 接入三种模型Provider

`model_provider.py` 对外统一暴露 `generate()`：

- MockProvider根据路径提示生成测试数据，不能作为模型成绩；
- LocalMultimodalProvider加载本地SmolVLM；
- APIProvider把图片转为Base64，通过OpenAI兼容的 `/chat/completions` 调用Qwen3-VL-Plus，同时记录token；TLS瞬断、429或5xx会最多重试3次并指数退避。

模型配置全部放在 `.env`。切换模式后必须重启FastAPI。

## 8. 组装Agent服务

`service.py` 串联以下步骤：

1. 生成 request-id；
2. 检索安全知识；
3. 构建多模态Prompt；
4. 调用模型；
5. 解析并校验JSON；
6. 校验工具白名单和安全规则；
7. 记录延迟并返回完整结果。

车辆行驶时，系统会拒绝可能分散注意力的非必要操作。所有工具只返回 `simulated`，没有真实车辆控制。

## 9. 封装FastAPI

`app/api.py` 提供：

- `GET /health`：查看模型、检索和配置状态；
- `POST /v1/analyze`：网页上传图片使用；
- `POST /v1/analyze/path`：本地脚本调试使用；
- `/docs`：FastAPI自动生成的交互式接口文档。

接口会校验图片扩展名、文件大小、真实图片内容和车辆状态JSON。

## 10. 构建Streamlit网页

`app/ui.py` 不直接调用核心Python类，而是通过HTTP访问FastAPI。这样前端和后端边界清晰，也能说明你理解接口封装。

启动两个终端：

```powershell
.\start_backend.ps1
```

```powershell
.\start_frontend.ps1
```

浏览器打开 `http://127.0.0.1:8502`，上传图片并调整车速即可演示。8502用于避免与你原来的RAG项目8501端口冲突。

## 11. 配置真实Qwen API

在阿里云百炼创建API Key后，只修改 `.env`：

```text
MODEL_MODE=api
API_BASE_URL=百炼控制台给出的OpenAI兼容Base URL
API_KEY=你的Key
API_MODEL=qwen3-vl-plus
RETRIEVER_MODE=bge
```

不要把Key写进代码、截图、简历或Git。保存后重启后端，通过 `/health` 确认 `api_configured=true`。

## 12. 评测和错误分析

```powershell
python scripts\evaluate.py --dataset-file data\processed\cabin_behavior\test.jsonl --limit 40 --output-name cabin_behavior_full
python scripts\build_error_sheet.py outputs\errors_cabin_behavior_full.jsonl outputs\errors_cabin_behavior_full_sheet.jpg
```

评测输出状态准确率、风险Macro-F1、JSON合法率、工具名准确率、混淆矩阵、分类报告、平均延迟、token和成本估算；每个样本的预测与错误样本分别写入JSONL，供后续分类复盘。

40张真实API主评测得到状态准确率97.5%、风险Macro-F1 76.56%、JSON合法率100%、工具名准确率95%、平均延迟7.43秒。该数字必须连同“40张合成车内图”一起表述。

`mock` 模式会利用路径提示，只能检查代码，绝不能把其指标当成模型效果。只有真实API或可靠本地模型的固定测试集结果才能写进简历。

## 13. QLoRA 训练记录

Qwen2.5-VL-3B-Instruct 的云端 LoRA 训练与 held-out test 已完成，实验配置、指标和错误分析见 `docs/SFT_EXPERIMENT_REPORT.md`。困难样本第二轮适配器是探索实验，不是正式模型。旧本机轻量 VLM 只用于工程验证，不应与云端训练成绩混写。

## 14. 多轮 CabinMind Agent

主项目已增加有界工具循环、RAG/MMR、会话风险摘要、动作人工确认、确定性复核器和可选多模态复核子 Agent。Agent 评测入口：

```powershell
python scripts\evaluate.py --dataset-file data\processed\cabin_behavior\test.jsonl --limit 20 --output-name agent_cabin_test
# 同一测试样本额外跑单轮基线；API调用增加，留意费用
python scripts\evaluate.py --dataset-file data\processed\cabin_behavior\test.jsonl --limit 20 --output-name agent_vs_baseline --compare-baseline
```

**截至本版本，Agent 专项评测尚未运行，集成后的自动化测试尚未重跑。** 因此此处只记录工程能力，不记录 Agent 的准确率或提升幅度。此前已报告的40张单轮 API 结果及160张 LoRA held-out 结果仍按各自原始模型/配置解释。

## 15. 当前边界

- 公开座舱图像为合成数据，车速等状态为程序生成数据。
- 车辆动作只由模拟器返回，不连接真实车机。
- 旧版本测试通过记录不等于多轮 Agent 集成后的测试结果。
- 真实道路或主体独立的座舱评测仍未完成。
