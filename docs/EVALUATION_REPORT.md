# CabinMind 真实API评测报告

评测日期：2026-12-02

## 1. 评测设置

- 模型：Qwen3-VL-Plus，阿里云百炼OpenAI兼容接口。
- 模式：`MODEL_MODE=api`，BGE语义检索，结构化JSON输出。
- 数据：`anywaylabs/synthetic-driver-monitoring-detection`，CC BY 4.0。
- 测试集：40张合成车内图，drinking、yawning、calling、texting各10张；摄像头视角做轮询均衡抽样。
- 状态映射：drinking→distracted，yawning→drowsy，calling/texting→phone_use。
- 车辆状态：固定随机种子合成，不是真实CAN数据。

## 2. 测试集结果

| 指标 | 结果 |
|---|---:|
| 行为状态准确率 | 97.5%（39/40） |
| 状态Macro-F1 | 97.56% |
| 风险等级Macro-F1 | 76.56% |
| JSON合法率 | 100%（40/40） |
| 工具名准确率 | 95%（38/40） |
| 平均端到端延迟 | 7.43秒 |
| 最终请求失败 | 0 |
| 输入/输出/总token | 62,820 / 5,825 / 68,645 |
| 公开原价估算 | 0.121元，未扣除免费额度或优惠 |

完整机器可读结果：

- `outputs/metrics_cabin_behavior_full.json`
- `outputs/predictions_cabin_behavior_full.jsonl`
- `outputs/errors_cabin_behavior_full.jsonl`
- `outputs/errors_cabin_behavior_full_sheet.jpg`

## 3. 错误分析

唯一状态错误来自一张手机位于方向盘下方、可见面积较小的texting图，模型输出distracted而非phone_use。它说明远距离小目标和手部遮挡仍是难点。

风险等级共有6处不一致，主要集中在“行驶中喝水”的medium/high划分。视觉行为本身判断正确，差异来自初版知识库没有写清车速阈值。工具名有2处不一致，均为疲劳状态下模型选择`alert_driver`而标签要求`navigate_to_rest_area`。

基于错误分析，项目新增自建安全策略知识：手机使用、疲劳、喝水在不同车速下的风险等级和工具边界。该策略只在验证集上检查，没有回头改测试预测。

验证集12张策略检查得到：状态准确率91.7%、风险Macro-F1 77.8%、JSON合法率100%、工具名准确率91.7%。其中唯一状态错误的公开标签是yawning，但图像明显显示驾驶员低头操作手机，属于数据标签与视觉内容冲突，应在扩大评测前人工复核。

## 4. 工程稳定性

40张评测过程中出现多次TLS瞬时中断。API Provider使用最多3次指数退避重试，所有请求最终恢复，`request_error_count=0`。逐样本文件保存状态、风险、工具、JSON合法性、耗时、token和原始输出，支持定位问题和复现实验。

## 5. 不能夸大的边界

- 40张样本规模小，且数据为合成车内图；97.5%不能代表真实道路或量产准确率。
- 车辆状态是程序合成，项目没有连接真实CAN总线。
- 工具调用是白名单模拟，不会控制真实车辆。
- 当前没有完成Qwen模型微调，也没有LoRA适配器权重或微调后对照结果。
- 下一步应扩展真实或主体独立测试、人工审查标签，并做Prompt/RAG/模型版本消融。

## 6. 复现命令

```powershell
cd D:\algorithm_practice\CabinMind
.\.venv\Scripts\Activate.ps1
python scripts\prepare_cabin_behavior_dataset.py --per-class 20
python scripts\evaluate.py --dataset-file data\processed\cabin_behavior\test.jsonl --limit 40 --output-name cabin_behavior_full
python scripts\build_error_sheet.py outputs\errors_cabin_behavior_full.jsonl outputs\errors_cabin_behavior_full_sheet.jpg
```
