# 简历可用内容

## 项目名称

**CabinMind｜智能座舱多模态安全分析与 Agent 系统**

技术栈：Python、PyTorch、Qwen2.5-VL、Qwen3-VL API、LoRA、FastAPI、Streamlit、RAG/MMR、SQLite、Pydantic

## 推荐项目描述

**模型训练版**

> 基于 Qwen2.5-VL-3B-Instruct 完成智能座舱行为识别 QLoRA 微调与学习率消融，在160张公开合成座舱 held-out 测试图上取得行为准确率93.75%、风险 Macro-F1 94.20%；通过混淆矩阵和困难样本分析定位类别混淆与风险判断误差。

**大模型应用/Agent 版**

> 开发 CabinMind 智能座舱多模态安全分析 Agent，接入视觉语言模型、RAG/MMR、同会话风险记忆和白名单工具，构建最多3次工具调用的规划闭环；实现 E# 证据回填与独立复核、低置信度拒判、模拟动作人工确认、车辆状态重检及 API/本地/规则降级，并编写 Agent 与单轮基线的同集评测脚本。

## 数据边界

160张指标来自 Qwen2.5-VL LoRA 的公开合成图 held-out 实验；Agent 代码尚未完成专项评测，不要把这些数字写成 Agent 成绩。Qwen3-VL-Plus 的40张单轮 API 成绩是另一组基线。车辆状态与告警历史为模拟数据，动作工具不连接真实车辆。

## 投递前的最后一步

在 D 盘主项目目录完成 Agent 的现有自动化测试，并用 `scripts/evaluate.py --compare-baseline` 在锁定测试集跑 Agent/单轮对比后，才能给 Agent 补充准确率、任务完成率或效果提升数字。评测前不要写“Agent 提升了 X%”。
