# QLoRA 微调阶段

本目录先提供数据导出，不在 RTX 2060 6GB 本机强行训练 3B 多模态模型。

1. 运行数据下载和预处理。
2. 执行 `python training/export_official_qwenvl.py --split train` 和 `--split val`。
3. 官方Qwen-VL训练框架已稀疏下载到 `vendor/Qwen3-VL/qwen-vl-finetune`。
4. 把项目上传到具有24GB以上显存的Linux云端GPU。
5. 按 `cloud_lora_command.sh` 顶部注释注册数据集，冻结视觉编码器，只训练语言模型LoRA适配器。
5. 在固定验证集选择配置，在测试集只做一次最终评估。

建议第一轮配置：LoRA r=8、alpha=16、dropout=0.05、学习率1e-6、epoch=2。它只是结合官方训练脚本参数范围设置的起点，必须根据验证集结果调整，不能把建议配置写成实验结论。

注意：当前只完成官方格式数据、官方框架和云端启动命令准备；尚未购买云GPU，也没有产生微调权重或微调指标。

重点记录：训练loss、验证集状态准确率、风险Macro-F1、JSON合法率、显存峰值和单样本延迟。

