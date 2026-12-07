# Qwen视觉API配置指南

项目代码已经支持OpenAI兼容的视觉接口，但API Key必须由你自己的账号创建，调用可能产生费用。

## 1. 创建Key

1. 登录阿里云百炼控制台并开通模型服务。
2. 在目标地域创建API Key。
3. 创建后立即复制保存；不要发到聊天、截图、代码仓库或简历。
4. 确认API Key、Base URL和模型属于同一地域/计费方案。

官方说明：

- https://help.aliyun.com/zh/model-studio/get-api-key
- https://help.aliyun.com/zh/model-studio/qwen-vl-compatible-with-openai

## 2. 修改 `.env`

按量付费旧版公共Endpoint可先使用：

```text
MODEL_MODE=api
API_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
API_KEY=sk-你创建的Key
API_MODEL=qwen-vl-max
RETRIEVER_MODE=bge
```

如果控制台给出了带WorkspaceId的新域名，优先完全复制控制台地址，不要自行拼写。Key与Endpoint地域不匹配通常会返回401/403。

## 3. 只发送一次测试请求

```powershell
cd D:\algorithm_practice\CabinMind
.\.venv\Scripts\Activate.ps1
python scripts\check_real_api.py
```

成功后结果保存到 `outputs/real_api_single_result.json`。先检查单次结果与费用，再决定是否运行400张测试集，避免误产生大量调用费用。

## 4. 保护Key

`.env` 已被 `.gitignore` 排除。若Key曾出现在截图、聊天或Git记录中，应立刻去控制台删除并重新创建，而不是只从文件中擦掉。
