# CabinMind 零基础手把手复刻教程

这份教程不是让你重新破坏已经完成的项目，而是让你在一个新目录里，从零复刻一遍，真正理解每个文件为什么存在、由谁调用、最后如何变成网页和接口。

正式成品目录：`D:\algorithm_practice\CabinMind`

教学复刻目录：`D:\algorithm_practice\CabinMind_rebuild`

整个过程只使用四类工具：

1. **VS Code**：建立文件、写Python代码、查看终端。
2. **PowerShell**：安装依赖、运行脚本、启动服务。
3. **浏览器**：创建阿里云百炼API Key、打开接口文档和网页。
4. **Python虚拟环境**：把这个项目的库与其他项目隔离。

---

## 一、最终要做成什么

用户在网页中上传一张车内图片，同时填写车速等车辆状态。网页把这些数据交给FastAPI后端。后端依次完成：

```text
车内图片 + 用户指令 + 车辆状态
              ↓
从本地安全知识库检索相关规则（RAG）
              ↓
拼成多模态Prompt
              ↓
调用Qwen3-VL-Plus视觉语言模型
              ↓
把模型输出校验成固定JSON
              ↓
校验工具白名单并模拟执行提醒/导航
              ↓
返回状态、风险、建议、依据、耗时和Token
              ↓
Streamlit网页展示结果
```

这不是“只调用一次API”。它包含数据、RAG、模型、Agent、安全规则、接口、网页、日志和评测。

---

## 二、完整学习顺序

必须按下面顺序做，不要跳到后面：

1. 检查Python、VS Code和显卡环境。
2. 新建项目根目录和Python虚拟环境。
3. 建立完整文件夹结构。
4. 安装最小依赖并生成依赖清单。
5. 编写配置模块，学会从`.env`读取配置。
6. 编写Pydantic数据结构，规定系统输入输出。
7. 编写本地安全知识库。
8. 编写RAG检索模块，先TF-IDF，后BGE。
9. 编写Prompt模块，把检索结果和车辆状态组合起来。
10. 编写模型Provider，先Mock，再真实Qwen API。
11. 编写工具白名单，模拟提醒和导航。
12. 编写Service，把前面所有模块串起来。
13. 编写FastAPI后端，把Python能力变成HTTP接口。
14. 编写Streamlit网页，让普通用户可以操作。
15. 下载并处理车内行为数据集。
16. 编写评测脚本，统计准确率、F1、JSON、工具、延迟和Token。
17. 编写错误分析脚本，生成错误样本拼图。
18. 增加日志、超时、重试和异常处理。
19. 写测试并完成端到端验证。
20. 整理README、评测报告和简历话术。

下面逐步说明每一步到底做什么。

---

## 第0步：明确哪些东西在本机，哪些在云端

### 本机完成

- 写Python代码；
- 保存图片和知识库；
- BGE文本向量检索；
- FastAPI后端；
- Streamlit网页；
- 数据预处理和指标统计。

### 阿里云完成

- Qwen3-VL-Plus真正读取图片；
- 根据图片、车辆状态和知识规则生成结构化答案。

### 为什么不用本机直接运行Qwen3-VL

当前电脑是RTX 2060 6GB。大型多模态模型除了权重，还需要推理显存和KV Cache。本机运行会很慢或显存不足。API方式相当于把模型放在云端GPU，本机只发送请求和接收答案。

---

## 第1步：检查软件

### 1.1 打开什么软件

打开 **VS Code**。

在VS Code顶部菜单点击：

```text
Terminal（终端） → New Terminal（新建终端）
```

底部会出现PowerShell。提示符通常类似：

```powershell
PS C:\Users\Lenovo>
```

### 1.2 检查Python

在这个PowerShell中输入：

```powershell
py -0p
```

它会列出电脑安装的Python。项目使用Python 3.10。然后输入：

```powershell
py -3.10 --version
```

预期看到：

```text
Python 3.10.x
```

如果提示找不到Python 3.10，去Python官网下载安装，并勾选`Add Python to PATH`。已经能看到版本就不要重复安装。

### 1.3 检查显卡（只用于了解，不影响API模式）

```powershell
nvidia-smi
```

如果显示RTX 2060和显存信息，说明显卡驱动正常。API模式即使没有显卡也能运行。

### 1.4 这一阶段的验收标准

- 能打开VS Code；
- 能打开PowerShell终端；
- `py -3.10 --version`能显示Python版本。

---

## 第2步：建立教学复刻项目

### 2.1 为什么不用正式项目目录

正式项目已经能运行。重新练习时如果在原目录随意改代码，容易把成品弄坏。因此新建：

```text
D:\algorithm_practice\CabinMind_rebuild
```

### 2.2 在PowerShell建立目录

```powershell
New-Item -ItemType Directory -Path D:\algorithm_practice\CabinMind_rebuild -Force
Set-Location D:\algorithm_practice\CabinMind_rebuild
```

`New-Item`是新建文件夹，`Set-Location`是进入文件夹，相当于CMD里的`cd`。

查看当前位置：

```powershell
Get-Location
```

必须显示：

```text
D:\algorithm_practice\CabinMind_rebuild
```

### 2.3 用VS Code打开这个文件夹

在当前终端运行：

```powershell
code .
```

`.`表示当前文件夹。VS Code左侧资源管理器应该显示`CabinMind_rebuild`。

---

## 第3步：建立虚拟环境

### 3.1 什么是虚拟环境

不同项目可能需要不同版本的库。`.venv`相当于给CabinMind单独准备一个Python和库仓库，不影响你以前的RAG项目。

### 3.2 创建虚拟环境

在项目根目录终端运行：

```powershell
py -3.10 -m venv .venv
```

完成后左侧会出现`.venv`文件夹。不要手工修改里面的文件。

### 3.3 激活虚拟环境

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
& D:\algorithm_practice\CabinMind_rebuild\.venv\Scripts\Activate.ps1
```

成功后提示符前面会出现：

```text
(.venv) PS D:\algorithm_practice\CabinMind_rebuild>
```

只有看到`(.venv)`后，才运行后面的`pip install`。

### 3.4 让VS Code使用这个Python

按`Ctrl+Shift+P`，输入：

```text
Python: Select Interpreter
```

选择：

```text
D:\algorithm_practice\CabinMind_rebuild\.venv\Scripts\python.exe
```

---

## 第4步：建立项目文件夹

在PowerShell逐行运行：

```powershell
New-Item -ItemType Directory -Force app
New-Item -ItemType Directory -Force src\cabinmind
New-Item -ItemType Directory -Force scripts
New-Item -ItemType Directory -Force tests
New-Item -ItemType Directory -Force docs
New-Item -ItemType Directory -Force data\knowledge
New-Item -ItemType Directory -Force data\raw
New-Item -ItemType Directory -Force data\processed
New-Item -ItemType Directory -Force models
New-Item -ItemType Directory -Force logs
New-Item -ItemType Directory -Force outputs
New-Item -ItemType File -Force app\__init__.py
New-Item -ItemType File -Force src\cabinmind\__init__.py
```

每个目录的作用：

| 目录 | 作用 |
|---|---|
| `app` | FastAPI后端和Streamlit网页 |
| `src/cabinmind` | 真正的核心业务代码 |
| `scripts` | 下载数据、评测、检查等可单独运行的脚本 |
| `tests` | 自动测试 |
| `docs` | 项目说明与评测报告 |
| `data/knowledge` | RAG使用的本地Markdown知识 |
| `data/raw` | 下载但没有加工的原始数据 |
| `data/processed` | 清洗、划分后的JSONL和图片 |
| `models` | 本地Embedding或VLM权重 |
| `logs` | 运行日志 |
| `outputs` | 指标、错误记录和拼图 |

`__init__.py`告诉Python该文件夹可以作为包导入。

---

## 第5步：安装依赖

确保终端前面有`(.venv)`，运行：

```powershell
python -m pip install --upgrade pip
python -m pip install fastapi uvicorn streamlit pydantic pydantic-settings python-dotenv requests python-multipart pillow numpy scikit-learn sentence-transformers pytest httpx
```

这些库分别负责：

| 库 | 用途 |
|---|---|
| FastAPI | 后端接口 |
| Uvicorn | 运行FastAPI服务器 |
| Streamlit | 网页界面 |
| Pydantic | 检查输入输出JSON结构 |
| python-dotenv | 从`.env`读取API配置 |
| requests | 发送HTTP请求给千问和后端 |
| python-multipart | FastAPI接收上传图片 |
| Pillow | 读取、验证和转换图片 |
| NumPy | 数值和向量计算 |
| scikit-learn | TF-IDF、指标和混淆矩阵 |
| sentence-transformers | 加载BGE Embedding模型 |
| pytest | 自动测试 |
| httpx | FastAPI测试客户端依赖 |

安装完成后检查：

```powershell
python -c "import fastapi, streamlit, pydantic, requests, PIL, sklearn; print('依赖正常')"
```

---

## 第6步：建立配置文件

### 6.1 新建`.env.example`

在VS Code左侧项目根目录新建`.env.example`：

```text
MODEL_MODE=mock
API_BASE_URL=
API_KEY=
API_MODEL=qwen3-vl-plus
RETRIEVER_MODE=tfidf
TOP_K=3
MAX_NEW_TOKENS=384
TEMPERATURE=0.2
TOP_P=0.9
API_TIMEOUT_SECONDS=180
MAX_UPLOAD_MB=10
API_URL=http://127.0.0.1:8000
```

复制一份命名为`.env`。最开始保持`MODEL_MODE=mock`，先不用真实API。

### 6.2 新建`.gitignore`

```text
.env
.venv/
__pycache__/
*.pyc
data/raw/
data/processed/
models/
logs/
outputs/
```

`.env`可能包含密钥，所以绝不能提交或发给别人。

### 6.3 编写`src/cabinmind/config.py`

这个文件只负责读取配置，不做模型推理。它应该包含：

- `PROJECT_ROOT`：项目根目录；
- `load_dotenv(PROJECT_ROOT / '.env')`：读取`.env`；
- `Settings`数据类；
- `model_mode`、`api_base_url`、`api_key`、`api_model`；
- `retriever_mode`、`top_k`、超时、最大图片大小；
- 最后创建全局`settings = Settings()`。

正式代码参考：`D:\algorithm_practice\CabinMind\src\cabinmind\config.py`。

调用关系：以后`model_provider.py`、`retrieval.py`、`api.py`都会从这里读取配置，而不是每个文件自己写死。

---

## 第7步：定义输入输出数据结构

新建`src/cabinmind/schemas.py`。

必须依次定义：

1. `Gear`：P/R/N/D挡位枚举；
2. `VehicleState`：车速、挡位、安全带、温度、电量、乘员数；
3. `ToolCall`：模型准备调用哪个工具及其参数；
4. `KnowledgeSource`：RAG检索出的标题、内容和分数；
5. `CabinDecision`：驾驶状态、场景、意图、风险、原因、建议和工具；
6. `AnalysisResult`：最终接口返回，包括请求ID、耗时、模型模式和Token；
7. `PathAnalysisRequest`：本地路径调试接口的请求结构。

为什么先定义结构：如果不先规定格式，模型可能一会输出中文段落，一会输出Markdown，后端无法稳定读取。Pydantic会把不合法字段直接拦截。

正式代码参考：`D:\algorithm_practice\CabinMind\src\cabinmind\schemas.py`。

---

## 第8步：建立RAG知识库

在`data/knowledge`新建两个文件：

```text
demo_vehicle_manual.md
demo_safety_policy.md
```

手册写疲劳驾驶、分心、手机使用、温度和工具边界。安全策略明确写：

- 行驶中打电话/发消息：high + alert_driver；
- 打哈欠且车速≥60：high + navigate_to_rest_area；
- 打哈欠且车速<60：medium + alert_driver；
- 喝水且车速≥80：high；否则medium；
- 看不清时返回unknown。

为什么不用网上随便抓知识：本项目是演示系统，需要可核验、可解释的业务规则。知识库必须说明是自建演示规则，不冒充法规。

---

## 第9步：编写RAG检索模块

新建`src/cabinmind/retrieval.py`。

实现顺序：

1. 遍历`data/knowledge/*.md`；
2. 按Markdown二级标题`##`切成小块；
3. 为每块保存标题和正文；
4. TF-IDF模式下用`TfidfVectorizer`编码知识和查询；
5. BGE模式下用`SentenceTransformer`编码；
6. 计算余弦相似度；
7. 返回分数最高的`top_k`个`KnowledgeSource`。

先用TF-IDF，因为它不需要下载模型，容易检查完整链路。项目跑通后再把`.env`改成：

```text
RETRIEVER_MODE=bge
```

BGE模型使用`BAAI/bge-small-zh-v1.5`。它不是大语言模型，只把文本变成向量，用于查找相似知识。

正式代码参考：`D:\algorithm_practice\CabinMind\src\cabinmind\retrieval.py`。

---

## 第10步：编写Prompt

新建`src/cabinmind/prompting.py`。

这个文件做两件事：

1. 写`SYSTEM_PROMPT`，规定模型身份、允许的状态、允许的工具和只能输出JSON；
2. 写`build_prompt()`，把用户指令、车辆状态JSON、RAG资料和输出格式合并。

送给模型的内容并不是只有图片，而是：

```text
系统规则
+ 用户问题
+ 车辆状态JSON
+ 检索到的安全知识
+ 必须返回的JSON格式
+ 车内图片
```

正式代码参考：`D:\algorithm_practice\CabinMind\src\cabinmind\prompting.py`。

---

## 第11步：先做Mock模型

新建`src/cabinmind/model_provider.py`。

不要第一天就买API。先定义统一接口：

```python
class VisionLanguageProvider(Protocol):
    def generate(self, image_path, prompt, vehicle_state) -> str:
        ...
```

然后实现`MockProvider`。Mock不会看图，只根据文件路径中的`drowsy`或`normal`返回固定JSON。它的作用是检查：

- 图片路径能否传进来；
- Prompt能否生成；
- JSON能否被Pydantic解析；
- 工具能否执行；
- FastAPI和网页是否能工作。

Mock成绩不能写进简历，因为它不是真模型。

接着写`parse_decision_with_status()`：先尝试直接解析完整JSON，如果模型多输出了文字，再寻找第一个合法JSON；仍失败就返回`unknown`。

---

## 第12步：接入真实Qwen3-VL-Plus API

### 12.1 去哪里创建

浏览器打开阿里云百炼控制台：

```text
https://bailian.console.aliyun.com/
```

完成实名认证后，进入：

```text
API管理 → API Key → 创建API-KEY
```

只在创建时复制Key。不要截图，不要发到聊天，不要写进Python代码。

控制台会给出OpenAI兼容Base URL。把Base URL和Key写进教学项目的`.env`：

```text
MODEL_MODE=api
API_BASE_URL=控制台给出的Base URL
API_KEY=你自己的Key
API_MODEL=qwen3-vl-plus
RETRIEVER_MODE=bge
```

### 12.2 APIProvider到底做什么

1. 用`image_path.read_bytes()`读取图片；
2. 用Base64把二进制图片转换为可放进JSON的字符串；
3. 构造`messages`，其中包含文字Prompt和`image_url`；
4. `requests.post()`发送到`/chat/completions`；
5. Header中放`Authorization: Bearer API_KEY`；
6. 从`choices[0].message.content`取模型回答；
7. 从`usage`取输入、输出和总Token；
8. TLS、429和5xx最多重试3次，等待1秒、2秒后再试；
9. 401/403属于密钥或权限问题，不盲目重试。

正式代码参考：`D:\algorithm_practice\CabinMind\src\cabinmind\model_provider.py`。

---

## 第13步：编写Agent工具白名单

新建`src/cabinmind/tools.py`。

实现这些模拟工具：

- `none`；
- `alert_driver`；
- `navigate_to_rest_area`；
- `set_temperature`；
- `play_music`；
- `adjust_window`。

模型只生成“想调用什么”。真正执行前，`execute_tool()`检查：

- 工具是否在白名单；
- 参数是否在合理范围；
- 行驶中是否应该拒绝分散注意力的娱乐操作。

所有结果都返回`simulated`，不连接真实车辆CAN总线。

---

## 第14步：编写Service串联所有模块

新建`src/cabinmind/service.py`，定义`CabinMindService`。

初始化时：

```text
KnowledgeRetriever() + create_provider()
```

每次`analyze()`严格按顺序：

1. 生成唯一request_id；
2. 检查图片存在；
3. 用指令和车速构造RAG查询；
4. 检索安全知识；
5. build_prompt；
6. provider.generate调用模型；
7. parse_decision解析JSON；
8. execute_tool做白名单校验；
9. 计算总耗时；
10. 返回`AnalysisResult`。

这个文件是系统总指挥，但它自己不实现检索、模型或工具细节。

---

## 第15步：写日志

新建`src/cabinmind/logging_utils.py`。

日志同时写到终端和`logs/cabinmind.log`。每次请求至少记录：

```text
request_id、图片名、模型模式、最终状态、风险、耗时
```

不能记录API Key，也不应把整张Base64图片写进日志。

---

## 第16步：封装FastAPI

新建`app/api.py`。

### 16.1 三个接口

```text
GET  /health
POST /v1/analyze
POST /v1/analyze/path
```

`/health`返回模型模式、检索模式、API是否配置。

`/v1/analyze`接收网页上传的图片和车辆状态JSON。处理步骤：

1. 检查扩展名；
2. 分块读取上传内容，限制文件大小；
3. 用Pillow确认它真的是图片；
4. 保存到临时目录；
5. 调用`CabinMindService.analyze()`；
6. 返回Pydantic结果；
7. 无论成功失败都删除临时目录。

`/v1/analyze/path`只用于本地脚本调试，传本机图片路径。

### 16.2 启动后端

```powershell
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000 --reload
```

看到`Uvicorn running`后，不要关闭这个终端。

浏览器打开：

```text
http://127.0.0.1:8000/docs
```

这里是FastAPI自动生成的接口调试页。

---

## 第17步：建立Streamlit网页

新建`app/ui.py`。

网页需要：

- 图片上传控件；
- 用户指令输入框；
- 车速、挡位、安全带、温度、电量、乘员数；
- 开始分析按钮；
- 图片预览；
- 状态、风险、耗时指标；
- Token显示；
- 工具调用JSON；
- RAG来源折叠框；
- 完整响应排错区。

重点：网页不直接`import CabinMindService`。网页用`requests.post()`访问FastAPI，这才是真正的前后端接口分层。

### 启动网页

保留后端终端，再点击VS Code终端右上角`+`新建第二个终端，激活同一个虚拟环境：

```powershell
Set-Location D:\algorithm_practice\CabinMind_rebuild
& .\.venv\Scripts\Activate.ps1
python -m streamlit run app\ui.py --server.port 8502
```

浏览器打开：

```text
http://127.0.0.1:8502
```

---

## 第18步：下载主评测数据

数据集页面：

```text
https://huggingface.co/datasets/anywaylabs/synthetic-driver-monitoring-detection
```

它有1,356张合成车内图、YOLO框和四类行为：

```text
drinking、yawning、calling、texting
```

许可证是CC BY 4.0。

不建议手工点1,356张下载。编写`scripts/prepare_cabin_behavior_dataset.py`：

1. 下载`metadata_train.jsonl`；
2. 读取每张图片的行为、摄像头和路径；
3. 每类固定选择20张；
4. 在14种摄像头视角之间轮询，避免某一机位占多数；
5. 用6个线程并发下载；
6. 转成质量88的JPEG；
7. 按类别交替划分val和test，各40张；
8. 写出JSONL；
9. 保存数据源、许可证和标签映射。

状态映射：

```text
drinking → distracted
yawning  → drowsy
calling  → phone_use
texting  → phone_use
```

运行：

```powershell
python scripts\prepare_cabin_behavior_dataset.py --per-class 20
```

最终应生成：

```text
data/processed/cabin_behavior/val.jsonl
data/processed/cabin_behavior/test.jsonl
```

正式代码参考：`D:\algorithm_practice\CabinMind\scripts\prepare_cabin_behavior_dataset.py`。

---

## 第19步：编写评测

新建`scripts/evaluate.py`。

它逐条读取JSONL，对每张图片调用真实服务，并保存：

- 真实状态和预测状态；
- 真实风险和预测风险；
- 真实工具和预测工具；
- JSON是否合法；
- 端到端延迟；
- 输入、输出、总Token；
- 原始模型回答；
- 请求是否最终失败。

最后计算：

- Accuracy；
- Macro-F1；
- Confusion Matrix；
- Classification Report；
- JSON合法率；
- 工具准确率；
- 平均延迟；
- 公开价格估算。

先跑12张冒烟测试：

```powershell
python scripts\evaluate.py --dataset-file data\processed\cabin_behavior\test.jsonl --limit 12 --output-name cabin_behavior_12
```

确认正常后再跑40张：

```powershell
python scripts\evaluate.py --dataset-file data\processed\cabin_behavior\test.jsonl --limit 40 --output-name cabin_behavior_full
```

不要一上来运行几百次API。

---

## 第20步：错误分析

新建`scripts/build_error_sheet.py`，读取错误JSONL，把错误图片、真实标签、预测标签和风险画成拼图。

运行：

```powershell
python scripts\build_error_sheet.py outputs\errors_cabin_behavior_full.jsonl outputs\errors_cabin_behavior_full_sheet.jpg
```

错误分析不是只看“错了几张”，而是分类：

- 图像里目标太小；
- 遮挡；
- 标签和视觉内容冲突；
- 行为识别正确但风险规则不明确；
- 模型输出合法但工具选择不符合策略；
- API失败。

---

## 第21步：写自动测试

在`tests/test_core.py`至少测试：

1. Pydantic能拒绝非法车速；
2. 模型返回多余文字时仍能提取合法JSON；
3. 非白名单工具被拒绝；
4. FastAPI拒绝伪造图片；
5. Mock模式完整链路能运行。

运行：

```powershell
python -m pytest -q
```

必须看到全部`passed`。

---

## 第22步：两个终端如何配合

### 终端1：后端

```powershell
Set-Location D:\algorithm_practice\CabinMind_rebuild
& .\.venv\Scripts\Activate.ps1
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000 --reload
```

### 终端2：网页

```powershell
Set-Location D:\algorithm_practice\CabinMind_rebuild
& .\.venv\Scripts\Activate.ps1
python -m streamlit run app\ui.py --server.port 8502
```

### 终端3：评测或安装

评测时新建第三个终端，同样进入目录并激活`.venv`。不同终端不会自动共享“已激活”的状态，所以每个新终端都要激活一次。

---

## 第23步：你需要真正学会哪些文件

### 必须能独立解释并能写出核心逻辑

- `schemas.py`：输入输出结构；
- `prompting.py`：Prompt如何组装；
- `retrieval.py`：Embedding、相似度、Top-k；
- `model_provider.py`：请求体、Base64、Header、响应、重试；
- `service.py`：全链路顺序；
- `tools.py`：工具白名单和安全规则；
- `evaluate.py`：指标、错误样本和Token统计。

### 必须看懂并能修改，不要求面试现场完整手写

- `api.py`：FastAPI路由、文件上传、异常码；
- `ui.py`：Streamlit控件和HTTP请求；
- 数据下载和拼图脚本。

### 不需要背

- 每个库的全部参数；
- Base64或HTTP底层协议实现；
- BGE模型内部每层Transformer代码；
- Qwen3-VL的完整模型源码。

---

## 第24步：项目做到什么程度才可以写简历

必须满足：

- 能在网页上传图片；
- 后端能真实调用API；
- 输出是可校验JSON；
- RAG来源能显示；
- Agent工具经过白名单；
- 真实固定测试集有评测；
- 能展示错误样本；
- 能说清数据和指标限制；
- API Key没有泄露；
- 测试通过。

CabinMind正式成品已经满足这些条件。

---

## 第25步：复刻时的互动规则

不要一次复制全部成品。每完成一个步骤，都做一次验收：

1. 你运行命令；
2. 把终端结果或截图发来；
3. 先修复当前问题；
4. 确认当前文件真的理解；
5. 再进入下一步。

第一轮只做到第3步：检查软件、建立`CabinMind_rebuild`、创建并激活`.venv`。不要提前创建后面的Python文件。
