from functools import lru_cache#缓存，避免反复加载大模型，省时间。
import json
from pathlib import Path
import shutil
import sys
import tempfile#用来临时存用户上传的图片，用完删掉。

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cabinmind.config import settings  # noqa: E402
#schemas：Pydantic 定义的数据模型，用来校验车辆状态、接口返回结果。
from cabinmind.schemas import AnalysisResult, ConfirmActionRequest, PathAnalysisRequest, VehicleState  # noqa: E402
#`CabinMindService`：真正干活的核心业务类，RAG、多模态推理全部在这个 service 里面**
from cabinmind.service import CabinMindService  # noqa: E402

#创建 FastAPI 实例，就是我们跑 uvicorn启动的那个服务。
app = FastAPI(
    title="CabinMind API",
    version="0.3.0",
    description="带有界工具循环、会话记忆与安全确认门的座舱多模态Agent演示接口",
)

#第一次调用的时候新建一个CabinMindService，之后所有请求都复用这同一个实例**。
@lru_cache(maxsize=1)
def get_service() -> CabinMindService:
    return CabinMindService()

#第一个接口
@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_mode": settings.model_mode,
        "fallback_chain": [
            "primary_model",
            "local_model" if settings.enable_local_fallback else None,
            "safety_rules",
        ],
        "tool_safety_policy": "allowlist+speed_guard+safe_degrade",
        "agent": {"max_tool_calls": 3, "human_confirmation_for_actions": True},
        "reviewer": {
            "rule_based": "rule_based_evidence_gate_v1",
            "multimodal_enabled": settings.enable_model_reviewer,
        },
        "retriever_mode": settings.retriever_mode,
        "api_configured": bool(settings.api_key and settings.api_base_url),
        "local_model_exists": Path(settings.local_model_path).exists(),
    }

#工具函数 `save_and_validate_upload`
#接收前端传上来的图片流，保存到临时文件，同时做两层校验
async def save_and_validate_upload(image: UploadFile, target: Path) -> None:
    max_bytes = settings.max_upload_mb * 1024 * 1024
    received = 0
    with target.open("wb") as output:
        while chunk := await image.read(1024 * 1024):
            received += len(chunk)
            if received > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"图片不能超过 {settings.max_upload_mb} MB",
                )
            output.write(chunk)
    try:
        with Image.open(target) as opened:
            opened.verify()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="上传内容不是有效图片") from exc

#核心接口
#接受三个前端的：上传图片文件，用户指令，前端传来的车辆状态字符串
@app.post("/v1/analyze", response_model=AnalysisResult)
async def analyze(
    image: UploadFile = File(...),
    instruction: str = Form("判断驾驶员状态和当前风险，并给出安全建议"),
    vehicle_state_json: str = Form(...),
    session_id: str = Form(""),
) -> AnalysisResult:
    suffix = Path(image.filename or "image.jpg").suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise HTTPException(status_code=400, detail="只支持 jpg/jpeg/png/webp 图片")
    try:
        #pydantic检验
        state = VehicleState.model_validate_json(vehicle_state_json)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"车辆状态JSON不合法：{exc}") from exc

    temp_dir = Path(tempfile.mkdtemp(prefix="cabinmind_"))
    original_stem = Path(image.filename or "image").stem
    safe_stem = "".join(char for char in original_stem if char.isalnum() or char in "-_ ")[:60] or "image"
    temp_path = temp_dir / f"upload_{safe_stem}{suffix}"
    try:
        await save_and_validate_upload(image, temp_path)
        #真正进入业务逻辑，多模态+RAG
        return get_service().analyze(temp_path, instruction, state, session_id)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


@app.post("/v1/analyze/path", response_model=AnalysisResult)
def analyze_path(request: PathAnalysisRequest) -> AnalysisResult:
    try:
        image_path = Path(request.image_path)
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            raise HTTPException(status_code=400, detail="只支持 jpg/jpeg/png/webp 图片")
        return get_service().analyze(image_path, request.instruction, request.vehicle_state, request.session_id)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v1/confirm")
def confirm_action(request: ConfirmActionRequest) -> dict:
    """Confirm a simulated cabin action and re-check the latest vehicle state."""
    result = get_service().confirm_action(request.request_id, request.current_vehicle_state)
    if result.get("status") == "not_found":
        raise HTTPException(status_code=404, detail=result["message"])
    return result

