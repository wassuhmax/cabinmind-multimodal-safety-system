"""Run exactly one real API request after the user has configured .env."""

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cabinmind.config import settings  # noqa: E402
from cabinmind.schemas import VehicleState  # noqa: E402
from cabinmind.service import CabinMindService  # noqa: E402


def first_test_image() -> Path:
    image_dir = ROOT / "data" / "processed" / "balanced" / "images" / "test"
    for label in ("drowsy", "normal"):
        images = sorted((image_dir / label).glob("*.jpg"))
        if images:
            return images[0]
    raise FileNotFoundError("没有测试图片，请先运行 scripts/prepare_dataset.py")


if __name__ == "__main__":
    if settings.model_mode != "api":
        raise SystemExit("请先在 .env 中设置 MODEL_MODE=api")
    if not settings.api_key:
        raise SystemExit("请先在 .env 中填写 API_KEY；不要把Key写进脚本")

    image_path = first_test_image()
    result = CabinMindService().analyze(
        image_path=image_path,
        instruction="判断驾驶员状态与安全风险，只依据可见证据回答",
        state=VehicleState(speed_kmh=80, gear="D", seatbelt_fastened=True),
    )
    output = ROOT / "outputs" / "real_api_single_result.json"
    output.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    print(json.dumps(result.model_dump(), ensure_ascii=False, indent=2))
    print(f"已保存：{output}")
