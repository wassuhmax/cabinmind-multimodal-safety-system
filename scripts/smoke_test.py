from pathlib import Path
import sys

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cabinmind.schemas import VehicleState
from cabinmind.service import CabinMindService


if __name__ == "__main__":
    image_path = ROOT / "outputs" / "unknown_demo.jpg"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (640, 360), "#263238")
    draw = ImageDraw.Draw(image)
    draw.text((40, 160), "CabinMind smoke test", fill="white")
    image.save(image_path)

    result = CabinMindService().analyze(
        image_path=image_path,
        instruction="判断驾驶员状态和当前风险",
        state=VehicleState(speed_kmh=80, gear="D", seatbelt_fastened=True),
    )
    print(result.model_dump_json(indent=2))

