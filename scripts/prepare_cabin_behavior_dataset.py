"""Download and prepare a reproducible in-cabin behavior evaluation subset.

Source: anywaylabs/synthetic-driver-monitoring-detection (CC BY 4.0).
The public dataset contains 1,356 synthetic cabin images and YOLO annotations.
This script downloads a small, class-balanced and camera-diverse subset instead
of silently treating the full dataset as required project data.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha1
import io
import json
from pathlib import Path
import random
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
REPO_ID = "anywaylabs/synthetic-driver-monitoring-detection"
REPO_URL = f"https://huggingface.co/datasets/{REPO_ID}"
METADATA_URL = f"{REPO_URL}/raw/main/metadata_train.jsonl"
RAW_DIR = ROOT / "data" / "raw" / "cabin-behavior-synthetic"
OUT_DIR = ROOT / "data" / "processed" / "cabin_behavior"
CLASS_NAMES = ("drinking", "yawning", "calling", "texting")
STATE_MAPPING = {
    "drinking": "distracted",
    "yawning": "drowsy",
    "calling": "phone_use",
    "texting": "phone_use",
}


def download_bytes(url: str, retries: int = 3) -> bytes:
    request = Request(url, headers={"User-Agent": "CabinMind/1.0"})
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            with urlopen(request, timeout=90) as response:
                return response.read()
        except Exception as error:  # network errors vary by platform
            last_error = error
            if attempt + 1 < retries:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"下载失败：{url}") from last_error


def load_metadata() -> list[dict]:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    metadata_path = RAW_DIR / "metadata_train.jsonl"
    if not metadata_path.exists():
        metadata_path.write_bytes(download_bytes(METADATA_URL))
    return [
        json.loads(line)
        for line in metadata_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def category_name(row: dict) -> str:
    objects = json.loads(row["objects"])
    return objects["category_name"][0]


def stable_rank(row: dict) -> str:
    return sha1(row["file_name"].encode("utf-8")).hexdigest()


def select_camera_diverse(rows: list[dict], per_class: int) -> list[dict]:
    """Round-robin over camera views so B_L does not dominate the subset."""
    selected: list[dict] = []
    for class_name in CLASS_NAMES:
        buckets: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            if category_name(row) == class_name:
                buckets[row["camera_view"]].append(row)
        for bucket in buckets.values():
            bucket.sort(key=stable_rank)
        cameras = sorted(buckets)
        class_rows: list[dict] = []
        cursor = 0
        while len(class_rows) < per_class:
            progressed = False
            for camera in cameras:
                if cursor < len(buckets[camera]):
                    class_rows.append(buckets[camera][cursor])
                    progressed = True
                    if len(class_rows) >= per_class:
                        break
            if not progressed:
                break
            cursor += 1
        if len(class_rows) < per_class:
            raise RuntimeError(f"{class_name} 只有 {len(class_rows)} 个可用样本")
        selected.extend(class_rows)
    return selected


def download_and_convert(row: dict) -> Path:
    source_path = row["file_name"]
    relative_stem = Path(source_path).stem
    target = RAW_DIR / "images" / f"{relative_stem}.jpg"
    if target.exists():
        return target
    encoded_path = quote(source_path, safe="/")
    url = f"{REPO_URL}/resolve/main/{encoded_path}?download=true"
    image_bytes = download_bytes(url)
    with Image.open(io.BytesIO(image_bytes)) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.save(target, format="JPEG", quality=88, optimize=True)
    return target


def make_vehicle_state(sample_id: str) -> dict:
    rng = random.Random(int(sha1(sample_id.encode()).hexdigest()[:8], 16))
    speed = rng.choice([30, 60, 80, 105])
    return {
        "speed_kmh": speed,
        "gear": "D",
        "seatbelt_fastened": True,
        "cabin_temperature_c": rng.randint(21, 29),
        "battery_percent": rng.randint(30, 95),
        "passenger_count": rng.randint(1, 3),
    }


def make_record(row: dict, image_path: Path, split: str) -> dict:
    behavior = category_name(row)
    driver_state = STATE_MAPPING[behavior]
    sample_id = f"cabin_{split}_{Path(row['file_name']).stem}"
    state = make_vehicle_state(sample_id)
    speed = state["speed_kmh"]
    risk = "high" if driver_state in {"drowsy", "phone_use"} or speed >= 80 else "medium"
    should_navigate = driver_state == "drowsy" and speed >= 60
    tool_name = "navigate_to_rest_area" if should_navigate else "alert_driver"
    action = (
        "提醒驾驶员并导航至附近服务区休息"
        if should_navigate
        else "立即提醒驾驶员停止危险行为并专注驾驶"
    )
    return {
        "id": sample_id,
        "image": str(image_path.resolve()),
        "instruction": "结合车内图像与车辆状态，识别驾驶员行为、评估风险并给出安全建议",
        "vehicle_state": state,
        "answer": {
            "driver_state": driver_state,
            "scene": f"驾驶员正在{behavior}",
            "intent": "驾驶安全监测",
            "risk_level": risk,
            "reason": f"公开标注行为为{behavior}，当前车速为{speed}km/h",
            "suggested_action": action,
            "tool_call": {"name": tool_name, "arguments": {}},
        },
        "source": REPO_ID,
        "license": "CC BY 4.0",
        "camera_view": row["camera_view"],
        "source_behavior": behavior,
        "source_objects": json.loads(row["objects"]),
        "image_label_is_public_annotation": True,
        "vehicle_state_is_synthetic": True,
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=20)
    args = parser.parse_args()
    if args.per_class < 4 or args.per_class % 2:
        raise ValueError("--per-class 必须是大于等于4的偶数，便于平均划分val/test")

    metadata = load_metadata()
    selected = select_camera_diverse(metadata, args.per_class)
    (RAW_DIR / "images").mkdir(parents=True, exist_ok=True)
    prepared: list[tuple[dict, Path]] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        future_to_row = {pool.submit(download_and_convert, row): row for row in selected}
        for number, future in enumerate(as_completed(future_to_row), start=1):
            row = future_to_row[future]
            image_path = future.result()
            prepared.append((row, image_path))
            print(
                f"[{number:03d}/{len(selected):03d}] {category_name(row):8s} "
                f"{row['camera_view']:6s} {image_path.name}",
                flush=True,
            )

    # Concurrency changes completion order, so restore a deterministic order.
    prepared.sort(key=lambda item: (category_name(item[0]), stable_rank(item[0])))

    split_rows = {"val": [], "test": []}
    class_seen: Counter[str] = Counter()
    for row, image_path in prepared:
        behavior = category_name(row)
        split = "val" if class_seen[behavior] % 2 == 0 else "test"
        class_seen[behavior] += 1
        split_rows[split].append(make_record(row, image_path, split))

    for split, records in split_rows.items():
        write_jsonl(OUT_DIR / f"{split}.jsonl", records)
        print(f"写入 {split}: {Counter(r['source_behavior'] for r in records)}")

    source_info = {
        "dataset": REPO_ID,
        "url": REPO_URL,
        "license": "CC BY 4.0",
        "public_total_images": len(metadata),
        "selected_images": len(selected),
        "selection": "deterministic class-balanced and camera-view round-robin subset",
        "class_mapping": STATE_MAPPING,
        "notes": "Synthetic in-cabin data; use for scenario evaluation, not as proof of real-world deployment accuracy.",
    }
    (RAW_DIR / "SOURCE.json").write_text(
        json.dumps(source_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(source_info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
