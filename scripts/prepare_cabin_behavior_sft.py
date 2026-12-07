"""Prepare a leakage-aware multimodal SFT dataset for CabinMind.

The source dataset contains nearby frames from the same synthetic capture
sequence. This script assigns the whole sequence to exactly one split before
sampling, preventing near-duplicate frames from leaking across train/val/test.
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
METADATA_SOURCE = (
    ROOT
    / "data"
    / "raw"
    / "cabin-behavior-synthetic"
    / "metadata_train.jsonl"
)
RAW_DIR = ROOT / "data" / "raw" / "cabin-behavior-sft"
OUT_DIR = ROOT / "data" / "processed" / "cabin_behavior_sft"
TRAINING_DIR = ROOT / "training"

CLASS_NAMES = ("calling", "drinking", "texting", "yawning")
STATE_MAPPING = {
    "calling": "phone_use",
    "drinking": "distracted",
    "texting": "phone_use",
    "yawning": "drowsy",
}
INSTRUCTIONS = (
    "结合车内图像与车辆状态，识别驾驶员行为、评估风险并给出安全建议",
    "分析驾驶员当前行为和驾驶风险，并选择合适的座舱安全工具",
    "根据图像和车辆状态输出驾驶员行为、风险等级与建议动作",
)


def load_metadata() -> list[dict]:
    if not METADATA_SOURCE.exists():
        raise FileNotFoundError(
            f"缺少元数据：{METADATA_SOURCE}\n"
            "请先运行 scripts/prepare_cabin_behavior_dataset.py。"
        )
    return [
        json.loads(line)
        for line in METADATA_SOURCE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def category_name(row: dict) -> str:
    return json.loads(row["objects"])["category_name"][0]


def sequence_group(row: dict) -> str:
    """Strip the final frame number to form a capture-sequence group."""
    stem = Path(row["file_name"]).stem
    return stem.rsplit("_", 1)[0]


def stable_number(text: str) -> int:
    return int(sha1(text.encode("utf-8")).hexdigest()[:12], 16)


def split_name(row: dict) -> str:
    bucket = stable_number(sequence_group(row)) % 100
    if bucket < 70:
        return "train"
    if bucket < 85:
        return "val"
    return "test"


def select_camera_diverse(rows: list[dict], per_class: int) -> list[dict]:
    """Balance labels while round-robining camera views within each label."""
    selected: list[dict] = []
    for class_name in CLASS_NAMES:
        buckets: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            if category_name(row) == class_name:
                buckets[row["camera_view"]].append(row)
        for camera_rows in buckets.values():
            camera_rows.sort(key=lambda row: stable_number(row["file_name"]))

        cameras = sorted(buckets)
        class_rows: list[dict] = []
        cursor = 0
        while len(class_rows) < per_class:
            progressed = False
            for camera in cameras:
                if cursor < len(buckets[camera]):
                    class_rows.append(buckets[camera][cursor])
                    progressed = True
                    if len(class_rows) == per_class:
                        break
            if not progressed:
                break
            cursor += 1

        if len(class_rows) != per_class:
            available = sum(len(items) for items in buckets.values())
            raise RuntimeError(
                f"{class_name} 需要 {per_class} 张，但该切分只有 {available} 张"
            )
        selected.extend(class_rows)
    return selected


def download_bytes(url: str, retries: int = 4) -> bytes:
    request = Request(url, headers={"User-Agent": "CabinMind-SFT/1.0"})
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            with urlopen(request, timeout=120) as response:
                return response.read()
        except Exception as error:
            last_error = error
            if attempt + 1 < retries:
                time.sleep(2**attempt)
    raise RuntimeError(f"下载失败：{url}") from last_error


def download_and_convert(row: dict) -> Path:
    source_path = row["file_name"]
    unique_name = f"{sha1(source_path.encode()).hexdigest()[:10]}_{Path(source_path).stem}.jpg"
    target = RAW_DIR / "images" / unique_name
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
    rng = random.Random(stable_number(sample_id))
    return {
        "speed_kmh": rng.choice([30, 60, 80, 105]),
        "gear": "D",
        "seatbelt_fastened": True,
        "cabin_temperature_c": rng.randint(21, 29),
        "battery_percent": rng.randint(30, 95),
        "passenger_count": rng.randint(1, 3),
    }


def make_answer(behavior: str, state: dict) -> dict:
    driver_state = STATE_MAPPING[behavior]
    speed = state["speed_kmh"]
    risk = "high" if driver_state in {"drowsy", "phone_use"} or speed >= 80 else "medium"
    navigate = driver_state == "drowsy" and speed >= 60
    tool_name = "navigate_to_rest_area" if navigate else "alert_driver"
    action = (
        "提醒驾驶员并导航至附近服务区休息"
        if navigate
        else "立即提醒驾驶员停止危险行为并专注驾驶"
    )
    return {
        "behavior": behavior,
        "driver_state": driver_state,
        "scene": f"驾驶员正在{behavior}",
        "intent": "驾驶安全监测",
        "risk_level": risk,
        "reason": f"图像行为标注为{behavior}，当前车速为{speed}km/h",
        "suggested_action": action,
        "tool_call": {"name": tool_name, "arguments": {}},
    }


def make_record(row: dict, image_path: Path, split: str) -> dict:
    behavior = category_name(row)
    sample_id = f"sft_{sha1(row['file_name'].encode()).hexdigest()[:14]}"
    state = make_vehicle_state(sample_id)
    instruction = INSTRUCTIONS[stable_number(sample_id) % len(INSTRUCTIONS)]
    return {
        "id": sample_id,
        "image": image_path.relative_to(ROOT).as_posix(),
        "instruction": instruction,
        "vehicle_state": state,
        "answer": make_answer(behavior, state),
        "source_behavior": behavior,
        "camera_view": row["camera_view"],
        "sequence_group": sequence_group(row),
        "source": REPO_ID,
        "license": "CC BY 4.0",
        "image_label_is_public_annotation": True,
        "vehicle_state_is_synthetic": True,
        "split": split,
    }


def to_official_format(records: list[dict]) -> list[dict]:
    samples = []
    for row in records:
        question = (
            "<image>\n"
            + row["instruction"]
            + "\n车辆状态："
            + json.dumps(row["vehicle_state"], ensure_ascii=False)
            + "\n只输出一个合法JSON对象。"
        )
        samples.append(
            {
                "image": row["image"],
                "conversations": [
                    {"from": "human", "value": question},
                    {
                        "from": "gpt",
                        "value": json.dumps(row["answer"], ensure_ascii=False),
                    },
                ],
            }
        )
    return samples


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in records) + "\n",
        encoding="utf-8",
    )


def validate_splits(split_records: dict[str, list[dict]]) -> None:
    group_sets = {
        split: {row["sequence_group"] for row in records}
        for split, records in split_records.items()
    }
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = group_sets[left] & group_sets[right]
        if overlap:
            raise RuntimeError(f"{left}/{right} 存在序列泄漏：{sorted(overlap)[:5]}")

    for split, records in split_records.items():
        missing = [row["image"] for row in records if not (ROOT / row["image"]).exists()]
        if missing:
            raise RuntimeError(f"{split} 有 {len(missing)} 张图片缺失")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-per-class", type=int, default=140)
    parser.add_argument("--val-per-class", type=int, default=20)
    parser.add_argument("--test-per-class", type=int, default=40)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    metadata = [row for row in load_metadata() if category_name(row) in CLASS_NAMES]
    rows_by_split = {
        split: [row for row in metadata if split_name(row) == split]
        for split in ("train", "val", "test")
    }
    requested = {
        "train": args.train_per_class,
        "val": args.val_per_class,
        "test": args.test_per_class,
    }
    selected = {
        split: select_camera_diverse(rows, requested[split])
        for split, rows in rows_by_split.items()
    }

    RAW_DIR.joinpath("images").mkdir(parents=True, exist_ok=True)
    unique_rows = {row["file_name"]: row for rows in selected.values() for row in rows}
    image_paths: dict[str, Path] = {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {
            pool.submit(download_and_convert, row): source_path
            for source_path, row in unique_rows.items()
        }
        for number, future in enumerate(as_completed(futures), start=1):
            source_path = futures[future]
            image_paths[source_path] = future.result()
            if number % 20 == 0 or number == len(futures):
                print(f"下载/检查图片：{number}/{len(futures)}", flush=True)

    split_records: dict[str, list[dict]] = {}
    for split, rows in selected.items():
        rows.sort(key=lambda row: stable_number(row["file_name"]))
        records = [make_record(row, image_paths[row["file_name"]], split) for row in rows]
        split_records[split] = records
        write_jsonl(OUT_DIR / f"{split}.jsonl", records)
        official_path = TRAINING_DIR / f"cabin_behavior_{split}_official.json"
        official_path.write_text(
            json.dumps(to_official_format(records), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    validate_splits(split_records)

    summary = {
        "source": REPO_ID,
        "license": "CC BY 4.0",
        "split_strategy": "sequence-group hash split 70/15/15, then class-balanced camera round-robin sampling",
        "group_key": "filename without final frame token",
        "splits": {},
    }
    for split, records in split_records.items():
        summary["splits"][split] = {
            "count": len(records),
            "behaviors": dict(Counter(row["source_behavior"] for row in records)),
            "states": dict(Counter(row["answer"]["driver_state"] for row in records)),
            "camera_views": dict(Counter(row["camera_view"] for row in records)),
            "sequence_groups": len({row["sequence_group"] for row in records}),
        }
    OUT_DIR.joinpath("summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
