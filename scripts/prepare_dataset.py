"""Extract a reproducible balanced subset and build CabinMind JSONL files."""

import argparse
from collections import Counter
from hashlib import sha1
import hashlib
import io
import json
from pathlib import Path
import random

from PIL import Image
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "driver-drowsiness-balanced" / "data"
OUT = ROOT / "data" / "processed" / "balanced"
LABELS = {0: "drowsy", 1: "normal"}
SPLIT_FILES = {
    "train": "train-*.parquet",
    "val": "validation-*.parquet",
    "test": "test-*.parquet",
}


def stable_rank(split: str, index: int) -> str:
    return sha1(f"{split}:{index}".encode()).hexdigest()


def fingerprints(row: dict) -> tuple[str, str]:
    raw = row["image"]["bytes"]
    exact_hash = hashlib.sha256(raw).hexdigest()
    with Image.open(io.BytesIO(raw)) as image:
        converted = image.convert("RGB")
        encoded = io.BytesIO()
        converted.save(encoded, format="JPEG", quality=92)
        encoded.seek(0)
        with Image.open(encoded) as saved_image:
            pixels = list(saved_image.convert("L").resize((9, 8)).getdata())
    bits = []
    for line in range(8):
        start = line * 9
        bits.extend(pixels[start + col] > pixels[start + col + 1] for col in range(8))
    d_hash = f"{sum(int(bit) << index for index, bit in enumerate(bits)):016x}"
    return exact_hash, d_hash


def synthetic_vehicle_state(sample_id: str, label: str) -> dict:
    rng = random.Random(int(sha1(sample_id.encode()).hexdigest()[:8], 16))
    speed = rng.choice([0, 30, 60, 80, 105, 120])
    return {
        "speed_kmh": speed,
        "gear": "P" if speed == 0 else "D",
        "seatbelt_fastened": rng.random() > 0.08,
        "cabin_temperature_c": rng.randint(19, 34),
        "battery_percent": rng.randint(15, 95),
        "passenger_count": rng.randint(1, 4),
    }


def make_record(image_path: Path, sample_id: str, label: str, state: dict) -> dict:
    speed = state["speed_kmh"]
    if label == "drowsy":
        risk = "high" if speed >= 60 else "medium"
        tool = {
            "name": "navigate_to_rest_area" if speed >= 60 else "alert_driver",
            "arguments": {},
        }
        action = "提醒驾驶员并建议尽快安全停车休息"
    else:
        risk = "low"
        tool = {"name": "none", "arguments": {}}
        action = "保持正常驾驶并继续监测"
    return {
        "id": sample_id,
        "image": str(image_path.resolve()),
        "instruction": "判断驾驶员状态、风险等级并给出安全建议",
        "vehicle_state": state,
        "answer": {
            "driver_state": label,
            "scene": f"驾驶员状态为{label}",
            "intent": "驾驶安全监测",
            "risk_level": risk,
            "reason": "依据舱内图像的真实状态标签与合成车辆状态构造监督答案",
            "suggested_action": action,
            "tool_call": tool,
        },
        "source": "n7i5x9/driver-drowsiness-dataset",
        "image_label_is_public_annotation": True,
        "vehicle_state_is_synthetic": True,
    }


def load_rows(split: str) -> list[tuple[int, dict]]:
    rows: list[tuple[int, dict]] = []
    global_index = 0
    for parquet_path in sorted(RAW.glob(SPLIT_FILES[split])):
        table = pq.read_table(parquet_path, columns=["image", "label"])
        for row in table.to_pylist():
            rows.append((global_index, row))
            global_index += 1
    return rows


def select_balanced(
    split: str,
    rows: list[tuple[int, dict]],
    per_class: int,
    seen_exact: set[str],
    seen_dhash: set[str],
) -> list[tuple[int, dict]]:
    by_label: dict[int, list[tuple[int, dict]]] = {0: [], 1: []}
    for item in rows:
        by_label[int(item[1]["label"])].append(item)
    selected: list[tuple[int, dict]] = []
    for label_id, items in by_label.items():
        items.sort(key=lambda item: stable_rank(split, item[0]))
        chosen = []
        for item in items:
            exact_hash, d_hash = fingerprints(item[1])
            if exact_hash in seen_exact or d_hash in seen_dhash:
                continue
            chosen.append(item)
            seen_exact.add(exact_hash)
            seen_dhash.add(d_hash)
            if len(chosen) >= per_class:
                break
        selected.extend(chosen)
        print(f"{split} / {LABELS[label_id]}: {len(chosen)} / {len(items)}")
    selected.sort(key=lambda item: stable_rank(split, item[0]))
    return selected


def extract_split(
    split: str,
    per_class: int,
    seen_exact: set[str],
    seen_dhash: set[str],
) -> list[dict]:
    rows = load_rows(split)
    if not rows:
        raise FileNotFoundError(f"没有找到 {split} Parquet，请先运行 scripts/download_dataset.py")
    selected = select_balanced(split, rows, per_class, seen_exact, seen_dhash)
    records = []
    for original_index, row in selected:
        label = LABELS[int(row["label"])]
        sample_id = f"{split}_{original_index:06d}"
        image_path = OUT / "images" / split / label / f"{sample_id}.jpg"
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
        image.save(image_path, quality=92)
        state = synthetic_vehicle_state(sample_id, label)
        records.append(make_record(image_path, sample_id, label, state))
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-per-class", type=int, default=1000)
    parser.add_argument("--val-per-class", type=int, default=200)
    parser.add_argument("--test-per-class", type=int, default=200)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    limits = {"train": args.train_per_class, "val": args.val_per_class, "test": args.test_per_class}
    summary = {}
    seen_exact: set[str] = set()
    seen_dhash: set[str] = set()
    for split, limit in limits.items():
        records = extract_split(split, limit, seen_exact, seen_dhash)
        target = OUT / f"{split}.jsonl"
        with target.open("w", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
        counts = Counter(record["answer"]["driver_state"] for record in records)
        summary[split] = {"total": len(records), "labels": dict(counts)}
        print(f"写入 {target}: {dict(counts)}")
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
