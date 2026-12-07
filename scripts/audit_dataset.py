"""Audit the processed dataset for corruption and cross-split duplicates."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path

from PIL import Image, UnidentifiedImageError


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "balanced"


def load_rows() -> list[dict]:
    rows = []
    for split in ("train", "val", "test"):
        path = DATA / f"{split}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            row["split"] = split
            rows.append(row)
    return rows


def difference_hash(image: Image.Image) -> str:
    gray = image.convert("L").resize((9, 8))
    pixels = list(gray.getdata())
    bits = []
    for row in range(8):
        start = row * 9
        bits.extend(pixels[start + col] > pixels[start + col + 1] for col in range(8))
    value = sum(int(bit) << index for index, bit in enumerate(bits))
    return f"{value:016x}"


if __name__ == "__main__":
    rows = load_rows()
    exact: dict[str, list[dict]] = defaultdict(list)
    perceptual: dict[str, list[dict]] = defaultdict(list)
    unreadable = []
    dimensions: dict[str, int] = defaultdict(int)

    for row in rows:
        path = Path(row["image"])
        try:
            raw = path.read_bytes()
            with Image.open(path) as image:
                image.load()
                width, height = image.size
                dimensions[f"{width}x{height}"] += 1
                d_hash = difference_hash(image)
            item = {
                "id": row["id"],
                "split": row["split"],
                "label": row["answer"]["driver_state"],
                "image": str(path),
            }
            exact[hashlib.sha256(raw).hexdigest()].append(item)
            perceptual[d_hash].append(item)
        except (OSError, UnidentifiedImageError) as exc:
            unreadable.append({"id": row["id"], "image": str(path), "error": str(exc)})

    exact_cross_split = [
        group for group in exact.values()
        if len(group) > 1 and len({item["split"] for item in group}) > 1
    ]
    dhash_cross_split = [
        group for group in perceptual.values()
        if len(group) > 1 and len({item["split"] for item in group}) > 1
    ]
    report = {
        "total_images": len(rows),
        "unreadable_count": len(unreadable),
        "unreadable": unreadable,
        "exact_cross_split_duplicate_groups": len(exact_cross_split),
        "exact_cross_split_duplicates": exact_cross_split,
        "identical_dhash_cross_split_groups": len(dhash_cross_split),
        "identical_dhash_cross_split_duplicates": dhash_cross_split,
        "most_common_dimensions": sorted(
            dimensions.items(), key=lambda item: item[1], reverse=True
        )[:20],
        "limitation": (
            "dHash相同只能提示视觉近似，不能自动判定数据泄漏；"
            "公开数据没有可靠驾驶员ID，无法验证主体独立划分。"
        ),
    }
    output = ROOT / "outputs" / "dataset_audit.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "total_images": report["total_images"],
        "unreadable_count": report["unreadable_count"],
        "exact_cross_split_duplicate_groups": report["exact_cross_split_duplicate_groups"],
        "identical_dhash_cross_split_groups": report["identical_dhash_cross_split_groups"],
        "output": str(output),
    }, ensure_ascii=False, indent=2))
