"""Download the balanced public drowsiness dataset used by CabinMind."""

from pathlib import Path
import sys

import requests


ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "data" / "raw" / "driver-drowsiness-balanced" / "data"
BASE_URL = (
    "https://huggingface.co/datasets/n7i5x9/driver-drowsiness-dataset/"
    "resolve/main/data"
)
FILES = (
    "train-00000-of-00002.parquet",
    "train-00001-of-00002.parquet",
    "validation-00000-of-00001.parquet",
    "test-00000-of-00001.parquet",
)


def download(url: str, target: Path) -> None:
    if target.exists() and target.stat().st_size > 1_000_000:
        print(f"已存在，跳过：{target.name}")
        return
    partial = target.with_suffix(target.suffix + ".part")
    with requests.get(url, stream=True, timeout=(20, 120)) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        received = 0
        with partial.open("wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                file.write(chunk)
                received += len(chunk)
                if total:
                    print(f"\r{target.name}: {received / total:.1%}", end="")
    partial.replace(target)
    print(f"\n完成：{target}")


if __name__ == "__main__":
    TARGET.mkdir(parents=True, exist_ok=True)
    try:
        for filename in FILES:
            download(f"{BASE_URL}/{filename}", TARGET / filename)
    except (requests.RequestException, OSError) as exc:
        print(f"下载失败：{exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print("数据来源：https://huggingface.co/datasets/n7i5x9/driver-drowsiness-dataset")
