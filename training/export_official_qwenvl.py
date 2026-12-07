"""Export CabinMind data to the official Qwen-VL finetune conversation format."""

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    args = parser.parse_args()

    source = ROOT / "data" / "processed" / "balanced" / f"{args.split}.jsonl"
    target = ROOT / "training" / f"cabinmind_{args.split}_official.json"
    samples = []
    for line in source.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        relative_image = Path(row["image"]).resolve().relative_to(ROOT.resolve()).as_posix()
        question = (
            "<image>\n"
            + row["instruction"]
            + "\n车辆状态："
            + json.dumps(row["vehicle_state"], ensure_ascii=False)
            + "\n只输出一个合法JSON对象。"
        )
        samples.append(
            {
                "image": relative_image,
                "conversations": [
                    {"from": "human", "value": question},
                    {
                        "from": "gpt",
                        "value": json.dumps(row["answer"], ensure_ascii=False),
                    },
                ],
            }
        )

    target.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"导出 {len(samples)} 条官方Qwen-VL格式数据：{target}")
