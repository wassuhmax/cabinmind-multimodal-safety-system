import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    args = parser.parse_args()
    source = ROOT / "data" / "processed" / "balanced" / f"{args.split}.jsonl"
    target = ROOT / "training" / f"qwen_vl_{args.split}.json"
    samples = []
    for line in source.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        user_text = (
            row["instruction"]
            + "\n车辆状态："
            + json.dumps(row["vehicle_state"], ensure_ascii=False)
            + "\n只输出JSON。"
        )
        samples.append(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": row["image"]},
                            {"type": "text", "text": user_text},
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": json.dumps(row["answer"], ensure_ascii=False)}],
                    },
                ]
            }
        )
    target.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"导出 {len(samples)} 条到 {target}")

