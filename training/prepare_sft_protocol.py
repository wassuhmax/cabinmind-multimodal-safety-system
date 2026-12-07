"""Regenerate trainer input with the same explicit instructions used in evaluation."""
import json
from pathlib import Path
from sft_task import PROTOCOL_VERSION, build_question, schema_valid

ROOT = Path(__file__).resolve().parents[1]


def main():
    groups = {}
    prepared = {}
    for split in ("train", "val", "test"):
        path = ROOT / "data/processed/cabin_behavior_sft" / f"{split}.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert rows, f"Empty split: {split}"
        groups[split] = {row["sequence_group"] for row in rows}
        for row in rows:
            assert (ROOT / row["image"]).is_file(), row["image"]
            assert schema_valid(row["answer"]), row["id"]
        prepared[split] = [
            {"image": row["image"], "conversations": [
                {"from": "human", "value": "<image>\n" + build_question(row)},
                {"from": "gpt", "value": json.dumps(row["answer"], ensure_ascii=False)},
            ]} for row in rows
        ]
        print(f"{split}: {len(rows)} samples; image paths and answer schemas OK")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        assert groups[a].isdisjoint(groups[b]), f"Sequence overlap: {a}/{b}"
    for split, samples in prepared.items():
        target = ROOT / "training" / f"cabin_behavior_{split}_official.json"
        backup = target.with_suffix(".before_v2.json")
        if target.exists() and not backup.exists():
            backup.write_bytes(target.read_bytes())
        target.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Prepared {PROTOCOL_VERSION}; original JSONL labels and splits are unchanged.")


if __name__ == "__main__":
    main()
