"""CPU preflight: verify train input, images, labels, split isolation and run history."""
import hashlib
import json
from pathlib import Path
import sys

from sft_task import build_question, schema_valid

ROOT = Path(__file__).resolve().parents[1]


def main():
    groups = {}
    data = ROOT / "data/processed/cabin_behavior_sft"
    for split in ("train", "val", "test"):
        rows = [json.loads(line) for line in (data / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        if not rows:
            raise ValueError(f"Empty split: {split}")
        groups[split] = {r["sequence_group"] for r in rows}
        ids = [r["id"] for r in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate IDs in {split}")
        if not all((ROOT / r["image"]).is_file() and schema_valid(r["answer"]) for r in rows):
            raise ValueError(f"Missing image or invalid reference in {split}")
        # Never run the test model or inspect test errors here. Only integrity checks.
        if split == "train":
            official = json.loads((ROOT / "training/cabin_behavior_train_official.json").read_text(encoding="utf-8"))
            expected = [{"image": r["image"], "conversations": [
                {"from": "human", "value": "<image>\n" + build_question(r)},
                {"from": "gpt", "value": json.dumps(r["answer"], ensure_ascii=False)}]} for r in rows]
            if official != expected:
                raise ValueError("Trainer input does not match current shared task contract; run prepare_sft_protocol.py first")
        print(f"PASS {split}: {len(rows)} samples, references and images valid")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if groups[a] & groups[b]:
            raise ValueError(f"Sequence leakage: {a}/{b}")
    print("PASS sequence groups disjoint (not a claim of subject-level isolation)")
    vendor = ROOT / "vendor/Qwen3-VL/qwen-vl-finetune"
    sys.path.insert(0, str(vendor))
    from qwenvl.data import data_dict
    entry = data_dict["cabinmind_behavior_sft"]
    if Path(entry["annotation_path"]).resolve() != (ROOT / "training/cabin_behavior_train_official.json").resolve():
        raise ValueError("Training registry points to a different annotation file")
    if Path(entry["data_path"]).resolve() != ROOT:
        raise ValueError("Training image root is incorrect")
    print("PASS trainer registry points to verified train file")
    val_path = data / "val.jsonl"
    for name in ("base_val_v2", "lora_val_v2"):
        m = json.loads((ROOT / "training_outputs" / f"{name}.json").read_text(encoding="utf-8"))
        if hashlib.sha256(val_path.read_bytes()).hexdigest() != m["dataset_sha256"]:
            raise ValueError("Validation dataset changed since original evaluation")
    print("PASS original evaluations used current validation dataset")


if __name__ == "__main__":
    main()
