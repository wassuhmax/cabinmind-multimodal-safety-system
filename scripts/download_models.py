import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


ROOT = Path(__file__).resolve().parents[1]


def download(repo_id: str, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    print(f"下载 {repo_id} 到 {target}")
    snapshot_download(repo_id=repo_id, local_dir=target, local_dir_use_symlinks=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedding", action="store_true")
    parser.add_argument("--local-vlm", action="store_true")
    parser.add_argument("--qwen-vlm", action="store_true")
    args = parser.parse_args()
    if not args.embedding and not args.local_vlm and not args.qwen_vlm:
        parser.error("至少选择 --embedding、--local-vlm 或 --qwen-vlm")
    if args.embedding:
        download("BAAI/bge-small-zh-v1.5", ROOT / "models" / "bge-small-zh-v1.5")
    if args.local_vlm:
        snapshot_download(
            repo_id="HuggingFaceTB/SmolVLM-500M-Instruct",
            local_dir=ROOT / "models" / "SmolVLM-500M-Instruct",
            allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors", "README.md", "LICENSE*"],
        )
    if args.qwen_vlm:
        download("Qwen/Qwen2.5-VL-3B-Instruct", ROOT / "models" / "Qwen2.5-VL-3B-Instruct")
    print("模型下载完成")

