from dataclasses import dataclass
from pathlib import Path
import os

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def _as_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def _as_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _as_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    project_root: Path = PROJECT_ROOT
    model_mode: str = os.getenv("MODEL_MODE", "mock").lower()
    local_model_path: str = os.getenv(
        "LOCAL_MODEL_PATH", str(PROJECT_ROOT / "models" / "SmolVLM-500M-Instruct")
    )
    api_base_url: str = os.getenv("API_BASE_URL", "").rstrip("/")
    api_key: str = os.getenv("API_KEY", "")
    api_model: str = os.getenv("API_MODEL", "qwen-vl-max")
    retriever_mode: str = os.getenv("RETRIEVER_MODE", "tfidf").lower()
    embedding_model_path: str = os.getenv(
        "EMBEDDING_MODEL_PATH", str(PROJECT_ROOT / "models" / "bge-small-zh-v1.5")
    )
    top_k: int = _as_int("TOP_K", 3)
    max_new_tokens: int = _as_int("MAX_NEW_TOKENS", 384)
    temperature: float = _as_float("TEMPERATURE", 0.2)
    top_p: float = _as_float("TOP_P", 0.9)
    api_timeout_seconds: int = _as_int("API_TIMEOUT_SECONDS", 180)
    enable_local_fallback: bool = _as_bool("ENABLE_LOCAL_FALLBACK", False)
    enable_model_reviewer: bool = _as_bool("ENABLE_MODEL_REVIEWER", False)
    max_upload_mb: int = _as_int("MAX_UPLOAD_MB", 10)
    api_url: str = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")


settings = Settings()

