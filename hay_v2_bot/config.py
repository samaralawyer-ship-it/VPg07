"""Настройки бота v2 из .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE = Path(__file__).resolve().parent
for candidate in (BASE / ".env", BASE.parent / ".env"):
    if candidate.exists():
        load_dotenv(candidate)

# выставляем ДО импорта haystack (config импортируется первым)
os.environ.setdefault("HAYSTACK_TELEMETRY_ENABLED", "false")
# кэш моделей Docling/HuggingFace — в проект, а не в профиль пользователя
os.environ.setdefault("HF_HOME", str(BASE.parent / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def _get_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _get_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    bot_token: str
    proxy_url: str
    proxy_fallback: bool
    probe_timeout: float
    pinecone_api_key: str
    pinecone_index_name: str
    pinecone_namespace: str
    docs_namespace: str
    openai_api_key: str
    openai_base_url: str
    chat_model: str
    vision_model: str
    embedding_model: str
    embedding_dim: int
    similarity_threshold: float
    chunk_length: int
    chunk_overlap: int
    docs_top_k: int
    max_file_mb: int
    log_level: str

    def require_telegram(self) -> None:
        if not self.bot_token:
            raise ValueError("в .env не задан BOT_TOKEN")

    def require_pinecone(self) -> None:
        if not self.pinecone_api_key:
            raise ValueError("в .env не задан PINECONE_API_KEY")

    def require_openai(self) -> None:
        if not self.openai_api_key:
            raise ValueError("в .env не задан OPENAI_API_KEY")


settings = Settings(
    bot_token=os.getenv("BOT_TOKEN", "").strip(),
    proxy_url=os.getenv("PROXY_URL", "").strip(),
    proxy_fallback=os.getenv("TG_PROXY_FALLBACK", "1").strip().lower() not in ("0", "false", "no"),
    probe_timeout=_get_float("TG_PROBE_TIMEOUT", 8.0),
    pinecone_api_key=os.getenv("PINECONE_API_KEY", "").strip(),
    pinecone_index_name=os.getenv("PINECONE_INDEX_NAME", "memory-demo").strip(),
    pinecone_namespace=os.getenv("PINECONE_NAMESPACE", "assistant").strip(),
    docs_namespace=os.getenv("PINECONE_DOCS_NAMESPACE", "docs").strip(),
    openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
    openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.proxyapi.ru/v1").rstrip("/"),
    chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini").strip(),
    vision_model=os.getenv("VISION_MODEL", "gpt-4o-mini").strip(),
    embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small").strip(),
    embedding_dim=_get_int("EMBEDDING_DIM", 1536),
    similarity_threshold=_get_float("SIMILARITY_THRESHOLD", 0.65),
    chunk_length=_get_int("CHUNK_LENGTH", 100),
    chunk_overlap=_get_int("CHUNK_OVERLAP", 15),
    docs_top_k=_get_int("DOCS_TOP_K", 3),
    max_file_mb=_get_int("MAX_FILE_MB", 20),
    log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
)