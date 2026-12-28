"""Загрузка документов: Docling для PDF/DOCX, прямое чтение для TXT/MD."""

from __future__ import annotations

import logging
from pathlib import Path

# config первым: выставляет HAYSTACK_TELEMETRY_ENABLED до импорта haystack
from config import settings  # noqa: F401

from haystack import Document, component

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".txt", ".md", ".markdown")
DIRECT_EXTENSIONS = (".txt", ".md", ".markdown")


class DocumentLoadError(RuntimeError):
    """Файл не поддержан, пуст или Docling не смог его разобрать."""


def load_docling(path: Path, filename: str, user_id: int) -> list[Document]:
    """PDF/DOCX → markdown → Haystack Document."""
    from docling.document_converter import DocumentConverter  # тяжёлый импорт — внутри

    converter = DocumentConverter()
    result = converter.convert(str(path))
    document = result.document
    markdown = (document.export_to_markdown() or "").strip()
    if not markdown:
        raise DocumentLoadError(f"Docling не извлёк текст из «{filename}»")

    pages = 0
    try:
        pages = len(getattr(document, "pages", {}) or {})
    except Exception:  # noqa: BLE001
        pages = 0

    meta = {"filename": filename, "user_id": user_id, "source": "document"}
    if pages:
        meta["pages"] = pages
        meta["page"] = 1
    return [Document(content=markdown, meta=meta)]


def load_document(path: str | Path, filename: str, user_id: int) -> list[Document]:
    file_path = Path(path)
    extension = file_path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise DocumentLoadError(f"Формат {extension or 'без расширения'} не поддерживается")
    if not file_path.exists():
        raise DocumentLoadError(f"Файл не найден: {path}")

    if extension in DIRECT_EXTENSIONS:
        text = file_path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            raise DocumentLoadError(f"Файл «{filename}» пуст")
        return [
            Document(
                content=text,
                meta={"filename": filename, "user_id": user_id, "source": "document", "pages": 1, "page": 1},
            )
        ]

    return load_docling(file_path, filename, user_id)


@component
class DocumentLoader:
    """Компонент Haystack: файл → Document(ы) с метаданными."""

    @component.output_types(documents=list[Document])
    def run(self, path: str, filename: str, user_id: int) -> dict:
        return {"documents": load_document(path, filename, user_id)}