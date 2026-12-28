"""Компоненты Haystack: запись и поиск чанков документов в Pinecone."""

from __future__ import annotations

import hashlib
import logging

from config import settings  # noqa: F401  (до haystack: телеметрия)
from haystack import Document, component

from components.pinecone_manager import PineconeManager

logger = logging.getLogger(__name__)


def doc_chunk_id(user_id: int, filename: str, chunk_index: int) -> str:
    """Стабильный id чанка: повторная загрузка перезаписывает тот же слот."""
    file_hash = hashlib.sha1(filename.lower().encode("utf-8")).hexdigest()[:8]
    return f"u{user_id}-doc-{file_hash}-c{chunk_index}"


@component
class PineconeWriter:
    """Записывает чанки документов в namespace docs."""

    def __init__(self, manager: PineconeManager, namespace: str) -> None:
        self.manager = manager
        self.namespace = namespace

    @component.output_types(written=int)
    def run(self, documents: list[Document], user_id: int, filename: str) -> dict:
        if not documents:
            return {"written": 0}

        # перезагрузка того же файла: старые чанки убираем, чтобы не было дублей
        self.manager.delete_by_filter(
            {"user_id": user_id, "filename": filename},
            namespace=self.namespace,
        )

        written = 0
        for index, doc in enumerate(documents):
            vector = getattr(doc, "embedding", None)
            if not vector:
                raise ValueError(f"у чанка {index} нет эмбеддинга")
            meta = {
                "text": doc.content or "",
                "filename": filename,
                "chunk_index": index,
                "user_id": user_id,
                "source": "document",
            }
            page = (doc.meta or {}).get("page")
            if page:
                meta["page"] = page
            self.manager.upsert_vector(
                doc_chunk_id(user_id, filename, index),
                list(vector),
                metadata=meta,
                check_similarity=False,  # чанки документов не «схлопываем» как память
                namespace=self.namespace,
            )
            written += 1

        logger.info("документ %s: записано чанков %s (user_id=%s)", filename, written, user_id)
        return {"written": written}


@component
class PineconeRetriever:
    """Ищет чанки документов пользователя по смыслу (namespace docs)."""

    def __init__(self, manager: PineconeManager, namespace: str, top_k: int = 3) -> None:
        self.manager = manager
        self.namespace = namespace
        self.top_k = top_k

    @component.output_types(documents=list[Document])
    def run(self, query_embedding: list[float], user_id: int, top_k: int | None = None) -> dict:
        hits = self.manager.query_by_vector(
            list(query_embedding),
            top_k=top_k or self.top_k,
            namespace=self.namespace,
            flt={"user_id": user_id},
        )
        documents: list[Document] = []
        for hit in hits:
            text = hit.get("text") or ""
            if not text:
                continue
            meta = hit.get("metadata") or {}
            documents.append(
                Document(
                    content=text,
                    meta={
                        "filename": meta.get("filename", ""),
                        "chunk_index": meta.get("chunk_index"),
                        "page": meta.get("page"),
                        "score": round(hit.get("score", 0.0), 4),
                    },
                )
            )
        return {"documents": documents}