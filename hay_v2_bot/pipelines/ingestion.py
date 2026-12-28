"""Пайплайн загрузки документа: Docling → чанки → эмбеддинги → Pinecone."""

from __future__ import annotations

from haystack import Pipeline
from haystack.components.embedders import OpenAIDocumentEmbedder
from haystack.components.preprocessors import DocumentSplitter
from haystack.utils import Secret

from config import settings
from components.documents import DocumentLoader
from components.pinecone_manager import PineconeManager
from components.pinecone_store import PineconeWriter


def build_ingestion_pipeline(manager: PineconeManager) -> Pipeline:
    """Собирает ingestion_pipeline и возвращает готовый Pipeline.

    Запуск:
        pipeline.run(
            {
                "loader": {"path": path, "filename": filename, "user_id": user_id},
                "writer": {"user_id": user_id, "filename": filename},
            },
            include_outputs_from={"loader"},
        )
    """
    pipeline = Pipeline()
    pipeline.add_component("loader", DocumentLoader())
    pipeline.add_component(
        "splitter",
        DocumentSplitter(
            split_by="word",
            split_length=settings.chunk_length,
            split_overlap=settings.chunk_overlap,
        ),
    )
    pipeline.add_component(
        "embedder",
        OpenAIDocumentEmbedder(
            api_key=Secret.from_token(settings.openai_api_key),
            model=settings.embedding_model,
            api_base_url=settings.openai_base_url,
        ),
    )
    pipeline.add_component("writer", PineconeWriter(manager, namespace=settings.docs_namespace))

    pipeline.connect("loader.documents", "splitter.documents")
    pipeline.connect("splitter.documents", "embedder.documents")
    pipeline.connect("embedder.documents", "writer.documents")
    return pipeline