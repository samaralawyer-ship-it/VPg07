"""Пайплайн ответа: вопрос → эмбеддинг → поиск по документам → агент."""

from __future__ import annotations

from haystack import Document, Pipeline, component
from haystack.components.embedders import OpenAITextEmbedder
from haystack.utils import Secret

import agent as agent_module
from config import settings
from components.pinecone_manager import PineconeManager
from components.pinecone_store import PineconeRetriever


@component
class AnswerBuilder:
    """Собирает ответ агента по найденным документам и памяти."""

    def __init__(self, agent=None) -> None:
        self.agent = agent

    @component.output_types(answer=str, sources=list, tool_calls=dict)
    def run(self, question: str, documents: list[Document], memories: list[dict]) -> dict:
        result = agent_module.run_agent(
            question,
            memories=memories,
            documents=documents,
            agent=self.agent,
        )
        sources = []
        for document in documents or []:
            meta = document.meta or {}
            sources.append(
                {
                    "filename": meta.get("filename", ""),
                    "chunk_index": meta.get("chunk_index"),
                    "score": meta.get("score"),
                    "text": (document.content or "")[:160],
                }
            )
        return {
            "answer": result["answer"],
            "sources": sources,
            "tool_calls": result["tool_calls"],
        }


def build_generation_pipeline(manager: PineconeManager, agent=None) -> Pipeline:
    """Собирает generation_pipeline.

    Запуск:
        pipeline.run(
            {
                "query_embedder": {"text": question},
                "retriever": {"user_id": user_id},
                "answer_builder": {"question": question, "memories": memories},
            }
        )
    """
    pipeline = Pipeline()
    pipeline.add_component(
        "query_embedder",
        OpenAITextEmbedder(
            api_key=Secret.from_token(settings.openai_api_key),
            model=settings.embedding_model,
            api_base_url=settings.openai_base_url,
        ),
    )
    pipeline.add_component(
        "retriever",
        PineconeRetriever(
            manager,
            namespace=settings.docs_namespace,
            top_k=settings.docs_top_k,
        ),
    )
    pipeline.add_component("answer_builder", AnswerBuilder(agent))

    pipeline.connect("query_embedder.embedding", "retriever.query_embedding")
    pipeline.connect("retriever.documents", "answer_builder.documents")
    return pipeline