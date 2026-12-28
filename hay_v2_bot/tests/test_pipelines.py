"""Тесты сборки пайплайнов и компонента AnswerBuilder."""

from haystack import Document, Pipeline

import agent as agent_module
import components.pinecone_manager as manager_module
from components.pinecone_manager import PineconeManager
from pipelines.generation import AnswerBuilder, build_generation_pipeline
from pipelines.ingestion import build_ingestion_pipeline


class FakeIndex:
    def query(self, **kwargs):
        return {"matches": []}

    def upsert(self, vectors, namespace=None):
        pass

    def delete(self, **kwargs):
        pass


def make_manager():
    return PineconeManager(api_key="t", index_name="i", namespace="assistant", openai_api_key="t", index=FakeIndex())


def test_ingestion_pipeline_structure():
    pipeline = build_ingestion_pipeline(make_manager())
    assert isinstance(pipeline, Pipeline)
    nodes = set(pipeline.graph.nodes)
    assert {"loader", "splitter", "embedder", "writer"} <= nodes


def test_generation_pipeline_structure():
    pipeline = build_generation_pipeline(make_manager())
    assert isinstance(pipeline, Pipeline)
    nodes = set(pipeline.graph.nodes)
    assert {"query_embedder", "retriever", "answer_builder"} <= nodes


def test_answer_builder_returns_sources(monkeypatch):
    def fake_run_agent(question, memories=None, documents=None, agent=None):
        return {"answer": "По документу: Турция в июле.", "tool_calls": {}, "steps": 1, "exit_reason": "text"}

    monkeypatch.setattr(agent_module, "run_agent", fake_run_agent)
    builder = AnswerBuilder()
    documents = [Document(content="Турция в июле жарко", meta={"filename": "guide.pdf", "chunk_index": 0, "score": 0.8})]
    out = builder.run(question="Когда ехать в Турцию?", documents=documents, memories=[{"text": "люблю жару"}])
    assert out["answer"].startswith("По документу")
    assert out["sources"][0]["filename"] == "guide.pdf"
    assert out["sources"][0]["chunk_index"] == 0
    assert out["tool_calls"] == {}