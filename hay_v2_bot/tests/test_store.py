"""Тесты компонентов Pinecone: запись чанков и поиск с фильтром по user_id."""

import pytest
from haystack import Document

from components.pinecone_manager import PineconeManager
from components.pinecone_store import (
    PineconeRetriever,
    PineconeWriter,
    doc_chunk_id,
)


class FakeIndex:
    def __init__(self, matches=None):
        self.matches = matches or []
        self.upserts = []
        self.deletes = []
        self.queries = []

    def query(self, **kwargs):
        self.queries.append(kwargs)
        return {"matches": self.matches}

    def upsert(self, vectors, namespace=None):
        self.upserts.append({"vectors": vectors, "namespace": namespace})

    def delete(self, **kwargs):
        self.deletes.append(kwargs)


def make_manager(index):
    return PineconeManager(
        api_key="test",
        index_name="test-index",
        namespace="assistant",
        openai_api_key="test",
        index=index,
        similarity_threshold=0.65,
    )


def test_chunk_id_is_stable():
    first = doc_chunk_id(42, "Guide.PDF", 0)
    second = doc_chunk_id(42, "guide.pdf", 0)
    assert first == second
    assert first.startswith("u42-doc-") and first.endswith("-c0")


def test_writer_writes_chunks(monkeypatch):
    index = FakeIndex()
    manager = make_manager(index)
    writer = PineconeWriter(manager, namespace="docs")
    docs = [
        Document(content="часть один", embedding=[0.1, 0.2], meta={"page": 1}),
        Document(content="часть два", embedding=[0.3, 0.4], meta={"page": 1}),
    ]
    result = writer.run(documents=docs, user_id=42, filename="guide.pdf")
    assert result["written"] == 2
    assert index.deletes[0]["filter"] == {"user_id": 42, "filename": "guide.pdf"}
    assert index.deletes[0]["namespace"] == "docs"
    records = index.upserts[0]["vectors"]
    assert records[0]["metadata"]["filename"] == "guide.pdf"
    assert records[0]["metadata"]["chunk_index"] == 0
    assert records[0]["metadata"]["user_id"] == 42
    assert records[0]["metadata"]["text"] == "часть один"
    assert index.upserts[0]["namespace"] == "docs"


def test_writer_requires_embedding():
    manager = make_manager(FakeIndex())
    writer = PineconeWriter(manager, namespace="docs")
    with pytest.raises(ValueError):
        writer.run(documents=[Document(content="без вектора")], user_id=1, filename="a.txt")


def test_retriever_filters_by_user():
    matches = [{
        "id": "u42-doc-abc-c0",
        "score": 0.78,
        "metadata": {"text": "Турция в июле", "filename": "guide.pdf", "chunk_index": 0, "user_id": 42},
    }]
    index = FakeIndex(matches=matches)
    manager = make_manager(index)
    retriever = PineconeRetriever(manager, namespace="docs", top_k=3)
    result = retriever.run(query_embedding=[0.1, 0.2], user_id=42)
    assert index.queries[0]["filter"] == {"user_id": 42}
    assert index.queries[0]["namespace"] == "docs"
    document = result["documents"][0]
    assert document.content == "Турция в июле"
    assert document.meta["filename"] == "guide.pdf"
    assert document.meta["score"] == 0.78


def test_retriever_skips_empty_text():
    matches = [{"id": "x", "score": 0.5, "metadata": {"text": "", "filename": "a.pdf"}}]
    manager = make_manager(FakeIndex(matches=matches))
    result = PineconeRetriever(manager, namespace="docs").run(query_embedding=[0.1], user_id=1)
    assert result["documents"] == []