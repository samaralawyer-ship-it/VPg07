"""Тесты PineconeManager с подменой индекса (без сети)."""

import pytest

import components.pinecone_manager as pm


class FakeIndex:
    def __init__(self, matches=None):
        self.matches = matches or []
        self.upserts = []
        self.updates = []
        self.deletes = []
        self.queries = []

    def query(self, **kwargs):
        self.queries.append(kwargs)
        return {"matches": self.matches}

    def upsert(self, vectors, namespace=None):
        self.upserts.append({"vectors": vectors, "namespace": namespace})

    def update(self, id, set_metadata=None, namespace=None):
        self.updates.append({"id": id, "set_metadata": set_metadata, "namespace": namespace})

    def delete(self, **kwargs):
        self.deletes.append(kwargs)

    def fetch(self, ids, namespace=None):
        return {"vectors": {}}

    def describe_index_stats(self):
        return {"total_vector_count": 3, "namespaces": {"bot": {}}}


def make_manager(index, threshold=0.75):
    manager = pm.PineconeManager(
        api_key="test",
        index_name="test-index",
        namespace="bot",
        openai_api_key="test",
        index=index,
        similarity_threshold=threshold,
    )
    manager.create_embedding = lambda text: [0.1] * 1536
    return manager


def test_new_text_inserted():
    index = FakeIndex()
    manager = make_manager(index)
    result = manager.upsert_document("Я люблю пиццу", {"user_id": 42})
    assert result["action"] == "inserted"
    assert index.upserts and index.upserts[0]["vectors"][0]["metadata"]["text"] == "Я люблю пиццу"
    assert index.upserts[0]["vectors"][0]["id"].startswith("u42-")


def test_similar_text_updated():
    index = FakeIndex(matches=[{
        "id": "u42-abc",
        "score": 0.91,
        "metadata": {"text": "Хочу на Марс", "user_id": 42},
    }])
    manager = make_manager(index)
    result = manager.upsert_document("Я полечу на Марс", {"user_id": 42})
    assert result["action"] == "updated"
    assert result["similarity_score"] == 0.91
    assert result["existing_id"] == "u42-abc"
    assert index.updates and index.updates[0]["id"] == "u42-abc"
    assert "Я полечу на Марс" in index.updates[0]["set_metadata"]["text"]


def test_same_text_skipped():
    index = FakeIndex(matches=[{
        "id": "u42-abc",
        "score": 0.99,
        "metadata": {"text": "хочу на марс", "user_id": 42},
    }])
    manager = make_manager(index)
    result = manager.upsert_document("Хочу на Марс", {"user_id": 42})
    assert result["action"] == "skipped"
    assert not index.upserts
    assert not index.updates


def test_low_similarity_inserted():
    index = FakeIndex(matches=[{
        "id": "u42-abc",
        "score": 0.3,
        "metadata": {"text": "Я люблю пиццу", "user_id": 42},
    }])
    manager = make_manager(index)
    result = manager.upsert_document("Хочу на Марс", {"user_id": 42})
    assert result["action"] == "inserted"
    assert index.upserts


def test_threshold_is_configurable():
    index = FakeIndex(matches=[{"id": "u42-abc", "score": 0.85, "metadata": {"text": "старое"}}])
    low = make_manager(index, threshold=0.75)
    assert low.upsert_document("новое", {"user_id": 42})["action"] == "updated"

    index2 = FakeIndex(matches=[{"id": "u42-abc", "score": 0.85, "metadata": {"text": "старое"}}])
    high = make_manager(index2, threshold=0.95)
    assert high.upsert_document("новое", {"user_id": 42})["action"] == "inserted"


def test_similarity_filtered_by_user():
    index = FakeIndex()
    manager = make_manager(index)
    manager.upsert_document("Хочу на Марс", {"user_id": 42})
    assert index.queries[0]["filter"] == {"user_id": 42}


def test_delete_by_filter():
    index = FakeIndex()
    manager = make_manager(index)
    manager.delete_by_filter({"user_id": 7})
    assert index.deletes == [{"filter": {"user_id": 7}, "namespace": "bot"}]


def test_make_id_prefix():
    assert pm.make_id("Хочу на Марс", 42).startswith("u42-")
    assert pm.make_id("Хочу на Марс", 42) == pm.make_id("хочу на марс ", 42)
    assert pm.make_id("текст").startswith("mem-")

class ListItem:
    def __init__(self, item_id):
        self.id = item_id


class ListPage:
    """Имитация pinecone.models.vectors.responses.ListResponse."""

    def __init__(self, ids):
        self.vectors = [ListItem(item_id) for item_id in ids]


class ListIndex(FakeIndex):
    def __init__(self, pages):
        super().__init__()
        self._pages = pages

    def list(self, prefix="", namespace=None, limit=100):
        return iter(self._pages)


def test_list_ids_parses_vectors_response():
    index = ListIndex([ListPage(["u42-aaa", "u42-bbb"])])
    manager = make_manager(index)
    assert manager.list_ids(prefix="u42-") == ["u42-aaa", "u42-bbb"]


def test_list_ids_empty_when_no_pages():
    manager = make_manager(ListIndex([]))
    assert manager.list_ids(prefix="u42-") == []


def test_list_ids_survives_list_error():
    class BrokenIndex(FakeIndex):
        def list(self, **kwargs):
            raise RuntimeError("list не поддержан")

    manager = make_manager(BrokenIndex())
    assert manager.list_ids(prefix="u42-") == []