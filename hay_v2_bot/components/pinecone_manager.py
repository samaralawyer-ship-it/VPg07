"""PineconeManager: запись и чтение векторной памяти с фильтрацией дубликатов.

Запуск самотеста:
    python pinecone_manager.py
"""

from __future__ import annotations

import hashlib
import logging
import os
from datetime import datetime, timezone

import httpx

logger = logging.getLogger(__name__)

DEFAULT_THRESHOLD = 0.65


class PineconeManagerError(RuntimeError):
    """Ошибка подключения или операции с индексом."""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def make_id(text: str, user_id: int | str | None = None) -> str:
    """Стабильный id: префикс u<id>- позволяет найти все записи пользователя."""
    digest = hashlib.sha1(text.strip().lower().encode("utf-8")).hexdigest()[:10]
    if user_id is not None:
        return f"u{user_id}-{digest}"
    return f"mem-{digest}"


class PineconeManager:
    """Управление векторной памятью в Pinecone."""

    def __init__(
        self,
        api_key: str | None = None,
        index_name: str | None = None,
        namespace: str | None = None,
        openai_api_key: str | None = None,
        openai_base_url: str | None = None,
        embedding_model: str = "text-embedding-3-small",
        dimension: int = 1536,
        similarity_threshold: float | None = None,
        client=None,
        index=None,
        timeout: float = 60.0,
    ) -> None:
        self.api_key = api_key or os.getenv("PINECONE_API_KEY", "")
        self.index_name = index_name or os.getenv("PINECONE_INDEX_NAME", "memory-demo")
        self.namespace = namespace or os.getenv("PINECONE_NAMESPACE", "bot")
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY", "")
        self.openai_base_url = (openai_base_url or os.getenv("OPENAI_BASE_URL", "https://api.proxyapi.ru/v1")).rstrip("/")
        self.embedding_model = embedding_model
        self.dimension = dimension
        if similarity_threshold is None:
            try:
                similarity_threshold = float(os.getenv("SIMILARITY_THRESHOLD", DEFAULT_THRESHOLD))
            except ValueError:
                similarity_threshold = DEFAULT_THRESHOLD
        self.similarity_threshold = float(similarity_threshold)
        self.timeout = timeout

        if index is None:
            if not self.api_key:
                raise PineconeManagerError("не задан PINECONE_API_KEY")
            from pinecone import Pinecone

            client = Pinecone(api_key=self.api_key)
            index = client.Index(self.index_name)
        self.index = index
        self.client = client

    # --- эмбеддинги ---------------------------------------------------

    def create_embedding(self, text: str) -> list[float]:
        if not text or not text.strip():
            raise ValueError("нельзя получить эмбеддинг пустого текста")
        if not self.openai_api_key:
            raise PineconeManagerError("не задан OPENAI_API_KEY")
        response = httpx.post(
            f"{self.openai_base_url}/embeddings",
            json={"model": self.embedding_model, "input": text.strip()},
            headers={"Authorization": f"Bearer {self.openai_api_key}"},
            timeout=self.timeout,
        )
        if response.status_code != 200:
            raise PineconeManagerError(f"эмбеддинги вернули {response.status_code}: {response.text[:200]}")
        data = response.json()
        items = data.get("data") or []
        if not items:
            raise PineconeManagerError("в ответе эмбеддингов нет данных")
        vector = items[0].get("embedding") or []
        if len(vector) != self.dimension:
            raise PineconeManagerError(
                f"размерность вектора {len(vector)}, ожидали {self.dimension}"
            )
        return vector

    # --- чтение -------------------------------------------------------

    def query_by_vector(
        self,
        vector: list[float],
        top_k: int = 5,
        namespace: str | None = None,
        flt: dict | None = None,
    ) -> list[dict]:
        kwargs = {
            "vector": vector,
            "top_k": top_k,
            "namespace": namespace or self.namespace,
            "include_metadata": True,
        }
        if flt:
            kwargs["filter"] = flt
        result = self.index.query(**kwargs)
        hits = []
        for match in result.get("matches", []):
            metadata = match.get("metadata") or {}
            hits.append(
                {
                    "id": match.get("id"),
                    "score": float(match.get("score", 0.0)),
                    "metadata": metadata,
                    "text": metadata.get("text", ""),
                }
            )
        return hits

    def query_by_text(
        self,
        text: str,
        top_k: int = 5,
        namespace: str | None = None,
        flt: dict | None = None,
    ) -> list[dict]:
        vector = self.create_embedding(text)
        return self.query_by_vector(vector, top_k=top_k, namespace=namespace, flt=flt)

    def fetch(self, vector_id: str, namespace: str | None = None) -> dict | None:
        result = self.index.fetch(ids=[vector_id], namespace=namespace or self.namespace)
        vectors = result.get("vectors") or {}
        item = vectors.get(vector_id)
        if not item:
            return None
        return {"id": vector_id, "values": item.get("values"), "metadata": item.get("metadata") or {}}

    def list_ids(self, prefix: str = "", namespace: str | None = None, limit: int = 100) -> list[str]:
        """Все id с указанным префиксом (для /memory и /reset).

        Pinecone возвращает страницы ListResponse: внутри .vectors — список ListItem с .id.
        """
        ids: list[str] = []
        try:
            pages = self.index.list(prefix=prefix, namespace=namespace or self.namespace, limit=limit)
            for page in pages:
                items = getattr(page, "vectors", None)
                if items is None and isinstance(page, dict):
                    items = page.get("vectors") or []
                if items is None:
                    if isinstance(page, str):
                        ids.append(page)
                    else:
                        ids.extend(getattr(page, "ids", None) or [])
                    continue

                for item in items:
                    if isinstance(item, str):
                        ids.append(item)
                    elif isinstance(item, dict):
                        item_id = item.get("id")
                        if item_id:
                            ids.append(item_id)
                    else:
                        item_id = getattr(item, "id", None)
                        if item_id:
                            ids.append(item_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("list недоступен: %s", exc)
        return ids
    # --- проверка похожести ------------------------------------------

    def _find_similar(
        self,
        vector: list[float],
        namespace: str | None = None,
        flt: dict | None = None,
    ) -> dict | None:
        hits = self.query_by_vector(vector, top_k=1, namespace=namespace, flt=flt)
        if hits and hits[0]["score"] >= self.similarity_threshold:
            return hits[0]
        return None

    # --- запись -------------------------------------------------------

    def upsert_vector(
        self,
        vector_id: str,
        vector: list[float],
        metadata: dict | None = None,
        check_similarity: bool = True,
        namespace: str | None = None,
    ) -> dict:
        """Записать вектор. Возвращает action: inserted | updated | skipped."""
        metadata = dict(metadata or {})
        target = namespace or self.namespace
        result = {"action": "inserted", "similarity_score": None, "existing_id": None}

        if check_similarity:
            flt = None
            if "user_id" in metadata:
                flt = {"user_id": metadata["user_id"]}
            similar = self._find_similar(vector, namespace=target, flt=flt)
            if similar is not None:
                existing_id = similar["id"]
                existing_meta = similar.get("metadata") or {}
                new_text = str(metadata.get("text", "")).strip().lower()
                old_text = str(existing_meta.get("text", "")).strip().lower()
                result["similarity_score"] = similar["score"]
                result["existing_id"] = existing_id

                if new_text and new_text == old_text:
                    result["action"] = "skipped"
                    return result

                result["action"] = "updated"
                merged = {**existing_meta, **metadata, "updated_at": now_iso()}
                try:
                    self.index.update(id=existing_id, set_metadata=merged, namespace=target)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("update не удался (%s), перезаписываю вектор", exc)
                    self.index.upsert(
                        vectors=[{"id": existing_id, "values": vector, "metadata": merged}],
                        namespace=target,
                    )
                return result

        self.index.upsert(
            vectors=[{"id": vector_id, "values": vector, "metadata": metadata}],
            namespace=target,
        )
        return result

    def upsert_document(
        self,
        text: str,
        metadata: dict | None = None,
        vector_id: str | None = None,
        check_similarity: bool = True,
        namespace: str | None = None,
    ) -> dict:
        """Записать текст: эмбеддинг + проверка дубликатов."""
        clean = (text or "").strip()
        if not clean:
            raise ValueError("пустой текст нельзя сохранять")

        meta = dict(metadata or {})
        meta.setdefault("created_at", now_iso())
        meta["text"] = clean
        vector_id = vector_id or make_id(clean, meta.get("user_id"))
        vector = self.create_embedding(clean)
        return self.upsert_vector(
            vector_id,
            vector,
            metadata=meta,
            check_similarity=check_similarity,
            namespace=namespace,
        )

    # --- служебные операции ------------------------------------------

    def update_metadata(self, vector_id: str, metadata: dict, namespace: str | None = None) -> None:
        merged = {**(metadata or {}), "updated_at": now_iso()}
        self.index.update(id=vector_id, set_metadata=merged, namespace=namespace or self.namespace)

    def delete(self, ids: list[str], namespace: str | None = None) -> None:
        if ids:
            self.index.delete(ids=ids, namespace=namespace or self.namespace)

    @staticmethod
    def _is_missing_namespace(exc: Exception) -> bool:
        text = str(exc).lower()
        return "not found" in text or "namespace not found" in text

    def delete_by_filter(self, flt: dict, namespace: str | None = None) -> None:
        target = namespace or self.namespace
        try:
            self.index.delete(filter=flt, namespace=target)
        except Exception as exc:  # noqa: BLE001
            if self._is_missing_namespace(exc):
                logger.info("namespace %s пуст: %s", target, exc)
                return
            raise

    def delete_all(self, namespace: str | None = None) -> None:
        target = namespace or self.namespace
        try:
            self.index.delete(delete_all=True, namespace=target)
        except Exception as exc:  # noqa: BLE001
            if self._is_missing_namespace(exc):
                logger.info("namespace %s пуст или не создан: %s", target, exc)
                return
            raise

    def describe_index_stats(self) -> dict:
        stats = self.index.describe_index_stats()
        return {
            "vectors": int(getattr(stats, "total_vector_count", 0) or 0),
            "namespaces": list((getattr(stats, "namespaces", None) or {}).keys()),
        }


# --- ручной тест ------------------------------------------------------


def run_self_test() -> int:
    from dotenv import load_dotenv

    load_dotenv()
    ns = os.getenv("PINECONE_SELFTEST_NAMESPACE", "selftest")
    manager = PineconeManager(namespace=ns)
    print(f"самотест: индекс {manager.index_name}, namespace {ns}, порог {manager.similarity_threshold}")
    manager.delete_all(ns)

    steps = [
        ("Хочу на Марс", "inserted"),
        ("Я полечу на Марс", "updated"),
        ("Я люблю пиццу", "inserted"),
    ]
    ok = True
    for text, expected in steps:
        result = manager.upsert_document(text, {"user_id": 0, "source": "selftest"})
        action = result["action"]
        mark = "ОК" if action in ("updated", "skipped") and expected == "updated" or action == expected else "??"
        if action not in ("updated", "skipped") if expected == "updated" else action != expected:
            ok = False
        print(
            f"  «{text}» → action={action} similarity={result['similarity_score']} "
            f"existing_id={result['existing_id']} [{mark}]"
        )

    print("\nпоиск «Марс»:")
    for hit in manager.query_by_text("Марс", top_k=3, namespace=ns):
        print(f"  {hit['id']} score={hit['score']:.3f} — {hit['text'][:70]}")

    print(f"\nстатистика: {manager.describe_index_stats()}")
    manager.delete_all(ns)
    print("тестовый namespace очищен")
    print(f"\nИТОГ: {'ОК' if ok else 'ЕСТЬ ОТКЛОНЕНИЯ'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(run_self_test())