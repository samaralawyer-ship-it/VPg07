"""Telegram-бот v2: Haystack-пайплайны, Docling, память и документы в Pinecone."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import tempfile
from pathlib import Path

from aiogram import Dispatcher, F
from aiogram.filters import Command
from aiogram.types import Message

from config import settings

from agent import summarize_document
from components.context import (
    FILE_DONE_TEXT,
    FILE_FORMAT_TEXT,
    FILE_RECEIVED_TEXT,
    FILE_TOO_BIG_TEXT,
    SUPPORTED_DOC_EXTENSIONS,
    build_user_metadata,
    extract_image,
    format_documents,
    format_memory,
)
from components.pinecone_manager import PineconeManager
from components.tools import describe_image

logger = logging.getLogger("bot")

HELP_TEXT = (
    "Я персональный ассистент на Haystack (v2). Умею:\n"
    "• отвечать по загруженным документам (PDF, DOCX, TXT, MD);\n"
    "• помнить, что вы рассказывали раньше;\n"
    "• показывать фото собаки с описанием породы;\n"
    "• рассказывать факт о кошках и сообщать погоду;\n"
    "• описывать присланные фото.\n\n"
    "Команды:\n"
    "/documents — список загруженных документов\n"
    "/memory — что я помню о вас\n"
    "/reset (или /clear) — забыть память и удалить документы\n"
    "/help — эта справка\n\n"
    "Пришлите файл PDF, DOCX, TXT или MD — я изучу его и кратко опишу."
)

USER_PHOTO_PROMPT = (
    "Опиши, что на фотографии. Если это животное — назови породу или вид (если уверен). "
    "Ответь по-русски, 2–4 предложения."
)


def setup_logging() -> None:
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def build_dispatcher(manager: PineconeManager, ingestion_pipeline, generation_pipeline, agent=None) -> Dispatcher:
    dispatcher = Dispatcher()

    async def user_memory_entries(user_id: int) -> list[dict]:
        ids = manager.list_ids(prefix=f"u{user_id}-", namespace=settings.pinecone_namespace)
        entries = []
        for item_id in ids:
            item = manager.fetch(item_id, namespace=settings.pinecone_namespace)
            if item:
                entries.append({"id": item_id, **(item.get("metadata") or {})})
        entries.sort(key=lambda item: item.get("updated_at") or item.get("created_at") or "", reverse=True)
        return entries

    async def user_document_names(user_id: int) -> list[str]:
        ids = manager.list_ids(prefix=f"u{user_id}-doc-", namespace=settings.docs_namespace)
        names: list[str] = []
        for item_id in ids:
            item = manager.fetch(item_id, namespace=settings.docs_namespace)
            if item:
                name = (item.get("metadata") or {}).get("filename")
                if name and name not in names:
                    names.append(name)
        return names

    @dispatcher.message(Command("start"))
    async def on_start(message: Message) -> None:
        await message.answer("Здравствуйте! " + HELP_TEXT)

    @dispatcher.message(Command("help"))
    async def on_help(message: Message) -> None:
        await message.answer(HELP_TEXT)

    @dispatcher.message(Command("memory"))
    async def on_memory(message: Message) -> None:
        entries = await user_memory_entries(message.from_user.id)
        await message.answer(format_memory(entries))

    @dispatcher.message(Command("documents"))
    async def on_documents(message: Message) -> None:
        names = await user_document_names(message.from_user.id)
        await message.answer(format_documents(names))

    @dispatcher.message(Command("reset", "clear"))
    async def on_reset(message: Message) -> None:
        user_id = message.from_user.id
        removed_memory = 0
        removed_docs = 0

        memory_ids = manager.list_ids(prefix=f"u{user_id}-", namespace=settings.pinecone_namespace)
        if memory_ids:
            manager.delete(memory_ids, namespace=settings.pinecone_namespace)
            removed_memory = len(memory_ids)
        else:
            manager.delete_by_filter({"user_id": user_id}, namespace=settings.pinecone_namespace)

        doc_ids = manager.list_ids(prefix=f"u{user_id}-doc-", namespace=settings.docs_namespace)
        if doc_ids:
            manager.delete(doc_ids, namespace=settings.docs_namespace)
            removed_docs = len(doc_ids)
        else:
            manager.delete_by_filter({"user_id": user_id}, namespace=settings.docs_namespace)

        logger.info(
            json.dumps(
                {"event": "reset", "user_id": user_id, "memory": removed_memory, "documents": removed_docs},
                ensure_ascii=False,
            )
        )
        await message.answer("Память и документы очищены. Я больше ничего о вас не помню.")

    @dispatcher.message(F.document)
    async def on_document(message: Message) -> None:
        document = message.document
        user_id = message.from_user.id
        filename = document.file_name or "file"
        extension = Path(filename).suffix.lower()

        if extension not in SUPPORTED_DOC_EXTENSIONS:
            await message.answer(FILE_FORMAT_TEXT)
            return
        if (document.file_size or 0) > settings.max_file_mb * 1024 * 1024:
            await message.answer(FILE_TOO_BIG_TEXT.format(mb=settings.max_file_mb))
            return

        await message.answer(FILE_RECEIVED_TEXT)

        buffer = io.BytesIO()
        temp_path = None
        try:
            await message.bot.download(document, destination=buffer)
            with tempfile.NamedTemporaryFile(delete=False, suffix=extension) as handle:
                handle.write(buffer.getvalue())
                temp_path = handle.name

            result = await asyncio.to_thread(
                lambda: ingestion_pipeline.run(
                    {
                        "loader": {"path": temp_path, "filename": filename, "user_id": user_id},
                        "writer": {"user_id": user_id, "filename": filename},
                    },
                    include_outputs_from={"loader"},
                )
            )
            written = result.get("writer", {}).get("written", 0)
            loaded_docs = result.get("loader", {}).get("documents", [])
            full_text = "\n".join((doc.content or "") for doc in loaded_docs)
            summary = await asyncio.to_thread(summarize_document, filename, full_text)
        except Exception as exc:  # noqa: BLE001
            logger.exception("ошибка обработки документа %s: %s", filename, exc)
            await message.answer("Не удалось обработать файл. Проверьте, что файл читается и не повреждён.")
            return
        finally:
            if temp_path:
                try:
                    Path(temp_path).unlink(missing_ok=True)
                except OSError:
                    logger.debug("не удалось удалить временный файл")

        logger.info(
            json.dumps(
                {
                    "event": "document",
                    "user_id": user_id,
                    "filename": filename,
                    "written": written,
                    "chars": len(full_text),
                },
                ensure_ascii=False,
            )
        )
        await message.answer(FILE_DONE_TEXT)
        await message.answer(summary)

    @dispatcher.message(F.photo)
    async def on_photo(message: Message) -> None:
        buffer = io.BytesIO()
        try:
            await message.bot.download(message.photo[-1], destination=buffer)
            data_url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
            description = await asyncio.to_thread(describe_image, data_url, USER_PHOTO_PROMPT)
        except Exception as exc:  # noqa: BLE001
            logger.warning("не удалось описать фото: %s", exc)
            await message.answer("Не получилось разобрать изображение. Попробуйте ещё раз.")
            return
        logger.info(
            json.dumps(
                {"event": "photo", "user_id": message.from_user.id, "chars": len(description)},
                ensure_ascii=False,
            )
        )
        await message.answer(description)

    @dispatcher.message(F.text)
    async def on_text(message: Message) -> None:
        user = message.from_user
        user_id = user.id
        text = (message.text or "").strip()
        if not text:
            return

        try:
            memories = await asyncio.to_thread(
                lambda: manager.query_by_text(text, top_k=3, flt={"user_id": user_id})
            )
            inputs = {
                "query_embedder": {"text": text},
                "retriever": {"user_id": user_id},
                "answer_builder": {"question": text, "memories": memories},
            }
            result = await asyncio.to_thread(lambda: generation_pipeline.run(inputs))
            builder = result.get("answer_builder", {})
            answer = builder.get("answer") or "Не получилось сформировать ответ."
            sources = builder.get("sources") or []
            tool_calls = builder.get("tool_calls") or {}
        except Exception as exc:  # noqa: BLE001
            logger.exception("ошибка generation_pipeline: %s", exc)
            await message.answer("Сервис сейчас недоступен, попробуйте через минуту.")
            return

        image_url, clean_text = extract_image(answer)
        if image_url:
            try:
                await message.answer_photo(image_url, caption=clean_text[:1024] or None)
            except Exception as exc:  # noqa: BLE001
                logger.warning("фото не отправилось (%s), отправляю текстом", exc)
                await message.answer(f"{clean_text}\n{image_url}".strip())
        else:
            await message.answer(clean_text[:4000])

        logger.info(
            json.dumps(
                {
                    "event": "agent",
                    "user_id": user_id,
                    "tools": tool_calls,
                    "sources": [source.get("filename") for source in sources],
                    "memory_found": len(memories),
                    "image": bool(image_url),
                },
                ensure_ascii=False,
            )
        )

        # в память — только текст пользователя (ответ агента не сохраняется)
        metadata = build_user_metadata(user)
        saved = manager.upsert_document(text, metadata, namespace=settings.pinecone_namespace)
        logger.info(
            json.dumps(
                {
                    "event": "memory",
                    "user_id": user_id,
                    "action": saved["action"],
                    "similarity_score": saved["similarity_score"],
                    "existing_id": saved["existing_id"],
                    "text": text[:80],
                },
                ensure_ascii=False,
            )
        )

    return dispatcher