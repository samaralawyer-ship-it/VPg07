"""Точка входа бота v2."""

from __future__ import annotations

import asyncio
import logging

from config import settings

from agent import build_agent
from bot.telegram_bot import build_dispatcher, setup_logging
from components.pinecone_manager import PineconeManager
from pipelines.generation import build_generation_pipeline
from pipelines.ingestion import build_ingestion_pipeline
from tg_access import create_bot

logger = logging.getLogger("main")


def build_manager() -> PineconeManager:
    return PineconeManager(
        api_key=settings.pinecone_api_key,
        index_name=settings.pinecone_index_name,
        namespace=settings.pinecone_namespace,
        openai_api_key=settings.openai_api_key,
        openai_base_url=settings.openai_base_url,
        embedding_model=settings.embedding_model,
        dimension=settings.embedding_dim,
        similarity_threshold=settings.similarity_threshold,
    )


async def main() -> None:
    setup_logging()
    try:
        settings.require_telegram()
        settings.require_pinecone()
        settings.require_openai()
    except ValueError as exc:
        logger.error("настройки: %s", exc)
        return

    manager = build_manager()
    agent = build_agent()
    ingestion_pipeline = build_ingestion_pipeline(manager)
    generation_pipeline = build_generation_pipeline(manager, agent)

    logger.info(
        "бот v2 запущен: модель=%s, память=%s, документы=%s, чанк=%s слов, top_k=%s",
        settings.chat_model,
        settings.pinecone_namespace,
        settings.docs_namespace,
        settings.chunk_length,
        settings.docs_top_k,
    )

    access = await create_bot(
        settings.bot_token,
        proxy_url=settings.proxy_url,
        probe_timeout=settings.probe_timeout,
        allow_direct_fallback=settings.proxy_fallback,
    )
    bot = access.bot
    logger.info("подключение к Telegram: %s", access.describe())

    try:
        await asyncio.wait_for(bot.delete_webhook(drop_pending_updates=True), timeout=10)
    except Exception as exc:  # noqa: BLE001
        logger.warning("не удалось снять вебхук: %s", exc)

    await build_dispatcher(manager, ingestion_pipeline, generation_pipeline, agent).start_polling(bot)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except RuntimeError as exc:
        logging.getLogger("main").error("%s", exc)
        raise SystemExit(1)