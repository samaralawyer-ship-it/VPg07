"""Единый способ подключения к Telegram для всех проектов курса.

Канонический файл: Zerocoder/shared/tg_access.py — копируется в проект как tg_access.py.

Задача: бот должен работать и через прокси, и напрямую.
Логика:
  1. если PROXY_URL задан — создаём бота с прокси-сессией и проверяем getMe;
  2. если прокси не отвечает, а fallback разрешён — пробуем напрямую;
  3. если не работает ни то, ни другое — падаем с понятным текстом, а не с таймаутом.

Требуется пакет aiohttp-socks: aiogram использует его для любого прокси.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from aiogram import Bot
from aiogram.client.default import DefaultBotProperties
from aiogram.client.session.aiohttp import AiohttpSession

logger = logging.getLogger(__name__)

DEFAULT_PROBE_TIMEOUT = 8.0


@dataclass
class TgAccess:
    """Результат подключения: готовый бот и способ, которым он ходит в Telegram."""

    bot: Bot
    mode: str  # "proxy" | "direct"
    proxy: str | None = None

    def describe(self) -> str:
        if self.mode == "proxy":
            return f"через прокси {self.proxy}"
        return "напрямую"


def normalize_proxy(proxy_url: str | None) -> str | None:
    """Пустая строка и пробелы означают «прокси не нужен»."""
    value = (proxy_url or "").strip()
    return value or None


def _describe(exc: Exception) -> str:
    """Текст ошибки; у таймаутов он пустой — тогда показываем тип."""
    text = str(exc).strip()
    return text or type(exc).__name__


async def _probe(bot: Bot, timeout: float) -> None:
    """Проверка связи: getMe с ограничением по времени."""
    await asyncio.wait_for(bot.get_me(), timeout=timeout)


async def _close_quietly(bot: Bot) -> None:
    try:
        await bot.session.close()
    except Exception:  # noqa: BLE001
        logger.debug("не удалось закрыть сессию", exc_info=True)


async def create_bot(
    token: str,
    proxy_url: str | None = "",
    probe_timeout: float = DEFAULT_PROBE_TIMEOUT,
    allow_direct_fallback: bool = True,
) -> TgAccess:
    """Создать бота и проверить, что Telegram отвечает.

    proxy_url: адрес вида http://127.0.0.1:8118 или пусто.
    allow_direct_fallback: пробовать ли прямое соединение, если прокси не работает.
    """
    if not token or not token.strip():
        raise ValueError("не задан BOT_TOKEN")

    proxy = normalize_proxy(proxy_url)
    problems: list[str] = []

    if proxy:
        session = AiohttpSession(proxy=proxy)
        bot = Bot(token, session=session, default=DefaultBotProperties())
        try:
            await _probe(bot, probe_timeout)
            logger.info("Telegram доступен через прокси %s", proxy)
            return TgAccess(bot=bot, mode="proxy", proxy=proxy)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"прокси {proxy}: {_describe(exc)}")
            logger.warning("прокси не сработал (%s), пробую напрямую", exc)
            await _close_quietly(bot)
            if not allow_direct_fallback:
                raise RuntimeError("Telegram недоступен: " + "; ".join(problems)) from exc

    bot = Bot(token, default=DefaultBotProperties())
    try:
        await _probe(bot, probe_timeout)
        logger.info("Telegram доступен напрямую%s", "" if proxy else " (прокси не задан)")
        return TgAccess(bot=bot, mode="direct", proxy=None)
    except Exception as exc:  # noqa: BLE001
        problems.append(f"напрямую: {_describe(exc)}")
        await _close_quietly(bot)
        hint = (
            "Telegram недоступен. Проверьте PROXY_URL (например http://127.0.0.1:8118) "
            "или включите VPN. Подробности: "
        )
        raise RuntimeError(hint + "; ".join(problems)) from exc
