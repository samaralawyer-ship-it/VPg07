"""Контекст пользователя: метаданные, формат памяти и документов, разбор ответа."""

from __future__ import annotations

import re

IMAGE_RE = re.compile(r"\[IMAGE\](https?://[^\s\]]+)\[/IMAGE\]")

SUPPORTED_DOC_EXTENSIONS = (".pdf", ".docx", ".txt", ".md", ".markdown")

FILE_RECEIVED_TEXT = "Файл получен. Запускаю анализ и сохранение. Это может занять немного времени…"
FILE_DONE_TEXT = "Готово. Я изучил этот файл, теперь можем его обсудить."
FILE_TOO_BIG_TEXT = "Файл слишком большой. Максимум — {mb} МБ."
FILE_FORMAT_TEXT = "Поддерживаются PDF, DOCX, TXT и MD."


def build_user_metadata(user) -> dict:
    """Метаданные из того, что реально есть у пользователя (Telegram может не отдать имя)."""
    meta = {"user_id": user.id, "source": "telegram"}
    if getattr(user, "username", None):
        meta["username"] = user.username
    if getattr(user, "first_name", None):
        meta["first_name"] = user.first_name
    if getattr(user, "last_name", None):
        meta["last_name"] = user.last_name
    return meta


def format_memory(entries: list[dict], limit: int = 5) -> str:
    """Текст для команды /memory."""
    if not entries:
        return "Память пуста. Напишите что-нибудь — я запомню."
    lines = []
    for item in entries[:limit]:
        text = (item.get("text") or "").strip().replace("\n", " ")
        if len(text) > 120:
            text = text[:120].rsplit(" ", 1)[0] + "…"
        created = item.get("created_at") or ""
        suffix = f" ({created[:10]})" if created else ""
        lines.append(f"• {text}{suffix}")
    return f"Запомнено записей: {len(entries)}. Последние:\n" + "\n".join(lines)


def format_documents(filenames: list[str]) -> str:
    """Текст для команды /documents."""
    if not filenames:
        return "Документов пока нет. Пришлите PDF, DOCX, TXT или MD — я изучу его."
    return f"Загружено документов: {len(filenames)}:\n" + "\n".join(f"• {name}" for name in filenames)


def extract_image(answer: str) -> tuple[str | None, str]:
    """Достать картинку из ответа агента: (url | None, текст без маркера)."""
    text = answer or ""
    match = IMAGE_RE.search(text)
    if not match:
        return None, text.strip()
    url = match.group(1)
    clean = IMAGE_RE.sub("", text)
    clean = re.sub(r"\n{3,}", "\n\n", clean).strip()
    return url, clean


def summary_messages(filename: str, text: str) -> list[dict]:
    """Сообщения для резюме документа в одно предложение."""
    clipped = (text or "").strip()
    if len(clipped) > 8000:
        clipped = clipped[:8000]
    return [
        {"role": "system", "content": "Ты кратко резюмируешь документы. Отвечай по-русски."},
        {
            "role": "user",
            "content": (
                f"Файл: {filename}\n\nСодержимое:\n{clipped}\n\n"
                "Сформулируй ровно одно короткое предложение: о чём этот файл. "
                "Без списков и вступительных слов."
            ),
        },
    ]