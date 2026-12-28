"""Haystack-агент: системный промпт, инструменты, память и документы.

Запуск проверки:
    python agent.py
"""

from __future__ import annotations

import logging
import sys

import httpx

# config первым: выставляет HAYSTACK_TELEMETRY_ENABLED до импорта haystack
from config import settings

from haystack.components.agents import Agent
from haystack.components.generators.chat import OpenAIChatGenerator
from haystack.dataclasses import ChatMessage
from haystack.utils import Secret

from components.context import summary_messages
from components.tools import get_cat_fact, get_dog_photo, get_weather

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "Ты персональный помощник в Telegram. Отвечай по-русски, коротко и дружелюбно: 2–6 предложений.\n"
    "У тебя есть инструменты, вызывай их, когда пользователь просит:\n"
    "- get_cat_fact — случайный факт о кошках;\n"
    "- get_weather(city) — текущая погода в городе (температура, ветер, состояние неба);\n"
    "- get_dog_photo — случайная фотография собаки: вернёт картинку и описание породы.\n"
    "Правила:\n"
    "1. Если в сообщении есть блок «Фрагменты документов» — отвечай по ним и указывай номера "
    "в квадратных скобках, например [1]. Если ответа в них нет — скажи об этом.\n"
    "2. Если есть блок «Что пользователь рассказывал ранее» — опирайся на него.\n"
    "3. Не выдумывай погоду, цены, даты и факты: бери из инструментов, документов или памяти.\n"
    "Не искажай смысл документа: если там сказано «визу оформляют по прилёту», так и передай.\n"
    "4. Если инструмент вернул строку с [IMAGE]…[/IMAGE] — сохрани маркер в ответе как есть.\n"
    "5. Если данных нет — так и скажи и задай уточняющий вопрос."
)


def build_documents_block(documents: list | None) -> str:
    """Строки «[1] файл: текст» для системного промпта."""
    lines = []
    for index, document in enumerate(documents or [], start=1):
        if isinstance(document, dict):
            text = document.get("text") or document.get("content") or ""
            meta = document.get("meta") or {}
        else:
            text = getattr(document, "content", "") or ""
            meta = getattr(document, "meta", None) or {}
        text = text.strip()
        if not text:
            continue
        filename = meta.get("filename") or "документ"
        lines.append(f"[{index}] {filename}: {text}")
    return "\n".join(lines)


def build_memory_block(memories: list[dict] | None) -> str:
    """Строки памяти для системного промпта."""
    lines = []
    for item in memories or []:
        text = (item.get("text") or "").strip()
        if not text:
            continue
        score = item.get("score")
        suffix = f" (сходство {score:.2f})" if isinstance(score, (int, float)) else ""
        lines.append(f"- {text}{suffix}")
    return "\n".join(lines)


def build_system_prompt(memories: list[dict] | None = None, documents: list | None = None) -> str:
    """Системный промпт + фрагменты документов + память."""
    prompt = SYSTEM_PROMPT
    docs_block = build_documents_block(documents)
    if docs_block:
        prompt += "\n\nФрагменты документов:\n" + docs_block
    memory_block = build_memory_block(memories)
    if memory_block:
        prompt += "\n\nЧто пользователь рассказывал ранее:\n" + memory_block
    return prompt


def build_agent(system_prompt: str | None = None, tools: list | None = None) -> Agent:
    """Собрать агента Haystack: генератор ProxyAPI + инструменты."""
    generator = OpenAIChatGenerator(
        model=settings.chat_model,
        api_key=Secret.from_token(settings.openai_api_key),
        api_base_url=settings.openai_base_url,
        generation_kwargs={"temperature": 0.2},
    )
    return Agent(
        chat_generator=generator,
        system_prompt=system_prompt or SYSTEM_PROMPT,
        tools=tools if tools is not None else [get_cat_fact, get_weather, get_dog_photo],
    )


def run_agent(
    question: str,
    memories: list[dict] | None = None,
    documents: list | None = None,
    agent: Agent | None = None,
) -> dict:
    """Один ход агента: вопрос → ответ + сведения о вызовах инструментов."""
    prompt = build_system_prompt(memories=memories, documents=documents)
    if agent is None:
        active = build_agent(prompt)
    elif prompt == SYSTEM_PROMPT:
        active = agent
    elif hasattr(agent, "clone"):
        # Haystack Agent: system_prompt задаётся при создании — клонируем с новым промптом
        active = agent.clone(system_prompt=prompt)
    else:
        active = build_agent(prompt)
    result = active.run(messages=[ChatMessage.from_user(question)])
    message = result.get("last_message")
    answer = getattr(message, "text", None)
    if not answer:
        messages = result.get("messages") or []
        answer = getattr(messages[-1], "text", "") if messages else ""
    return {
        "answer": (answer or "").strip(),
        "tool_calls": result.get("tool_call_counts") or {},
        "steps": result.get("step_count", 0),
        "exit_reason": result.get("exit_reason"),
    }


def summarize_document(filename: str, text: str) -> str:
    """Резюме документа в одно предложение (fallback — нейтральная фраза)."""
    payload = {
        "model": settings.chat_model,
        "temperature": 0.2,
        "max_tokens": 90,
        "messages": summary_messages(filename, text),
    }
    headers = {"Authorization": f"Bearer {settings.openai_api_key}"}
    try:
        response = httpx.post(
            f"{settings.openai_base_url}/chat/completions",
            json=payload,
            headers=headers,
            timeout=60,
        )
        if response.status_code == 200:
            data = response.json()
            content = (((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
            if content:
                return content
        logger.warning("резюме не получено: %s", response.status_code)
    except httpx.HTTPError as exc:
        logger.warning("резюме: сеть %s", exc)
    return f"Файл «{filename}» загружен и проиндексирован."


def main() -> int:
    print("=" * 78)
    print("HAYSTACK-АГЕНТ v2: проверка сборки")
    print("=" * 78)
    print(f"модель:        {settings.chat_model} ({settings.openai_base_url})")
    print(f"инструменты:   {', '.join(tool.name for tool in [get_cat_fact, get_weather, get_dog_photo])}")
    print(f"namespace:     {settings.pinecone_namespace} / docs: {settings.docs_namespace}")
    print(f"чанк:          {settings.chunk_length} слов, перекрытие {settings.chunk_overlap}")
    print(f"top_k по docs: {settings.docs_top_k}")
    print("\nописания инструментов:")
    for tool in (get_cat_fact, get_weather, get_dog_photo):
        print(f"  {tool.name}: {tool.description[:90]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())