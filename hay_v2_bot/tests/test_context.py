"""Тесты контекста: метаданные, память, документы, картинка, резюме."""

from types import SimpleNamespace

from components.context import (
    build_user_metadata,
    extract_image,
    format_documents,
    format_memory,
    summary_messages,
)


def user(**kwargs):
    base = {"id": 42, "username": None, "first_name": None, "last_name": None}
    base.update(kwargs)
    return SimpleNamespace(**base)


def test_metadata_without_names():
    assert build_user_metadata(user()) == {"user_id": 42, "source": "telegram"}


def test_metadata_partial():
    meta = build_user_metadata(user(first_name="Олег"))
    assert "first_name" in meta
    assert "last_name" not in meta


def test_format_memory_empty():
    assert "пуста" in format_memory([])


def test_format_memory_entries():
    text = format_memory([{"text": "Хочу на Марс", "created_at": "2026-12-20T10:00:00+00:00"}])
    assert "Хочу на Марс" in text


def test_format_documents():
    assert "нет" in format_documents([]).lower()
    text = format_documents(["guide.pdf", "notes.md"])
    assert "Загружено документов: 2" in text
    assert "guide.pdf" in text


def test_extract_image():
    url, text = extract_image("[IMAGE]https://random.dog/a.jpg[/IMAGE]\nЭто мопс.")
    assert url == "https://random.dog/a.jpg"
    assert text == "Это мопс."


def test_extract_image_none():
    url, text = extract_image("Просто текст")
    assert url is None and text == "Просто текст"


def test_summary_messages_contains_filename_and_truncates():
    messages = summary_messages("guide.pdf", "а" * 9000)
    content = messages[1]["content"]
    assert "guide.pdf" in content
    assert "одно короткое предложение" in content
    assert len(content) < 9000