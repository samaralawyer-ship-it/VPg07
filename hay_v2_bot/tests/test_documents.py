"""Тесты загрузки документов: TXT/MD напрямую, PDF/DOCX через Docling (mock)."""

import pytest
from haystack import Document

import components.documents as documents
from components.documents import DocumentLoadError, DocumentLoader, load_document


def test_md_loads_directly(tmp_path):
    path = tmp_path / "notes.md"
    path.write_text("# Заголовок\n\nТекст про Турцию.", encoding="utf-8")
    docs = load_document(path, "notes.md", 42)
    assert docs[0].content.startswith("# Заголовок")
    assert docs[0].meta["filename"] == "notes.md"
    assert docs[0].meta["user_id"] == 42
    assert docs[0].meta["source"] == "document"


def test_empty_file_error(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("   ", encoding="utf-8")
    with pytest.raises(DocumentLoadError):
        load_document(path, "empty.txt", 1)


def test_unsupported_extension(tmp_path):
    path = tmp_path / "image.png"
    path.write_bytes(b"not a doc")
    with pytest.raises(DocumentLoadError):
        load_document(path, "image.png", 1)


def test_docling_used_for_pdf(tmp_path, monkeypatch):
    path = tmp_path / "doc.pdf"
    path.write_bytes(b"%PDF-1.4 stub")
    monkeypatch.setattr(
        documents,
        "load_docling",
        lambda p, f, u: [
            Document(
                content="# Doc\nText",
                meta={"filename": f, "user_id": u, "source": "document", "pages": 2, "page": 1},
            )
        ],
    )
    docs = load_document(path, "doc.pdf", 7)
    assert docs[0].content.startswith("# Doc")
    assert docs[0].meta["filename"] == "doc.pdf"


def test_loader_component(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("Привет мир", encoding="utf-8")
    result = DocumentLoader().run(path=str(path), filename="a.txt", user_id=5)
    assert result["documents"][0].meta["user_id"] == 5
    assert result["documents"][0].content == "Привет мир"