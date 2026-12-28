# Архитектура бота v2

## Схема

```
                 ┌────────────── ingestion_pipeline ──────────────┐
 файл ── loader ──► splitter ──► embedder ──► writer ──► Pinecone (namespace docs)
 (PDF/DOCX/TXT/MD)  Docling     DocumentSplitter  OpenAIDocumentEmbedder   PineconeWriter
                     │
                     └─► loader.documents → полный текст для резюме

 сообщение ──► generation_pipeline
   query_embedder ──► retriever ──► answer_builder
   OpenAITextEmbedder   PineconeRetriever    агент Haystack (инструменты + память + документы)
                        (top-3, user_id)      └─► answer, sources, tool_calls
```

## Компоненты

| Компонент | Вход → выход | Что делает |
|---|---|---|
| `DocumentLoader` (`components/documents.py`) | `path, filename, user_id` → `documents` | TXT/MD — читает напрямую; PDF/DOCX — Docling `DocumentConverter` → markdown → `Document` |
| `DocumentSplitter` (Haystack) | `documents` → `documents` | чанки по 100 слов, перекрытие 15 |
| `OpenAIDocumentEmbedder` (Haystack) | `documents` → `documents` с `embedding` | эмбеддинги через ProxyAPI `/v1/embeddings` |
| `PineconeWriter` | `documents, user_id, filename` → `written` | удаляет старые чанки файла, пишет `u{uid}-doc-{hash}-c{n}` с метаданными |
| `OpenAITextEmbedder` (Haystack) | `text` → `embedding` | вектор вопроса |
| `PineconeRetriever` | `query_embedding, user_id` → `documents` | поиск по `docs`, `filter={"user_id": uid}`, top-3 |
| `AnswerBuilder` | `question, documents, memories` → `answer, sources, tool_calls` | вызывает `agent.run_agent` с клонированным промптом |

## Настройки (`.env` в корне VPg07)

| Переменная | По умолчанию | Смысл |
|---|---|---|
| `PINECONE_NAMESPACE` | `assistant` | память о пользователе |
| `PINECONE_DOCS_NAMESPACE` | `docs` | чанки документов |
| `CHUNK_LENGTH` / `CHUNK_OVERLAP` | 100 / 15 | размер чанка в словах |
| `DOCS_TOP_K` | 3 | сколько чанков доставать |
| `MAX_FILE_MB` | 20 | лимит файла |
| `SIMILARITY_THRESHOLD` | 0.65 | порог дубликатов памяти |

## Решения

- **Свои компоненты для Pinecone** вместо `pinecone-haystack`: интеграция не установлена, а наш
  `PineconeManager` уже проверен в VPg05–VPg06 (косинусный фильтр, user_id-фильтр).
- **Чанки документов пишутся без cosine-дедупликации** (`check_similarity=False`): чанки — части
  одного документа, «схлопывать» их нельзя. Дедупликация осталась для памяти пользователя.
- **`split_by="word"`**, потому что `sentence` требует nltk и загрузки данных.
- **Резюме** — отдельный вызов chat completions по полному тексту (из выхода `loader` через
  `include_outputs_from={"loader"}`).
- **Документы не смешиваются между пользователями**: фильтр `user_id` в retriever, префикс `u{uid}-doc-`
  в id, `/documents` и `/reset` работают в `docs`-namespace.
- **`HF_HOME`** указывает в `VPg07/.cache/huggingface`: модели Docling не пишутся в профиль
  пользователя (и не попадают в репозиторий — `.cache/` в `.gitignore`).