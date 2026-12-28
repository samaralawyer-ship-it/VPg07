# ТЗ: поиск по своим данным — Haystack pipelines + Docling (VPg07)

Урок: «Кейс 3: Поиск по своим данным». Модуль 8, урок 7 из 12.
Версия 1.0. Вторая версия бота: модульная архитектура, пайплайны Haystack, обработка файлов
через Docling, поиск по загруженным документам.

## 1. Цель

Переделать бота из VPg06 в **модульную** версию (`hay_v2_bot`): логика разделена на компоненты
и пайплайны. Бот принимает файлы (PDF, DOCX), разбирает их через Docling, режет на чанки,
сохраняет в Pinecone и потом отвечает на вопросы с опорой на содержимое документов.
Все прежние возможности сохраняются: память о пользователе, инструменты (кошки, собака, погода).

## 2. Требования ДЗ и как закрываем

| требование ДЗ | как закрываем |
|---|---|
| Новая версия бота в отдельной директории, модульная архитектура: компоненты и пайплайны | `hay_v2_bot/`: `components/`, `pipelines/`, `bot/`, `main.py`, `README.md`, `ARCHITECTURE.md` |
| Интеграция Docling: полноценная обработка PDF, DOCX и др., анализ, разбиение на чанки | `components/documents.py`: `DocumentLoader` на Docling `DocumentConverter` → markdown → `Document`; чанки — Haystack `DocumentSplitter` |
| Сохранение структурированного контента в Pinecone | `components/pinecone_store.py`: writer/retriever; namespace `docs`, метаданные: `filename`, `chunk_index`, `page`, `user_id`, `text` |
| Резюме после загрузки файла | одно предложение от модели по тексту файла |
| Ответы на вопросы с учётом документов | `pipelines/generation.py`: query embedder → retriever по документам → агент (память + документы в системном промпте) |
| Скриншоты + репозиторий | README со сценариями, коммит, скриншоты по сценарию |

## 3. Стек

| Слой | Технология | Почему |
|---|---|---|
| Пайплайны | **Haystack 3.6**: `Pipeline`, `@component`, `Document` | тема урока |
| Эмбеддинги | Haystack `OpenAIDocumentEmbedder` / `OpenAITextEmbedder` с `api_base_url` | без локальных эмбеддингов, только через ProxyAPI |
| Разбиение | Haystack `DocumentSplitter` | готовый компонент вместо ручного чанкинга |
| Документы | **Docling 2.x** (`DocumentConverter`, `export_to_markdown`) | тема урока; PDF, DOCX |
| Векторная база | Pinecone 11 + наш `PineconeManager` | проверен в VPg05–VPg06; интеграционный пакет `pinecone-haystack` не нужен |
| Агент | Haystack `Agent` + `@tool` из VPg06 | кошки, собака, погода, память |
| Telegram | aiogram 3 + `tg_access.py` | прокси/напрямую |
| Модели | ProxyAPI `https://api.proxyapi.ru/v1`, `gpt-4o-mini`, `text-embedding-3-small` | единый адрес |
| Тесты | pytest | без сети, с подменой Docling/HTTP/Pinecone |

Риски и решения:

- **Docling тянет torch** (порядка гигабайта) и при первом разборе PDF скачивает модели.
  Ставим в проектный `.venv`; для `.md`/`.txt` Docling не нужен — читаем напрямую;
  для `.docx` работает лёгкий парсер Docling.
- **Телеметрия Haystack** — `HAYSTACK_TELEMETRY_ENABLED=false` выставляется до импорта (как в VPg06).
- **Локальные эмбеддинги запрещены** — `sentence-transformers` не используем; только `OpenAI*Embedder`
  с `api_base_url` и `Secret.from_token`.

## 4. Архитектура

```
VPg07/
├── ТЗ-VPg07-поиск-по-документам.md
├── .env, .env.example, .gitignore
├── requirements.txt
├── README.md
└── hay_v2_bot/
    ├── main.py                  точка входа бота
    ├── config.py                настройки из .env (+ выключение телеметрии)
    ├── agent.py                 Haystack Agent: инструменты, память, документы в промпте
    ├── bot/
    │   ├── __init__.py
    │   └── telegram_bot.py      aiogram: текст, фото, файлы, команды
    ├── components/
    │   ├── __init__.py
    │   ├── documents.py         Docling → Haystack Document; сборка чанков
    │   ├── pinecone_store.py    PineconeWriter / PineconeRetriever (@component)
    │   ├── context.py           память пользователя (из VPg06: PineconeManager)
    │   └── tools.py             @tool: кошки, собака, погода
    ├── pipelines/
    │   ├── __init__.py
    │   ├── ingestion.py         файл → Docling → splitter → embedder → Pinecone
    │   └── generation.py        вопрос → query embedder → retriever → агент → ответ
    ├── tests/
    ├── README.md
    └── ARCHITECTURE.md
```

Поток сообщения:

```
текст → память (assistant) + поиск по документам (docs) → системный промпт → агент → ответ
файл → «Файл получен…» → скачать → Docling → чанки → эмбеддинги → upsert (docs)
     → «Готово. Я изучил этот файл…» → резюме в одно предложение
```

## 5. Пайплайны Haystack

### ingestion_pipeline (`pipelines/ingestion.py`)

```
loader (custom: path + filename + user_id → [Document])
  → splitter (DocumentSplitter)
  → embedder (OpenAIDocumentEmbedder, text-embedding-3-small, api_base_url)
  → writer (PineconeWriter: upsert в namespace docs)
```

- `DocumentSplitter`: `split_by="sentence"` (или `"word"`), `split_length≈8` предложений
  (~600 символов), `split_overlap=1`; настройки вынести в `config.py`.
- Метаданные каждого чанка: `filename`, `chunk_index`, `page` (если Docling даёт страницы),
  `user_id`, `source="document"`, `text`.
- ID: `u{user_id}-doc-{hash(filename)}-c{chunk_index}` — повторная загрузка того же файла
  перезаписывает чанки, а не плодит дубли.
- Перезагрузка того же файла пользователем: старые чанки этого файла удалить перед записью.

### generation_pipeline (`pipelines/generation.py`)

```
query_embedder (OpenAITextEmbedder)
  → retriever (PineconeRetriever: top-3, filter {"user_id": uid}, namespace docs)
  → answer_builder (custom @component: документы + память + вопрос → агент → ответ)
```

- В системный промпт агента добавляются:
  - «Фрагменты документов:» `[1] … [2] …` со ссылкой на файл;
  - «Что пользователь рассказывал ранее:» из namespace `assistant` (как в VPg06);
  - правило: отвечать по фрагментам, если их нет — сказать об этом.
- Если документов нет — pipeline всё равно отвечает (агент с инструментами).
- Возвращает: `answer`, `documents` (источники: filename, chunk_index, score), `tool_calls`.

## 6. Бот (по требованиям урока)

Команды: `/start`, `/help`, `/memory`, `/reset` (и `/clear`), `/documents` (список загруженных файлов).

### Текстовое сообщение

1. поиск памяти пользователя (`assistant`) + поиск по документам (`docs`);
2. ответ агента с опорой на документы и память (инструменты доступны);
3. отправка ответа (при `[IMAGE]url[/IMAGE]` — фото с подписью);
4. сохраняется только текст пользователя (ответ агента не пишется).

### Файл (PDF, DOCX, TXT, MD)

1. Сообщение: «Файл получен. Запускаю анализ и сохранение. Это может занять немного времени…»
2. Скачать файл, определить тип (по расширению); лимит размера — 20 МБ, иначе отказ.
3. `ingestion_pipeline`: Docling → markdown → чанки → эмбеддинги → Pinecone (`docs`, filter `user_id`).
4. Сообщение: «Готово. Я изучил этот файл, теперь можем его обсудить.»
5. Резюме — **одно предложение** от модели по содержимому файла.
6. При ошибке Docling/загрузки — понятное сообщение, лог, файл не оставляет мусора.

### Фото

Как в VPg06: скачать → base64 → vision-описание.

## 7. Конфигурация `.env`

```
HAYSTACK_TELEMETRY_ENABLED=false

BOT_TOKEN=
PROXY_URL=http://127.0.0.1:8118
TG_PROXY_FALLBACK=1
TG_PROBE_TIMEOUT=8

PINECONE_API_KEY=
PINECONE_INDEX_NAME=memory-demo
PINECONE_NAMESPACE=assistant
PINECONE_DOCS_NAMESPACE=docs

OPENAI_API_KEY=
OPENAI_BASE_URL=https://api.proxyapi.ru/v1
OPENAI_CHAT_MODEL=gpt-4o-mini
VISION_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIM=1536

SIMILARITY_THRESHOLD=0.65
CHUNK_LENGTH=8
CHUNK_OVERLAP=1
DOCS_TOP_K=3
MAX_FILE_MB=20
LOG_LEVEL=INFO
```

## 8. Тесты

Без сети, с подменой:

- `documents.py`: `.md`/`.txt` читаются без Docling; mock Docling для PDF/DOCX; страницы и
  метаданные; пустой файл → понятная ошибка;
- `pinecone_store.py`: запись чанков (id с префиксом, метаданные), поиск с фильтром по `user_id`,
  перезапись того же файла;
- `pipelines`: граф собирается (компоненты соединены), запуск ingestion/generation с заглушками
  (fake store / fake embedder / fake agent);
- `agent.py`: системный промпт содержит блок документов и блок памяти;
- `bot`: метаданные пользователя без имён, разбор `[IMAGE]`, формирование сообщений «Файл получен…»,
  «Готово…», резюме.

## 9. Критерии приёмки

| № | Критерий | Как проверить |
|---|---|---|
| 1 | Модульная структура | `components/`, `pipelines/`, `bot/`, `main.py`, `README.md`, `ARCHITECTURE.md` |
| 2 | Ingestion pipeline собран | `python -c "from pipelines.ingestion import build_ingestion_pipeline"` |
| 3 | Generation pipeline собран | то же для generation |
| 4 | TXT/MD обрабатываются | загрузить `.txt` → «Готово…» + резюме |
| 5 | PDF обрабатывается Docling | загрузить PDF → чанки в Pinecone с `filename` |
| 6 | DOCX обрабатывается Docling | загрузить DOCX → чанки в Pinecone |
| 7 | Резюме в одно предложение | после загрузки файла |
| 8 | Вопрос по документу | «О чём файл?» → ответ по содержимому, источник filename |
| 9 | Данные пользователя не смешиваются | два user_id — поиск только своих документов |
| 10 | Память и инструменты работают | «факт о кошках», «погода», «что я говорил» |
| 11 | Повторная загрузка файла без дублей | загрузить файл дважды → чанки не удвоились |
| 12 | В память пишется только текст пользователя | `/memory` и Pinecone — только его фразы |
| 13 | Тесты | `pytest -q` |
| 14 | Секреты и телеметрия | `.env` не в репо; `HAYSTACK_TELEMETRY_ENABLED=false` |

## 10. Что не входит

- OCR сканов и распознавание формул/картинок (Docling умеет, но модели тяжёлые — базовый текстовый разбор);
- несколько файлов за раз, очередь загрузки;
- LangChain, Chroma — только Haystack и Pinecone;
- деплой на VPS.

## 11. Сдача

Репозиторий: `hay_v2_bot/` (код, тесты, README, ARCHITECTURE), требования, `.env.example`.
Скриншоты: загрузка PDF/DOCX (сообщения «Файл получен…», «Готово…», резюме), вопрос по документу,
`/documents`, `/memory`, лог с `action`.