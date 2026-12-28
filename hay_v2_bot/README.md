# Бот v2: поиск по своим данным (VPg07)

Вторая версия Telegram-бота из VPg06 на **Haystack-пайплайнах** и **Docling**: пользователь
присылает PDF/DOCX/TXT/MD, бот разбирает файл, режет на чанки, сохраняет в Pinecone и потом
отвечает на вопросы по содержимому документов. Память о пользователе и инструменты
(кошки, собака, погода) сохранены.

## Структура

```
hay_v2_bot/
├── main.py                  точка входа
├── config.py                настройки из ../.env (или ./.env), телеметрия и HF_HOME
├── agent.py                 Haystack Agent: промпт, инструменты, документы, память
├── tg_access.py             прокси/напрямую для Telegram
├── components/
│   ├── documents.py         Docling → Haystack Document (PDF/DOCX), чтение TXT/MD
│   ├── pinecone_store.py    PineconeWriter / PineconeRetriever (@component)
│   ├── pinecone_manager.py  работа с Pinecone (из VPg05/VPg06)
│   ├── context.py           метаданные, /memory, /documents, [IMAGE], резюме
│   └── tools.py             @tool: кошки, собака, погода
├── pipelines/
│   ├── ingestion.py         loader → splitter → embedder → writer
│   └── generation.py        query_embedder → retriever → answer_builder
├── bot/telegram_bot.py      aiogram: текст, фото, файлы, команды
├── tests/                   37 тестов без сети
├── samples/                 turkey-notes.docx, egypt-memo.pdf (в VPg07/samples)
├── requirements.txt, pyproject.toml
└── README.md, ARCHITECTURE.md
```

Запуск из папки `VPg07`: `.venv\Scripts\activate.bat`, затем `cd hay_v2_bot` и `python main.py`.

## Установка

```cmd
cd "C:\Users\Working hard\Documents\Zerocoder\VPg07"
py -m venv .venv
.venv\Scripts\activate.bat
pip install -r hay_v2_bot\requirements.txt
copy .env.example .env
cd hay_v2_bot
python main.py
```

Docling тянет torch (~ГБ). Модели Docling скачиваются при первом разборе PDF в `VPg07/.cache/huggingface`
(папка в `.gitignore`; путь задаётся через `HF_HOME` в `config.py`).

## Что проверено на живых данных

### Загрузка файлов (ingestion_pipeline)

| Файл | Чанков | Символов | Резюме |
|---|---|---|---|
| `turkey-notes.docx` | 1 | 402 | «Файл содержит заметки о туристических особенностях поездки в Турцию в июле.» |
| `egypt-memo.pdf` | 1 | 106 | «Файл содержит памятку для туристов о лучших сезонах для отдыха в Египте.» |

### Вопросы по документам (generation_pipeline)

| Вопрос | Ответ | Источники |
|---|---|---|
| «Когда лучше ехать в Египет и что там с визой?» | «Лучший сезон — с октября по апрель… Визу оформляют по прилёту…» | `egypt-memo.pdf` 0.627, `turkey-notes.docx` 0.374 |
| «Какие курорты есть в Турции?» | «Анталья, Бодрум, Мармарис, Фетхие и Кушадасы» | `turkey-notes.docx` 0.541, `egypt-memo.pdf` 0.198 |

Документы разных пользователей не смешиваются: запрос от чужого `user_id` возвращает 0 источников.

## Команды бота

`/start`, `/help`, `/memory`, `/documents`, `/reset` (или `/clear` — удаляет память и документы пользователя).
Файлы: PDF, DOCX, TXT, MD (лимит 20 МБ). После загрузки:
«Файл получен. Запускаю анализ и сохранение…» → «Готово. Я изучил этот файл, теперь можем его обсудить.» → резюме одним предложением.

## Тесты

```
cd hay_v2_bot
pytest
```

37 тестов: загрузка TXT/MD и mock Docling, компоненты записи/чтения чанков (id, метаданные,
фильтр по user_id), структура пайплайнов, AnswerBuilder, промпт с документами и памятью,
метаданные без имён, разбор `[IMAGE]`, резюме, менеджер памяти.

## Особенности

- **Haystack 3.6**: `Pipeline`, `@component`, `OpenAIDocumentEmbedder`/`OpenAITextEmbedder`
  (эмбеддинги только через ProxyAPI, без локальных моделей), `DocumentSplitter` (split_by="word":
  с "sentence" нужен nltk с загрузкой данных — лишняя зависимость).
- **Память и документы — два namespace**: `assistant` (фразы пользователя) и `docs` (чанки документов);
  всё с фильтром по `user_id`.
- **Повторная загрузка файла** удаляет старые чанки этого файла (`delete_by_filter`) и пишет заново —
  дублей нет.
- **Системный промпт с документами/памятью**: Haystack `Agent` хранит `system_prompt` при создании,
  поэтому в `run_agent` агент клонируется: `agent.clone(system_prompt=prompt)` (без этого документы
  и память в промпт не попадали — было поймано на живом прогоне).
- **Телеметрия выключена** (`HAYSTACK_TELEMETRY_ENABLED=false` в `config.py` до импорта haystack;
  в тестах — через `conftest.py`).
- **Отдельный `samples/`**: два тестовых документа, на которых проверялись сценарии.

## Ограничения

- OCR сканов и распознавание картинок/формул Docling не включены (базовый текстовый разбор);
- один файл за раз;
- модель отвечает по top-3 чанкам (порог не отсекается, качество зависит от документа);
- деплой на VPS не входит.