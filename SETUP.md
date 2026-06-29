# Установка и запуск

## Требования

- Python 3.10+
- OpenAI-совместимый LLM endpoint (локальный или удалённый)

Baddle сам не загружает модели — вся генерация через API. Это делает установку
тривиальной и позволяет использовать любой endpoint: LM Studio, llama-server,
Ollama, OpenAI, Groq, Together и т.д.

---

## Установка

```bash
git clone https://github.com/Volk-Arch/Baddle
cd Baddle
python setup.py        # установит flask + numpy
```

Или вручную:

```bash
pip install -r requirements.txt
```

---

## Настройка LLM endpoint

Нужен OpenAI-совместимый сервер. Самый простой вариант — **LM Studio**:

1. Скачай [LM Studio](https://lmstudio.ai)
2. В LM Studio зайди в **Discover** и загрузи модель, например `Qwen3-8B` (Q4_K_M)
3. Загрузи embedding-модель: `text-embedding-nomic-embed-text-v1.5`
4. Во вкладке **Local Server** нажми **Start Server**. URL обычно `http://localhost:1234`
5. Запусти Baddle, зайди в **Settings** и укажи:
   - `api_url`: `http://localhost:1234`
   - `api_model`: имя чат-модели из LM Studio (например `qwen/qwen3-8b`)
   - `embedding_model`: имя embedding-модели (если загружена)

### Альтернативные endpoints

| Endpoint | api_url |
|----------|---------|
| **LM Studio** | `http://localhost:1234` |
| **llama-server** | `http://localhost:8080` |
| **Ollama** (нужен `OLLAMA_MODELS` и OpenAI-режим) | `http://localhost:11434` |
| **OpenAI** | `https://api.openai.com` (+ `api_key`) |
| **Groq** | `https://api.groq.com/openai` (+ `api_key`) |

Для облачных — заполни `api_key`. Для локальных — не нужен.

### Выбор модели

**Чат-модели (GGUF для локального использования):**

| Модель | Размер (Q4) | Статус | Комментарий |
|--------|-------------|--------|-------------|
| **Qwen3-8B** | ~5 GB | ✅ протестирована | Основной выбор. Отлично следует коротким инструкциям, стабильная генерация |
| Qwen3.5-9B | ~6 GB | ⚠️ проблемы | Более "разговорчивая" — начинает рассуждать вместо выдачи идеи, эхоит промпт |
| Qwen3-14B | ~9 GB | не тестирована | Если хватает VRAM |
| Llama-3.1-8B | ~5 GB | не тестирована | Альтернатива Qwen |

> **Рекомендация:** Qwen3-8B (Q4_K_M). Протестирована, работает стабильно с циклом generate→merge→elaborate→doubt.

**Embedding-модель** (для графовых связей, SmartDC centroid, novelty check):

- `nomic-embed-text-v1.5` — 140 MB, быстрая, качественная
- `bge-large-en-v1.5` — 1.3 GB, лучше для английского
- Любой другой с поддержкой `/v1/embeddings`

---

## Запуск

```bash
python run.py                 # веб-интерфейс на http://localhost:5000
python run.py --port 8080     # другой порт
```

Браузер откроется автоматически.

Как использовать → [README](README.md)

---

## Структура проекта

```
baddle/
├── run.py               # точка входа (Flask app из api.app)
├── requirements.txt     # зависимости
├── api/                 # HTTP-слой: app.py + routes/ (чат, сенсоры, эмиссии…)
├── core/                # S1-субстрат: волна, химия, belief_core, phase_memory,
│                        #   cortical_resonator, suppression_posterior, felt_sense…
├── process/             # процессы над S1: режимы, open_question, chat, rem_cycle…
├── memory/              # символьный неокортекс (graph.py)
├── adapters/            # энкодеры входа (phase_text, phase_cochlear, polar…)
├── sensors/             # потоки сенсоров (HRV, keystroke)
├── scripts/             # пробы и health-чеки (substrate_vitals, clinical_probe…)
├── data/                # 🔒 gitignored — все runtime-данные (soul, граф, цели…)
└── docs/                # документация
```

**При первом запуске** `data/` создаётся автоматически; runtime-состояние субстрата
(soul-файл, граф, цели) пишется туда и в git не попадает.

---

## Устранение проблем

**"API not configured"** — открой Settings в UI, заполни api_url и api_model, сохрани.

**"Connection refused"** — проверь что LM Studio запущен и сервер включён
(Local Server → Start).

**Embeddings не работают** — нужна загруженная embedding-модель. В LM Studio:
Discover → поиск "embed" → Load. Потом в Settings укажи `embedding_model`.

**Медленная генерация** — в LM Studio проверь GPU offload (все слои на GPU если
есть VRAM). Baddle на скорость не влияет — просто HTTP-клиент.
