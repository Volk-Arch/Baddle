# Установка и запуск

## Требования

- Python 3.10+ (проверено на Python 3.14 + PyTorch CUDA)
- Рекомендуется GPU с ≥ 8 ГБ VRAM (на 16 ГБ VRAM WaveCore 10D `16 384 × 96` занимает ~1.4 ГБ рядом с локальной Qwen3-8B ~5 ГБ)
- `ffmpeg` в `PATH` — нужен для декодирования MP3/потоков **Радио** (`world/radio.py`) и сборки демо-видео
- Опционально: OpenAI-совместимый LLM endpoint (LM Studio, llama-server, Ollama, OpenAI и т.д.) — нужен для режима `speech_mode = "llm"`; в режимах `"phonemes"` (0-текстовые фонемы `MC_ph`) и `"wave"` (обратная кохлея `M_aud`) Baddle работает **без LLM**.

Baddle сам не загружает веса LLM — вся литературная генерация идёт через HTTP API. При первом запуске автоматически подхватывается готовый начитанный мозг `data/v2/baddle.baddle` (если присутствует), либо создаётся чистый `16 384 × 96` 10D квазикристалл.

---

## Установка

```bash
git clone https://github.com/Volk-Arch/Baddle
cd Baddle
pip install -r requirements.txt
```

---

## Настройка LLM endpoint

Нужен OpenAI-совместимый сервер. Самый простой вариант — **LM Studio**:

1. Скачай [LM Studio](https://lmstudio.ai)
2. В LM Studio зайди в **Discover** и загрузи модель, например `Qwen3-8B` (Q4_K_M)
3. Во вкладке **Local Server** нажми **Start Server**. URL обычно `http://localhost:1234`
4. Запусти Baddle, зайди в **Settings** и укажи:
   - `api_url`: `http://localhost:1234`
   - `model`: имя чат-модели из LM Studio (например `qwen/qwen3-8b`)
5. Рот — piper: положи `piper.exe` и один голос `*.onnx` в `%LOCALAPPDATA%/baddle_piper`
   (`piper/piper.exe` ⊕ `voices/ru_RU-irina-medium.onnx`; см. `speech/mouth.py`). Без рта
   субстрат не читает слов (рот учит ухо их звуку) и не говорит.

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

> **Рекомендация:** Qwen3-8B (Q4_K_M). Протестирована, работает стабильно.

---

## Запуск

```bash
python run.py                 # веб-интерфейс на http://localhost:5000
python run.py --port 8080     # другой порт
```

Как использовать → [README](README.md)

---

## Структура проекта

Пакет — раздел карты мозга, файл — орган: строение — [docs/README.md](docs/README.md), «Строение». В корне: `run.py` —
точка входа (Flask app из `api.app`), `requirements.txt` — зависимости, `scripts/` — приборы, каждый с вопросом и баром
(`docs/probes.md`), `docs/` — документация, `data/` — 🔒 gitignored связка (душа, органы, тело).

**При первом запуске** `data/` создаётся автоматически; связка субстрата пишется туда и в git не попадает.

---

## Устранение проблем

**"API not configured"** — открой Settings в UI, заполни api_url и model, сохрани.

**"Connection refused"** — проверь что LM Studio запущен и сервер включён
(Local Server → Start).

**Медленная генерация** — в LM Studio проверь GPU offload (все слои на GPU если
есть VRAM). Baddle на скорость не влияет — просто HTTP-клиент.
