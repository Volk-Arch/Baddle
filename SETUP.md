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
3. Во вкладке **Local Server** нажми **Start Server**. URL обычно `http://localhost:1234`
4. Запусти Baddle, зайди в **Settings** и укажи:
   - `api_url`: `http://localhost:1234`
   - `api_model`: имя чат-модели из LM Studio (например `qwen/qwen3-8b`)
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

> **Рекомендация:** Qwen3-8B (Q4_K_M). Протестирована, работает стабильно с циклом generate→merge→elaborate→doubt.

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
├── api/                 # окно наружу: app.py + routes/ (разговор, чувства, связка, настройки)
├── house/               # дом: рантайм и миг, дверь чувств, кадр, связка, часы, законы дома, устройство
├── vision/              # зрение: оптика, сетчатка, стоячее поле, взгляд мига, двухолмие, взгляд сверху
├── hearing/             # слух: улитка, ухо, чей голос, слова, учитель меток
├── body/                # тело: своё движение, вестибуляр, мозжечок, рефлексы, акты, свидетели ближнего, путь
├── memory/              # память: поле мысли, ямы, гиппокамп (эпизоды), места, вещи, звук, ночь
├── chem/                # нейромодуляция: состояние, оседание, торможение, оценка входа, день
├── speech/              # речь: разговор, внутренний голос, язык, рот
├── world/               # мир: CARLA, кольцо, записи, стерео-камера
├── scripts/             # приборы — мерят организм снаружи, каждый с вопросом и баром (docs/probes.md)
├── data/                # 🔒 gitignored — связка (душа, органы, тело)
└── docs/                # документация
```

**При первом запуске** `data/` создаётся автоматически; runtime-состояние субстрата
(душа, граф, органы) пишется туда и в git не попадает.

---

## Устранение проблем

**"API not configured"** — открой Settings в UI, заполни api_url и api_model, сохрани.

**"Connection refused"** — проверь что LM Studio запущен и сервер включён
(Local Server → Start).

**Медленная генерация** — в LM Studio проверь GPU offload (все слои на GPU если
есть VRAM). Baddle на скорость не влияет — просто HTTP-клиент.
