# Эмерджентный вопрос из волны + ожидание ответа (задачи #1–5)

> Дизайн-док (Igor + Claude, 2026-06-16). Кластер из 5 связанных задач вокруг GAP'а:
> вопрос всплывает из волны (не LLM) → ожидание ответа → проактивность → необычные
> вопросы → оторванность от мира. Основа: переиспользовать Zeigarnik (open loops) +
> spontaneous (всплывание) + dialog-RPE (ожидание), НЕ новый `question_module`.

## Диагностика #3 — что УЖЕ есть

Проактивные каналы (`api/runtime.py` tick loop): **spontaneous** (z-outlier state-резонанс,
PURE WAVE) · **inner_voice** (DMN, focus-gated, LLM, `rag_top_k=0`) · **greeting** (arrival
после absence → `maybe_probe`) · **proactive find** (`maybe_voice_finding`) · **self-goals** ·
**morning briefing** (волна/шаблон) · **analogy probe** (камертон).

**dialog-RPE РАБОТАЕТ (#2 уже подключён):** речь = prediction; `_compute_dialog_rpe` =
`circular_similarity(ответ_пользователя, последняя_речь)`; age-gate 300с; `_apply_dialog_feedback`
→ 5HT↑(понял)/NE↑(промах)/LTP. Probe: резонанс 0.93 > off-topic 0.89, 5HT 0.50→0.52, stale→None.

⊙ **Но живьём (self-сервер, idle 96с, no user) → 0 эмиссий.** focus=None (diffuse → inner voice
молчит), spontaneous требует резкого z-outlier (редко на стабильном idle), остальные сильно gated.
**Механика инициации есть, «драйва к вопросу» нет.** Примитива `open_question` нет.

## #1 — Вопрос ВСПЛЫВАЕТ из волны (LLM не сочиняет)

GAP = high novelty + failed self-resolution (recall пустой) + user-relevance. Когда субстрат
встречает то, что не может разрешить своими силами про пользователя — это незакрытый цикл.

- **Создать `open_question` узел** на gap: graph-узел (`kind='open_question'`), Zeigarnik-заряд
  α=β=1 (frontier = max variance, тянет реактивацию), auto-embedded (в scout/RAG). Хранит САМ gap
  (что непонятно + его felt-окраска), не готовую формулировку.
- **Всплывает** тем же путём, что воспоминание: spontaneous (z-outlier) / scout-резонанс. Open
  loop с зарядом тянет. LLM только **вербализует всплывший gap** как вопрос (как `listen_reply`
  вербализует резонанс) — *что* спросить пришло из волны, не выдумано.
- Литмус: переиспользуем Zeigarnik (`goals.py` open loops) + spontaneous. Не новый модуль.

## #2 — Ожидание ответа

- Вербализованный вопрос → `_track_response_for_dialog_rpe` (уже есть). open_question = prediction.
- Ответ резонирует → close loop (`bayes_update(LOOP_CLOSE_STRENGTH)`, discharge) + RPE+ → 5HT.
- Не ответили (age 300с) → prediction expires, НО заряд open_question держится (Zeigarnik tension)
  → всплывает снова при высокой неопределённости → **переспрос** (переформулировка через wave_walk,
  не повтор). Escalation: ~3 раза → отпустить (close, низкий RPE). Cooldown растёт с каждым разом.

## #4 — Необычные вопросы

«Я включил запись» → «зачем записываешь?». GAP из ДЕЙСТВИЯ пользователя + felt-окраска
(запись → настороженность / негативный felt). Тот же механизм: входное событие непонятно (зачем)
+ его felt-тон → open_question. Не шаблон — gap из конкретного входа и того, как он лёг по felt.

## #5 — Оторванность от мира

При пустом grounding (нет recall + high novelty) LLM «generates freely, grounded only in system
prompt» = выдумывает (оторванно). Биологически: gap → **не выдумывать** → честность «не знаю»
ИЛИ вопрос (#1).

- **Связь с #1**: пустой grounding + user-relevance → вместо свободной генерации → open_question
  (любопытство о gap). Оторванность и вопрос — две стороны одного gap'а.
- **Когда не про вопрос** (general talk): не сужать top_k вслепую (Explore: high novelty уже
  эскалирует в `hybrid_think`). Правильнее — честный сигнал «нет опоры» в prompt + опора на
  felt/state (что СЕЙЧАС реально), а не на выдуманное содержание. LLM должен признавать пустоту,
  не заполнять её уверенной выдумкой.

## Порядок (выбран Igor: #3 первой = диагностика — СДЕЛАНО)

1. ~~#3 диагностика~~ — done (выше).
2. **#1 ядро** — gap-детект → `open_question` узел (Zeigarnik) → проба, что всплывает по
   резонансу БЕЗ LLM. Доказать механику прежде вербализации/переспроса.
3. #2 ожидание — связать open_question с dialog-RPE + charge/discharge + переспрос.
4. #4 необычные — gap из действия+felt.
5. #5 оторванность — честность grounding + опора на состояние.
