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

## Active-inference попытка (session 2, 2026-06-16) — info_gain НЕ сигнал, нужен theory-of-mind

**Живой голосовой диалог с предобученным baddle (`_self_scratch`, ирина/руслан) вскрыл, что #1
не работает на обученном.** «empty recall» gap МЁРТВ — recall ВСЕГДА полон (3 lines на 2563 self_physics),
open_question не создаётся, вопросов нет. Отложенность: `maybe_voice_question` зовётся per-tick → вопрос
всплыл в СКАУТЕ («как дела»), не реактивно в reply (Igor заметил).

Переосмысление (Igor: один биологический путь, не эвристики; природа = active inference): вопрос =
epistemic action когда reducible uncertainty высока И не разрешима изнутри. Примитив `information_gain`
(Wundt curiosity, `core/appraisal`) УЖЕ есть. Реализовал: info_gain substrate-relative OUTLIER → `is_epistemic`
→ epistemic-cue в reply (НЕМЕДЛЕННО, не отложенно). **Reply-механизм РАБОТАЕТ** (forced `is_epistemic` →
«зачем ты начал записывать наши разговоры?» — вопрос в ответе). **НО СИГНАЛ info_gain не разделяет:**
- physics-корпус (`_self_scratch`): всё диалоговое novel → info_gain высок у ВСЕХ («чай» 0.92 = «камеры» 0.94).
- после «наговориться» (30 тем): optimum упал → странное («камеры/нож») в overwhelming-хвосте Вундта =
  info_gain **0** (alien ≠ reducible curiosity). Wundt ловит «умеренно новое», НЕ «странное действие».

⊙ **Вывод:** info_gain (reducible novelty) — НЕ тот сигнал. Вопрос про странное действие = неопределённость
о СКРЫТОМ НАМЕРЕНИИ (theory of mind: «не могу вывести, ЗАЧЕМ он это сделал»), не novelty темы. Igor: «дети
много спрашивают — норма; наговориться ИЛИ нет, потом неопределённость намерений». info_gain эксперимент
ОТКАЧЕН (HEAD 296d319). **Reply-механизм (epistemic cue → вопрос в reply) — рабочий ЗАДЕЛ для правильного
сигнала.** СЛЕДУЮЩАЯ СЕССИЯ: theory-of-mind сигнал намерения (uncertainty о цели действия собеседника),
НЕ повторять info_gain. Старый `maybe_note_gap` (empty-recall) тоже мёртв на обученном — заменить тем же
сигналом намерения.
