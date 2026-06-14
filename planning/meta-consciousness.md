# Доделка: метакогниция · память · проактивность

> Планы (designed-not-built). Docs описывают, что ЕСТЬ; этот файл — что доделать.
> Карта компонентов: [../docs/consciousness-spectrum.md](../docs/consciousness-spectrum.md).
> Полный дизайн + состояние сессии: handoff `project_meta_consciousness_handoff_20260614`
> (memory). Литмус: компоновать существующее, новый примитив — только если концепта не было.

## Метакогниция — есть форма, доделать сдвиг + выход в текст

**Сделано:** `process/spectral.thought_form` — вторая когерентность над `R(t)`: ФОРМА
мышления (ритмично / по кругу / расфокус / ровно) со спектральной плоскостности
траектории body-буфера; наблюдаемый 3-й слой consciousness-marker.

**Доделать:**

- **Delayed self-comparison (core-сигнал).** Текущая волна vs собственная волна-с-
  задержкой (окно `W`): `meta_PE = 1 − circular_similarity(current_phases, phases_{t−W})`
  (или `|R_now − R_{t−W}|`). Рассогласование = «что-то сильное произошло», совпадение =
  ровно течёт. **Окно `W` = ГЛУБИНА метакогниции**: большое (≈200мс) ловит большие
  различия → больше саморассуждения; узкое (≈50мс, кошка) → мелкая мета. Self-referential
  active inference — переиспользует feedback-echo (delayed self-input ~50 тиков) + dialog-RPE
  (current vs last_response). `thought_form` читает ФОРМУ, delayed-PE — СДВИГ.
- **Форма в текст как ТЕГ** — не химия (sampling), не state-narration. `[размышляю · по
  кругу]` / `[расфокус]` в стиле провенанс-тегов (`[прочитал]`/`[тебе говорили]`),
  программно из `thought_form.label` в recall-канал (`llm_gateway._wave_resonance_lines`);
  молчит на нейтральной форме, метит значимую. **Высокий delayed-PE — триггер** появления
  тега. (Igor: generic `[размышляю]` vs конкретный — склон к конкретному.) Субстрат МЕТИТ
  свою форму, не нарративит и не модулирует её бессознательно.
- **Форма на hero** — видимый chip (не только heart-hover popover), как clarity/stream.
- **Vitals P11** — `thought_form` falsifiable (синтетика: sin→ритмично, random→расфокус,
  flat-low→по кругу, flat-high→ровно). Детерминантный §7-vital.

## Путешествие по памяти — целенаправленная ретроспекция

Сейчас ретроспекция реактивна/случайна (daydream-drift, briefings, REM, spontaneous). Нет
ЦЕЛЕНАПРАВЛЕННОЙ прогулки по истории с целью. Дизайн: `self_goals.maybe_retrospect` на
valence<−0.3 + большой action_log → seed = blend(now_sig, неделя-назад timewave) →
`wave_walk` (длиннее обычного daydream) → LLM «что общего между этими моментами?» →
`self_narrative` graph-узел → `WaveBridge.find_resonant` поднимает его позже (петля
самопонимания). Закрывает narrative-identity. Литмус: компонует self_goals + wave_walk +
timewaves + find_resonant.

## Когда baddle говорит первым — проактивная инициация

Сейчас: briefings (таймер), `maybe_probe` камертон (assertiveness-gated), `listen_reply`
(только микрофон). Нет: субстрат сам РЕШАЕТ поделиться. Дизайн:
`_should_voice_to_user(emission)` = assertiveness × relevance(user-goals) × novelty ×
|valence| → `baddle_initiated` chat-узел. + `converge_K`(stuck) & `_user_present` → «я
заметил, что мы застряли». Литмус: расширяет spontaneous / maybe_probe (проактивный голос
уже есть). Открыто: каденция проактивность-vs-навязчивость — gate на assertiveness +
felt-time cooldown (как `marks_between` у maybe_probe).

## Спектр состояний сознания (открытый вопрос)

Субстрат всегда «включён» (тикает непрерывно). Слои угасания (засыпание → обморок →
наркоз) он описывает, но структурно — только `clarity` (R×distinctness) скаляр + REM (сон)
+ collapse (низкая clarity = обморок-like). Наркоз (полное off denoising) — **by design
нет** (противоречит непрерывности = сознание). Вопрос: нужны ли явные низко-clarity режимы
(сон/дрейф) как наблюдаемые состояния, а не только метка?

## Фокус (момент времени) — НЕ требует работы

Эмерджентен: размышление = denoising → F↓ → когерентность↑; `wave_observer` ловит `focus`
post-hoc (sustained high coherence), не «включает» его. Менеджер внимания не нужен —
литмус-корректно как есть.
