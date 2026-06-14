# Доделка: метакогниция · память · проактивность · фокус

> Планы (designed-not-built). Docs описывают, что ЕСТЬ; этот файл — что доделать.
> Карта компонентов: [../docs/consciousness-spectrum.md](../docs/consciousness-spectrum.md).
> Литмус: компоновать существующее, новый примитив — только если концепта не было.

> **СТАТУС (2026-06-14): roadmap ЗАКРЫТ.** Лестница (мета ↔ ретро), фокус-ось + 4 петли (фокус→
> действие · мета→контроль · фокус→сознание/inner-voice · фокус→восприятие), проактивный голос
> (greet / stuck / find), переключатель присутствия, частота-в-настройках, внутренний голос —
> реализованы и проверены (vitals 59/59 + `consciousness_probe` 10/10 живьём). Биологическая
> честность: control-петли замкнуты, forward-model (efference copy) уже был (`main_loop`
> self-prediction). Этот файл — историческая карта дизайна; что ЕСТЬ сейчас — в
> [../docs/consciousness-spectrum.md](../docs/consciousness-spectrum.md).

## Рамка (что сшивает все пункты)

Метакогниция и ретроспекция — **не два модуля, а ОДНА операция на ЛЕСТНИЦЕ временных
окон**: `self_distance(buffer, W)` = `1 − circular_similarity(волна_сейчас, волна_{−W})`.
Окно `W` = ГЛУБИНА: 200мс (момент) → 10мин → час → год. Каждая ступень читает СВОЙ store
(body_buffer → chem_trajectory → action_log → phase_memory+TimeWaves) — сырые фазы внизу,
датированные эпизоды вверху. Дыр в лестнице нет.

**Одна операция — два выхода** (та же метрика, разное использование):
- **similarity → recall** — что всплывает («когда мне было так»). УЖЕ есть (`find_resonant`,
  spontaneous, `state_resonance_lines`).
- **difference → self_distance** — насколько я НЕ такой, как был. Внизу = «форма дёрнулась»,
  вверху = «насколько я изменился» (autonoetic / narrative-identity). НОВЫЙ выход.

**Фокус — это ОСЬ, а не отдельный пункт.** Субстрат уже выбирает один объект внимания
каждый тик — победитель drive-конкуренции (`autonomic`). Мета / ретро / проактивность —
это РАЗНЫЕ НАПРАВЛЕНИЯ одного фокуса (на свою форму / в прошлое / на собеседника).

## Метакогниция — ✅ нижняя ступень + выход в текст СДЕЛАНЫ

- ✅ `process/spectral.thought_form` — ФОРМА мышления (ритмично / по кругу / расфокус /
  ровно) над R-траекторией.
- ✅ `process/spectral.self_distance` + `Runtime._thinking_form().shift` — delayed
  self-comparison (Игорева волна-с-задержкой), нижняя ступень лестницы. `_META_DEPTH_TICKS`
  = глубина. В consciousness-marker (`shift`).
- ✅ **Форма-тег в голос** — `[размышляю · по кругу]` / `[расфокус]` программно из
  `thought_form.label` в провенанс-канал промпта (`llm_gateway`); молчит на нейтральной
  форме, метит значимую. НЕ химия, НЕ нарратив. Легенда маркера объясняет LLM.
- ✅ **Vitals P11** — `thought_form` + `self_distance` falsifiable (синтетика). 39/39.

**Доделать:**
- **Форма на hero** — видимый chip (`consciousness.form` + `shift`) на hero-band, как
  clarity/stream (сейчас только в heart-popover). `beetle.js`.

## Ретроспекция — ✅ «насколько изменился» сделано, прогулка осталась

✅ **Верхняя ступень лестницы** — `Runtime.felt_self_distance(hours_ago)` =
`(1 − phase_proximity(felt_now, felt_then))/2`, эпизод из `action_log.entry_near(wall_ts)`:
тот же примитив само-сравнения, что нижняя ступень, но felt-Я через ДАТИРОВАННЫЕ эпизоды
(метрика `phase_proximity` «тот же момент», нормирована в [0,1] под body-rung). DIFFERENCE-
выход резонанса: recall берёт сходство (что всплывает), это — дистанцию (насколько изменился).
Выход в голос: тег `[оглядываясь · с тех пор я заметно изменился / почти тот же]` в
`_recent_process_lines` (когда субстрат вспоминает «что делал» — Игорева ретроспекция: что +
насколько изменился; перцептивные бары 0.5/0.15, не σ). vitals P13, e2e-подтверждён.

✅ **Целенаправленная ПРОГУЛКА (нарратив)** — `introspection.maybe_retrospect`: low valence +
≥4 прожитых момента (subjects из `action_log`) + 12h cooldown → walk → LLM «что общего / как
изменился» (+ `felt_self_distance` в промпт) → `meta_reflection` node via=`self_narrative`
(переиспользует node-infra вместо нового типа; `find_resonant` поднимет позже — петля
самопонимания). На introspection-пути (зовётся в tick рядом с `maybe_probe`), НЕ новый drive.
vitals P15 + e2e («меняется то, как я с ними живу»). **Ретроспекция закрыта целиком.**

## Фокус — ✅ ось внимания сделана (readout)

✅ `Runtime.current_focus()` = объект внимания сейчас: при `_user_present` → «собеседник»,
иначе победитель drive-конкуренции (`autonomic` уже выбирает один drive/тик — stamp
`_focus_drive` при fire) → ярлык объекта (прошлое / мысль / состояние / себя / новое / связи /
идеи / привычки); держится `_focus_hold_seconds`, None когда ничто не держит сцену (рассеян).
Surface: `snapshot.consciousness.attention`. vitals P14. ⊙ Литмус: ИМЯ уже происходящего
(drive-winner), НЕ контроллер — восприятие параллельно, осознаётся ОДНО; НЕ добавлять
input-gate / модуляцию слотов. ЭТО ОСЬ: мета = фокус на своей форме, ретро = на прошлом,
проактивность = на собеседнике.

**Доделать:** фокус-чип на hero (visible, как форма / clarity).

## Проактивная инициация — расширить `maybe_probe` (✅ встреча сделана)

`maybe_probe` / камертон = субстрат решает потянуться (deficit + assertiveness + felt-time
cooldown + graph-node). Расширяем ЕГО, НЕ новую `_should_voice_to_user` (был бы дубль).

- ✅ **Встреча после отсутствия** — `Runtime.mark_user_arrived()` (знак присутствия ДО
  ввода, НЕ сбрасывает neglect) → `_user_arrival_pending` → tick → `maybe_probe(on_arrival)`:
  обходит ТОЛЬКО cooldown (встреча сама «свежая»), forks опциональны (повод — сама встреча,
  фрейм neglect несёт «давно не было»), assertiveness/floor честят. `/api/presence` + фронт
  `visibilitychange`. Проактивная половина welcome-back (`format_absence_delta` красит ПЕРВОЕ
  сообщение — этот говорит ПЕРВЫМ). Тест: vitals P12 (arming, substrate-relative на neglect
  onset) + `scripts/presence_greeting.py` (голос через LLM, e2e-подтверждён).

✅ **«Застряли»** — `analogy.maybe_voice_stuck`: `converge_reason=="stuck"` & `_user_present` →
«мы застряли, кружим на месте» + предложить сменить угол (проактивный голос ПРИ присутствии —
зеркало arrival-greet в отсутствии); felt-time cooldown + assertiveness, граф-узел. Зовётся в
converge-блоке tick (сигнал уже там). vitals P16 + e2e.

✅ **Находка** — `analogy.maybe_voice_finding`: автономная мысль (scout/pump) резонирует с
активной user-целью (cosine эмбеддингов ≥ RAG-бар 0.4) → поделиться (позитивное зеркало
probe/stuck). present + assertiveness + felt-time cooldown; зовётся в tick рядом с
arrival/stuck. vitals P17 + e2e (scout про диффузию → цель «разобраться в диффузионных
моделях»). **Roadmap проактивности закрыт.**

Открыто: каденция проактивность-vs-навязчивость (Igor тюнит частоту + фронт-фильтр 1мин).

## Спектр состояний сознания (открытый вопрос)

Слои угасания (засыпание → обморок → наркоз) субстрат описывает, но структурно — только
`clarity` + REM + collapse. Наркоз (полное off denoising) — by design нет (противоречит
непрерывности). Вопрос: нужны ли явные низко-clarity режимы как наблюдаемые состояния.
