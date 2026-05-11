# Roadmap

> 🗺 **Status (2026-05-11):** baddle-v2/ rewrite landed — 16 commits, 226 tests,
> ~4800 LOC. См. [target-architecture.md](../docs/target-architecture.md)
> blueprint + memory `project_v2_layer1_landed_20260511.md` для current
> architecture state.
>
> Этот roadmap содержит:
> - v2 polish (post-rewrite refinement)
> - v1 legacy items (reference / migration source)
> - Open architectural questions для v2

---

## 🎯 Прайм-директива

**`sync_error = d(model_prediction, user_action)`** — единственная метрика
ценности любого пункта. Под v2 inhibitory paradigm: sync_error = Baddle's
stabilization quality under current input ≈ free energy F at equilibrium.

### Принцип: параметр с теоретической основой не выходит на переговоры

Если механика выводится из физической / биологической / математической модели
(Friston FEP, Hopfield/Ising, VAD, ВНС, SDT, нейрохимия) — она **остаётся** и
только калибруется на данных. Gate-решения («оставлять или убирать?») —
исключительно для ad-hoc механик.

---

## v2 (post-rewrite) polish

### counter_wave application к substrate (~1-2ч)

Generator emits `counter_wave` Signal при sustained high PE. Consumer пока
**не applies** bias shift. Implementation: subscribe Dispatcher к
counter_wave signals → modify `substrate.posteriors[axis]` mean (temporary
shift в opposite direction, ~3-5 ticks).

Альтернативы: phase dynamics K perturbation, LLM probe question (через
Dispatcher → Graph → next chat).

### Real chat CLI demo (~30мин)

Wraps existing components (Substrate.fresh + TextEncoder + LLMGateway +
MainLoop) в interactive script. Нужен running LM Studio или OpenAI endpoint.

### Wave engine events → dispatcher auto-wiring (~30мин)

MainLoop emits wave events каждый tick; currently consumer должен manually
route к Dispatcher. Add `MainLoop(dispatcher=...)` constructor arg.

### Tuning real-world parameters (data-driven)

После 1-2 нед use baddle-v2:
- Mode Blender prompt fragments — observe LLM responses, refine wordings
- PhaseMemory `recall_min_similarity` (default 0.92) — empirical adjustment
- Generator `sustained_pe_threshold` — calibrate к actual PE distribution
- HRV Path A weighting в state.body

---

## v1 legacy (reference / migration)

### Soul migration script (v1 → v2)

Когда понадобится мigrate personal state:
- Export v1 graph.json + median_baddle.json + posteriors → JSON
- Map к v2 `Substrate.from_dict()` schema
- Bootstrap baddle-v2 с migrated soul

Не блокер — v2 can start fresh.

### v1 deferred items (cancel если v1 пойдёт в архив)

- `detect_evening_retro` расширить — v1 capacity polishing
- Forgotten-to-wire backends — Pattern viewer / Valence chart / Goal detail /
  Sensor lab / HRV setup wizard / 4F view (~7-12ч total)

---

## Decisions (still relevant)

| Item | Decision | Re-trigger condition |
| --- | --- | --- |
| `chat_history.py` trim | **Не trim** — UI persistence complementary с workspace | Истории чата перегрузят UI/диск |
| EN i18n strategy | **Defer до B2C** — single-user RU production | Second EN user materializes |
| LLM integration tests | **Mocks adequate** для current pace | Mock-only test miss настоящий regression |

---

## Backlog wishlist (v2 statuses)

13 items от 2026-05-11 paradigm-shift discussion:

| # | Item | Status |
|---|------|--------|
| 1 | Убрать метрики юзера, только baddle + влияние | ✅ paradigm-built-in (chem axes = impedance) |
| 2 | Прокинуть книгу в wave (обучить) | 🆕 future enhancement |
| 3 | NASA task load index | 🆕 future projection |
| 4 | Задачи на временной шкале вперёд | 🆕 future ActionGraph schema |
| 5 | Модель Изинга | ✅ Hopfield network = continuous Ising lattice |
| 6 | sync_error как скорость + направление | ✅ PE-vector в Generator |
| 7 | Не активации, а подавление (inhibition) | ✅ adopted в blueprint + Layer 1 |
| 8 | Фри режим = чат + контекст в нейросеть | ✅ LLMGateway.chat (state prefix + RAG) |
| 9 | HRV → осцилляторы напрямую | ✅ Path A wired (hrv_phase → state.body) |
| 10 | HRV aggregate для юзера | 🆕 future UI |
| 11 | Почему много волновых файликов? | ✅ Single soul.json (atomic) |
| 12 | Человек не основа, baddle живёт сам | ✅ reinforced; one Hopfield substrate |
| 13 | Строить план по задачам утро/вечер | 🆕 future application |

---

## Backlog (post-v2 features)

### Memory / Reasoning

- **Beta-prior consumers (CI к решениям)** — ActionGraph node `confidence_ci`
  conservative gate (`ci_lower > 0.6` вместо `confidence > 0.6`). ~2-3ч.
- **Прогностическая модель expectation vs reality** — daily PE
  (commitment → closure diff). Substrate готов (Generator/PE tracking). ~3-5ч.
- **Dialog pivot detection** — embedding distance между messages
  (TextEncoder existing). ~2ч.

### UX / Workflow

- **Task progress live tracking** (~2-3ч)
- **Future-scheduled tasks** — `start_after: ts` + conditional triggers (~3-6ч)
- **Insight viewer (⭐ list)** — UI tab для bookmarks (~2-3ч)
- **`plan.create_from_text`** — natural-language → plan-object (~2ч)
- **Constraint expansion через LLM** — synonyms (~1-2ч)
- **Snapshot-якорь узора при перерыве** — restore prompt после break (~3ч)
- **Дыхательный режим** — [breathing-mode.md](breathing-mode.md) spec (~5ч)

### Эмоциональная модель

- **Модель Рассела (Valence × Arousal, 2D)** — UI-карта над valence + aperture (~3-4ч)

### Tools / Desktop

- **Слой действий** (calendar/weather/web.search) — separate session когда use case
- **Desktop notifications** — pystray + plyer (~2-3ч)

### Long-term

- **Glutamate** — 6-я ось substrate (rgk-spec §4). После real HRV data
- **Attention-weighted PE** — precision-weights per channel (classical Friston)

---

## 🤔 Открытые архитектурные вопросы (v2)

### #1 counter_wave application semantics

Generator emits `counter_wave` Signal. Как consumer applies?
- **A:** Temporary bias shift opposite problematic axis (~3-5 ticks)
- **B:** Phase dynamics K perturbation (shake oscillator coupling)
- **C:** LLM probe question (route к chat через Dispatcher)

Решение: empirical pilot после accumulated PE patterns.

### #2 Mode Blender fragments tuning

Default fragments в `process/mode_blender.py` — placeholder. Refinement
требует real-chat data — какие wordings LLM лучше воспринимает.

### #3 PhaseMemory recall threshold

Default 0.92 — может быть слишком high (recall events rare). Real-world
data покажет.

### #4 Path A breath_phase quality

Hilbert-style extraction может быть noisy. Real Polar data покажет signal
quality. Если плохо — alternative (peak detection, low-pass filter).

### #5 PE-vector per axis (vs scalar magnitude)

Generator сейчас uses scalar `pe_magnitude`. PE-vector per axis даёт богаче
info — какая ось специфически failing predict. Может drive per-axis
counter_wave.

---

## Связь

- [breathing-mode.md](breathing-mode.md) — design spec, portable к v2
- [card-branching-design.md](card-branching-design.md) — v1 UI feature spec
- [audit-playbook.md](audit-playbook.md) — methodology, portable
- [wave-overlay-spec.md](wave-overlay-spec.md) — **mostly obviated under v2** (см. file header)
- [docs/target-architecture.md](../docs/target-architecture.md) — v2 blueprint
- [docs/architecture-rules.md](../docs/architecture-rules.md) — 10 rules
- [docs/foundation.md](../docs/foundation.md) — почему проект existence
