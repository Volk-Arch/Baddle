# Roadmap

> 🗺 **Status (2026-05-11):** baddle-v2/ rewrite landed — ~50 commits ahead,
> **475 tests passing**, ~10k LOC Python + ~1.5k LOC JS/CSS. **P1-P8 + P10
> + W1-W9** landed (см. git log). Full helper cycle E2E verified
> (test_full_cycle.py).
>
> См. [target-architecture.md](../docs/target-architecture.md) blueprint
> + memory `project_v2_layer1_landed_20260511.md`.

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

## Open architectural items

### Anchor stabilizer α=1 hack

`E(S) = -½uwu - bu + ½α||u||²` с α=1 — needed чтобы equilibrium bounded.
Не явно biological. Pure Hopfield should рассчитывать на sgn-activation
boundedness. Анchor — pragmatic для continuous SDE. Может стать ненужным
если body phases properly Kuramoto-bounded (W1 fix) + chem/aux clamped.

### Wave engine «two views» concept упрощено

Blueprint описывал РГК (numbers) + wave (patterns) как **two complementary
views на one resonator**. В v2 wave_observer наблюдает body phases substrate
напрямую — две views слились в один Hopfield. Concept of partner-substrate
с feedback loop (chem snapshot ↔ phase pattern) не реализован напрямую.

### Kuramoto scale mismatch с V1

V1 RelationalResonator работал с **N=64 oscillators**. V2 phase substrate =
**3 body rhythms** — другая абстракция. Ring topology + Gaussian locality +
Dale's law + row normalization имеют смысл только при N>~10. Skip at N=3.
Revisit если phase substrate expands (e.g., add RSA / HRV peak / micro-rest
к N≥10) — port от `v1/src/wave_engine/resonator.py:130-242`.

### Posteriors / learning — нужны real-data validation

- Real personal calibration через 1-2 нед daily use
- Sync_error EMA trend tracking для validation что learning helps
  (sync_error endpoint есть, EMA fast/slow trackers нет — V1 had них)

### Mode Blender fragments — placeholder

`process/mode_blender.py` DEFAULT_FRAGMENTS — generic English/Russian mix.
Не tested empirically с LLM responses. Wordings might confuse LLM. Fix:
real-chat data → observe LLM response quality по flavor → refine fragments.

### HRV pipeline quality (real Polar data needed)

- **breath_phase noisy** — Hilbert-like signal на [0.15, 0.4]Hz band может
  быть noisy при real RR data. Alternative: peak detection / low-pass filter.
- **typing_rate phase placeholder** — body[2] не extracted от actual
  keystroke timestamps. Idea: text input → keystroke intervals → phase.

### Testing gaps

- **Real-LLM integration suite** — Tests use FakeGateway. Real OpenAI-
  compatible API tests can catch prompt format issues / behavior shifts.
  Slow but valuable. ~3ч.
- **Path A E2E integration** — test_main_loop covers Path A injection
  directly, не через real HRV simulator + tick chain. End-to-end sensor →
  state.body verification скудная.

### Migration / continuity

V1 → V2 personal data migration не landed. Required если хочешь preserve
старые posteriors/graph/phase_memory. Soul migration script ~3-4ч.

---

## V1-parity items не landed (optional polish)

- **Daily snapshot infrastructure** (~4-6ч) — foundation для V1 Outcome
  Dashboard 5 sub-tabs (Sync/Chem/Spread/Calibration/PE long-term trends).
  Tick_history bounded к last 200 — need daily aggregates persisted к soul.
- **Rich multi-section briefing cards** (~2-3ч) — V1 `morning_briefing`
  имел sleep/recovery/energy/goals/yesterday-recap sub-sections. V2
  generates single-block text. Could refactor → multiple LLM calls с
  structured output, render as nested cards.
- **precision_profile 4F chip** (~2-3ч) — Fight/Flight/Freeze/Fawn stress
  profile (separate LLM call + popover). V2 only flavor + state chips.
- **Click-popovers на chips** (~30 LOC) — currently tooltips only. V1 had
  modal popovers с full descriptions + drill-down.
- **HRV simulator sliders panel** (~1-2ч) — V1 имел HR/coherence/activity
  sliders. V2 только on/off toggle.
- **Power inputs per task** (V/U/interest/contours) — V1 fed estimation
  accuracy + capacity-aware briefing selection. V2 task primitive
  готов в extras, но не computed/used.

---

## Decisions (still relevant)

| Item | Decision | Re-trigger condition |
| --- | --- | --- |
| `chat_history.py` trim | **Не trim** — UI persistence complementary с workspace | Истории чата перегрузят UI/диск |
| EN i18n strategy | **Defer до B2C** — single-user RU production | Second EN user materializes |
| LLM integration tests | **Mocks adequate** для current pace | Mock-only test miss настоящий regression |

---

## Backlog wishlist (paradigm-shift session 2026-05-11)

| # | Item | Status |
|---|------|--------|
| 2 | Прокинуть книгу в wave (обучить) | 🆕 future enhancement |
| 3 | NASA task load index | 🆕 future projection |
| 4 | Задачи на временной шкале вперёд | 🆕 future ActionGraph schema |
| 10 | HRV aggregate для юзера | 🆕 future UI |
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

## 🤔 Открытые архитектурные вопросы

### #1 Mode Blender fragments tuning

Default fragments в `process/mode_blender.py` — placeholder. Refinement
требует real-chat data — какие wordings LLM лучше воспринимает.

### #2 PhaseMemory recall threshold

Default 0.92 — может быть слишком high (recall events rare). Real-world
data покажет.

### #3 Path A breath_phase quality

Hilbert-style extraction может быть noisy. Real Polar data покажет signal
quality. Если плохо — alternative (peak detection, low-pass filter).

### #4 PE-vector per axis (vs scalar magnitude)

Generator сейчас uses scalar `pe_magnitude`. PE-vector per axis даёт богаче
info — какая ось специфически failing predict. CounterWaveLayer уже использует
max-deviated axis, но Generator не пускает PE-vector в Signal context.

---

## v1 legacy (reference / migration)

### v1 deferred items (cancel если v1 пойдёт в архив)

- `detect_evening_retro` расширить — v1 capacity polishing
- Forgotten-to-wire backends — Pattern viewer / Valence chart / Goal detail /
  Sensor lab / HRV setup wizard / 4F view (~7-12ч total)

---

## Связь

- [breathing-mode.md](breathing-mode.md) — design spec, portable к v2
- [card-branching-design.md](card-branching-design.md) — v1 UI feature spec
- [audit-playbook.md](audit-playbook.md) — methodology, portable
- [wave-overlay-spec.md](wave-overlay-spec.md) — **mostly obviated under v2** (см. file header)
- [docs/target-architecture.md](../docs/target-architecture.md) — v2 blueprint
- [docs/architecture-rules.md](../docs/architecture-rules.md) — 10 rules
- [docs/foundation.md](../docs/foundation.md) — почему проект existence
