# Roadmap

> 🗺 **Status (2026-05-12):** baddle-v2 strip Phase 1-5 landed (commit
> 21598c2 → 7360678). 568 tests passing 37s, ~15k LOC Python + ~1.3k JS/CSS.
> Goals → predictive primitives, curiosity unified, wave replay added,
> tasks/briefings/activity/mode_blender dropped. Substrate continuously
> evolves; user observable in browser preview.

---

## 🎯 Прайм-директива

**`sync_error = d(model_prediction, user_action)`** — единственная метрика
ценности любого пункта. ≈ free energy F at equilibrium.

### Принцип: параметр с теоретической основой не выходит на переговоры

Если механика выводится из физической / биологической / математической модели
(Friston FEP, Hopfield/Ising, VAD, ВНС, SDT, нейрохимия) — она **остаётся** и
только калибруется на данных. Gate-решения («оставлять или убирать?») —
исключительно для ad-hoc механик.

---

## Active direction (next chunks)

### Phase 7 candidate: **Subtractive imagination paradigm**

Koenig-Robert, Pace, Pearson (2024, *Psych Review*) — мозг не генерирует
образы, а подавляет baseline noise до нужного контура. Top-down inhibition
signals sculpt activation pattern из spontaneous background activity.

Implementation tier:
1. **Local POC (cortical_resonator)** — flip Dale's law к 20E/80I, baseline
   высокая uniform-ноисс активность, top-down inhibition через input channels
   sculpts coherent slots. ~1-2 chunks. Reversible.
2. **Full inversion** — chem axes high-baseline, posteriors → inhibition pattern,
   Langevin gradient sign-flipped. Months. Defer до POC validates.

### Phase 8 candidate: **Char-level encoder (replace sentence-transformer)**

Pure-wave text encoding: char streams as phase deltas + online co-occurrence
SVD for semantic structure. 0 deps, emergent semantics, paradigm-fit.
Replaces 22MB pretrained dep. ~500 LOC re-architecture. Defer до Phase 7.

---

## Open architectural items

### Anchor stabilizer α=1 hack

`E(S) = -½uwu - bu + ½α||u||²` с α=1 — needed чтобы equilibrium bounded.
Не явно biological. Может стать ненужным если body phases properly Kuramoto-
bounded + chem/aux clamped.

### Posteriors / learning — real-data validation needed

- Real personal calibration через 1-2 нед daily use
- Sync_error EMA trend trackers (V1 had fast/slow EMA, V2 endpoint exists
  но trackers нет)

### HRV pipeline quality (real Polar data needed)

- **breath_phase noisy** — Hilbert-like signal на [0.15, 0.4]Hz band может быть
  noisy при real RR. Alternative: peak detection / low-pass.
- **typing_rate phase placeholder** — body[2] не extracted от keystrokes.

### Testing gaps

- **Real-LLM integration suite** — Tests use FakeGateway. Real API tests
  catch prompt format issues. ~3ч.
- **Path A E2E integration** — test_main_loop covers direct injection,
  не через real HRV simulator + tick chain.

### Migration / continuity

V1 → V2 personal data migration не landed. Required если хочешь preserve
старые posteriors/graph/phase_memory. Soul migration script ~3-4ч.

---

## Decisions (still relevant)

| Item | Decision | Re-trigger condition |
| --- | --- | --- |
| `chat_history.py` trim | **Не trim** — UI persistence complementary | Истории чата перегрузят UI/диск |
| EN i18n strategy | **Defer до B2C** — single-user RU production | Second EN user materializes |
| LLM integration tests | **Mocks adequate** для current pace | Mock-only miss настоящий regression |

---

## Backlog (post-strip features)

### Memory / Reasoning

- **Beta-prior consumers (CI к решениям)** — ActionGraph `ci_lower > 0.6`
  conservative gate вместо `confidence > 0.6`. ~2ч.
- **Daily PE expectation vs reality** — commitment → closure diff aggregated
  (Generator/PE tracking ready). ~3-5ч.
- **Dialog pivot detection** — embedding distance между messages. ~2ч.

### UX / Workflow

- **Insight viewer (⭐ list)** — UI tab для bookmarks (~2-3ч)
- **Дыхательный режим** — [breathing-mode.md](breathing-mode.md) spec (~5ч)

### Эмоциональная модель

- **Модель Рассела (Valence × Arousal, 2D)** — UI-карта над valence + aperture (~3-4ч)

### Tools / Desktop

- **Слой действий** (calendar/weather/web.search) — separate session когда use case
- **Desktop notifications** — pystray + plyer (~2-3ч)

### Long-term

- **Glutamate** — 6-я ось substrate (rgk-spec §4). После real HRV data.
- **Attention-weighted PE** — precision-weights per channel (classical Friston)
- **Wave consolidate intermittent** — low-rate replay каждые N ticks (not only REM)

---

## 🤔 Открытые архитектурные вопросы

### #1 PhaseMemory recall threshold

Default 0.92 — может быть слишком high (recall events rare). Real-world data покажет.

### #2 Path A breath_phase quality

Hilbert-style extraction может быть noisy. Real Polar data покажет signal quality.

### #3 PE-vector per axis (vs scalar magnitude)

Generator uses scalar `pe_magnitude`. PE-vector per axis даёт богаче info —
какая ось specifically failing predict. CounterWaveLayer уже uses max-deviated;
Generator не пускает PE-vector в Signal context.

### #4 Subtractive vs additive paradigm coexistence

Если subtractive POC works в cortical_resonator — должен ли chem/posteriors
тоже инвертироваться? Или layers могут coexist different paradigm (cortex
subtractive, basal ganglia additive — как реальный мозг)?

---

## Связь

- [breathing-mode.md](breathing-mode.md) — design spec
- [card-branching-design.md](card-branching-design.md) — v1 UI feature spec
- [wave-overlay-spec.md](wave-overlay-spec.md) — **mostly obviated** (см. file header)
- [docs/target-architecture.md](../docs/target-architecture.md) — v2 blueprint
- [docs/architecture-rules.md](../docs/architecture-rules.md) — 10 rules
- [docs/foundation.md](../docs/foundation.md) — почему проект existence
