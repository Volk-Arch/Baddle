# Target Architecture — Чистая схема Baddle

> Целевая архитектура для **rewrite from scratch**. Не описание текущего
> кода (часто bloat'нутого случайным накоплением), а **blueprint**: какие
> primitives обязательно нужны, как они connect, что derived vs primary,
> какие flows реально доводят value до user.
>
> Это **не** документация что сейчас в коде. Это **что должно быть** после
> reset. Игорь использует как reference для clean rewrite.

---

## Three layers

```
USER (external) ──→ SUBSTRATE (Baddle resonator) ──→ OUTPUT (response + UI)
       ↑                                                       │
       └───────────────────────────────────────────────────────┘
                 feedback loop через interaction
```

Один резонатор Baddle (single-resonator paradigm). User — external. Wave engine + РГК = **two views на one object** (substrate). Output layer = что user видит/слышит.

---

## Layer 1 — Substrate (Baddle's resonator state)

**Two complementary views на one resonator** (per `docs/wave-paradigm.md`
§ Wave events ≠ Thresholds — empirically validated Phase 3 D pilot).

### View A — РГК (numbers, sustained state)

**Что хранит:** point estimates с explicit uncertainty.

```
5 chem axes posteriors (BaddleAxisPosterior each):
  gain (DA)        — engagement / motivation
  hyst (5HT)       — stability / smoothing
  aperture (NE)    — attention width / arousal
  plasticity (ACh) — learning rate / novelty
  damping (GABA)   — inhibition / capacity

Each axis = (mean, variance, evidence_count)

Plus single mode bit: R / C (resonance / counter-wave, hysteresis 0.15/0.08)
Plus balance() scalar = (DA·NE·ACh) / (5HT·GABA) — healthy corridor [0.5, 1.5]
Plus auxiliary axes: valence [-1,1], agency, burnout (как BaddleAxisPosterior)
Plus pressure layer: conflict / silence_press / imbalance_press (EMAs)
```

**Кто отвечает за updates:**
- Sensor observations (HRV, action, text) → `aggregate_multi_source` → Bayesian update per axis
- Median-baddle prior loaded once from `data/median_baddle.json`
- Posterior tightness grows с evidence (variance shrinks)

**Что projects (derived per tick, не stored):**
- `named_state` — nearest 8-region attractor (flow/stable/focus/explore/overload/apathy/burnout/insight)
- `capacity_zone` — green/yellow/red per контур (phys/affect/cogload)
- `frequency_regime` — long_wave/mixed/short_wave/flat
- `precision_profile` — 4F response + scales
- `sync_regime` — FLOW/REST/PROTECT/CONFESS (R/C × levels table)

### View B — Wave engine (patterns, change events)

**Что хранит:** distributed phase patterns в coupled oscillators.

```
WaveResonator:
  weights / posteriors — accumulated structure (~30-50 MB soul file)
                         determines resonance behavior
                         (chem axes posteriors + coupling matrix +
                          landscape topology + LoRA semantic adapter)
  short RAM buffer     — last few minutes raw inputs
                         не persisted

PhaseMemory:
  snapshots с фазами + metadata (kind, timestamp, ctx)
  Hebbian-style accumulation
  retrievable via phase coherence lookup

TimeWaves:
  circadian / ultradian / infradian oscillators
  wall-clock anchored
  pure functions of time

Multi-channel input:
  text / audio / video / HRV — each as phase channel
  32-channel max (8 axes × 4 modalities typical)
  multi-channel dissonance preserved (не collapsed в single average)
```

**Что emit'ит (3 event kinds):**
- `dissonance` — sudden coherence drop (channels conflict)
- `focus` — stability emerged just now
- `recall` — past pattern surfaced (auto-spontaneous через memory probe)

### Bridge (View A ↔ View B)

```
Wave engine                              РГК
   │                                      │
   │  feedback (chem snapshot)            │
   │  ←──────────────────────────────────│
   │                                      │
   │  emission (3 kinds) ─→ Dispatcher  │
   │                              │       │
   │                              ▼       │
   │                            workspace │
   │                                      │
   │  state_prefix (LLM context) ─────────│
   │  ←──────────────────────────────────│
```

**Single source of truth:** РГК chem axes posteriors (state vector). Wave engine produces ephemeral phase patterns + memory recall, feeds back chem updates через sensor observations.

**Wave engine не parallel substrate** — it's the **dynamics layer** that:
1. Reads chem state (input)
2. Runs coupled oscillator dynamics на phase channels
3. Detects phase events → emissions
4. Writes back updates через encoded sensor stream

РГК = state numbers. Wave engine = state dynamics + pattern memory. Not duplication.

---

## Layer 2 — Input channels (User → Substrate)

```
User streams                Path                          Updates
───────────                  ────                          ───────
Text message            →    sentence-transformer →       phase channels (8-dim)
                             encoder              →       РГК (via cognition)

HRV (Polar / sim)       →    coherence + RMSSD    →       hyst posterior (primary)
                             LF/HF + stress       →       aperture posterior
                                                          ne / damping axes

Actions (start/stop/    →    activity_log entry   →       personal_categories
done task)                                                contour distribution

Feedback (accept/       →    feedback channel     →       gain posterior
reject suggestion)                                         (Hebbian update via
                                                          attribute_action_outcome)

Time-of-day             →    TimeWaves            →       circadian / ultradian
                                                          phase channels
                                                          (autonomic)

Sensor stream entries   →    sensor_stream.push   →       wave engine RAM buffer
                                                          (event-based, raw HRV
                                                          not persisted)
```

**Принцип:** каждый input channel имеет **one path** к state update. Никаких parallel copies (одна activity = одна запись в activity_log = consumers reading from there).

---

## Layer 3 — Output (Substrate → User)

User reaches Baddle через 5 surfaces:

### 3a — Direct visualization (no decision layer)

**Single cone** — shape from `aperture` + `frequency_regime`, color from `named_state`. Pump T когда `cognitive_state == integration` ИЛИ `thinking == pump`. Valence orientation на apex Y.

**Capacity bars** — 3 контура зон через `project("capacity")`.

**Wave thoughts panel** — recent emissions list (kind/ts/ctx_summary).

**Neurochem panel** (Состояние tab) — 5 chem axes bars + named_state chip + Stress profile chip (click → 4F + scales detail).

### 3b — Threshold detectors (sustained-state pipeline)

```
Detectors (pure functions)
  21 detectors read substrate state every tick
       │
       ▼
  Signal candidates (type, urgency, content, expires_at, dedup_key)
       │
       ▼
  Dispatcher
    - throttle budget per dominant loop (R1/R2/B1/B3/B4)
    - push_muted gate (mode='C' OR balance > 1.5)
    - dedup / expires_at filter
       │
       ▼
  workspace.record_committed
       │
       ▼
  Emit как card / alert
       │
       ▼
  UI render в chat stream
```

**Detector сategories:**
- 3 state indicators (coherence_crit, physical_strain, distinct_anomaly)
- 4 simple (idle_too_long, silent_too_long, graph_novel, day_start)
- 5 medium (balance_zone, sync_regime, plan_coherence, focus_decay, surprise_threshold)
- 4 heavy (DMN runners, night_cycle, graph_pump)
- 5 analogy probes (curiosity, learning_edge, recovery_window, coherence_shift, valence_drop)

### 3c — Wave emissions (change-driven pipeline)

Wave engine emissions → Bridge → same Dispatcher path → emit as card.

Wave events answer **«что только что изменилось»**:
- `dissonance` → alert about phase mismatch
- `focus` → flow confirmation card
- `recall` → memory surfacing («помнишь когда…»)

Empirically validated complementary к threshold detectors (Phase 3 D pilot — wave events ≠ thresholds, 23% miss rate если drop-in replace).

### 3d — LLM context injection

```
state_prefix builder reads:
  - named_state (current 8-region label)
  - time-of-day (humanized circadian phase)
  - coherence (R level)
  - capacity zone (recovery/normal/heavy)
  - recent recall (last auto-spontaneous emission если <60s)
  - today consolidation summary

→ Short prefix string prepended к LLM system prompt
→ LLM generates response с substrate context injected
→ Response не «blind» к owner state
```

### 3e — Action graph (RAG retrieval)

User asks question → embedding query на action_graph nodes → relevant nodes retrieved by cosine similarity → fed к LLM как RAG context → response considers past actions/discussions.

---

## Layer 4 — Persistent storage

State что lives across sessions:

```
What persists                Where                          Why persists
─────────────────             ─────                          ────────────
РГК posteriors                data/baddle_state.json         Personal calibration
+ day_summary trim 30d                                       across sessions

Wave resonator weights        data/wave_state/default/       Soul file
+ PhaseMemory bounded         (~30-50 MB)                    portability

Action graph                  graphs/main/                   Memory across time
(nodes + edges + actions)

activity_log                  data/activity.jsonl            User timeline
(append-only, daily rolloff)                                 + cognitive_load
                                                             aggregation source

prime_directive snapshots     data/prime_directive.jsonl    Validation log
(hourly, EMA fast/slow)                                      (sync_error trend)

Sensor stream                 RAM only (event compression)   Raw RR never disk;
                              compressed events to disk      only events that
                                                             trigger state shift
```

**Принцип:** один поток данных → один storage path. Никаких parallel copies. Все consumers read from same file.

---

## Decision / dispatch layer

```
                        Signal candidates (от detectors + wave)
                                       │
                                       ▼
                            ┌─ Dispatcher ─┐
                            │              │
                Loop engine policy        Workspace
                (R1/R2/B1/B3/B4 weights)  (action_kind taxonomy)
                            │              │
                            └──────┬───────┘
                                   ▼
                              Emit card
                                   │
                                   ▼
                              UI render
```

**Loop engine** (5 stateless loops + lateral inhibition):
- R1_Flow — exploration mode
- R2_Stress — protective compensation
- B1_Homeostasis — baseline
- B3_Recovery — energy restoration
- B4_Calibration — sync_error feedback adaptation

Each loop has activation level. Dominant loop selects policy → policy modulates dispatcher (filter, tone, suggest mode, budget_mode, urgency_floor).

**Workspace** = STM scope before LTM crystallization. action_kind taxonomy classifies events. Cross-batch convergence per night cycle.

---

## Anti-bloat invariants

Что **must hold** для clean architecture:

### 1. Single primary owner per primitive

Каждое state primitive имеет **один owner**:
- chem axes posteriors → РГК
- phase patterns → wave engine
- nodes/edges → action graph
- activity events → activity_log

Никаких parallel state-containers. Если новое поле — расширяет existing primitive, не создаёт parallel.

### 2. Projections are derived, не stored

`capacity_zone`, `named_state`, `sync_regime`, `frequency_regime`, `precision_profile`, `balance()` — все **computed per tick from chem axes**, never persisted as separate fields.

### 3. One observable, one storage path

`activity_log` writes once. All consumers (cognitive_load aggregator, briefing_sleep, patterns detector, /assist/activity route) read from there. Никаких mirror writes.

### 4. Wired = consumed end-to-end

Output каждого module **must reach user-visible behavior** OR **feed gate that does**.

Stored-but-unread = doesn't ship. Wired-but-not-flowering = either finish wiring OR drop module.

Test: trace module output → consumer → consumer's consumer → ... → user-visible (cone/card/cone/LLM response/briefing section). Если chain ends в jsonl что nobody reads, OR UI chip user никогда clicks, OR metric никогда не surfaces — это **half-built** не **dead**. Решение: finish wiring (build the surface) OR drop.

### 5. One concept = one implementation

`sync_error` has **one formula**, **one source of truth**.
`balance()` has **one formula**, **one source**.
`gain` posterior has **one update path** (через `update_personal`).

Никаких parallel definitions. Если новое определение — это refactor существующего, не addition.

### 6. Math invariant under paradigm shift

Когда meaning shifts (e.g. «user state estimate» → «Baddle's own state»), **math stays**. Numbers те же, semantics новый.

---

## What this means для rewrite

### Start minimal — substrate first

1. **РГК primitive:** 5 chem axes posteriors + R/C mode + balance + projections
2. **Wave engine primitive:** coupled oscillators + TimeWaves + 3 emission kinds
3. **Bridge:** wave reads chem state, emits events, feeds back через sensors
4. **Storage:** баддл_state.json + wave_state/ + main graph + activity.jsonl

### Then output

5. **Single cone visualization** — direct projection rendering
6. **Detector pipeline (subset)** — 6-10 critical detectors, не 21 (drop low-fire probes)
7. **LLM context injection** — state_prefix builder
8. **Briefing sections (subset)** — 5-6 core sections, не 10+ (drop rarely-surfaced)

### Decision layer last

9. **Loop engine** — 5 loops + dispatcher policy
10. **Workspace** — STM scope + action_kind
11. **Action graph** — nodes/edges/RAG

### Анти-паттерны что НЕ переносить

- ❌ Parallel state containers (UserState class shim, Neurochem class, ProtectiveFreeze class — все уже dropped). Substrate single owner.
- ❌ Sync_error «user prediction vs reality» framing — это measure of Baddle's stabilization quality (one resonator).
- ❌ Cascade зеркал dual cone rendering — single cone visualizes Baddle's resonator state.
- ❌ Write-only logging без read consumer — либо surface метрику, либо drop log path.
- ❌ Probe detectors что 95% throttled — либо tune gates, либо drop detector.
- ❌ Half-built feature что accumulates data без surfacing path — finish wiring OR drop.

---

## Связь с существующими docs

- [wave-paradigm.md](wave-paradigm.md) — companion-not-mirror + single resonator philosophy
- [baddle-as-resonator.md](baddle-as-resonator.md) — overview для нового читателя (метафоры → understanding)
- [rgk-spec.md](rgk-spec.md) — формальная физическая модель РГК + testable claims
- [wave-engine.md](wave-engine.md) — wave engine architecture ingredients
- [architecture-rules.md](architecture-rules.md) — 10 rules + filter для new features
- [foundation.md](foundation.md) — почему проект существует
- [continuous-substrate.md](continuous-substrate.md) — Rule 9 personal posteriors implementation

Этот документ pulls them together в **target schema** для rewrite. Existing docs описывают concepts и current state; target-architecture.md = **что построить заново**.
