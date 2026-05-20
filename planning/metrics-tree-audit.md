# Metrics tree audit — primary state vs derived projections

> 2026-05-18 audit per Igor's request: «сгруппировать метрики — глобальные,
> от них проекции, для будущей сессии». Prep для metrics-tab redesign
> (Igor's pt #8).
>
> **STATUS: ACTED ON 2026-05-20 (todo-26).**
> - A — CONSOLIDATE: flat 28-field DETAIL split into 5 themed subtrees
>   (Posteriors / HRV state / Wave quality / Memory / Raw). 9 themed
>   groups total. `horizon` dropped от tree (redundant с horizon_state).
> - B — ADD: 6 projections landed (coupling_top_shifts · chem_trajectory_
>   bbox · phase_memory_stats · recent_recall_resonance · recent_thoughts
>   · auto_life_trajectory). New «Learning · motion» tree group.
> - C — sparklines per leaf: vitals + wave-quality fields render inline
>   SVG sparkline + min/max bounds от rolling history (pt #8 «не plain
>   числа»).
> Doc kept as structural reference (primary/derived classification).

---

## Primary state (source-of-truth)

Substrate's actual stored / measured values. Что substrate IS.

### Chem axes (5)
- `chem[0]` DA / gain — drive · reward · motivation
- `chem[1]` 5HT / hyst — confidence · stability · belief level
- `chem[2]` NE / aperture — arousal · attention width
- `chem[3]` ACh / plasticity — learning rate · openness
- `chem[4]` GABA / damping — inhibition · recovery

### Aux axes (3)
- `aux[0]` valence — chem-side affect (learned via chat_feedback)
- `aux[1]` agency — control sense (Mehrabian dominance)
- `aux[2]` burnout — depletion accumulator

### Body phases (3)
- `body[0]` breath_phase
- `body[1]` hr_phase
- `body[2]` typing_phase

### Wave-layer state
- `coherence_R` — Kuramoto order parameter over body + timewave phases
- `distinctness` — body phase spread metric
- `cortical_resonator.phases` (N=64) — cortical ring state

### Time carriers
- `timewaves.phases` (3) — circadian / ultradian / infradian phases
- `tick`, `ts` — substrate clock

### Posteriors (kernel banks per axis)
- 8 `SuppressionPosterior` instances (chem 5 + aux 3)
- Each: kernel_centres · kernel_weights · evidence_count · kernel_count

### Couplings matrix
- `w[i, j]` — Hopfield coupling weights (Hebbian-learned)
- Subset surfaced: DA-5HT · DA-NE · DA-valence · burnout-DA

### Autonomous-life scalars (Layers 2+3)
- `substrate.energy` — Layer 2 reservoir [0, 1]
- `substrate.valence` — Layer 3 AR(1) mood [-1, +1]
- `substrate.negative_rpe_streak` — frustration counter

### Logs / buffers
- `recent_events` — wave events (focus / dissonance / recall)
- `recent_interventions` — counter_wave signals
- `phase_memory.snapshots` — phase-text resonance store
- `graph.nodes` — episodic memory + thoughts
- `_recent_regime_changes` — sync_regime transitions
- `_tick_history` — rolling state buffer
- `_chem_trajectory` — chem state path (Wave 2 viz buffer)
- `antenna.observations` — long-period observer log

### Counters
- `cognition_load.system1/system2` — rolling window event counters
  (system2 user-only after Igor's 2026-05-18 split)
- `dispatcher_signals` count
- `text_encoder.total_chars` — char encoder corpus state

---

## Derived projections (functions of primary state)

What substrate's state LOOKS LIKE through various lenses. All pure
projections — `f(primary_state) → metric`.

### Chem-axis projections
- `balance = (DA·NE·ACh)/(5HT·GABA)` — global health corridor [0.5, 1.5]
- `named_state` + `named_state_proximities` — 8 fuzzy classes
  (flow/focus/overload/burnout/apathy/explore/stable/regroup)
- `activity_zone` — chem L1 norm bucket (rest/light/active/intense)
- `activity_zone_rich` — same + HRV coherence
- `aperture_radians` — cone width from chem
- `q_factor` — precision × coherence

### Posterior projections
- `posterior_confidence(axis)` — max kernel weight
- `precision_proximities` — 4F + syndromes (12 signatures)
- `four_f_response` — fight/flight/freeze/fawn (renormalised subset)
- `syndrome_proximities` — 8 mental-health signatures
- `precision_scales` — 4 bipolar scales

### HRV-derived
- `frequency_regime` — long_wave / short_wave / mixed / flat
- `frequency_proximities` — long_wave + short_wave levels
- `hrv_surprise` — time-of-day baseline deviation
- `hrv_bands` — VLF / LF / HF + LF/HF ratio (from RR buffer)

### Loop engine
- `dominant_loop` — argmax of 4-loop activations
  (R1_Flow / R2_Stress / B1_Homeostasis / B3_Recovery)
- `loop_activations` — full 4-vector

### Affect / behaviour
- `russell` — V × A × D + 8-segment label_ru (Russell circumplex)
- `profile` — DA × 5HT quadrant (4-way Оптимист/Авантюрист/...)
- `posture` — LLM tone hint from sync_regime
- `pattern_health` — last coherence_R value

### Wave layer derived
- `spectral_body` — FFT over body buffer (VLF/LF/HF + PLV pairs)
- `spectral_cortical` — spatial FFT over cortical ring

### Regime / policy
- `sync_regime` — FLOW / REST / PROTECT / CONFESS
- `policy` — budget_mode + filter_urgency_floor + tone
- `cognition.system2_pressure` — user-LLM rolling-window saturation
- `capacity_pressure` — phys / affect / cogload (user-state)

### Radar (6 personality axes)
- A Концептуалист/Сенсорик
- B Поглощённость/Поиск (DMN↔TPN)
- C Активность/Покой
- D Своя/Внешняя
- E Фокус/Многомерность
- F Темп/Спайки

### Origin / horizon
- `origin` — DMN/TPN attribution
- `horizon_state` — looking-direction label
- `horizon` — short-form chip

### Curiosity
- `curiosity.idle_seconds` — time since user activity
- `curiosity.explore_score` — composite drive
- `curiosity.should_explore` — gate decision

### Outcome
- `outcome.success_rate` — goal completion
- `outcome.completed / missed / active` — counts

### Substrate's autonomic clock
- `clock.clock_str` — substrate's perceived time-of-day
- `clock.day_of_week` / `day_idx` / `ultradian_pos`

### Couplings shift
- `couplings.{name}.delta` — Hebbian-learned drift от biology_init

---

## Suggested groupings (для metrics tree UI)

### Level 1 — substrate's body
```
Chem (5)         DA · 5HT · NE · ACh · GABA
Aux (3)          valence · agency · burnout
Body phases (3)  breath · hr · typing
Wave             coherence_R · distinctness · cortical_phases
TimeWaves        circadian · ultradian · infradian + clock
```

### Level 2 — derived от chem
```
Health        balance · activity_zone · activity_zone_rich
Mood          named_state + proximities · horizon_state · russell · profile
Tone          posture · aperture_radians · q_factor · sync_regime
```

### Level 3 — derived от posteriors
```
Confidence    posterior_confidence per axis · evidence_count per axis
Precision     four_f_response · syndrome_proximities · precision_scales
Personality   6 radar axes (trait/state split)
```

### Level 4 — derived от HRV + sensors
```
Frequency     frequency_regime + proximities · dominant_loop + activations
HRV bands     VLF · LF · HF · LF/HF ratio
Spectral      body FFT · cortical FFT
```

### Level 5 — derived от counters / logs
```
Cognition     system1_load · system2_load · system2_pressure
Capacity      phys · affect · cogload (user-state)
Curiosity     idle_seconds · explore_score · should_explore
Outcome       success_rate · completed · missed · active
Recent        wave events · interventions · regime changes
```

### Level 6 — autonomous-life
```
Layer 2       energy
Layer 3       valence (Layer 3 mood)
Learning      negative_rpe_streak · couplings deltas
Profile       DA × 5HT quadrant + advice
```

---

## Add / consolidate / remove recommendations

### ADD (UI-helpful new projections):

- **`chem_trajectory_bbox`** — bbox of recent chem motion в 5D (or 2D
  PCA-projected). Tells «how much substrate moved last N min».
- **`coupling_top_shifts`** — top 5 most-shifted couplings от
  biology_init (with name + delta + direction). «Substrate's actual
  learning footprint» одним списком.
- **`phase_memory_stats`** — total entries · per-source breakdown
  (chat/baddle_response/book/etc) · recall_rate (events/min). Memory
  health surfaced.
- **`recent_recall_resonance`** — top sims of last spontaneous recalls.
  Shows substrate's «what's currently resonating».
- **`recent_thoughts`** — last 5 graph nodes от scout/pump/REM with
  trigger reason. Substrate's «what it generated unprompted».
- **`auto_life_trajectory`** — energy + valence + mood plot over last
  N min. Layers 2+3 over time, not just point estimate.

### CONSOLIDATE (UI clarity, no data change):

- **`named_state` + `named_state_proximities` + `horizon_state`** —
  group as «mood label» tree node (3 representations of same).
- **`balance` + `balance_scales` + `radar_scales`** — group as
  «bipolar dimensions». Different sources но UI-similar pattern.
- **`frequency_regime` + `proximities` + `hrv_bands`** — group as
  «HRV state» subtree.
- **`dominant_loop` + `loop_activations`** — pair under «loop engine».
- **`q_factor` + `distinctness` + `coherence_R` + `pattern_health`** —
  group as «wave quality».
- **`origin` + `horizon` + `horizon_state`** — drop `horizon` chip
  (redundant с `horizon_state`).
- **`profile.profile_label_ru` + `russell.label_ru`** — both emotion-
  type labels от chem. Could co-render OR pick primary.

### REMOVE (stale / redundant):

- **`stuck_observation`** — always None (Layer 3 retired in c.6).
  Drop key entirely.
- **`hrv_buffer` count в `subsystem_counts`** — already в `cognition`.
  Duplicate.
- **`chip-valence` rendering** (chem.aux[0] dual с chip-affect) — was
  cleaned 2026-05-18 but UI may still have dead path; verify.

---

## Implementation hint для metrics-tab redesign

UI-side, JSON output может stay flat (back-compat) but `_render_metrics_
tree` should group keys by category hierarchy выше. JS uses а
`METRICS_TREE` config:

```javascript
const METRICS_TREE = {
  'Тело substrate': {
    'Chem': ['chem[0]', 'chem[1]', ...],
    'Aux': ['aux[0]', ...],
    'Wave': ['coherence_R', 'distinctness'],
    'TimeWaves': ['clock'],
  },
  'Настроение': {
    'Лейблы': ['named_state', 'named_state_proximities', 'horizon_state'],
    'Russell': ['russell'],
    'DA×5HT': ['profile'],
    'Tone': ['posture', 'aperture_radians', 'q_factor'],
  },
  // ...
};
```

Per Igor's pt #8: «не plain числа, а min/max/dynamics visualization».
Each leaf metric should render sparkline + current value + min/max
bounds from `_tick_history` rolling buffer (`runtime._tick_history`
already accumulates relevant series).

---

## What's NOT в this audit

- UI layout / styling (Igor pt #2/9 covered separately)
- Mode selector modal (done 2026-05-18 — Igor pt #10)
- Phase cone viz (Igor pt #9 — UI session)

Pure structural audit of state_snapshot keys; UI session can use this
как configuration spec.
