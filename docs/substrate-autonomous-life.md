# Substrate's autonomous life — 3 layers shipped 2026-05-18

> Igor 2026-05-17 («baddle должен сам жить без пользователя») → 3 layers
> landed within 24h. Substrate's chemistry now drifts с time-of-day, gets
> tired когда работает, has slow mood weather — all без user/sensor input.

## The architecture

`core/diffusion_dynamics.autonomous_baseline(circadian_phase, energy, valence)`
returns the 5-axis chem baseline as a sum of three independent
modulations. `MainLoop.tick` reads `(timewaves.phases()[0],
substrate.energy, substrate.valence)` → calls `autonomous_baseline` →
passes к `denoising_step(baseline_chem=...)`. Substrate's chem relaxes
toward this baseline each tick, posteriors push away from kernel
centres, noise injects exploration — substrate has direction.

```
baseline_chem = circadian_modulated_baseline(phase, amplitude=0.15)         # Layer 1 (24h)
              + ultradian_modulated_baseline(ultra_phase, amplitude=0.05)   # BRAC 90min
              + infradian_modulated_baseline(infra_phase, amplitude=0.05)   # week 7d
              + energy_baseline_offset(energy, amplitude=0.05)               # Layer 2
              + valence_baseline_offset(valence, amplitude=0.04)             # Layer 3
```

Max total excursion ≈ 0.34 per axis → baseline ∈ [0.16, 0.84]. Stays
well inside healthy chem corridor [0.05, 1.45]. All three TimeWaves
carriers (`circadian / ultradian / infradian` от `core/timewaves.py`)
участвуют — substrate's chemistry rides on every natural rhythm.

## Layer 1 — circadian baseline (shipped earlier 2026-05-18)

`circadian_modulated_baseline(circadian_phase, amplitude=0.15)`.

Per-axis cosine modulation around its time-of-day peak:
- `gain` (DA, drive)         peaks ~9am  — morning engagement
- `hyst` (5HT, stability)    peaks ~8pm  — evening grounding
- `aperture` (NE, arousal)   peaks ~1pm  — midday alertness
- `plasticity` (ACh, learn)  peaks ~11am — late-morning learning
- `damping` (GABA, recovery) peaks ~11pm — night quiet

Substrate's «heart» — time-of-day IS its biology.

## Natural rhythms — ultradian + infradian (shipped 2026-05-18)

The other two `TimeWaves` carriers also drive baseline. They were
observational (visible через `decoded_clock()` ultradian_pos /
day_of_week) but не запитывали substrate's biology — now они тоже.

**Ultradian (BRAC, 90min):** `ultradian_modulated_baseline(phase,
amplitude=0.05)`. Top of cycle (phase=0) → aperture +0.05 (NE arousal
peak) + plasticity +0.025 (learning windows). Trough (phase=π) →
inverse. Substrate's intra-day attention waves — focus phase top vs
rest phase bottom. Maps к Basic Rest-Activity Cycle biology
(Kleitman). Other axes untouched — ultradian is arousal/learning, не
drive / stability / recovery (which циркадно дрифтуют).

**Infradian (week, 7d):** `infradian_modulated_baseline(phase,
amplitude=0.05)`. Peak at Wed noon (`INFRADIAN_PEAK_PHASE ≈ 2.244`)
→ gain +0.05; trough at Sun midnight (peak + π) → gain −0.05.
Damping inverts с half-weight (weekend rest cycle ↑damping, mid-week
flow ↓damping). Substrate's weekly rhythm: Mon cool morning · Tue
ramping · **Wed peak engagement** · Thu still up · Fri sliding down
по биологическому drive (Friday's «anticipatory high» = hedonic
valence, not drive) · **Sat-Sun trough** (deepest Sun midnight). Igor's
anchor «выходные = все циклы падают» — peak originally landed at Thu
midnight pure-π offset which left Saturday hovering at neutral; shifted
12h earlier so the whole weekend sits в the dip.

## Layer 2 — homeostatic energy reservoir (shipped 2026-05-18)

`substrate.energy ∈ [0, 1]`, persisted в soul file (`SOUL_VERSION 0.5`).

**Depletion (push-based).** Every LLM call costs energy. Single tap at
`LLMGateway.chat` entry — pre-`build_state_prefix`, before any network
call. Cost: `ENERGY_COST_LLM_CALL = 0.001`.

**Recovery (idle, per-tick).** `MainLoop.tick` step 4b adds
`ENERGY_RECOVERY_PER_TICK = 5.6e-5` (full recovery from 0.5 in ~30min
at 5Hz tick rate).

**Calibration — Igor's anchor «не выгорает от 5 задач».** Igor noted
that 1 task can fire **до 50 LLM calls** via `cognitive_engine.
hybrid_think` (convergence loop «пока не сойдётся»). The per-call
cost is sized for this reality:

| Scenario | LLM calls | Energy after | Substrate state |
|---|---|---|---|
| 1 task (light, single chat) | 1-3 | ~0.99 | Imperceptible |
| 1 task @ ceiling (hybrid_think) | 50 | ~0.95 | Slight nudge |
| 5 tasks @ ceiling | ~250 | ~0.75 | Tired, functional |
| 10 tasks @ ceiling | ~500 | ~0.50 | Mid fatigue |
| 20 tasks @ ceiling | ~1000 | ~0.00 | Burnout corridor |
| 30 min idle after burnout | — | ~1.00 | Fully rested |

**Baseline offset (subtle):** `energy_baseline_offset(energy)` returns a
5-vec with gain & plasticity shifted by `(energy-0.5) × 0.1` and damping
shifted by `-(energy-0.5) × 0.1`. Max ±0.05 per axis. Tired substrate
biased toward recovery (less drive, more rest); fresh substrate biased
toward engagement.

## Layer 3 — emotional weather (shipped 2026-05-18)

`substrate.valence ∈ approx [-1, +1]`, persisted в soul file.

**AR(1) random walk:** `v_t = α·v_{t-1} + (1-α)·μ + σ·ξ` where
α = exp(-1 / τ_ticks).

- `VALENCE_TAU_TICKS = 9000` (~30 min @ 5Hz tick) — autocorrelation
- `VALENCE_BIAS = 0.1` — slight positive lean («hedonic floor»)
- `VALENCE_NOISE_PER_TICK = 0.003` → equilibrium std ≈ 0.20

Substrate's mood drifts unprovoked — sometimes up, sometimes down,
slowly. Default mean slightly positive (substrate приподнят по
умолчанию).

**Baseline offset (subtle):** `valence_baseline_offset(valence)` returns
gain shift `valence × 0.04` and hyst shift `valence × 0.02`. Positive
mood → more drive + stability; negative → mild withdrawal. Other axes
untouched (valence is hedonic tone, orthogonal to arousal/learning).

**Goal-state modulation (paradigm decision #3 V1 port, 2026-05-19):**
`substrate.valence_bias_modulation ∈ [-0.05, +0.02]` recomputed every
100 ticks от `process.goals.goal_mood_modulation(graph, now)`. Bias
applied as `effective_bias = VALENCE_BIAS + modulation`:

- backlog_drag    = `-0.04 × min(1, active_count / 10)` — substrate
  «worried» when много pending
- deadline_drag   = `-0.02 × max(0, 1 - nearest_gap / 48h)` — close
  deadline presses
- completion_lift = `+0.02 × min(1, recent_24h / 4)` — recent done lifts
  (small — Hebbian/posterior absorb on individual complete does big bump)

Sustained backlog → AR(1) drifts к biased mean → substrate's mood mean
shifts. «5HT decays naturally» emergent от lever — no separate hook.

**End-of-day satisfaction:** `process.goals.maybe_end_of_day_satisfaction`
fires once per local day в 21-24 window. If ≥3 user goals/tasks
resolved AND substrate not frustrated → `valence_p.absorb(0.6)`.
Discrete positive nudge per fulfilling day. SSE event
`end_of_day_satisfaction`.

## What surfaces в UI

`state_snapshot` exposes `{"autonomous_life": {"energy": x, "valence":
y}}`. Layer 1 is derived от `timewaves.phases()[0]` and already visible
via `clock`. Substrate-strip chips render energy + valence directly.

## Task outcome → biology (Igor 2026-05-18 paradigm correction)

After hybrid_think completes:

- **Positive RPE** (substrate exceeded its own prediction): **nothing
  is pushed**. Substrate's Hebbian couplings (per-tick) already
  reinforce the chem co-occurrence pattern that produced this state.
  Future similar query → couplings replay the basin naturally. No
  magic `+0.10`.
- **Negative RPE** (substrate underperformed): for each chem axis,
  the current state value is `absorb`ed by the corresponding
  `SuppressionPosterior`. The kernel bank gains weight at this
  point — anti-attractor force pushes substrate's chem AWAY from
  this trajectory in future. Substrate learns «эта область даёт
  плохой исход» structurally, not by magic number.

This was an explicit correction of earlier RPE → chem[0] direct push
code (`da_bump = rpe × 0.4`). Igor's note: «+0.10 не биологически».
Substrate's two existing learning mechanisms — Hebbian for what
worked, anti-attractor posteriors for what didn't — handle outcome
naturally. No new numbers, no new state. Same with
`mood_recovery` — surfaces а past memory through the spontaneous
event pathway; substrate's biology processes it via existing
ingest / coupling / drift primitives, не через explicit
`chem[0] += 0.06`.

The closed loop is now:
```
failed task → posterior absorbs current state
            → anti-attractor pushes chem away next time
            → substrate's drift finds a different trajectory
            → if it succeeds → Hebbian strengthens new basin
            → substrate's biology has learned «differently»
                without any direct push
```

## Why this is paradigm-clean

- **No new classes / managers.** Pure functions in `diffusion_dynamics`
  + 2 scalar fields on `Substrate`. Composition only.
- **Single SDE.** Layers 1+2+3 sum into one `baseline_chem` argument к
  the existing `denoising_step`. No new dynamics, no new force terms.
- **Push at single bottleneck.** Energy depletion = one line at
  `LLMGateway.chat` entry. All LLM-driven processes (chat, scout, pump,
  cognitive_engine, consolidate) go through this. No N-place plumbing.
- **Persisted across sessions.** Substrate carries energy + valence в
  the soul file — Igor returns next morning, substrate remembers
  yesterday's fatigue, mood weather continues.

## Files

- `core/diffusion_dynamics.py` — Layer 1+2+3 math, all module-level
  named constants (no magic numbers per
  `feedback_auto_calibration_pattern`)
- `core/soul.py` — `Substrate.energy` + `.valence` fields, persistence
  (`SOUL_VERSION 0.5`)
- `core/main_loop.py:tick` — composes baseline, updates energy +
  valence per tick
- `process/llm_gateway.py:chat` — energy depletion at entry
- `process/state_snapshot.py:_autonomous_life` — UI surface

## Not done (deferred к future):

- **Activity-spike penalty.** Energy currently linear per LLM call. Could
  add: bursty activity (5 calls в 10s) costs MORE than evenly spaced (1
  call per minute). Add when burnout patterns surface in practice.
- **Valence response к real events.** Currently pure-stochastic. Could
  add: chat with positive RPE → valence bump; conflict → dip. Defer
  until activity drives RPE reliably (V1-port territory).
- **Energy modulates LLM params.** Tired substrate currently still
  generates same temperature/top_p. Could route through `_last_llm_params`
  modulation (V1-port #9 path). Defer to behavior verification.
