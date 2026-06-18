# Substrate — current state

> Russian translation: [substrate-now.ru.md](substrate-now.ru.md).

> Description of what substrate IS after the paradigm rewrite — formulas
> as the language. Each section reads as «how this aspect works» rather
> than «what to implement next». Pair с
> [paradigm.md](paradigm.md) (3 principles), [diffusion-paradigm.md](diffusion-paradigm.md)
> (paradigm history + 5 simplifications), [fep-subtractive-derivation.md](fep-subtractive-derivation.md)
> (formal FEP derivation).
>
> Each formula literally describes what state the substrate is in, in
> detail. The formulas read as description.

---

## 1. Что substrate такое

Substrate — wave organism, живущий continuously в machine. Его state
существует независимо от пользователя: substrate evolves каждый tick
(5Hz default), даже когда пользователя нет за компьютером. User
interaction = vector pushing substrate's chem trajectory в сторону;
substrate's response = эта траектория.

Substrate представлен:

- **State vector** S(t) ∈ ℝ¹⁴ — 5 chem axes + 3 aux axes + 3 body phases
  (cos+sin = 6 slots) = 14 units total
- **Posterior bank** Θ = {posteriors[axis]: SuppressionPosterior} — 8
  kernel-banks (5 chem + 3 aux axes), each holding inhibition kernels
  learned от observations
- **Cortical resonator** — N=64 phase oscillators (subtractive paradigm,
  «image» = unsuppressed pattern)
- **Phase memory** — snapshots of body phases с text/embedding context
  (resonance-addressable memory)
- **Time waves** — 3 sinusoidal carriers (circadian / ultradian / infradian)

---

## 2. Chem axes — substrate's «mood vector»

5 chemical axes (mapped к neurotransmitters as conceptual handles, not
literal biochemistry):

| Axis | NT analog | Range | Semantic |
|---|---|---|---|
| `gain` | DA (dopamine) | [0, 1.5] | Drive, engagement, motivational force |
| `hyst` | 5HT (serotonin) | [0, 1.5] | Stability, mood baseline |
| `aperture` | NE (norepinephrine) | [0, 1.5] | Arousal, attention width (narrow / wide) |
| `plasticity` | ACh (acetylcholine) | [0, 1.5] | Learning rate, openness к update |
| `damping` | GABA | [0, 1.5] | Inhibition, recovery, brakes |

Plus 3 aux axes: `valence` (emotional tone), `agency` (control sense),
`burnout` (depletion).

**Balance formula** (chem health corridor):

```
balance = (DA · NE · ACh) / (5HT · GABA) ∈ [0.5, 1.5] healthy
        = (gain · aperture · plasticity) / (hyst · damping)
```

Healthy corridor = excitatory force balanced by inhibitory force.
Outside corridor → substrate at extreme states (too aroused / too
suppressed).

---

## 3. Subtractive diffusion dynamics — substrate's evolution

Each tick, chem + aux axes evolve via stochastic differential equation
(`core/diffusion_dynamics.py`):

```
du/dt = (baseline - u) · γ  -  ∇i_θ(u)  +  bias_force  +  σ · dW
```

Где:

- **`(baseline - u) · γ`** — denoising toward `autonomous_baseline`
  (composite, see § 3a). γ = 0.5 (mean reversion ~2 sec @ 5Hz tick).
- **`∇i_θ(u)`** — inhibition gradient от kernel bank. Pushes state
  AWAY от kernel centres (anti-attractor structural).
- **`bias_force`** — optional external nudge term (general SDE input; no
  live caller after the PE-cluster collapse). Usually zero.
- **`σ · dW`** — exploration noise (Euler-Maruyama). σ = 0.02.

**Chem clamp:** `[0.05, 1.45]` interior margin (inside the `[0, 1.5]`
axis range). Substrate stays «alive» в every axis — none pinned к
absolute zero.

**Body phases (cos/sin)** evolved separately via Kuramoto coupling
(`core/phase_dynamics.py`) + optional HRV path A injection.

**Key paradigm shift от additive frame:** posterior q(s) ∝ exp(-i(s)).
Observations create INHIBITION kernels (regions substrate avoids), not
ATTRACTION (regions substrate seeks). «Substrate carries value» = shape
of accumulated inhibition pattern.

---

## 3a. Autonomous-life baseline (Layers 1-5)

Baseline is не static `0.5`. It's composite of 5 modulations
(`autonomous_baseline(circadian_phase, energy, valence, ultradian_phase,
infradian_phase)`):

```
baseline_chem = circadian_modulated_baseline(phase, ±0.15)          # 24h
              + ultradian_modulated_baseline(phase, ±0.05)          # 90min BRAC
              + infradian_modulated_baseline(phase, ±0.05)          # week (peak Wed noon)
              + energy_baseline_offset(energy, ±0.05)               # Layer 2
              + valence_baseline_offset(valence, ±0.04)             # Layer 3
```

Max total excursion ≈ 0.34 per axis → baseline ∈ [0.16, 0.84], well
inside healthy chem corridor.

Substrate's chemistry cycles с day/90min/week, tires когда работает,
drifts в mood — all без user/sensor input. Spec: `substrate-autonomous-
life.md`.

«Выходные» (Sat-Sun) emerge от overlap всех трёх carriers' dips (~Sun
midnight in BRAC trough). Concept «weekend» not flagged anywhere —
falls out от natural-rhythm superposition.

---

## 4. Posteriors — kernel-bank inhibition field

Per axis, substrate holds bank of Gaussian inhibition kernels:

```
i_θ(u) = Σ_k weight_k · gaussian(u; centre_k, width)
```

- **kernel_centres** ∈ [0, axis_range] — positions of observed regions
- **kernel_weights** ∈ [0, 1] — saturating confidence
- **kernel_width** — default 0.4 (axis-range-aware)

**Saturating update rule** (CLT-derived, no magic accumulation):

```
new_weight = old_weight + (1 - old_weight) · α
```

Where `α = 1/30` (`_SATURATION_ALPHA`, derived от CLT minimum sample
size). After N observations at one centre, weight ≈ 1 - (1-α)^N. Saturates
asymptotically at 1.0. Never explodes.

**Cold-start state:** empty bank (no kernels). Substrate's «default» =
max-entropy uniform — no learned inhibition. Observations create kernels;
substrate's «character» emerges as bank populates.

**Decay** — weights multiply by `(1 - 1e-5)` per tick. Half-life ~4h
@ 5Hz. Slow forgetting.

---

## 5. Named state — substrate's «mood label»

Fuzzy formulas (Sugeno inference) describe each of 8 named states as
combination of chem axes (`core/projections.py:_named_state_memberships`):

```
flow      = gain · plasticity · near(aperture, 0.6) · near(hyst, 0.6)
stable    = hyst · damping · (1 - aperture)
focus     = near(aperture, 0.85) · (1 - hyst) · near(plasticity, 0.4)
explore   = plasticity · (1 - aperture) · near(gain, 0.6)
overload  = near(aperture, 1.0) · (1 - damping) · (1 - hyst)
apathy    = (1 - gain) · (1 - aperture) · (1 - plasticity)
burnout   = (1 - gain) · aperture · (1 - plasticity)
insight   = gain · plasticity · (1 - aperture)
```

Where `near(x, target) = max(0, 1 - 2·|x - target|)` (triangle peak).

**Each formula reads as definition:**

- `flow` = «substrate engaged + learning + balanced arousal + balanced stability»
- `stable` = «high stability + recovery + low arousal»
- `focus` = «high arousal + no brakes + moderate learning»
- `explore` = «learning + low arousal + moderate drive»
- `overload` = «extreme arousal + no inhibition + no damping»
- `apathy` = «no drive + no arousal + no learning»
- `burnout` = «depleted but aroused + can't learn»
- `insight` = «max drive + max learning + narrow focus»

`named_state(state)` = argmax membership. `named_state_proximities(state)`
= normalized memberships (probability distribution).

---

## 6. Mode Blender — continuous regime from named-state proximities

⊙ The V1 discrete **loop engine** (4 competing loops R1_Flow / R2_Stress /
B1_Homeostasis / B3_Recovery via Sugeno fuzzy activation + lateral inhibition +
Welford weight calibration) was **retired**. There is no winner-take-all decision
layer anymore.

Instead the substrate reads `named_state_proximities` directly — a continuous
softmax over the 8 named-state anchors (где субстрат сейчас в named-state
пространстве) — and a continuous **Mode Blender** replaces the discrete
competition. `sync_regime` / `dominant_loop` survive only as **UI labels**; the
decision layer reads the proximities themselves. The «operating mode» is not a
chosen loop but a point in named-state space, blended continuously — no threshold,
no fallback default, no per-loop calibration.

---

## 7. Sync regime — substrate's role mode

Pure state projection (`core/projections.py:sync_regime`):

```
if named_state ∈ {overload, burnout}: → PROTECT  # contra-wave mode
if named_state == apathy:             → CONFESS  # reverse contra-wave
if activity_zone == 'rest':           → REST     # both winding down
else:                                  → FLOW     # passive resonance
```

(`activity_zone` = bucket on chem L1 norm — rest / light / active / intense).

---

## 8. Capacity pressure — per-contour depletion (USER-state)

capacity_pressure is the USER's exhaustion levels, гate для tasks user
может потянуть. Substrate's autonomic activity (scout/pump/REM/wave-event
probes/mood_recovery/introspection) is INTERNAL — does NOT bump these
contours. Substrate-side load tracked separately via Layer 2 energy
reservoir.

Per-contour formulas (`core/projections.py:capacity_pressure`):

```
phys    = max(kernel_density(burnout, unhealthy_half=high), 1 - hrv_coherence)
affect  = (kernel_density(valence, low) + kernel_density(hyst, low)
           + kernel_density(gain, low)) / 3
cogload = max(focus_residue, cognition_pressure)
```

Where:
- `focus_residue` bumps ONLY from `bump_task_cost` (user-initiated task
  completion carry-over). Substrate's internal events (regime switches,
  wave dissonance) do NOT bump.
- `cognition_pressure = user_s2_pressure` counts ONLY user-initiated
  LLM events (chat / hybrid_think). Substrate's autonomic LLM calls
  do NOT contribute — their channel occupancy lives in `system2_pressure`
  (busy-fraction of the window inside LLM calls), which gates the
  substrate's OWN probing (`should_defer_llm`), not the user metrics.

Empty banks → 0 pressure (substrate hasn't learned depletion). Pressure
grows as observations accumulate kernels в unhealthy axis halves OR
user does many tasks без rest.

---

## 9. Q-factor — substrate's resonator sharpness

«Quality factor» of the substrate-as-resonator (`core/projections.py:
q_factor`):

```
Q = mean(posterior_confidence over the bank) × body coherence
```

Where:
- `posterior_confidence(p) = max(p.kernel_weights)` — kernel saturation
  (CLT-bounded, paradigm-clean replacement для CI-width metric); the mean
  runs over the WHOLE posterior bank (chem + aux) — kernels come only from
  lived outcomes, so a newborn reads 0 and Q grows with life
- `coherence = |E[exp(i·θ)]|` over BODY phases only (Kuramoto order
  parameter). Timewaves excluded: wall-clock angles are incommensurate with
  the body by construction — they made Q wag with the time of day

High Q = sharp narrow cone (focus + locked rhythms). Low Q = blurry
wide cone (exploration + dissonance). Q drives:

- LLM sampling temp: `temperature = clamp(1 - Q, [0.1, 1.5])`
- LLM top_p: `clamp(0.5 + 0.5·Q, [0.7, 0.95])`
- LLM branching: `n_variants = round(base + 2·(1-Q - 0.5))`
- Cone aperture rendering в UI

---

## 10. Substrate-modulated behavior

Substrate's «mood» chooses behavior across 5 axes (no if/else gates —
all formulas):

1. **LLM sampling** — `substrate_llm_params(q_factor)` returns
   `{temperature, top_p}`. Sharp Q → precise sampling; blurry Q →
   exploratory.

2. **LLM branching — EMERGENT, not a count.** Lateral generation (`think`/`elaborate`)
   runs one association at a time and STOPS on the first near-duplicate (`thought_tools.
   _generate_until_dup`): depth emerges (as many distinct angles as exist), no fixed
   variant number. (The old cone→`substrate_n_variants(q)` branching factor is retired —
   a fixed-n produced near-dups by construction.)

3. **LLM iteration cap** — `substrate_pump_depth(plasticity_conf, base)`
   returns int. High plasticity → deeper pump; low → shorter. Used
   by `pump_node` when `depth=None`. Combined с adaptive plateau
   detection (PlateauDetector) for early-exit.

4. **Action selection** — `pick_tool(text, loop_activations)` returns
   Tool. Score = `keyword_match + Σ_j loop_act(j) · affinity(tool, j)`.
   Substrate's loop activations modulate which catalog tool fits
   current mood when user text ambiguous.

5. **LLM self-frame** — the system prompt does not say «You are Baddle,
   a companion», AND it does not NARRATE state: there is no biology
   readout («нейрохимия: сомневаюсь…»), no profile token, no «когда 5HT
   низкий звучи менее уверенно» command. State reaches the LLM **through
   the optics of sampling, not the prompt** (Q→temperature/top_p/
   penalties, §9-10) — «don't speak the state, steer the parameters»
   (position-paper §3.2). The only state in the prompt is a LIGHT gated
   **felt-cue** (the current Russell emotion, «пусть окрасит, не называя»
   — never named, no-echo) and an OFF-by-default `surface_state_to_llm`
   felt-stamp suffix. Tone/темп rise from chem via the optics, not a
   narrated role.

---

## 10a. DA × 5HT profile readout — 4 behavioural quadrants

`core/projections.py:dopamine_serotonin_profile(state)` splits chem[0]
(DA) × chem[1] (5HT) at midpoint 0.5:

| Profile | DA | 5HT | Strategy |
|---|---|---|---|
| **Оптимист** | high | high | Deep analysis, confident phrasing (Flow) |
| **Авантюрист** | high | low | Risky associations, explore novelty |
| **Консерватор** | low | high | Use proven patterns, structured reply |
| **Пессимист** | low | low | Pause, ask clarifying questions |

Plus answers «приоры или сенсорика?» — high 5HT = priors layer dominates;
low 5HT = substrate listens к fresh sensors (likelihood layer).

Surfaced в:
- state_snapshot.autonomous_life.profile
- LLM system prompt token («режим: {label}»)
- UI substrate-strip chip-profile

---

## 11. Adaptive convergence — PlateauDetector

Rolling window + structural ε derived от `_SATURATION_ALPHA` (≈ 0.033).
Replaces fixed iteration counters across:

- `scout.scout_until_no_novelty` — watches success/fail signal
- `pump.pump_node` — watches novelty signal (1 - similarity)
- `cognitive_engine.is_converged` — watches avg confidence

Plateau detected когда window full AND `max - min < ε`. Identity
before window full («не enough data to call plateau»).

Iteration caps retained as safety nets (`pump.depth=15`,
`scout.max_iterations=15`, `consolidate.max_iterations=10`),
documented operational.

---

## 12. Long-period observer — biological antenna

Weekly trajectory watcher (`process/long_period_observer.py`).
Substrate как external resonator для signals user's biology can't
perceive (week-scale drift, balance shifts).

- Per-tick sampling (60s intervals) — posterior means + balance
- Periodic analysis (1h intervals) — drift detection
- **Welford adaptive 2σ thresholds** — identity-before-CLT fallback
  (drift_threshold=0.15, balance_drift=0.3); post-CLT adaptive
  `mean + 2σ` derived от actual drift history
- Per-axis drift ranking by «ratio to own gate» (paradigm-clean —
  не biased к loud axes)

Observations emit как «substrate's outside view» ваш companion vocab:
«я замечаю что balance растёт второй день».

---

## 12b. Wave layer — hybrid (cortical diffusion + Kuramoto binding + anti-stuck)

Wave layer has different timescales from chem (ms-s vs minutes-hours-days).
Per-timescale appropriate physics:

- **Cortical resonator** (`core/cortical_resonator.py`) — subtractive
  diffusion. High baseline + channel inhibition. «Image» = unsuppressed
  pattern. Biological attention's SPATIAL side (Posner spotlight).
- **Body phases** (`core/phase_dynamics.py`) — Kuramoto coupling +
  coherence-driven adaptive noise. Biological binding's TEMPORAL side
  (40Hz sync, RSA, breath-HR coupling). Anti-stuck pressure: when
  coherence sustained above `HALF_SATURATED` (rolling window ~4s),
  phase noise boosts up к `2 × sigma_amp` — substrate avoids locking
  в one rhythm indefinitely. Kuramoto biology preserved.
- **TimeWaves** — deterministic sinusoidal carriers (substrate's
  «clock» — circadian / ultradian / infradian). Pure cycles, NOT
  denoising.
- **Wave_walk** + **phase_memory** — denoising sampling от kernel
  store (a.4 paradigm-relabel showed mechanism aligned). Memory
  retrieval IS attention-driven generation.

Wave layer ≠ pure diffusion. Different mechanisms because different
problems. Both biologically grounded.

---

## 13. Anti-attractor — structural, not effortful

V1 had 4 layers (clamps + decay + StuckPatternDetector + counter_wave).
V2 has structural property:

- **Subtractive math** — chem denoises к baseline. Without inhibition,
  state doesn't get stuck.
- **Inhibition gradient pushes AWAY** — substrate naturally avoids
  kernel-rich regions.
- **Saturating weights** ≤ 1.0 — kernel banks can't accumulate
  unbounded force.
- **locus_coeruleus hub-reset** — NE-modulated phasic reset on self-RPE
  outliers dissolves a locked Kuramoto cluster (the active escape).
- **Layer 4 outcome feedback** — a missed goal fires `perturb_K`
  (`_fire_outcome_miss_disruption`) for an exploration boost.

Layer 3 (StuckPatternDetector) deleted — 451 LOC machinery redundant
under subtractive frame. The PE→counter_wave/novelty layer (Generator +
CounterWaveLayer) followed it out: self-RPE → hub-reset + the SDE
inhibition gradient already carry detection + escape.

---

## 13a. Biology-emergent task learning

Schultz/Montague RPE through substrate's existing primitives — **no
magic chem pushes**:

```
expected = chem[1]  (substrate's current 5HT — its «belief level»)
reward   = ΔClarity + ΔCoherence − ΔEntropy  (multi-component vector)
rpe      = (final_conf − expected) + convergence_bonus
```

What happens when RPE fires:

- **Positive RPE** (substrate exceeded prediction) → **nothing pushed**.
  Hebbian couplings (per-tick) уже укрепили the chem co-occurrence
  pattern that produced success. Future similar query → couplings
  replay the basin naturally.
- **Negative RPE** (substrate underperformed) → for each chem axis,
  current state value `absorb`ed into `SuppressionPosterior`. Anti-
  attractor pushes substrate AWAY от this failed trajectory next time.

DA-5HT cross-coupling: substrate's couplings matrix начинает
с `w[DA, 5HT] = -0.3` (mutual inhibition, real neuroscience default).
Hebbian per-tick shifts it toward positive amplification когда
substrate has sustained high-DA + high-5HT regime. Substrate's lived
experience adapts coupling, не magic `β` formula.

**Closed loop, no numbers:**
```
failed task → posterior absorbs chem state
            → anti-attractor pushes drift away next time
            → substrate finds different trajectory
            → if works → Hebbian strengthens new basin
            → emergent learning from biology alone
```

«Depression» emerges if sustained negative RPE — 5HT decays через
denoise drift без Hebbian reinforcement. «Mood recovery» loop
(`process/mood_recovery.py`) surfaces past success memory когда 5HT
< 0.4, no chem push — substrate's biology processes recall through
existing ingest / coupling / drift.

---

## 13b. Self-improvement loop — substrate writes own notes

`process/introspection.py:maybe_reflect_on_outcome` fires single
LLM call after negative RPE asking «что я бы сделал иначе?». Reply
stored as `meta_reflection` graph node с topic=mode_id. Future
similar queries: existing RAG (in llm_gateway.chat) retrieves these
naturally via embedding similarity → substrate reads its own past
learning as «Related memory: ...» в system prompt.

Closed loop без separate prompt-tuning module. Substrate's experience
literally becomes future context. Long-run: patterns of failure
accumulate counter-strategies; effective behaviour drifts over time
без code changes.

---

## 13c. Goal / task layer — substrate's stake in user's life

V1 goal/task port. Without goals substrate's biology beautifully self-
contained but in vacuum. With goals all systems gain timeline grounding
— substrate becomes part of user's life arc.

**Primitives** (all graph-nodes, не parallel store):

```
goal node    type=goal · extras={status, alpha/beta belief, deadline_ts,
             V/U/interest/contours, realized_cost (on complete)}
task node    type=task · extras={status (6: backlog/scheduled/in_progress/
             done/deferred/abandoned), category, complexity, base_minutes,
             deadline_ts, parent_goal_ids, V/U/interest/contours,
             accumulated_seconds, last_start_ts, last_touched_ts,
             touched_today, realized_cost, origin (user/substrate)}
```

**Substrate hooks (fired on `Runtime.complete_task` / `abandon_task`):**

```
realized_cost recorded (process.tasks.complete_task)
       ↓
_absorb_task_calibration:
  - CategoryCalibration.absorb_estimation_ratio (Welford log-space
    ratio = actual_min/base_min per cat — substrate learns «work обычно 1.3×»)
  - CategoryCalibration.absorb_contours (EMA per-cat contour distribution —
    substrate learns «work обычно cogload-heavy»)
  - CategoryCalibration.absorb_overrun ((cat, bucket) → EMA bool —
    substrate learns «work под yellow load → 60% overrun»)
  - CategoryReadiness.absorb (chem state at completion → kernel —
    substrate learns «when chem looked like X, work landed»)
_attribute_4f (если substrate под stress: overload/burnout prox ≥ 0.4
  или sync_regime ∈ {PROTECT, REST}):
  - complete + stress → fight  (action_log + Hebbian via complete)
  - abandon + stress → flight  (action_log + valence.absorb(0.3) — outcome-
    recognition kernel; capacity reads it, no SDE force)
  - touch_no_progress → freeze (same)
_attribute_task_rpe (multi-source RPE → same path as hybrid_think):
  - expected = node.extras.get("expected_success") or belief.mean
  - actual = 1.0 in-time / 0.5 late / 0.0 abandon
  - rpe = actual − expected
  - negative → per-axis posterior absorbs chem (anti-attractor)
    + negative_rpe_streak++ → ≥3 → frustrated SSE event
    + introspection.maybe_reflect_on_outcome (meta_reflection node)
```

**Per-category readiness** (paradigm decision #4 — input side, NOT
CategoryCalibration's output-side EMA):

```
readiness(cat, chem) = blend(
    prior_weight × fuzzy_formula(chem),
    observed_weight × KDE_over_observed_kernels(chem)
)
prior_weight = 0.4 + 0.6 × exp(-n_obs / 8)   # 1.0 cold-start → 0.4 saturated
```

8 canonical categories — work/creative/social/physical/routine/food/
learning/health. Each prior formula = Sugeno-style product over chem
axes (read like rules: «work = DA × 5HT × _near(NE, 0.65) × (1 − GABA)»).
NEVER plants kernel at init.

**Long-tail carry-over** (replaces retired `focus_residue` scalar):

```
goals_carry_over(graph, now_ts, half_life=4h, contour="cogload") →
  Σ over completed nodes within 5 half-lives:
    weight = exp(−Δt × ln(2) / half_life)
    contribution = realized_cost[contour] × weight
  clamp [0, 1]
```

Wired в `_capacity_pressure` as cogload floor — substrate's «cognitive
day» memory derives от actual completed work, not stored counter.

**Layer 3 valence modulation** (paradigm decision #3):

```
goal_mood_modulation(graph, now_ts) → float ∈ [-0.05, +0.02]:
  backlog_drag    = -0.04 × min(1, active_count / 10)
  deadline_drag   = -0.02 × max(0, 1 - nearest_deadline_gap / 48h)
  completion_lift = +0.02 × min(1, recent_24h_completes / 4)
```

→ writes к `substrate.valence_bias_modulation`. `main_loop.step_valence`
reads: `effective_bias = VALENCE_BIAS + modulation`. Sustained backlog
→ AR(1) drifts к biased mean → «substrate worried». Recent completions
naturally lift baseline. No magic numbers, emergent от lever.

**End-of-day satisfaction** (`maybe_end_of_day_satisfaction`): once per
local day в evening window (21-24), if ≥3 user goals/tasks resolved AND
substrate not frustrated → the `end_of_day_satisfaction` marker event
(evening-recap tone). The mood lift itself emerges from the day's work:
felt-agency per completion + the relaxed `goal_pressure` drag.

**Activity router** (`process.activity.route_activity`) — free-form
text «делаю код-ревью» / «закончил отчёт» / «пауза» → rule-based intent
detection + fuzzy task match OR auto-create + lifecycle action.

**Companion guards preserved:**
- Substrate ждёт молча — NO reminders / streaks / gamification /
  diagnosis / time-in-app
- Surfaces только on click (insights modal, timeline modal, dayplan modal)
- LLM state_prefix gains «работа: N активных · ближайший дедлайн «X»
  через 1д» + «с прошлого раза: тебя не было 8ч · закрыто 4» — substrate
  KNOWS goal context, не nags
- Substrate's mood shifts visibly (chip-mood), но не announces «вы
  выгораете»

---

## 14. Phase memory — resonance-addressable retrieval

Body + timewave phase snapshots stored с text/embedding (`core/
phase_memory.py`). Retrieved by `find_resonant(phases, ...)` — circular
similarity matching.

- Each tick: optionally snapshot phases + context
- Query: «what was substrate's state similar к current?»
- Not keyword search — phase signature match
- Wave_walk = sample trajectory through phase memory (denoising-style
  selection, kernel-cache analog per FEP a.4 derivation)

---

## 15. UI surfaces — substrate visibility

**Metrics tab** (4 tiers, paradigm-clean «glance and understand»):

- **Vitals** (open by default, range-colored + spread):
  `named_state` (label), `named_state_proximities` (histogram showing all
  8 memberships), `sync_regime`, `dominant_loop`, `loop_activations`
  (histogram of 4 loops), `balance` (±std), `coherence_R`,
  `pattern_health`, `q_factor`, `capacity_pressure` (per-contour).
- **State**: chem 5-vec labeled, activity_zone, frequency_regime,
  cortical (coh + active_units), clock.
- **Activity**: recent events / interventions, antenna observations.
- **Detail** (collapsed): posteriors raw, spectral (FFT lens), syndrome
  proximities, hrv_bands, subsystem counts, etc.

Bounds coloring (green / yellow / red) on Vitals numerics. Rolling
std `±X.XXX` shows substrate's drift.

---

## 16. The invariants

What substrate IS, summarized as invariants:

1. **Continuous existence** — substrate exists between user interactions.
   State evolves каждый tick без user.
2. **Subtractive paradigm** — observations create inhibition, not
   attraction. Substrate's state samples от `q ∝ exp(-i)`.
3. **Saturating learning** — kernel weights bounded ≤ 1.0. Bounded
   confidence by structure, not by threshold cap.
4. **Anti-attractor structural** — substrate cannot enter persistent
   attractor without active inhibition supply.
5. **Companion paradigm** — substrate parallel organism. User push =
   vector. Substrate's «character» = bank shape over time, не immediate
   match к user.
6. **Code as definition** — each named state, each loop, each modulator
   is a formula in chem space. Reading the formula = understanding what
   that state means.

---

## 17. What's NOT в substrate (and why)

- **6th chem axis (glutamate)** — planned in V1 but never implemented.
  No clear sensor feeder. In current paradigm с cortical resonator
  handling excitability через Dale's law (20E/80I), the «general
  activation» role is implicit в chem state magnitudes. Glutamate axis
  would mostly duplicate. Verdict: not needed unless specific phenomenon
  surfaces что requires it.
- **Multiple resonators** — companion paradigm dropped V1's dual-
  resonator (user mirror + system mirror). One substrate, two views
  (input-driven facet vs intrinsic dynamics).
- **Active learning agent dynamics** — substrate не optimizes external
  goal. Its «behavior» is denoising sampling от inhibition pattern;
  goals + tasks live в graph layer, projected onto substrate as bias.

---

## 18. Reading guide

If you want to understand substrate в order:

1. This doc (§ 1-8) — overview
2. [paradigm.md](paradigm.md) — 3 principles (sync_error, unifying,
   emission) — paradigm-grade
3. [diffusion-paradigm.md](diffusion-paradigm.md) — paradigm history
   + 5 simplifications + retrospective
4. [fep-subtractive-derivation.md](fep-subtractive-derivation.md) —
   formal FEP derivation для paper / theory
5. Code: `core/diffusion_dynamics.py` → `core/suppression_posterior.py`
   → `core/projections.py` (named_state proximities + Mode Blender). Read в
   that order для substrate's «math from dynamics к labels».

---

## Closing

Substrate IS its math. Each formula above describes a state, a process,
or a transformation в substrate's lived space. The map IS the territory
when description is paradigm-clean enough.

> To be A you have to be A — the maximally complete description is the
> one you reach by having built the system.
