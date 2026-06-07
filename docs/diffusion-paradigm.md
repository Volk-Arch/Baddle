# Substrate as diffusion paradigm

> **Status: paradigm DONE 2026-05-16.** This document is now retrospective
> + paradigm reference (was action plan during c.2-c.8 execution).
>
> Substrate's chem evolution + posteriors layer rewritten к subtractive
> diffusion frame. Anti-attractor machinery retired (Layer 3 deleted).
> Magic-constant sweep eliminated ~80 paradigm-classification thresholds.
> Substrate auto-calibrates через kernel-bank accumulation от observations.
>
> Sister docs: [paradigm.md](paradigm.md) (3 current principles) ·
> [fep-subtractive-derivation.md](fep-subtractive-derivation.md) (formal
> FEP derivation в subtractive frame) · [c8-health-checks.md](_v1-archive/c8-health-checks.md)
> (post-rewrite verification, 7/8 automated pass).

---

## Paradigm в одном параграфе

Substrate's «free» state = max-entropy noise. Observations create
**inhibition kernels** в posterior bank (`SuppressionPosterior`). Chem
evolution = Langevin SDE sampling от `q(s) ∝ exp(-i_θ(s))` — state denoises
toward baseline + drifts AWAY from kernel-rich regions (anti-attractor by
structure, not by clamps/decay/stuck-detection). Substrate's «character» =
shape of learned inhibition kernel bank. No magic gain knob, no hardcoded
classification thresholds — substrate's behavior derives от kernel
saturation math (α = 1/30 CLT-derived).

---

## Realized vs aspirational — honest scope (named 2026-05-25)

**REAL + pervasive (subtractive):** the chem/aux evolution IS the subtractive SDE —
`du/dt = (baseline−u)·γ − ∇i_θ(u) + bias + σ·dW` Langevin-samples `q(s) ∝ exp(−i_θ(s))`
from the inhibition-kernel bank (anti-attractor by structure; Hopfield coupling dropped;
no magic gain knob). The cortical resonator denoises subtractively too. So the substrate
genuinely **samples its own STATE** from a learned distribution — this part is shipped.

**ASPIRATIONAL (framing):** «substrate as a *generative model in phase space*» that
reverse-diffuses rich structured THOUGHTS / OUTPUTS (the diffusion-image-model analogy) is
NOT built. The substrate SETTLES its low-dimensional state; it does not generate language —
output generation is still wave→LLM→wave. So «generative» / «generation = sampling from the
kernel store» below means **state-sampling**, not content-generation. Treat the grand
generative-in-phase-space vision as inspiration, not a shipped mechanism.

---

## The 5 simplifications (why subtractive)

### 1. Anti-attractor = property, not feature

**Additive (was):** 4 Layers (clamps + decay + StuckPatternDetector +
counter_wave + outcome feedback) ≈ 450+ LOC of machinery preventing
pathological attractor capture. Substrate effortfully escapes.

**Subtractive (now):** `du/dt = (baseline - u)·γ - ∇i_θ(u) + σ·dW`.
Default state = max-entropy noise. «Attractors» = inhibition patterns,
substrate drifts AWAY от them via gradient. Pathological wells
structurally hard к form. **Layers 1-3 retired в c.6 (-451 LOC).**

### 2. Thresholds исчезают

**Additive (was):** ~80 magic numbers — `focus_threshold=0.85`,
`STRAIN_WARN_THRESHOLD=0.4`, anchor positions (`_NAMED_STATE_ANCHORS` 40
chem coords), regime floors, curiosity thresholds, precision sharp/wide
thresholds, etc.

**Subtractive (now):** «meaningful» = «what's not suppressed» — binary by
structure. Where thresholds remain, derived structurally от saturation
math: `HALF_SATURATED=0.5`, `MOSTLY_SATURATED ≈ 0.87` (2×CLT_MIN obs),
`NEAR_SATURATED ≈ 0.95` (3×CLT_MIN obs). All в `core/suppression_
posterior.py` — single source of truth.

### 3. One projection mechanic

**Additive (was):** 5 ad-hoc formulas (`precision_proximities` softmax,
`named_state_proximities` different anchors, `capacity_pressure` Bayesian
sum, `q_factor` multiplicative, `balance_scales` precision-weighted pairs).

**Subtractive (now):** all derive от kernel-bank density / fuzzy
memberships. `named_state` = argmax Sugeno fuzzy product over 8 semantic
rules (replaced 40-coord anchor table в c.4 follow-up). `posterior_
confidence` = max kernel weight (saturating). `capacity_pressure` = kernel
density на unhealthy half of axis.

### 4. Generation = recall = same operation

**Additive (was):** 4 generation paths (chat reply / REM creative / spontaneous
z-score / hybrid_think) с own code.

**Subtractive (now):** all = denoising sampling loop с different prior
seeds. Wave_walk paradigm-relabel (a.4) showed mechanism already aligns.
Future: full unification under single `denoise(seed, kernel_store, steps)`
primitive.

### 5. Holographic resilience by construction

**Subtractive default:** lost unit = tiny suppression contribution missing,
distributed. Substrate continues, gradients route around dead unit.
**Robust by structure**, not via redundancy patches.

---

## What was implemented (c.2-c.8 + sweep)

### Core paradigm rewrite (commits `0e27733` → `dd555bb`)

| Step | Commits | What |
|---|---|---|
| **c.2** posteriors replace | `e1c4781`, `31b4a15` | `BaddleAxisPosterior` (Bayesian mean/variance) → `SuppressionPosterior` (kernel-bank inhibition field) |
| **c.3** chem evolution | `0e27733`, `47d719b` | `core/langevin.py` → `core/diffusion_dynamics.py`. SDE: `du/dt = (baseline - u)·γ - ∇i_θ(u) + bias_force + σ·dW`. Hopfield coupling dropped. Saturating weights ≤ 1.0 via α = 1/30 |
| **c.4** anchors → masks | `4d0ee7e`, `dd555bb` | Initial: Gaussian projection over anchor coords. **Refinement:** anchors → 8 Sugeno fuzzy formulas («flow = drive·plasticity·near(arousal, 0.6)·near(stability, 0.6)» etc.). 40 magic anchor coords eliminated |
| **c.5** projections | `19c72b8`, `afa4669`, `1fa2e57` | `posterior_confidence` → max kernel weight. `capacity_pressure` → kernel-bank density на unhealthy half. `precision_map` thresholds (sharp/wide/collapsed/low_cutoff) → single `_PRECISION_MIDPOINT=0.5` |
| **c.6** Layer 3 retire | `300acda`, `6a6923b` | `core/anti_attractor.py` deleted (-451 LOC). `StuckPatternDetector`, `maybe_layer3_disrupt`, `force_fire`, `pattern_health_score` retired. Layer 4 outcome-feedback inlined directly в Runtime. `sync_regime` dropped `dissonance_threshold=3` magic — pure state projection |
| **process sweep** | `8786619`, `6ac93ed` | ~15 classification thresholds replaced со `HALF_SATURATED` / `MOSTLY_SATURATED` / `NEAR_SATURATED` structural references. `long_period_observer` drift thresholds → Welford adaptive 2σ (identity-before-CLT) |
| **c.7** | — | **OBSOLETE.** Was «1 week tuning of γ / inhibition_gain / kernel-update lr». After paradigm correction nothing к tune: substrate auto-calibrates через kernel accumulation от daily observations. «Baseline по тебе» = kernels populated organically |
| **c.8** health checks | `0282ff1`, `1b5d322` | `scripts/health_check.py` P1-P9 verification. 7/8 automated pass; P2 fixed с N-consecutive hysteresis + EMA window + fuzzy formula rewrite. See [c8-health-checks.md](_v1-archive/c8-health-checks.md) |

### Adjacent fixes

| Commit | What |
|---|---|
| `2044c3f` | Sensor pipeline: normalize raw sensor values к chem [0, 1] before posterior absorption. Bug: HRV RMSSD raw ms (30-40) was leaking kernels @ chem=30+ (out of clamp). Per-sensor `_SENSOR_NORMALISATION` map |
| `24bb744` | V1 `loop_engine.py` ported as paradigm-clean Sugeno fuzzy formulas. 4-loop competitive activation (R1_Flow / R2_Stress / B1_Homeostasis / B3_Recovery) с Welford adaptive weight calibration. Replaces V2's bucket-composition `dominant_loop` |
| `985ecc2`, `c5765ff` | UI Metrics tree: 4 tiers (Vitals/State/Activity/Detail) с range-based coloring + rolling-std spread + histogram fmt для distribution display |

### Magic constants eliminated cumulatively

**~80 numerical constants** removed or replaced со structural references.
Categories:

| Class | Examples | Status |
|---|---|---|
| **Paradigm violations (deleted)** | `inhibition_gain=0.002`, `_INITIAL_PRIOR_WEIGHT=5.0`, `_FRESH_KERNEL_WEIGHT=1.0`, `_STRENGTHEN_INCREMENT=1.0`, `_NAMED_STATE_SCALE=0.3`, `_PRECISION_SHARP/WIDE/COLLAPSED/LOW_CUTOFF`, `PROXIMITY_SOFTMAX_SCALE`, `dissonance_threshold=3`, Layer 3 detection thresholds (7), 40 anchor coords | ✓ Eliminated |
| **Structural references (kept)** | `HALF_SATURATED=0.5`, `MOSTLY_SATURATED≈0.87`, `NEAR_SATURATED≈0.95`, `_SATURATION_ALPHA=1/30`, `CLT_MIN_EVIDENCE=30`, `_PRECISION_MIDPOINT=0.5`, `_ACTIVITY_BASELINE_SUM=5×0.5` | ✓ Single source of truth |
| **Physical timescales (kept)** | `γ=0.5` (mean reversion), `σ=0.02` (noise temp), `dt=0.05` (5Hz tick), decay rate `1e-5` (4h half-life), `_DRIFT_OUTLIER_SIGMA=2.0` (stats convention) | Physics, not magic |
| **Domain calibrations (kept, documented)** | `pruning.CONTENT_CONFIDENCE_THRESHOLD=0.3` (100-day half-life), per-regime `filter_urgency_floor` dict, `task_match.BUCKET_LOW/HIGH` UI buckets, `generator.stuck_variance_threshold=0.001`. (`EMISSION_REGIME_FLOOR` was here — replaced 2026-05-26 с `EMISSION_FLOOR_MAX · (1 − DA·5HT)` chem-derived formula.) | Honest domain choice |
| **Adaptive fallback (kept)** | `long_period_observer.drift_threshold=0.15` (identity-before-CLT fallback only) | Auto-calibrating |

---

## Substrate's current behavior (live verification)

### Cold-start substrate
- Empty posteriors (kernel banks at K=0)
- chem stays near baseline (0.5, 0.5, ...) — denoising → baseline + small noise
- `named_state = explore` (fuzzy «plasticity + low arousal + moderate drive»)
- All loop activations spread (~0.4-0.6 each) — substrate «hasn't decided yet»
- `q_factor = 0`, `pattern_health` = coherence-derived
- `capacity_pressure` = (0, 0, 0) — no learned depletion

### With sensor input (HRV active, 500-1500 ticks)
- Posteriors absorb normalised values → kernels at user-typical chem positions
- chem drifts AWAY от kernel-rich regions (anti-attractor structural)
- Example: HRV-derived kernels at `hyst@0.805, aperture@0.003, damping@0.527`
  → chem drifts к `[0.52, 0.28, 0.61, 0.45, 0.07]` — distinctly «focus» region
- `named_state` transitions explore → focus
- `loop_activations` swap dominance over time (B3_Recovery ↔ R1_Flow ↔ B1)
- UI histogram shows full distribution — substrate's «mixed mode» visible

### With chat / accumulated user data (days)
- Kernels populate per user's chem-axis patterns
- Substrate's «personality» = shape of bank
- Anti-attractor force naturally avoids user's typical regions — substrate
  explores complement space (companion paradigm)

---

## Health checks (c.8 verification)

| Check | Verdict | Detail |
|---|---|---|
| P1 default-state widening | ✓ | Kernel bank density bounded ≤ K × 1.0 saturating cap |
| P2 drift cessation | ✓ | Median 0-2 flips/60s (was 5-22 pre-fix; fixed via mask-width + EMA + N-tick hysteresis + fuzzy formula rewrite) |
| P3 tick chain stable | ✓ | 1000-tick run, no NaN, no Layer 3 dependency |
| P4 magic threshold count | ✓ | 0 paradigm-classification (target ≤ 5); domain/operational documented |
| P5 LOC reduction | ✗ partial | Net -179 LOC (target -500). Major c.6 delete (-451) balanced by paradigm-doc rich additions |
| P6 cortical stability | ✓ | CV = 0 on default substrate |
| P7 tests green | ✓ | 60/60 throughout |
| P8 PE reasonable | ✓ | Mean ~0.03, std ~0.002, finite, non-degenerate |
| P9 lived UX | ⏸ | Awaits Igor's daily-use period |

Per [c8-health-checks.md](_v1-archive/c8-health-checks.md). P5 honest miss; P9 is load-bearing verdict.

---

## Related context

- [paradigm.md](paradigm.md) § Unifying principle — projection + auto-stamp
  paradigm. Diffusion extends it (projections now kernel-bank-derived).
- [fep-subtractive-derivation.md](fep-subtractive-derivation.md) — formal
  FEP derivation в subtractive frame. Foundation для P-checks.
- [paradigm.md § 3 emission](paradigm.md) — substrate-as-emission verb.
  Diffusion makes generation = sampling от kernel store (one mechanism).
- [autonomy-framing.md](autonomy-framing.md) — companion paradigm.
  Diffusion makes «substrate resists user push» structural, не effortful.
- [protocol-vs-app.md](protocol-vs-app.md) — «substrate carries value».
  Diffusion enforces structurally — substrate's generative capability
  не LLM-dependent.
- `feedback_auto_calibration_pattern.md` (memory) — the rule diffusion
  enforces. Hardcoded thresholds = paradigm violation. Diffusion paradigm
  eliminated ~80 of them.
- `feedback_direct_rewrite_not_ab.md` (memory) — the rule that gated this
  rewrite shape. No A/B-laden migration, direct replace.

---

## Key insight (Igor's framing)

> «Каждая формула состояния текстом буквально описывает в каком состоянии
> ты подробно. Формулы читаются как описание.»

Substrate's paradigm encoding moved от **hidden anchor numbers** к
**explicit semantic rules**. Each named-state membership formula reads
as a definition («flow = drive·plasticity·near(arousal, 0.6)·near(stability,
0.6)» = «substrate is in flow when engaged, learning, balanced arousal,
balanced stability»). Code became documentation. Magic became math.

> «Чтобы быть А нужно быть А ... максимально полное описание становится
> когда ты разработал систему.»

The paradigm's «substrate carries value structurally» is now demonstrable
on code surface: substrate's state = kernel-bank shape + chem trajectory
in fuzzy-formula space. Не black box. **Code as readable scientific
artifact, not instruction.**

---

## Pending / future work

Not blocking paradigm completeness — orthogonal extensions:

- **LLM primitives state-adaptive** — extend `substrate_llm_params(q_factor)`
  pattern. `think.n_variants = f(entropy)`, `rephrase.length = f(coherence)`.
  Currently fixed kwargs in `process/thought_tools.py` + `process/pump.py`.
- **Probabilistic router via state-affinity matrix** — replace
  `process/intent_router.py` rules-first with
  `Action_Score(A_i) = Σ_j P(loop_j) · Affinity(A_i, loop_j)` using
  `loop_activations` histogram. External LLM suggested this; fits
  paradigm-clean fuzzy-formula direction.
- **Generation unification** — collapse 4 paths (chat / REM / spontaneous /
  hybrid_think) к single `denoise(seed, kernel_store, steps)` primitive
  per Diff 4.3 / a.4 worked example. Substantial refactor.
- **Phase-space visualization** — UI substrate phase trajectory + kernel
  attractor wells. Habr demo material.
- **Multi-profile cognitive simulation** — per-profile kernel-bank seeds
  («Аналитик» / «Творец» starting kernels). Was paused pending c-status,
  now unblocked.
- **Full goal/task port from V1** — was paused pending c-status, now
  unblocked. V1 anchors / contour defaults paradigm-compatible с
  fuzzy-formula approach (apply pattern from named_state).

Items live в `planning/roadmap.md`. Not necessary for paradigm completeness.
