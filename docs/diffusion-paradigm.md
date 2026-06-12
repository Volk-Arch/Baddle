# Substrate as diffusion paradigm

> Russian translation: [diffusion-paradigm.ru.md](diffusion-paradigm.ru.md).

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
> FEP derivation в subtractive frame).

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

### 4. Generation = recall = same *shape* (NOT one merged path)

**The relabel that IS real:** the pure-wave recall MECHANISM is subtractive —
«scan kernel store, score by resonance, blend cursor» is a denoising step
(wave_walk paradigm-relabel, a.4). And the duplicated *scan* IS centralised:
one semantic-channel primitive (`_resonant_snaps`, circular_similarity) + one
felt-channel primitive (`score_state_resonant`, phase_proximity). That is the
litmus-clean unification, and it shipped.

**The merge that must NOT happen (scrutinised 2026-06-10):** the original framing
«all 4 paths collapse to one `denoise(seed, kernel_store, steps)`» is OVER-REACH.
The four are genuinely different operations, not duplicated code:
- **wave_walk** = a multi-STEP cursor walk on the **semantic** channel
  (`circular_similarity`);
- **spontaneous_recall** = a single z-score outlier pick on the **felt** channel
  (`phase_proximity`) — a *different channel*, deliberately separate (semantic vs
  felt recall — collapsing them was rejected TWICE, see
  `feedback`/MEMORY «two channels»);
- **REM** = an offline 4-pass LLM consolidation cycle;
- **hybrid_think** = an iterative LLM tool-routing orchestrator.
Folding these into one primitive would merge the two recall channels AND abstract
over wave-sampling vs LLM-orchestration — anti-litmus (an abstraction over
different operations, not the deletion of a duplicate). STOP: this is mature.

### 5. Holographic resilience by construction

**Subtractive default:** lost unit = tiny suppression contribution missing,
distributed. Substrate continues, gradients route around dead unit.
**Robust by structure**, not via redundancy patches.

## Substrate's current behavior (live verification)

### Cold-start substrate
- Empty posteriors (kernel banks at K=0)
- chem stays near baseline (0.5, 0.5, ...) — denoising → baseline + small noise
- `named_state = explore` (fuzzy «plasticity + low arousal + moderate drive»)
- named_state proximities spread (~equidistant) — substrate «hasn't decided yet»
- `q_factor = 0`, `pattern_health` = coherence-derived
- `capacity_pressure` = (0, 0, 0) — no learned depletion

### With sensor input (HRV active, 500-1500 ticks)
- Posteriors absorb normalised values → kernels at user-typical chem positions
- chem drifts AWAY от kernel-rich regions (anti-attractor structural)
- Example: HRV-derived kernels at `hyst@0.805, aperture@0.003, damping@0.527`
  → chem drifts к `[0.52, 0.28, 0.61, 0.45, 0.07]` — distinctly «focus» region
- `named_state` transitions explore → focus
- named_state dominance shifts over time (explore ↔ focus ↔ rest …) — continuous Mode Blender over proximities, no discrete loop engine
- UI histogram shows full distribution — substrate's «mixed mode» visible

### With chat / accumulated user data (days)
- Kernels populate per user's chem-axis patterns
- Substrate's «personality» = shape of bank
- Anti-attractor force naturally avoids user's typical regions — substrate
  explores complement space (companion paradigm)

## Related context

- [paradigm.md](paradigm.md) § Unifying principle — projection + auto-stamp
  paradigm. Diffusion extends it (projections now kernel-bank-derived).
- [fep-subtractive-derivation.md](fep-subtractive-derivation.md) — formal
  FEP derivation в subtractive frame. Foundation для P-checks.
- [paradigm.md § 3 emission](paradigm.md) — substrate-as-emission verb.
  Diffusion makes generation = sampling от kernel store (one mechanism).
- [positioning.md](positioning.md) — companion paradigm.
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
- ~~**Generation unification** — collapse 4 paths to one `denoise` primitive.~~
  **Dropped (scrutinised 2026-06-10)** — see simplification #4 above: the per-
  channel scan unification already shipped; collapsing the 4 paths further would
  merge the deliberately-separate semantic/felt recall channels and abstract over
  wave-vs-LLM operations (anti-litmus). The mature state IS the goal.
- **Phase-space visualization** — UI substrate phase trajectory + kernel
  attractor wells. Habr demo material.
- **Multi-profile cognitive simulation** — per-profile kernel-bank seeds
  («Аналитик» / «Творец» starting kernels). Was paused pending c-status,
  now unblocked.
- **Full goal/task port from V1** — was paused pending c-status, now
  unblocked. V1 anchors / contour defaults paradigm-compatible с
  fuzzy-formula approach (apply pattern from named_state).

Items live в `planning/roadmap.md`. Not necessary for paradigm completeness.
