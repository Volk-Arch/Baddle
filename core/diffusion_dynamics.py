"""Diffusion dynamics — denoising step (subtractive paradigm, workstream c.3
в `docs/diffusion-paradigm.md`).

```
du/dt = (baseline - u) · γ - ∇i_θ(u) + bias_force + σ · dW
```

Where:
- `baseline` — max-entropy default state (chem uniform 0.5, aux 0.0). Substrate's
  «free» configuration when no posterior pressure is present.
- `γ` — denoise rate (relax toward baseline; replaces additive anchor α).
- `∇i_θ(u)` — gradient of suppression at `u` from `SuppressionPosterior` bank.
  Pushes state AWAY from kernel-rich regions (anti-attractor by structure).
- `bias_force` — optional external nudge vector (general SDE input; no live
  caller after the PE-cluster collapse, orthogonal к structural anti-attractor).
- `σ · dW` — exploration noise (Euler-Maruyama).

Per `docs/fep-subtractive-derivation.md` § 2.3 free energy form `F_sub =
H[q] + E_q[i(s)] + const` + § 5.3 belief-update gradient (Boltzmann-Gibbs).

**Hopfield coupling dropped.** Additive frame had `du/dt = -∇U = w·u - α·u + b`
(recurrent Hebbian + anchor + bias). Subtractive replaces this entirely:
substrate's «free» dynamics no longer thread chem axes через coupling matrix —
inhibition kernels carry the learned structure instead. `Substrate.couplings`
still maintained для Hebbian updates that feed cortical / wave layers; chem
state evolution decouples от it.

**No magic gain knob (paradigm correction 2026-05-16).** Earlier ship had
`inhibition_gain` ad-hoc multiplier masking unstable defaults — pure tuning
constant, paradigm violation per `feedback_auto_calibration_pattern`.
Removed. Stability comes от structure: kernel weights saturate ≤ 1.0 в
`SuppressionPosterior._absorb_observation`, default width 0.4 (axis range /
~4), cold-start posteriors empty (no planted prior kernel). With these,
math runs unscaled.

**Body phases unchanged** — cos/sin slots evolved separately via
`evolve_body_phases` (Kuramoto). Same as in additive frame.
"""

from __future__ import annotations

import math

import numpy as np

from .state_vector import AUX_AXES, CHEM_AXES, StateVector


_N_CHEM = len(CHEM_AXES)  # 5
_N_AUX = len(AUX_AXES)    # 3

# Default baselines — max-entropy defaults для chem / aux ranges.
# chem ∈ [0, 1.5] → midpoint 0.5 (matches StateVector default).
# aux  ∈ [-1, 1.5] → 0.0 (neutral, matches StateVector default).
# Public: phase_space + other diagnostic projections derive от these
# rather than duplicate the numbers (single source of truth).
DEFAULT_BASELINE_CHEM = np.full(_N_CHEM, 0.5)
DEFAULT_BASELINE_AUX = np.zeros(_N_AUX)
# Mean-reversion rate, calibrated for dt = the real tick interval (0.2s @ 5Hz) so
# model time = wall-clock. Real-time τ = 1/(gamma·dt·tick_hz) = 1/(0.125·0.2·5) ≈ 8 s
# (unchanged from the old gamma=0.5 at dt=0.05 — same real τ, the dt-fix only made
# body/chem run in real seconds instead of 0.25× realtime). Shared by phase_space's
# gradient-field viz so the picture matches the live substrate.
DEFAULT_GAMMA: float = 0.125

# Back-compat aliases (private names existed pre-refactor)
_DEFAULT_BASELINE_CHEM = DEFAULT_BASELINE_CHEM
_DEFAULT_BASELINE_AUX = DEFAULT_BASELINE_AUX


def circadian_modulated_baseline(
    circadian_phase: float, amplitude: float = 0.15,
) -> np.ndarray:
    """5-axis chem baseline modulated by circadian phase — substrate's «heart».

    `circadian_phase` ∈ [0, 2π]: 0 = midnight, π = noon. Sourced от
    `Substrate.timewaves.phases()[0]` (the slowest carrier).

    Per-axis cosine modulation centered on time-of-day peaks (24h cycle):
      gain (DA, drive)         peaks ~9am  — morning engagement
      hyst (5HT, stability)    peaks ~8pm  — evening grounding
      aperture (NE, arousal)   peaks ~1pm  — midday alertness
      plasticity (ACh, learn)  peaks ~11am — late-morning learning
      damping (GABA, recovery) peaks ~11pm — night quiet

    Each axis: `0.5 + amplitude × cos(2π × (hour - peak_hour) / 24)`.
    Default amplitude=0.15 keeps все axes in `[0.35, 0.65]` healthy
    corridor — gentle modulation, not extreme. Substrate's chemistry
    drifts с daily cycle even без user/sensor input.

    Per docs/substrate-autonomous-life.md (Option A): substrate's
    «internal driver / heart» = circadian phase. Time becomes substrate's
    biology, not just a label.
    """
    hour = (float(circadian_phase) / (2 * math.pi)) * 24.0 % 24.0
    peaks = (9.0, 20.0, 13.0, 11.0, 23.0)  # gain, hyst, aperture, plasticity, damping
    return np.array([
        0.5 + amplitude * math.cos(2 * math.pi * (hour - peak) / 24.0)
        for peak in peaks
    ], dtype=float)


# Layer 2 — homeostatic energy reservoir.
# Energy depletes per LLM call (push-based at LLMGateway.chat entry);
# recovers slowly while idle (per-tick in MainLoop.tick).
# Calibration target: «substrate не выгорает от 5 задач» (Igor anchor).
# В реальности 1 task = до 50 LLM calls (cognitive_engine.hybrid_think
# convergence loop — «пока не сойдётся»). С учётом этого:
#   1 task @ ceiling (50 calls × 0.001) = -0.05  (1.0 → 0.95, barely
#                                                   noticeable nudge)
#   5 tasks @ ceiling (~250 calls)      = -0.25  (1.0 → 0.75 — tired,
#                                                   functional, NOT burnout)
#   10 tasks @ ceiling (~500 calls)     = -0.50  (mid fatigue corridor)
#   20 tasks @ ceiling (~1000 calls)    = -1.00  (burnout, recovery needed)
# Recovery: 30min idle @ 5Hz tick ≈ 9000 ticks × 5.6e-5 ≈ 0.5 (full
# recovery from half-depleted).
ENERGY_COST_LLM_CALL: float = 0.001
ENERGY_RECOVERY_PER_TICK: float = 5.6e-5

# Layer 3 — emotional weather (now the felt-sense, core/felt_sense.py). The
# valence AR(1) random walk was retired: mood is evidence-driven slow state.
# VALENCE_BIAS survives as the ambient mood set-point — the slight positive
# «hedonic floor» (Igor's spec) the felt-sense valence drifts toward, modulated
# by goal-pressure via substrate.valence_bias_modulation.
VALENCE_BIAS: float = 0.1              # slight positive ambient mood set-point

# Baseline modulation amplitudes — kept small so Layers 2+3 add texture,
# Layer 1 (circadian, ±0.15) still dominates daily arc.
ENERGY_BASELINE_AMPLITUDE: float = 0.05   # max ±0.05 per axis
FELT_BASELINE_AMPLITUDE: float = 0.04  # max ±0.04 on gain/hyst

# Natural-rhythm extensions — ultradian (90min BRAC) + infradian (7-day
# week). Both subtle (±0.05) so Layer 1 circadian still dominates daily
# arc. Together max excursion ≈ 0.34 per axis → baseline ∈ [0.16, 0.84],
# stays inside healthy chem corridor [0.05, 1.45].
ULTRADIAN_BASELINE_AMPLITUDE: float = 0.05
INFRADIAN_BASELINE_AMPLITUDE: float = 0.05

# Infradian peak phase — Wed noon. Was π (Thu midnight) by pure offset,
# но это оставляло Saturday в neutral inflection (Sat midnight gain
# +0.011, fading к 0 noon). Bumped 12h earlier к (2.5/7)·2π ≈ 2.244 rad
# так что cos trough приходится на Sun midnight (peak + π) — весь
# weekend (Sat afternoon → Sun → Mon early morning) сидит в dip.
#
# Это даёт emergent «выходные = все циклы вниз»: Sun midnight совпадает
# с circadian gain low + infradian deepest + ultradian BRAC trough →
# substrate в максимально-rest корридоре. Понятие «weekend» получается
# наложением трёх биологических ритмов жизни, а не отдельным флагом
# в коде. Igor's anchor 2026-05-18.
INFRADIAN_PEAK_PHASE: float = (2.5 / 7.0) * 2.0 * math.pi  # ≈ 2.244 rad (Wed noon)


def energy_baseline_offset(
    energy: float, amplitude: float = ENERGY_BASELINE_AMPLITUDE,
) -> np.ndarray:
    """5-axis baseline offset от energy reservoir (Layer 2).

    `energy` ∈ [0, 1]: 1.0 = full / fresh, 0.0 = burnout.

    High energy → more drive (gain↑), more learning (plast↑), less rest
    (damping↓). Low energy → opposite — substrate gets «tired когда
    работает», pushed toward recovery corridor. Hyst + aperture left
    untouched (energy orthogonal к stability + arousal).

    Centred at `energy=0.5` → zero offset (homeostatic midpoint).
    """
    pivot = float(energy) - 0.5  # ∈ [-0.5, +0.5]
    scale = pivot * 2.0 * amplitude  # ∈ [-amplitude, +amplitude]
    # axes: gain, hyst, aperture, plasticity, damping
    return np.array([scale, 0.0, 0.0, scale, -scale], dtype=float)


# Layer 2 EXISTENTIAL FLOOR — homeostatic rootedness (Damasio core consciousness): the felt-
# sense should have a real BOTTOM, not just a colour. The mild linear energy offset above is
# «устал»; THIS is «угасаю» — a nonlinear valence dip as the reservoir nears collapse, the
# stake that mobilises (it pushes valence down → the recovery drive fires harder, existing
# path). Feeling = the body relative to survival.
_EXISTENTIAL_CRITICAL: float = 0.15   # below this the reservoir is nearing collapse
_EXISTENTIAL_MAX_DIP: float = 0.35    # full existential pull at empty (steeper than mood)


def existential_floor(energy: float) -> float:
    """Nonlinear negative valence push as the energy reservoir nears collapse — the
    homeostatic stake under the felt-sense. 0 above the critical tail; rises QUADRATICALLY
    (steep near empty) to −_EXISTENTIAL_MAX_DIP at 0. Damasio: feeling is the body relative
    to survival — this is where valence stops being decorative and starts being at stake."""
    e = max(0.0, float(energy))
    if e >= _EXISTENTIAL_CRITICAL:
        return 0.0
    frac = (_EXISTENTIAL_CRITICAL - e) / _EXISTENTIAL_CRITICAL   # 0 → 1 as e → 0
    return -_EXISTENTIAL_MAX_DIP * (frac * frac)                 # quadratic — steep near empty


def felt_baseline_offset(
    felt: "np.ndarray | None", amplitude: float = FELT_BASELINE_AMPLITUDE,
) -> np.ndarray:
    """5-axis chem baseline offset from the felt-sense (Layer 3) — the slow
    interoceptive state biases chemistry, so a mood has INERTIA. Replaces the
    old valence-only AR(1) offset: now valence + agency + burnout.

    `felt` = [valence, agency, burnout]; None -> neutral (zero offset).
      - valence (good mood)  -> gain (DA) up + hyst up (drive + stability).
      - agency  (in-control) -> gain up half-weight (engaged); helpless = withdrawn.
      - burnout (depleted)   -> gain (DA) DOWN + damping up. This wires the long-
        intended burnout->DA pull (was dead on the decoupled Hopfield matrix;
        см. docs/can-baddle-develop-depression.md): sustained burnout sags the DA
        set-point, so recovery genuinely takes a while, not one good moment.
    axes: gain, hyst, aperture, plasticity, damping.
    """
    if felt is None:
        return np.zeros(5, dtype=float)
    v = float(felt[0])
    ag = float(felt[1])
    bo = float(felt[2])
    return np.array([
        (v + 0.5 * ag - bo) * amplitude,   # gain (DA): mood+agency lift, burnout drags down
        v * amplitude * 0.5,               # hyst: good mood = stability
        0.0,                               # aperture
        0.0,                               # plasticity
        bo * amplitude * 0.5,              # damping: burnout -> pushed toward rest
    ], dtype=float)


def ultradian_modulated_baseline(
    ultradian_phase: float, amplitude: float = ULTRADIAN_BASELINE_AMPLITUDE,
) -> np.ndarray:
    """5-axis baseline offset от BRAC (Basic Rest-Activity Cycle, 90min).

    `ultradian_phase` ∈ [0, 2π]: 0 = start of focus phase, π = transition
    к rest, 2π = back к next focus phase.

    Biology: ultradian cycle drives intra-day attention waves. Top of
    cycle = NE-driven focus peak (aperture↑) с mild plasticity boost
    (learning windows). Bottom = natural rest dip (aperture↓), useful
    к recognise когда substrate's «not lazy, just dipping into BRAC
    trough». Sourced от `Substrate.timewaves.phases()[1]`.
    """
    cos_phase = math.cos(float(ultradian_phase))
    return np.array([
        0.0,                            # gain — circadian + valence territory
        0.0,                            # hyst — slow stability, не ultradian
        cos_phase * amplitude,          # aperture — NE arousal
        cos_phase * amplitude * 0.5,    # plasticity — mild learning window
        0.0,                            # damping — circadian carries night
    ], dtype=float)


def infradian_modulated_baseline(
    infradian_phase: float, amplitude: float = INFRADIAN_BASELINE_AMPLITUDE,
) -> np.ndarray:
    """5-axis baseline offset от weekly cycle (7-day infradian).

    `infradian_phase` ∈ [0, 2π]: 0 = Mon 0:00, π = mid-week midnight Thu,
    2π = end of Sun. Sourced от `Substrate.timewaves.phases()[2]`.

    Biology + culture: mid-working-week flow window (peak Wed noon);
    weekend rest cycle (Sat afternoon → Sun → Mon early morning sits
    в the trough). Damping inverts с half-weight (weekend ↑damping).

    Peak phase = (2.5/7) × 2π ≈ 2.244 rad = Wed noon. Trough at
    `peak + π` = Sun midnight. By shifting from a pure π-offset (Thu
    midnight peak, which left Saturday neutral) к Wed noon, the entire
    Sat-Sun span lands в the gain dip — matches Igor's «выходные = все
    циклы падают» anchor.
    """
    cos_phase = math.cos(float(infradian_phase) - INFRADIAN_PEAK_PHASE)
    return np.array([
        cos_phase * amplitude,            # gain — Wed-noon peak / weekend trough
        0.0,                              # hyst — slow stability constant
        0.0,                              # aperture — ultradian territory
        0.0,                              # plasticity — circadian territory
        -cos_phase * amplitude * 0.5,     # damping — inverse, weekend rest
    ], dtype=float)


def autonomous_baseline(
    circadian_phase: float,
    energy: float = 1.0,
    felt: "np.ndarray | None" = None,
    ultradian_phase: float = 0.0,
    infradian_phase: float = 0.0,
    circadian_amplitude: float = 0.15,
) -> np.ndarray:
    """Composite chem baseline — all autonomous-life layers.

    Sum of five independent modulations sharing the same baseline
    primitive:
      - circadian   (±0.15 — Layer 1, daily arc)
      - ultradian   (±0.05 — BRAC 90min, aperture / mild plasticity)
      - infradian   (±0.05 — week, mid-week gain peak / weekend damping)
      - energy      (±0.05 — Layer 2, fatigue offset)
      - valence     (±0.04 — Layer 3, mood weather)

    Max total excursion ≈ 0.34 per axis → baseline ∈ [0.16, 0.84],
    well inside healthy chem corridor [0.05, 1.45].

    Substrate's autonomous chemistry: cycles с day + 90-min BRAC +
    weekly rhythm, tires when working, drifts in mood — all без
    user/sensor input. См. docs/substrate-autonomous-life.md.

    `ultradian_phase` + `infradian_phase` default к 0 для callers that
    don't have them; only the circadian modulation fires (legacy
    Layer-1-only behavior).
    """
    return (
        circadian_modulated_baseline(circadian_phase, circadian_amplitude)
        + ultradian_modulated_baseline(ultradian_phase)
        + infradian_modulated_baseline(infradian_phase)
        + energy_baseline_offset(energy)
        + felt_baseline_offset(felt)
    )


def denoising_step(
    state: StateVector,
    posteriors: dict | None = None,
    gamma: float = DEFAULT_GAMMA,
    bias_force: np.ndarray | None = None,
    dt: float = 0.05,
    sigma: float = 0.02,
    rng: np.random.Generator | None = None,
    baseline_chem: np.ndarray | None = None,
    baseline_aux: np.ndarray | None = None,
) -> StateVector:
    """One Euler-Maruyama denoising step.

    Returns new `StateVector` with chem + aux evolved one step; body phases
    untouched (handled separately by `evolve_body_phases` Kuramoto).

    Args:
        state: current substrate state.
        posteriors: `{axis_name: SuppressionPosterior}` — if None, treated as
            empty (state denoises к baseline без inhibition force). Only the
            CHEM axes exert force; aux banks are recognition stores (see § 2).
        gamma: relax-toward-baseline rate. Substrate без input drifts к
            baseline over ~1/γ ticks.
        bias_force: optional external force vector matching
            `StateVector.n_units()` (chem + aux + body slots). Only the
            chem + aux slots are applied; body slots ignored.
        dt: integration step (seconds equivalent).
        sigma: exploration noise std.
        rng: PRNG; defaults к `np.random.default_rng()`.
        baseline_chem: override max-entropy baseline для chem (5-vec).
        baseline_aux: override max-entropy baseline для aux (3-vec).
    """
    if rng is None:
        rng = np.random.default_rng()
    if baseline_chem is None:
        baseline_chem = _DEFAULT_BASELINE_CHEM
    if baseline_aux is None:
        baseline_aux = _DEFAULT_BASELINE_AUX

    # 1. Denoising drift — relax toward max-entropy baseline.
    drift_chem = (baseline_chem - state.chem) * gamma
    drift_aux = (baseline_aux - state.aux) * gamma

    # 2. Inhibition gradient — push state away from posterior kernel centres.
    # Per docs/fep-subtractive-derivation.md § 2.2 (q ∝ exp(-i)) and § 5.3
    # (Boltzmann-Gibbs gradient identity), substrate samples от q via Langevin
    # SDE `du = -∇i · dt + σ dW`. Per-axis kernel-bank gradient computed by
    # `_inhibition_gradient`. CHEM ONLY: aux posteriors exert no state force
    # (deleted 2026-06-11). They live in the [0,1] sensor domain while
    # state.aux is [−1,1] around neutral 0, so ANY outcome kernel (success
    # 0.65 / miss 0.35) sat above neutral and dragged idle mood DOWN —
    # probed: one completed goal −0.075 idle valence, 20 → −0.38; the
    # «positive толчок» the goal docs promised was the additive-era
    # «nudge toward» that the c.2 absorb swap silently inverted. Aux
    # kernels remain RECOGNITION stores (capacity affect-pressure, Q-factor
    # precision, evening diary); mood pushes live in the felt organ
    # (outcome → _pending_felt_agency) + the goal_pressure coupling.
    grad_i_chem = np.zeros(_N_CHEM)
    if posteriors:
        for i, axis in enumerate(CHEM_AXES):
            post = posteriors.get(axis)
            if post is not None:
                grad_i_chem[i] = _inhibition_gradient(post, state.chem[i])

    # 3. External bias (optional nudge vector; no live caller). Body slots
    # ignored — bias_force vector matches full StateVector layout but only
    # chem + aux slots influence the step.
    if bias_force is not None:
        bias_chem = bias_force[:_N_CHEM]
        bias_aux = bias_force[_N_CHEM:_N_CHEM + _N_AUX]
    else:
        bias_chem = np.zeros(_N_CHEM)
        bias_aux = np.zeros(_N_AUX)

    # 4. Stochastic step (Euler-Maruyama).
    noise_chem = sigma * np.sqrt(dt) * rng.standard_normal(_N_CHEM)
    noise_aux = sigma * np.sqrt(dt) * rng.standard_normal(_N_AUX)

    new_chem = (
        state.chem
        + (drift_chem - grad_i_chem + bias_chem) * dt
        + noise_chem
    )
    new_aux = (
        state.aux
        + (drift_aux + bias_aux) * dt
        + noise_aux
    )

    # 5. NaN/Inf guard — reset к baseline if blew up.
    if not (np.all(np.isfinite(new_chem)) and np.all(np.isfinite(new_aux))):
        new_chem = baseline_chem.copy()
        new_aux = baseline_aux.copy()

    # 6. Clamp к biological ranges с interior margin — substrate stays
    # «alive» в every axis, none pinned к absolute zero. Igor's «baddle
    # must live, have internal heart». Prevents degenerate states like
    # damping=0 → balance formula divide-by-tiny → millions. Interior
    # floor 0.05 keeps минимальный drive в каждой axis; ceiling 1.45
    # symmetric around midpoint 0.5 (balance corridor 0.5..1.5 healthy).
    np.clip(new_chem, 0.05, 1.45, out=new_chem)
    np.clip(new_aux, -0.95, 1.45, out=new_aux)

    return StateVector(chem=new_chem, aux=new_aux, body=state.body.copy())


# Stuck-state annealing — when the substrate is detected stuck (PE-variance
# plateau → G8 «novelty» signal) the phase field already gets a perturb_K kick;
# this is the chem counterpart. A one-shot stochastic shake of the chem axes to
# escape a chem attractor (low-5HT basin / axes pinned in a corner). Annealing,
# NOT a directed push — zero-mean noise, like the per-tick diffusion σ but
# escalated for a detected stuck-state. Magnitude ≈ 4× the baseline diffusion
# σ (sigma_amp ≈ 0.02), so it's a relative annealing strength, not a magic level.
STUCK_CHEM_ANNEAL_STD: float = 0.08


def perturb_chem(
    state: StateVector,
    magnitude: float = STUCK_CHEM_ANNEAL_STD,
    rng: "np.random.Generator | None" = None,
) -> None:
    """Inject a one-shot zero-mean Gaussian into the chem axes (in place),
    clamped to the healthy corridor [0.05, 1.45] — a stochastic escape from a
    chem attractor. Mirrors `phase_dynamics.perturb_K` on the chem side."""
    rng = rng or np.random.default_rng()
    noise = magnitude * rng.standard_normal(state.chem.shape)
    np.clip(state.chem + noise, 0.05, 1.45, out=state.chem)


def _inhibition_gradient(posterior, u: float) -> float:
    """`∂i/∂u` for `SuppressionPosterior` kernel bank.

    `i(u) = Σ_k weight_k · gaussian(u; centre_k, width)`
    `∂i/∂u = Σ_k weight_k · gaussian(u; centre_k, width) · -(u - centre_k) / width²`

    Sign: when `u > centre_k`, gradient is negative (`i` decreasing as `u`
    moves further above `centre_k`). The SDE applies `-∂i/∂u`, so positive
    correction → `u` increases → moves AWAY from `centre_k`. Anti-attractor
    by construction.
    """
    if posterior.kernel_centres.size == 0:
        return 0.0
    w = float(posterior.kernel_width)
    if w <= 0:
        return 0.0
    diffs = float(u) - posterior.kernel_centres
    norm = 1.0 / (w * math.sqrt(2.0 * math.pi))
    gaussians = norm * np.exp(-0.5 * (diffs / w) ** 2)
    grad = -float(
        np.dot(posterior.kernel_weights, gaussians * diffs / (w * w))
    )
    return grad


def total_inhibition(state: StateVector, posteriors: dict | None) -> float:
    """`F_sub` surrogate — sum of suppression projected at current chem + aux
    coordinates. Replaces additive `core.energy.energy()` in ranking and
    diagnostic contexts (`Generator.imagine` trajectory selection, runtime
    `F` metric для tick history + summary).

    Per `docs/fep-subtractive-derivation.md` § 2.3:
    `F_sub[q; x] = H[q] + E_q[i(s; x)] + const`. Evaluated at a single sample
    `s`, the data-fit term reduces to `i(s; x)` — что мы и считаем здесь.
    Entropy term `H[q]` depends on full distribution shape — omitted as
    a per-tick constant (kernel bank shape is slow-varying across one tick).
    """
    if not posteriors:
        return 0.0
    total = 0.0
    for i, axis in enumerate(CHEM_AXES):
        post = posteriors.get(axis)
        if post is not None:
            total += post.project(float(state.chem[i]))
    for i, axis in enumerate(AUX_AXES):
        post = posteriors.get(axis)
        if post is not None:
            total += post.project(float(state.aux[i]))
    return float(total)
