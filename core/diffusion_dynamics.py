"""Diffusion dynamics — the denoising step of chem ⊕ aux and its autonomous baseline
(`docs/fep-subtractive-derivation.ru.md`, `docs/substrate-autonomous-life.md`):

    du/dt = (baseline − u)·γ − ∇i_θ(u) + bias_force + σ·dW

∇i_θ — the suppression kernels (`SuppressionPosterior`, chem only) push the state off learned regions. No coupling
matrix and no gain knob: the kernels carry the structure and their weights saturate at 1. Body phases evolve separately.
"""

from __future__ import annotations

import math

import numpy as np

from .state_vector import AUX_AXES, CHEM_AXES, StateVector


_N_CHEM = len(CHEM_AXES)  # 5
_N_AUX = len(AUX_AXES)    # 3

# Default baselines when the caller has none — the StateVector defaults (chem 0.5, aux 0).
_DEFAULT_BASELINE_CHEM = np.full(_N_CHEM, 0.5)
_DEFAULT_BASELINE_AUX = np.zeros(_N_AUX)


def circadian_modulated_baseline(
    circadian_phase: float, amplitude: float = 0.15,
) -> np.ndarray:
    """Chem baseline over the day: each axis `0.5 + amplitude·cos(2π·(hour − peak)/24)`.
    `circadian_phase` ∈ [0, 2π): 0 = midnight, π = noon (`timewaves.phases()[0]`)."""
    hour = (float(circadian_phase) / (2 * math.pi)) * 24.0 % 24.0
    peaks = (9.0, 20.0, 13.0, 11.0, 23.0)  # gain, hyst, aperture, plasticity, damping
    return np.array([
        0.5 + amplitude * math.cos(2 * math.pi * (hour - peak) / 24.0)
        for peak in peaks
    ], dtype=float)


# Energy reservoir: spent per LLM call (`LLMGateway.chat`), recovered per tick while idle (`MainLoop.tick`).
# A thousand calls empty it; ~9000 idle ticks refill half.
ENERGY_COST_LLM_CALL: float = 0.001
ENERGY_RECOVERY_PER_TICK: float = 5.6e-5

VALENCE_BIAS: float = 0.1              # ambient mood set-point — a slight hedonic floor the felt valence drifts to

# Small beside the circadian ±0.15, so the daily arc dominates.
ENERGY_BASELINE_AMPLITUDE: float = 0.05   # max ±0.05 per axis
FELT_BASELINE_AMPLITUDE: float = 0.04

# Ultradian (90-min BRAC) and infradian (week) rhythms, as small as energy; all layers together keep the baseline
# well inside the chem clamp [0.05, 1.45].
ULTRADIAN_BASELINE_AMPLITUDE: float = 0.05
INFRADIAN_BASELINE_AMPLITUDE: float = 0.05

# Peak Wed noon: the trough (peak + π) falls on the Sat→Sun midnight, so the weekend is a dip of the rhythms, not a flag.
INFRADIAN_PEAK_PHASE: float = (2.5 / 7.0) * 2.0 * math.pi  # ≈ 2.244 rad (Wed noon)


def energy_baseline_offset(
    energy: float, amplitude: float = ENERGY_BASELINE_AMPLITUDE,
) -> np.ndarray:
    """Baseline offset from the energy reservoir, `energy` ∈ [0, 1] (0.5 → zero): fresh lifts gain and plasticity
    and lowers damping, tired the opposite."""
    pivot = float(energy) - 0.5  # ∈ [-0.5, +0.5]
    scale = pivot * 2.0 * amplitude  # ∈ [-amplitude, +amplitude]
    # axes: gain, hyst, aperture, plasticity, damping
    return np.array([scale, 0.0, 0.0, scale, -scale], dtype=float)


def felt_baseline_offset(
    felt: "np.ndarray | None", amplitude: float = FELT_BASELINE_AMPLITUDE,
) -> np.ndarray:
    """Chem baseline offset from the felt-sense `felt` = [valence, agency, burnout] (None → zero): valence lifts gain
    and hyst, agency lifts gain at half weight, burnout sags gain and raises damping."""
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
    """Baseline offset from the 90-min BRAC (`timewaves.phases()[1]`; 0 = focus peak, π = rest dip): aperture (NE)
    follows the cycle, plasticity at half weight."""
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
    """Baseline offset from the week (`timewaves.phases()[2]`; 0 = Mon 0:00): gain peaks Wed noon
    (`INFRADIAN_PEAK_PHASE`) and dips over the weekend; damping the inverse at half weight."""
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
    """Chem baseline of autonomous life: circadian ⊕ ultradian ⊕ infradian ⊕ energy ⊕ felt-sense offsets — the
    substrate cycles, tires and drifts in mood without any input (`docs/substrate-autonomous-life.md`)."""
    return (
        circadian_modulated_baseline(circadian_phase, circadian_amplitude)
        + ultradian_modulated_baseline(ultradian_phase)
        + infradian_modulated_baseline(infradian_phase)
        + energy_baseline_offset(energy)
        + felt_baseline_offset(felt)
    )


def denoising_step(
    state: StateVector,
    posteriors: dict,
    gamma: float,
    bias_force: np.ndarray | None = None,
    dt: float = 0.05,
    sigma: float = 0.02,
    rng: np.random.Generator | None = None,
    baseline_chem: np.ndarray | None = None,
    baseline_aux: np.ndarray | None = None,
) -> StateVector:
    """One Euler–Maruyama step of chem ⊕ aux → a new `StateVector`; body phases are copied untouched.

    posteriors: `{axis: SuppressionPosterior}` of the five chem axes (aux has no bank). gamma: relax rate, 1/s;
    dt: step, s; sigma: noise std per √s. bias_force: length `StateVector.n_units()`, only the chem ⊕ aux slots act.
    baseline_chem (5,) / baseline_aux (3,): the set-points; None → the StateVector defaults.
    """
    if rng is None:
        rng = np.random.default_rng()
    if baseline_chem is None:
        baseline_chem = _DEFAULT_BASELINE_CHEM
    if baseline_aux is None:
        baseline_aux = _DEFAULT_BASELINE_AUX

    # 1. Denoising drift — relax toward the baseline.
    drift_chem = (baseline_chem - state.chem) * gamma
    drift_aux = (baseline_aux - state.aux) * gamma

    # 2. Inhibition gradient — push away from posterior kernel centres (Langevin sampling of q ∝ exp(−i),
    #    fep-subtractive-derivation § 2.2, § 5.3). Chem only: aux's [−1, 1] felt scale does not fit a [0, 1]
    #    observation kernel (a bank there drags idle mood down); mood moves through the felt-sense.
    grad_i_chem = np.array(
        [posteriors[axis].inhibition_gradient(state.chem[i]) for i, axis in enumerate(CHEM_AXES)],
        dtype=float,
    )

    # 3. External bias (the discomfort load on aux[0]); the body slots of bias_force are ignored.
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

    # 6. Clamp with an interior margin: no axis pinned at zero (damping → 0 would blow up the balance ratio).
    np.clip(new_chem, 0.05, 1.45, out=new_chem)
    np.clip(new_aux, -0.95, 1.45, out=new_aux)

    return StateVector(chem=new_chem, aux=new_aux, body=state.body.copy())


def total_inhibition(state: StateVector, posteriors: dict) -> float:
    """`F_sub` surrogate — the suppression at the current chem point: the data term `i(s; x)` of
    `F_sub = H[q] + E_q[i] + const` (`docs/fep-subtractive-derivation.ru.md` § 2.3); `H[q]` changes slowly and is
    omitted. The appraisal reads its ΔF across an arousal shove."""
    return float(sum(
        posteriors[axis].project(float(state.chem[i])) for i, axis in enumerate(CHEM_AXES)
    ))
