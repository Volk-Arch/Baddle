"""Derived projections from state vector — computed per tick, never stored:
balance · named_state · Q-factor · the LLM sampling optics · the voice's prosody · the living heart's rate."""

from __future__ import annotations

import math

import numpy as np

from .state_vector import StateVector
from utils.swallow import swallowed


def _near(x, target):
    """Fuzzy «x около target»: a triangle ∈ [0, 1], 1 at target, 0 at distance 0.5. Scalar or ndarray."""
    return np.maximum(0.0, 1.0 - 2.0 * np.abs(np.asarray(x) - float(target)))


# ── Named-state rules — one structured source ──────────────────────────────
# Each named state = product of fuzzy factors over the 5 chem axes — a table a
# reader can argue with, not inline products.
# chem axes: 0=gain(DA/drive) · 1=hyst(5HT/stability) · 2=aperture(NE/arousal)
#            · 3=plasticity(ACh/learning) · 4=damping(GABA/recovery).
# factor = (axis, mode, target): mode ∈ {"hi": x, "lo": 1−x, "near": _near(x,t)}.

_STATE_RULES: dict[str, tuple[tuple[int, str, float | None], ...]] = {
    # Engaged drive + learning, balanced arousal/stability
    "flow":     ((0, "hi", None), (3, "hi", None), (2, "near", 0.6), (1, "near", 0.6)),
    # Stability + rest, low arousal
    "stable":   ((1, "hi", None), (4, "hi", None), (2, "lo", None)),
    # High arousal, no brakes (low hyst), engaged learning (ACh rises in sustained focus, Sarter et al.)
    "focus":    ((2, "near", 0.85), (1, "lo", None), (3, "hi", None)),
    # Learning, low arousal (wide cone), moderate drive
    "explore":  ((3, "hi", None), (2, "lo", None), (0, "near", 0.6)),
    # Extreme arousal + no inhibition (low damping AND low hyst)
    "overload": ((2, "near", 1.0), (4, "lo", None), (1, "lo", None)),
    # No drive, no arousal, no learning capacity
    "apathy":   ((0, "lo", None), (2, "lo", None), (3, "lo", None)),
    # Depleted but aroused — paradoxical, can't learn
    "burnout":  ((0, "lo", None), (2, "hi", None), (3, "lo", None)),
    # Max drive + max learning, narrow focus (low arousal)
    "insight":  ((0, "hi", None), (3, "hi", None), (2, "lo", None)),
}


def _factor_value(x, mode: str, target):
    """One fuzzy factor's membership ∈ [0, 1]. Vectorized (scalar or ndarray)."""
    if mode == "hi":
        return x
    if mode == "lo":
        return 1.0 - x
    return _near(x, target)


def _named_state_memberships(state):
    """Fuzzy membership ∈ [0, 1] of each named state — the product of its `_STATE_RULES` factors.

    `state` is a `StateVector` (→ dict of floats) or a chem ndarray `(..., 5)` (→ dict of ndarrays with the
    last dim collapsed; the felt-sense reads burnout this way). Argmax is `named_state`.
    """
    chem = state.chem if hasattr(state, "chem") else np.asarray(state)
    raw = {}
    for name, factors in _STATE_RULES.items():
        m = None
        for axis, mode, target in factors:
            f = _factor_value(chem[..., axis], mode, target)
            m = f if m is None else m * f
        raw[name] = m
    # Scalar path: caller passed StateVector, expects dict of floats.
    if hasattr(state, "chem"):
        return {k: float(v) for k, v in raw.items()}
    return raw


def balance(state: StateVector) -> float:
    """(DA · NE · ACh) / (5HT · GABA) — healthy corridor [0.5, 1.5].

    The denominator floor 0.01 keeps the value readable at extreme chem.
    """
    gain, hyst, aperture, plasticity, damping = state.chem
    return float((gain * aperture * plasticity) / max(hyst * damping, 0.01))


def named_state(state: StateVector) -> str:
    """Current named state — argmax of the fuzzy memberships (`_STATE_RULES`)."""
    return max(_named_state_memberships(state).items(), key=lambda kv: kv[1])[0]


def posterior_confidence(posterior) -> float:
    """Confidence ∈ [0, 1] about one axis — the max kernel weight of its inhibition bank; empty bank → 0."""
    if posterior is None or posterior.kernel_count == 0:
        return 0.0
    return float(min(1.0, posterior.kernel_weights.max()))


def q_factor(
    posteriors: dict,
    body_phases: np.ndarray,
) -> float:
    """Resonator quality factor ∈ [0, 1] — precision × coherence (`docs/substrate-now.ru.md` §9).

    Precision: mean kernel-bank confidence over the chem posteriors; kernels come only from lived surprises,
    so a newborn reads 0. Coherence: Kuramoto order parameter of the body ring only — timewaves are
    wall-clock angles that never lock with the body and would make coherence follow the time of day.
    """
    if posteriors:
        precision = float(np.mean(
            [posterior_confidence(p) for p in posteriors.values()],
        ))
    else:
        precision = 0.0

    phases = np.asarray(body_phases, dtype=float)
    if phases.size == 0:
        coherence = 0.0
    else:
        coherence = float(np.abs(np.exp(1j * phases).mean()))

    return float(max(0.0, min(1.0, precision * coherence)))


# LLM sampling bounds — part of the formula (API-param ranges), not free coefficients.
_LLM_TEMP_MIN = 0.1
_LLM_TEMP_MAX = 1.5
_LLM_TOP_P_MIN = 0.7
_LLM_TOP_P_MAX = 0.95
# cone depth (top_k) and rotation (penalties) — the optics axes beyond aperture (temperature/top_p)
_LLM_TOP_K_MIN = 20            # sharp cone — focused sampling, anti-hallucination
_LLM_TOP_K_MAX = 100          # wide cone — rare tokens
_LLM_FREQ_PENALTY_MAX = 0.6   # wide cone rotates the beam — anti-recursion/tautology
_LLM_PRES_PENALTY_MAX = 0.6   # wide cone explores new tokens
_LLM_COMPLETION_TEMP = 0.3    # max temperature drop for a collected held portrait (apart from Q and chem)


def substrate_llm_params(q_factor_value: float, state=None,
                         collectedness: float | None = None) -> dict:
    """Q-factor ⊕ chem ⊕ collectedness → LLM sampling params: state colours the decoding, never the prompt.

    1. Q (cone optics): temperature = 1 − Q, top_p = 0.5 + 0.5·Q; top_k and both penalties grow with 1 − Q.
       Each is clamped to its `_LLM_*` bounds.
    2. Chem nudges (when `state` is given): NE above 0.5 raises temperature and lowers top_p; 5HT below 0.5
       raises temperature; ACh above 0.5 raises frequency_penalty.
    3. Collectedness — the held portrait's coherence (`BeliefCore.coherence`), a tone, not a reward: above
       the scattered-field level 0.5 it lowers temperature by up to `_LLM_COMPLETION_TEMP`. None → neutral.

    Used by `LLMGateway.chat` when `LLMConfig.substrate_modulation=True`.
    """
    p = max(0.0, min(1.0, float(q_factor_value)))
    wide = 1.0 - p  # wide-cone / exploratory factor
    temperature = max(_LLM_TEMP_MIN, min(_LLM_TEMP_MAX, 1.0 - p))
    top_p = max(_LLM_TOP_P_MIN, min(_LLM_TOP_P_MAX, 0.5 + 0.5 * p))
    top_k = int(round(_LLM_TOP_K_MIN + wide * (_LLM_TOP_K_MAX - _LLM_TOP_K_MIN)))
    freq_penalty = wide * _LLM_FREQ_PENALTY_MAX
    pres_penalty = wide * _LLM_PRES_PENALTY_MAX

    if state is not None:
        chem = state.chem
        # NE excess — surprise / arousal directly spreads distribution.
        ne_excess = max(0.0, float(chem[2]) - 0.5)
        temperature = min(_LLM_TEMP_MAX, temperature + ne_excess * 0.4)
        top_p = max(_LLM_TOP_P_MIN, top_p - ne_excess * 0.08)
        # 5HT deficit — low confidence widens cone.
        sht_deficit = max(0.0, 0.5 - float(chem[1]))
        temperature = min(_LLM_TEMP_MAX, temperature + sht_deficit * 0.3)
        # ACh excess — encoding mode suppresses repetition (fresh content).
        ach_excess = max(0.0, float(chem[3]) - 0.5)
        freq_penalty = min(
            _LLM_FREQ_PENALTY_MAX, freq_penalty + ach_excess * 0.4,
        )

    # a scattered field sits at ~0.5: map [0.5, 1] → [0, 1] and only sharpen above it
    if collectedness is not None:
        collected = max(0.0, 2.0 * float(collectedness) - 1.0)
        temperature = max(_LLM_TEMP_MIN, temperature - collected * _LLM_COMPLETION_TEMP)

    return {
        "temperature": round(temperature, 3),
        "top_p": round(top_p, 3),
        "top_k": top_k,
        "frequency_penalty": round(freq_penalty, 3),
        "presence_penalty": round(pres_penalty, 3),
    }


# Voice prosody bounds around the synthesizer's neutral (F0_BASE, rate 1.0): state moves the voice
# within a humane range.
_VOICE_F0_SPAN = 0.12      # valence swings F0 by up to ±12% (≈ ±14 Hz at 120)
_VOICE_F0_AROUSAL = 0.06   # arousal lifts F0 by up to +6% (excited voice sits higher)
_VOICE_RATE_SPAN = 0.45    # arousal swings tempo: chem[2] 0→1.5 maps ≈ 0.86×..1.2×
_VOICE_RATE_MIN, _VOICE_RATE_MAX = 0.8, 1.25


def substrate_voice_params(state) -> dict:
    """Substrate state → the voice's prosody {f0 (Hz), rate}: state changes how it sounds, never the words.

      rate — arousal (chem[2], NE): excited speaks faster.
      f0   — valence (aux[0]): warm sits higher, heavy lower; arousal adds a small lift regardless of sign.

    Neutral state (chem[2]=0.5, aux[0]=0) → exactly (F0_BASE, 1.0). Malformed state → neutral."""
    from process.piper_voice import F0_BASE
    f0, rate = float(F0_BASE), 1.0
    try:
        a_dev = float(state.chem[2]) - 0.5          # arousal departure from baseline
        v = max(-1.0, min(1.0, float(state.aux[0])))  # live felt valence
        rate = max(_VOICE_RATE_MIN, min(_VOICE_RATE_MAX, 1.0 + a_dev * _VOICE_RATE_SPAN))
        f0 = F0_BASE * (1.0 + v * _VOICE_F0_SPAN
                        + max(0.0, a_dev) * _VOICE_F0_AROUSAL)
    except Exception:
        swallowed()
    return {"f0": round(f0, 2), "rate": round(rate, 3)}


def aperture_radians(
    state: StateVector,
    min_aperture: float = math.pi / 12,   # ~15° — narrowest sustained focus
    max_aperture: float = math.pi / 2,    # ~90° — diffuse / scanning mode
) -> float:
    """Cone aperture in radians: higher NE (chem[2], clamped to [0, 1]) → narrower cone.

    chem[2] = 0 → `max_aperture` (diffuse); chem[2] = 1 → `min_aperture` (sharp).
    """
    ne = float(max(0.0, min(1.0, state.chem[2])))
    return float(min_aperture + (max_aperture - min_aperture) * (1.0 - ne))


# ── Biological time — the substrate's living heart + breath ─────────────────
# Expressed rates only — the avatar beats and breathes at them; they do not drive the integration.
_HR_BPM_BASE, _HR_BPM_SPAN = 56.0, 56.0          # ~56 calm … ~112 aroused
_BREATH_PM_BASE, _BREATH_PM_SPAN = 7.0, 11.0     # ~7 calm/deep … ~18 aroused


def bio_rhythm(state: StateVector) -> dict:
    """Heart and breath rate from arousal: drive = NE minus a small GABA brake, clamped to [0, 1].

    Returns BPM, breaths per minute, their Hz for the avatar, and the drive. A projection only.
    """
    ne = float(state.chem[2])        # aperture / arousal
    gaba = float(state.chem[4])      # damping / recovery
    drive = max(0.0, min(1.0, ne - 0.25 * (gaba - 0.5)))
    hr_bpm = _HR_BPM_BASE + _HR_BPM_SPAN * drive
    breath_pm = _BREATH_PM_BASE + _BREATH_PM_SPAN * drive
    return {
        "hr_bpm": round(hr_bpm, 1),
        "breath_per_min": round(breath_pm, 1),
        "hr_hz": round(hr_bpm / 60.0, 4),
        "breath_hz": round(breath_pm / 60.0, 4),
        "drive": round(drive, 3),
    }
