"""Derived projections from state vector — computed per tick, never stored.

MVP: balance + named_state placeholder. Refinement в next waves
(actual attractor coords, capacity_zone, frequency_regime, sync_regime).
"""

from __future__ import annotations

import math

import numpy as np

from .state_vector import StateVector


NAMED_STATES = (
    "flow", "stable", "focus", "explore",
    "overload", "apathy", "burnout", "insight",
)


def balance(state: StateVector) -> float:
    """(DA · NE · ACh) / (5HT · GABA) — healthy corridor [0.5, 1.5]."""
    gain, hyst, aperture, plasticity, damping = state.chem
    return float((gain * aperture * plasticity) / max(hyst * damping, 1e-6))


def named_state(state: StateVector) -> str:
    """Nearest 8-region attractor (MVP placeholder — magnitude-based)."""
    activation = state.chem[0] + state.chem[2]  # DA + NE
    calm = state.chem[1] + state.chem[4]  # 5HT + GABA
    if activation > 1.2 and calm < 0.6:
        return "flow"
    if activation < 0.6 and calm > 1.2:
        return "burnout"
    if activation > 0.8:
        return "focus"
    return "stable"


def activity_zone(state: StateVector) -> str:
    """Chem-activation classification: rest / light / active / intense.

    Based on L1 norm of chem (sum of all 5 neurotransmitter amplitudes).
    Healthy resting state has sum ~2.5 (5 axes × 0.5 baseline). Higher
    activation indicates sustained sympathetic/dopaminergic load.
    """
    chem_sum = float(state.chem.sum())
    if chem_sum < 1.8:
        return "rest"
    if chem_sum < 2.5:
        return "light"
    if chem_sum < 3.2:
        return "active"
    return "intense"


def target_response_length(state: StateVector) -> int:
    """Substrate state → LLM max response char budget (V1 wave-overlay A3).

    Wave determines «сколько LLM should say» от user's current capacity.
    Overload/intense → terse (capacity protection). Flow/explore/insight →
    fuller depth allowed. Apathy → short (не overwhelm). Stable midground.

    Callers convert chars → tokens (~4 chars/token) для LLM max_tokens override.
    См. v1/wave_engine/state_prefix.py:200-236.
    """
    zone = activity_zone(state)
    ns = named_state(state)
    if zone == "intense" or ns in ("overload", "burnout"):
        return 80
    if ns == "apathy":
        return 120
    if ns in ("flow", "explore", "insight"):
        return 400
    return 200


SYNC_REGIMES = ("FLOW", "REST", "PROTECT", "CONFESS")


def sync_regime(
    state: StateVector,
    recent_dissonance_count: int = 0,
    dissonance_threshold: int = 3,
) -> str:
    """Per `docs/resonance-model.md` § «Две роли одного резонатора»:

    | regime  | роль резонатора                                                |
    |---------|----------------------------------------------------------------|
    | FLOW    | Пассивный резонанс — юзер + система sync, Baddle усиливает волну |
    | REST    | Выход из обоих режимов — оба снижают активность                |
    | PROTECT | Контрволна — Baddle берёт управление, инвертирует юзерский хаос |
    | CONFESS | Обратная контрволна — Baddle тормозит сам себя, фаза к юзеру    |

    Classification:
    - **PROTECT**: overload / burnout state OR sustained dissonance signals
    - **CONFESS**: apathy state (low activation + low valence)
    - **REST**: chem activation low (`rest` zone)
    - **FLOW**: default (flow / focus / stable / explore / insight)

    Args:
        state: substrate StateVector
        recent_dissonance_count: count of recent wave_observer dissonance
            events (optional augmentation — sustained dissonance flips to
            PROTECT even outside overload region).
        dissonance_threshold: how many recent dissonance events trigger
            PROTECT regime independent of named_state.

    Returns one of `SYNC_REGIMES`.
    """
    ns = named_state(state)
    if ns in ("overload", "burnout"):
        return "PROTECT"
    if recent_dissonance_count >= dissonance_threshold:
        return "PROTECT"
    if ns == "apathy":
        return "CONFESS"
    if activity_zone(state) == "rest":
        return "REST"
    return "FLOW"


def posterior_confidence(posterior) -> float:
    """[0, 1] — narrow posterior CI = high confidence.

    Per `docs/resonance-model.md` § Конус как резонатор: «precision задаёт
    базовую остроту настройки». Substrate's certainty about an axis maps
    к 1 - normalized_ci_width.

    Pre-CLT (evidence_count < 30), `safe_ci_width` floors к prior CI — so
    early-life substrate has lower confidence by design.
    """
    if posterior is None:
        return 0.0
    ci = posterior.safe_ci_width()
    # Typical CI range: 0.05 (very confident) — 1.0+ (wide). Normalize к [0,1].
    return float(max(0.0, min(1.0, 1.0 - ci)))


def q_factor(
    posteriors: dict,
    body_phases: np.ndarray,
    timewave_phases: np.ndarray | None = None,
    primary_axis: str = "gain",
) -> float:
    """Resonator quality factor — precision × coherence.

    Per `docs/resonance-model.md` § Конус как резонатор:
    «precision из CognitiveState, умноженная на когерентность текущей
    сессии: precision задаёт базовую остроту настройки, а когерентность
    усиливает её... В литературе это **Q-factor** (quality factor)».

    - Precision: confidence в `posteriors[primary_axis]` (DA / gain default).
      High = posterior tight, substrate sure of this axis.
    - Coherence: kuramoto order parameter on body+timewave phases.
      High = phases locked together, substrate's rhythms synchronize.

    Returns ∈ [0, 1]. Avatar visualization scales — high Q = sharp focus
    rendering, low Q = blurry / diffuse.
    """
    if not posteriors:
        precision = 0.0
    else:
        p = posteriors.get(primary_axis)
        precision = posterior_confidence(p)

    # Coherence — combine body + timewaves if both available
    phases = np.asarray(body_phases, dtype=float)
    if timewave_phases is not None:
        tw = np.asarray(timewave_phases, dtype=float)
        if tw.size > 0:
            phases = np.concatenate([phases, tw])
    if phases.size == 0:
        coherence = 0.0
    else:
        coherence = float(np.abs(np.exp(1j * phases).mean()))

    return float(max(0.0, min(1.0, precision * coherence)))


def aperture_radians(
    state: StateVector,
    min_aperture: float = math.pi / 12,   # ~15° — narrowest sustained focus
    max_aperture: float = math.pi / 2,    # ~90° — diffuse / scanning mode
) -> float:
    """Cone aperture as radians — geometric width parameter.

    Per `docs/resonance-model.md` § Конус как резонатор + § Нейрохимия:
    NE (state.chem[2]) controls aperture. **Higher NE = sharper attention
    = narrower cone** (Yerkes-Dodson arousal → focal field). Lower NE =
    relaxed / scanning / wide field.

    Mapping: `aperture = max - (max - min) × clamp(chem[2], 0, 1)`.
    chem[2]=0 → max_aperture (diffuse); chem[2]=1 → min_aperture (sharp).

    Returns radians. UI maps к visual cone width.
    """
    ne = float(max(0.0, min(1.0, state.chem[2])))
    return float(min_aperture + (max_aperture - min_aperture) * (1.0 - ne))


def truncate_at_sentence_boundary(text: str, max_chars: int) -> str:
    """Graceful truncation — cut at last sentence boundary before max_chars.

    Falls back to hard cut + ellipsis if no boundary within budget. Returns
    text unchanged when short enough. См. v1/wave_engine/state_prefix.py:239.
    """
    if not text or len(text) <= max_chars:
        return text
    truncated = text[:max_chars]
    for terminator in (". ", "! ", "? ", ".\n", "!\n", "?\n"):
        idx = truncated.rfind(terminator)
        if idx > max_chars * 0.5:
            return truncated[: idx + len(terminator)].rstrip()
    return truncated.rstrip() + "…"
