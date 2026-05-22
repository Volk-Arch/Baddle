"""Derived projections from state vector — computed per tick, never stored.

MVP: balance + named_state placeholder. Refinement в next waves
(actual attractor coords, capacity_zone, frequency_regime, sync_regime).
"""

from __future__ import annotations

import math

import numpy as np

from .state_vector import StateVector


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


# The 3 capacity contours (docs/capacity-design.md): physical / emotional /
# cognitive load. The canonical vocabulary — `process/task_power` imports
# this so cost and pressure speak the same contours.
CAPACITY_CONTOURS = ("phys", "affect", "cogload")


NAMED_STATES = (
    "flow", "stable", "focus", "explore",
    "overload", "apathy", "burnout", "insight",
)


def _near(x, target):
    """Fuzzy membership «x около target» — Sugeno-style triangle peak.

    Returns ∈ [0, 1]: 1.0 при x == target, linear falloff к 0 over
    distance 0.5 in either direction. Vectorized: accepts scalar OR
    ndarray (used by `core.phase_space` для grid-sample peak derivation).
    """
    return np.maximum(0.0, 1.0 - 2.0 * np.abs(np.asarray(x) - float(target)))


# ── Named-state rules — one structured source ──────────────────────────────
# Each named state = product of fuzzy factors over the 5 chem axes. Structured
# (not inline products) so BOTH the membership AND the binding-constraint
# attribution («не flow because NE off-target») derive from ONE definition —
# no drift between «what the state is» and «what's limiting it».
# chem axes: 0=gain(DA/drive) · 1=hyst(5HT/stability) · 2=aperture(NE/arousal)
#            · 3=plasticity(ACh/learning) · 4=damping(GABA/recovery).
# factor = (axis, mode, target): mode ∈ {"hi": x, "lo": 1−x, "near": _near(x,t)}.
_AXIS_RU = {0: "DA", 1: "5HT", 2: "NE", 3: "ACh", 4: "GABA"}
_WANT_RU = {"hi": "выше", "lo": "ниже", "near": "≈"}

_STATE_RULES: dict[str, tuple[tuple[int, str, float | None], ...]] = {
    # Engaged drive + learning, balanced arousal/stability
    "flow":     ((0, "hi", None), (3, "hi", None), (2, "near", 0.6), (1, "near", 0.6)),
    # Stability + rest, low arousal
    "stable":   ((1, "hi", None), (4, "hi", None), (2, "lo", None)),
    # High arousal, no brakes (low hyst), moderate plasticity
    "focus":    ((2, "near", 0.85), (1, "lo", None), (3, "near", 0.4)),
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
    """Fuzzy memberships of each named state given current chem profile.

    Per Sugeno-style fuzzy inference: each state = product of fuzzy
    memberships over chem axes. Replaces hardcoded V1 anchor table (40
    magic chem-space coordinates) с explicit RULES that domain experts
    can read / edit / argue about — each formula encodes a SEMANTIC
    definition of what state means in terms of chem axis combinations.

    Chem axes (5D): gain (DA = drive), hyst (5HT = stability),
    aperture (NE = arousal/focus), plasticity (ACh = learning),
    damping (GABA = inhibition/recovery).

    Fuzzy primitives:
      «high X»  = X            (closer к 1)
      «low X»   = 1 - X        (closer к 0)
      «X mid»   = _near(X, 0.5)
      «X near target» = _near(X, target)

    Returns {name: ∈ [0, 1]} dict — 8 entries. Argmax = `named_state`.
    Normalized = `named_state_proximities`.

    Vectorized: `state` may be a `StateVector` (returns dict of floats)
    OR an ndarray of shape `(..., 5)` (returns dict of ndarrays с last
    dim collapsed — `core.phase_space` uses this for grid-sample peak
    derivation, paradigm-clean «формулы — единственный источник правды»).

    Spec consistency verified: substrate at each V1 anchor (chem profile
    legacy table) returns the correct label as argmax. See c8 health
    check P2 + spec sanity test.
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

    Denominator floor 0.01 (was 1e-6) keeps balance в readable range
    even при extreme chem (e.g., damping ≈ 0.05 interior clip floor →
    max balance ≈ 80, не millions). Substrate-level fix to clip к
    [0.05, 1.45] (see core/diffusion_dynamics.py) gives this floor
    structural meaning: substrate stays alive в каждой axis.
    """
    gain, hyst, aperture, plasticity, damping = state.chem
    return float((gain * aperture * plasticity) / max(hyst * damping, 0.01))


def named_state(state: StateVector) -> str:
    """Substrate's current named state — argmax fuzzy membership.

    Per fuzzy inference paradigm (c.4 + Igor's «формулы отношений»
    follow-up): each named state has a SEMANTIC RULE describing chem-
    profile membership; substrate's label = state-rule с highest
    membership. Replaces V1 hardcoded anchor table (40 magic chem coords).
    """
    return max(_named_state_memberships(state).items(), key=lambda kv: kv[1])[0]


def named_state_proximities(state: StateVector) -> dict[str, float]:
    """Probability distribution over 8 named-state memberships — normalised
    fuzzy memberships at current state.chem. Sums к 1.

    Per fuzzy inference: each rule's membership / Σ memberships.
    Distribution shows substrate's «mix» (e.g., 0.4 flow + 0.3 focus
    + 0.1 explore + ... = «mostly flow, leaning focus»). Replaces
    Gaussian-projection-over-anchors (c.4) with paradigm-clean fuzzy
    composition.
    """
    mem = _named_state_memberships(state)
    total = sum(mem.values()) or 1.0
    return {n: round(v / total, 4) for n, v in mem.items()}


# Symmetric balance corridor [0.5, 2.0] in multiplicative space = ±ln2 in log.
# `balance` is a product ratio, so «distance from healthy» belongs in log space:
# ×k and ÷k are equal-magnitude excursions only after ln(). Shared by the
# attribution decomposition AND the loop-engine homeostasis membership.
BALANCE_LOG_CORRIDOR = math.log(2.0)


def balance_log(state: StateVector) -> float:
    """ln(balance) — symmetric around 0 (healthy balance = 1.0).

    `balance` = `(DA·NE·ACh)/(5HT·GABA)` is a product ratio whose «distance from
    healthy» is multiplicative: ×1.5 and ÷1.5 are equal-magnitude excursions, but
    the linear value reads them as +0.5 vs −0.33. ln() makes them symmetric
    (+0.405 vs −0.405) and additive over axes:
    `+ln DA +ln NE +ln ACh −ln 5HT −ln GABA`. Each axis floored at 0.01 so the
    log stays finite at the interior clip floor.
    """
    g, h, a, p, d = (max(float(v), 0.01) for v in state.chem)
    return math.log(g) + math.log(a) + math.log(p) - math.log(h) - math.log(d)


def balance_contributions(state: StateVector) -> dict:
    """Per-axis signed contribution to ln(balance) — «кто вносит вклад».

    The additive log decomposition: each axis's term pushes balance up (+) or
    down (−); they sum к `balance_log`. The dominant driver = the axis whose
    term most strongly pushes balance in its CURRENT deviation direction (the
    «guilty» axis — e.g. balance↓ из-за ACh). `band` reads the symmetric
    corridor [0.5, 2.0]: норма inside, спад below, перегрев above.
    """
    g, h, a, p, d = (max(float(v), 0.01) for v in state.chem)
    terms = {
        "DA": math.log(g), "NE": math.log(a), "ACh": math.log(p),
        "5HT": -math.log(h), "GABA": -math.log(d),
    }
    values = {"DA": g, "NE": a, "ACh": p, "5HT": h, "GABA": d}
    bl = sum(terms.values())
    band = (
        "перегрев" if bl > BALANCE_LOG_CORRIDOR
        else "спад" if bl < -BALANCE_LOG_CORRIDOR
        else "норма"
    )
    direction = 1.0 if bl >= 0 else -1.0
    axis, term = max(terms.items(), key=lambda kv: direction * kv[1])
    return {
        "balance_log": round(bl, 4),
        "terms": {k: round(v, 4) for k, v in terms.items()},
        "dominant_axis": axis,
        "dominant_term": round(term, 4),
        "dominant_value": round(values[axis], 3),
        "direction": "up" if bl >= 0 else "down",
        "band": band,
    }


def named_state_binding(state: StateVector, name: str | None = None) -> dict:
    """The binding constraint on a named state — its smallest fuzzy factor.

    Each named state's membership is a product of fuzzy factors (`_STATE_RULES`);
    the smallest factor is what most limits it — «не flow because NE off-target».
    Returns which axis binds + what it wants (выше / ниже / ≈target). `name`
    defaults к the current argmax `named_state`.
    """
    if name not in _STATE_RULES:
        name = named_state(state)
    chem = state.chem
    evaluated = [
        (float(_factor_value(float(chem[axis]), mode, target)), axis, mode, target)
        for axis, mode, target in _STATE_RULES[name]
    ]
    val, axis, mode, target = min(evaluated, key=lambda e: e[0])
    want = _WANT_RU[mode] + (f"{target}" if mode == "near" else "")
    return {
        "state": name,
        "axis": _AXIS_RU[axis],
        "factor": round(val, 3),
        "want": want,
    }


_ACTIVITY_BASELINE_SUM = 5 * 0.5         # 5 chem axes × baseline midpoint
_ACTIVITY_STEP = 0.7                     # «substantial deviation» per zone


def activity_zone(state: StateVector) -> str:
    """Chem-activation classification: rest / light / active / intense.

    Based on L1 norm of chem (sum of all 5 neurotransmitter amplitudes).
    Baseline sum = 5 axes × 0.5 midpoint = 2.5. Zone bounds = baseline
    ± step (`_ACTIVITY_STEP = 0.7` = «substantial deviation»). Domain
    calibration; «step» size operational, не paradigm threshold.
    """
    chem_sum = float(state.chem.sum())
    if chem_sum < _ACTIVITY_BASELINE_SUM - _ACTIVITY_STEP:    # < 1.8
        return "rest"
    if chem_sum < _ACTIVITY_BASELINE_SUM:                     # < 2.5
        return "light"
    if chem_sum < _ACTIVITY_BASELINE_SUM + _ACTIVITY_STEP:    # < 3.2
        return "active"
    return "intense"


# (active, hrv_ok) → (zone, advice, emoji). V1 rgk.py:1818 — 2D HRV-aware
# activity classification. Advice in Russian, matching V1.
_ACTIVITY_ZONE_RICH: dict[tuple[bool, bool], tuple[str, str, str]] = {
    (False, True): (
        "recovery", "Хорошее время для отдыха или медитации.", "🟢",
    ),
    (False, False): (
        "stress_rest",
        "Тело напряжено без нагрузки — подыши минуту.", "🟡",
    ),
    (True, True): (
        "healthy_load", "Хороший ритм — используй его для работы.", "🔵",
    ),
    (True, False): (
        "overload",
        "Высокая активность при низком HRV — риск перегрузки, притормози.",
        "🔴",
    ),
}


def activity_zone_rich(
    state: StateVector, hrv_coherence: float | None,
) -> dict | None:
    """HRV-aware activity zone — 2D (activity × HRV coherence).

    V1 crossed an accelerometer activity magnitude with HRV coherence; V2
    has no accelerometer, so it uses the chem-activation `activity_zone` as
    the activity axis and the HRV snapshot's coherence as the recovery axis:

      | active? | HRV ok? | zone         |
      |---------|---------|--------------|
      |   no    |   yes   | recovery     |
      |   no    |   no    | stress_rest  |
      |   yes   |   yes   | healthy_load |
      |   yes   |   no    | overload     |

    Returns {zone, advice, emoji, active, hrv_ok}, or None when there is no
    HRV signal (the plain `activity_zone` projection still applies then).
    Per V1 rgk.py — restores the HRV-aware version V2 had degraded к the
    chem-L1-norm `activity_zone`.
    """
    if hrv_coherence is None:
        return None
    active = activity_zone(state) in ("active", "intense")
    hrv_ok = float(hrv_coherence) >= 0.5
    zone, advice, emoji = _ACTIVITY_ZONE_RICH[(active, hrv_ok)]
    return {
        "zone": zone, "advice": advice, "emoji": emoji,
        "active": active, "hrv_ok": hrv_ok,
    }


def _kernel_bank_pressure(posterior, direction: str) -> float:
    """Sum of kernel weights on the unhealthy half of the axis ∈ [0, 1].

    Subtractive paradigm (c.5): «pressure on axis X» = how much learned
    inhibition has substrate accumulated в X's unhealthy region. Healthy /
    unhealthy halves split by `posterior._prior_centre` (median-person
    reference); kernels above (direction='high') or below (direction='low')
    that point indicate the substrate has «learned to recognise» that
    pattern → contributes к the contour's pressure.

    direction='high' для burnout-like axes (high value = unhealthy).
    direction='low' для valence/hyst/gain-like axes (low value = unhealthy).
    """
    if posterior is None or posterior.kernel_count == 0:
        return 0.0
    centres = posterior.kernel_centres
    weights = posterior.kernel_weights
    mid = posterior._prior_centre
    mask = (centres > mid) if direction == "high" else (centres < mid)
    return float(min(1.0, weights[mask].sum()))


def capacity_pressure(
    posteriors: dict,
    hrv_coherence: float | None = None,
    cognition_pressure: float = 0.0,
) -> dict[str, float]:
    """Per-contour capacity pressure ∈ [0, 1] — phys / affect / cogload.

    USER-state metric (Igor 2026-05-18) — gates user tasks based on
    user's exhaustion. Substrate-internal noise (autonomic scout / pump
    / wave dissonance / regime flicker) does NOT bump these contours;
    tracked separately via Layer 2 energy.

      | contour | high pressure when …                            |
      |---------|-------------------------------------------------|
      | phys    | burnout kernels above prior, HRV coherence low  |
      | affect  | valence/hyst/gain kernels below prior           |
      | cogload | rolling 60s user-LLM events saturate capacity   |

    `cognition_pressure` = `cognition_load.system2_pressure(now)` —
    only user-initiated LLM events feed it (chat / hybrid_think).
    Autonomic substrate activity does not record toward this counter.

    Subtractive paradigm (c.5): pressure derived от kernel-bank density
    в unhealthy axis regions. Cold-start substrate (empty banks) reads
    pressure ≈ 0 (no learned depletion); pressure rises gradually as
    observations accumulate kernels in unhealthy ranges.

    `focus_residue` retired 2026-05-18 — was scalar carry-over that,
    after removing substrate-internal bumps, had only one source (goal
    completion) и effectively никогда не accumulated в pre-goals-port
    state. Long-tail task carry-over will return как projection over
    goals.history when V1 goal/task port lands.

    Per docs/capacity-design.md § 3 контура + docs/diffusion-paradigm.md
    § Workstream c · c.5.
    """
    posteriors = posteriors or {}

    # phys — burnout kernel mass above prior (high = unhealthy) + HRV.
    burnout_pressure = _kernel_bank_pressure(
        posteriors.get("burnout"), direction="high",
    )
    if hrv_coherence is not None:
        phys = max(burnout_pressure, 1.0 - _clamp01(hrv_coherence))
    else:
        phys = burnout_pressure

    # affect — kernel mass below prior на valence/hyst/gain (low = unhealthy).
    val_pressure = _kernel_bank_pressure(
        posteriors.get("valence"), direction="low",
    )
    hyst_pressure = _kernel_bank_pressure(
        posteriors.get("hyst"), direction="low",
    )
    gain_pressure = _kernel_bank_pressure(
        posteriors.get("gain"), direction="low",
    )
    affect = (val_pressure + hyst_pressure + gain_pressure) / 3.0

    # cogload — user-initiated System-2 LLM rolling-window saturation.
    cogload = _clamp01(cognition_pressure)

    return {
        "phys": round(_clamp01(phys), 4),
        "affect": round(_clamp01(affect), 4),
        "cogload": round(_clamp01(cogload), 4),
    }


FREQUENCY_REGIMES = ("long_wave", "short_wave", "mixed", "flat")


def _freq_sigmoid(x: float) -> float:
    """Steep sigmoid (gain 6) — ~0.05-unit transition band. V1 rgk.py."""
    return 1.0 / (1.0 + math.exp(-6.0 * float(x)))


def frequency_proximities(
    hrv_coherence: float | None,
    hrv_rmssd: float | None,
    ne: float,
) -> dict[str, float]:
    """Continuous carrier-frequency proximities — long_wave / short_wave.

    Per `docs/resonance-model.md` § «ВНС как переключатель несущей» + V1
    rgk.py. `long_wave` = relaxed / reflective carrier (high HRV coherence
    AND high RMSSD AND low NE — all three crossed); `short_wave` = aroused /
    reactive (low coherence OR high NE). Both ∈ [0, 1].

    Returns {} when there is no HRV signal — the caller reads that as the
    «flat» regime. `ne` is the substrate's NE axis (state.chem[2]).
    """
    if hrv_coherence is None or hrv_rmssd is None:
        return {}
    rmssd_norm = float(hrv_rmssd) / 80.0
    ne = max(0.0, min(1.0, float(ne)))
    long_wave = min(
        _freq_sigmoid(float(hrv_coherence) - 0.6),
        _freq_sigmoid(rmssd_norm - 0.375),
        _freq_sigmoid(0.5 - ne),
    )
    short_wave = max(
        _freq_sigmoid(0.4 - float(hrv_coherence)),
        _freq_sigmoid(ne - 0.75),
    )
    return {
        "long_wave": round(long_wave, 3),
        "short_wave": round(short_wave, 3),
    }


def frequency_regime(
    hrv_coherence: float | None,
    hrv_rmssd: float | None,
    ne: float,
) -> str:
    """Discrete carrier-frequency label from `frequency_proximities`.

    `long_wave` / `short_wave` when that proximity dominates (> 0.5),
    `mixed` otherwise; `flat` when there is no HRV signal at all.
    """
    prox = frequency_proximities(hrv_coherence, hrv_rmssd, ne)
    if not prox:
        return "flat"
    if prox["long_wave"] > 0.5:
        return "long_wave"
    if prox["short_wave"] > 0.5:
        return "short_wave"
    return "mixed"


LOOP_LABELS = ("R1_Flow", "R2_Stress", "B1_Homeostasis", "B3_Recovery")


def dominant_loop(
    state: StateVector,
    freq_regime: str,
    regime: str,
    named_state_override: str | None = None,
) -> str:
    """The substrate's dominant operating loop — V1's loop-engine label.

    V1 ran a 5-contour activation-function competition; V2 derives the
    label from projections it already has — `sync_regime` (`regime`)
    carries the coarse signal, `frequency_regime` (`freq_regime`) +
    `activity_zone` + `named_state` add the finer within-regime distinction
    (e.g. active deep-work flow R1_Flow vs idle homeostatic stable
    B1_Homeostasis — both «FLOW» к sync_regime alone).

      - R2_Stress      — aroused / reactive (PROTECT, short_wave, overload)
      - B3_Recovery    — winding down (REST / CONFESS, burnout, long+rest)
      - R1_Flow        — active productive flow (flow state / active zone)
      - B1_Homeostasis — the default stable attractor

    `named_state_override` lets callers feed an EMA-smoothed `named_state`
    (Pre-work § projection smoothing) so the dominant loop label inherits
    the smoothing instead of re-deriving от raw chem each tick.

    Per V3 merger plan Phase 3c + V1 capacity/loop_engine.py
    (the full activation-function engine — «maybe V4» — is not ported).
    """
    ns = named_state_override if named_state_override is not None else named_state(state)
    zone = activity_zone(state)
    if (
        regime == "PROTECT"
        or freq_regime == "short_wave"
        or ns == "overload"
    ):
        return "R2_Stress"
    if (
        regime in ("REST", "CONFESS")
        or ns == "burnout"
        or (freq_regime == "long_wave" and zone == "rest")
    ):
        return "B3_Recovery"
    if ns == "flow" or zone in ("active", "intense"):
        return "R1_Flow"
    return "B1_Homeostasis"


HORIZON_STATES = (
    "exploration", "execution", "recovery", "integration",
    "stabilize", "conflict", "protective_freeze",
)


def horizon_state(
    precision: float,
    hrv_coherence: float | None = None,
    freeze_active: bool = False,
    recent_surprise: float = 0.0,
    pe_degrading: bool = False,
    novelty: float | None = None,
) -> str:
    """Cognitive-control horizon state — V1's CognitiveState state machine
    rendered as a pure projection.

    V1's `horizon.py` is a stateful controller (hysteresis + 2-tick
    debounce); that machinery is controller plumbing, not the readout —
    V2's continuous substrate damps jitter on its own, so this keeps the
    entry-threshold logic without the debounce.

    Priority: protective_freeze > stabilize (HRV) > conflict > recovery >
    precision-driven (exploration / execution / integration).

    Single-resonator reframe (the companion paradigm dropped V1's dual
    resonator): V1's `conflict` was user↔system chem divergence; V2's is
    the substrate's own prediction model degrading (`pe_degrading` — recent
    PE rising above baseline).

    c.6 retirement: V1's `protective_freeze` was driven by Layer 3
    `StuckPatternDetector`; substrate-paradigm-clean subtractive frame
    makes attractor structurally hard, Layer 3 retired. `freeze_active`
    parameter retained для API stability but callers pass False (= state
    unreachable). Will retire fully когда horizon_state next refactored.

    Per V3 merger plan Phase 3c + V1 substrate/horizon.py.
    """
    if freeze_active:
        return "protective_freeze"
    if hrv_coherence is not None and hrv_coherence < 0.3:
        return "stabilize"
    if pe_degrading:
        return "conflict"
    if recent_surprise > 0.3:
        return "recovery"
    if precision < 0.4:
        return "exploration"
    if precision > 0.7:
        return "execution"
    if novelty is not None and novelty < 0.3:
        return "integration"
    return "exploration" if precision < 0.5 else "integration"


def project(domain: str, state: StateVector, **kwargs) -> dict:
    """Unified projector — one entry point for a grouped subset of
    projections.

    V1 had a scattered `project(domain)`; V2 keeps the convenience-grouping
    but over the co-located `core/projections.py` primitives.
    `domain` ∈ {named_state, capacity, frequency}. `kwargs` carries the
    non-state inputs a domain needs (hrv_coherence / hrv_rmssd / ne).
    Unknown domains return {}.
    """
    if domain == "named_state":
        return {
            "named_state": named_state(state),
            "balance": balance(state),
        }
    if domain == "capacity":
        return {
            "activity_zone": activity_zone(state),
            "activity_zone_rich": activity_zone_rich(
                state, kwargs.get("hrv_coherence"),
            ),
            "capacity_pressure": capacity_pressure(
                kwargs.get("posteriors") or {},
                hrv_coherence=kwargs.get("hrv_coherence"),
                cognition_pressure=kwargs.get("cognition_pressure", 0.0),
            ),
        }
    if domain == "frequency":
        ne = float(kwargs.get("ne", state.chem[2]))
        hrv_coh = kwargs.get("hrv_coherence")
        hrv_rmssd = kwargs.get("hrv_rmssd")
        return {
            "frequency_regime": frequency_regime(hrv_coh, hrv_rmssd, ne),
            "frequency_proximities": frequency_proximities(
                hrv_coh, hrv_rmssd, ne,
            ),
        }
    return {}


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


def sync_regime(state: StateVector) -> str:
    """Per `docs/resonance-model.md` § «Две роли одного резонатора»:

    | regime  | роль резонатора                                                |
    |---------|----------------------------------------------------------------|
    | FLOW    | Пассивный резонанс — юзер + система sync, Baddle усиливает волну |
    | REST    | Выход из обоих режимов — оба снижают активность                |
    | PROTECT | Контрволна — Baddle берёт управление, инвертирует юзерский хаос |
    | CONFESS | Обратная контрволна — Baddle тормозит сам себя, фаза к юзеру    |

    Classification (pure state projection):
    - **PROTECT**: overload / burnout named state (substrate's chem signature
      matches stressed region)
    - **CONFESS**: apathy named state (low activation + low valence)
    - **REST**: chem activation low (`rest` zone — chem sum below baseline)
    - **FLOW**: default (flow / focus / stable / explore / insight)

    c.6 paradigm correction: was gated on `recent_dissonance_count >=
    dissonance_threshold=3` (magic). Dropped — substrate's anti-attractor
    is structural (subtractive frame), wave dissonance events feed
    other channels (`focus_residue.bump_dissonance` + Generator G1
    `counter_wave`) but не drive sync_regime classification directly.
    Pure state projection — paradigm-clean.

    Returns one of `SYNC_REGIMES`.
    """
    ns = named_state(state)
    if ns in ("overload", "burnout"):
        return "PROTECT"
    if ns == "apathy":
        return "CONFESS"
    if activity_zone(state) == "rest":
        return "REST"
    return "FLOW"


def posterior_confidence(posterior) -> float:
    """[0, 1] — kernel-bank concentration (subtractive paradigm, c.5).

    Substrate's «confidence» about an axis = max kernel weight в the
    inhibition bank. Saturating updates bound weight ≤ 1.0; growth rate
    α = 1/30 (CLT-derived). Empty bank → 0 (no learned inhibition pattern).

    Per `docs/resonance-model.md` § Конус как резонатор: «precision задаёт
    базовую остроту настройки» — subtractive analog: «strongest learned
    inhibition kernel = sharpness of substrate's recognition».

    Replaces additive `1 - safe_ci_width` derivation (CLT-floor was hidden
    threshold semantic) с direct kernel-bank concentration measure.
    """
    if posterior is None or posterior.kernel_count == 0:
        return 0.0
    return float(min(1.0, posterior.kernel_weights.max()))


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


# Personality-radar scale shape, matching precision_map._SCALE_DEFS items so
# UI renders them uniformly. Bipolar position ∈ [−1, +1]; left pole negative,
# right positive; |position| < `RADAR_BALANCED_THRESHOLD` = balanced. The
# threshold is shared with `precision_map.precision_scales` — one source
# of truth (§ Constants audit: was duplicated, now imported).
from core.precision_map import RADAR_BALANCED_THRESHOLD


def _scale_dict(
    key: str, label: str,
    left: dict, right: dict,
    position: float,
    trait_position: float | None = None,
) -> dict:
    """Assemble a personality-radar scale entry. `left`/`right` carry the
    pole labels; `advice` is read from the *opposite* pole (how к bring
    balance back) when one side dominates, mirroring `precision_scales`.

    `trait_position` (optional) — slow / personality-baseline value for
    the same axis. UI renders it как a faded backdrop marker around
    which the `position` dot moves (the «priors layer» vs «likelihood
    layer» split). None → axis surfaces a single value only (axes where
    trait/state are inherently the same: C engagement, F tempo, B DMN
    rolling-window).
    """
    position = max(-1.0, min(1.0, float(position)))
    balanced = abs(position) < RADAR_BALANCED_THRESHOLD
    if balanced:
        dominant_side, advice = "balanced", "В балансе. Continue what works."
    elif position > 0:
        dominant_side, advice = "right", right.get("advice", "")
    else:
        dominant_side, advice = "left", left.get("advice", "")
    out: dict = {
        "key": key,
        "label": label,
        "left": left,
        "right": right,
        "position": round(position, 3),
        "balanced": balanced,
        "dominant_side": dominant_side,
        "advice": advice,
    }
    if trait_position is not None:
        out["trait_position"] = round(
            max(-1.0, min(1.0, float(trait_position))), 3,
        )
    return out


def engagement_scale(posteriors: dict) -> dict:
    """Σ precision — Активность ↔ Покой (radar axis C).

    Per planning radar memory: mean posterior confidence across the 5 chem
    posteriors. High mean = sharp posteriors all around = «engaged» substrate
    («Активность» pole). Low mean = wide CIs everywhere ≈ V1's
    flat_precision anchor (depressive-like flatness) («Покой» pole).

    Cold-start posteriors are wide → engagement reads low at first; settles
    к the personal baseline as evidence accumulates (SuppressionPosterior
    kernel bank densifies). Pure projection: NO anchor proximity, NO
    state.chem read.
    """
    keys = ("gain", "hyst", "aperture", "plasticity", "damping")
    confs = [
        posterior_confidence((posteriors or {}).get(k)) for k in keys
    ]
    mean_conf = sum(confs) / max(1, len(confs))
    # high mean → engaged → left pole → negative position
    position = 1.0 - 2.0 * mean_conf
    return _scale_dict(
        key="engagement",
        label="Активность ↔ Покой",
        left={
            "key": "active", "label": "Активность", "emoji": "⚡",
            "advice": "Время для отдыха. Снизь нагрузку, дай posteriors остыть.",
        },
        right={
            "key": "calm", "label": "Покой", "emoji": "🌙",
            "advice": "Можно прибавить engagement — sharp posteriors говорят «ты готов».",
        },
        position=position,
    )


def focus_scale(
    q_factor_value: float,
    mean_posterior_precision: float | None = None,
) -> dict:
    """Q-factor → Фокус ↔ Многомерность (radar axis E).

    Per docs/resonance-model.md § Конус как резонатор: Q = precision ×
    coherence. High Q = sharp narrow cone = «Фокус» pole. Low Q = wide /
    blurry = «Многомерность» pole. Pure projection of the already-computed
    `q_factor` projection.

    `mean_posterior_precision` (optional) — average posterior_confidence
    across the chem axes (the «priors layer»). If given, surfaces as
    `trait_position` — the slow «focusing habit» baseline, separable от
    the instantaneous coherence contribution that makes up the rest of
    Q. UI renders trait as a faded marker the state-dot orbits.
    """
    q = max(0.0, min(1.0, float(q_factor_value)))
    # high Q → focused → left pole → negative position
    position = 1.0 - 2.0 * q
    trait_position: float | None = None
    if mean_posterior_precision is not None:
        p = max(0.0, min(1.0, float(mean_posterior_precision)))
        trait_position = 1.0 - 2.0 * p
    return _scale_dict(
        key="focus",
        label="Фокус ↔ Многомерность",
        left={
            "key": "narrow", "label": "Фокус", "emoji": "🔍",
            "advice": "Полезно расширить взгляд — wide cone catches what's missed.",
        },
        right={
            "key": "wide", "label": "Многомерность", "emoji": "🌈",
            "advice": "Полезно сузить конус — narrow focus crystallises insight.",
        },
        position=position,
        trait_position=trait_position,
    )


def dmn_tpn_scale(
    origin_window,
    min_samples: int = 60,
) -> dict | None:
    """DMN ↔ TPN bias → Поглощённость задачей ↔ Свободный поиск (radar axis B).

    Reads the recent `origin_window` (a sequence of per-tick origin labels)
    and measures the ratio of autonomous (DMN-side) к user_input (TPN-side)
    ticks. Other origins (`hrv` / `sensor` / `decay` / `init` / `feedback`)
    are ignored — only the autonomous-vs-task dichotomy carries the bias
    signal.

    Per `feedback_adhd_modeling`: СДВГ-like → DMN→TPN transition difficulty,
    NOT switch frequency. Position high (right) = DMN-dominant; position
    low (left) = TPN-dominant. The user emerges between the poles as their
    personal baseline accumulates.

    Returns None if fewer than `min_samples` task-or-autonomic ticks have
    been recorded — the radar then falls back к the F-style placeholder
    until the buffer is hot.
    """
    if not origin_window:
        return None
    dmn = 0
    task = 0
    for origin in origin_window:
        if origin == "autonomous":
            dmn += 1
        elif origin == "user_input":
            task += 1
    total = dmn + task
    if total < min_samples:
        return None
    ratio_dmn = dmn / total
    # high DMN → right pole (Свободный поиск) → positive position
    position = 2.0 * ratio_dmn - 1.0
    return _scale_dict(
        key="tpn_dmn",
        label="Поглощённость задачей ↔ Свободный поиск",
        left={
            "key": "task", "label": "Поглощённость задачей", "emoji": "🎯",
            "advice": "Полезно сделать DMN-окно — отойти, дать substrate'у блуждать.",
        },
        right={
            "key": "dmn", "label": "Свободный поиск", "emoji": "🌊",
            "advice": "Полезен якорь на task — короткий sustained-focus блок 25-45мин.",
        },
        position=position,
    )


# LLM-sampling-param mapping for the substrate→LLM modulation port (V1 port
# audit #9). Bounds carried over from V1 horizon.to_llm_params — (b)
# calibrated values, treated as part of the formula not free coefficients.
_LLM_TEMP_MIN = 0.1
_LLM_TEMP_MAX = 1.5
_LLM_TOP_P_MIN = 0.7
_LLM_TOP_P_MAX = 0.95
# Cone DEPTH (top_k) + ROTATION (penalties) — the other optics axes beyond
# aperture (temp/top_p). Bounds are API-param ranges (part of the formula, like
# the temp/top_p bounds), not free coefficients.
_LLM_TOP_K_MIN = 20            # sharp cone — focused sampling, anti-hallucination
_LLM_TOP_K_MAX = 100          # wide cone — peek into the "shadows" (rare tokens, DMN)
_LLM_FREQ_PENALTY_MAX = 0.6   # wide cone rotates the beam — anti-recursion/tautology
_LLM_PRES_PENALTY_MAX = 0.6   # wide cone explores new tokens (paradigm rotation)


def substrate_n_variants(q_factor_value: float, base: int = 3) -> int:
    """Substrate-modulated branching factor для lateral generation
    (think / elaborate).

    Per external LLM proposal: «N_variants = base + k · entropy». Entropy
    proxy = `1 - q_factor` (low Q = wide cone = more variation worth
    exploring). High Q (sharp focus) → fewer, more focused variants.

    Returns int ∈ `[max(1, base-1), base+2]` — substrate's «mood» adds
    ±1 typically. Bounded for sane safety. Used in `think` / `elaborate`
    when caller passes `n=None`.
    """
    q = max(0.0, min(1.0, float(q_factor_value)))
    entropy = 1.0 - q
    # base + 2·(entropy - 0.5) = base ± 1 across [0, 1] entropy range
    n = round(base + 2.0 * (entropy - 0.5))
    return max(max(1, base - 1), min(base + 2, n))


def substrate_pump_depth(plasticity_confidence: float, base: int = 15) -> int:
    """Substrate-modulated pump iteration cap (base depth before adaptive
    plateau cuts short).

    Per external LLM: «count = f(metric)». Plasticity confidence (ACh —
    learning capacity) modulates depth — high plasticity = substrate
    ready к sustain longer elaboration; low = stop sooner.

    Bounded [max(3, base-5), base+5]. Combined с `PlateauDetector` early-
    exit, this is the safety cap not primary stop condition.
    """
    p = max(0.0, min(1.0, float(plasticity_confidence)))
    n = round(base + 10.0 * (p - 0.5))  # base ± 5
    return max(max(3, base - 5), min(base + 5, n))


def substrate_llm_params(q_factor_value: float) -> dict:
    """Substrate Q-factor → LLM sampling params — the FULL cone→optics map.

    `q_factor` (precision × coherence) is the «острота конуса» — the cone's
    sharpness. Every sampling axis is a projection of it (§ Unifying principle):

      APERTURE (V1-port #9, exact):
        temperature = clamp(1 − Q,        [0.1, 1.5])
        top_p       = clamp(0.5 + 0.5·Q,  [0.7, 0.95])
      DEPTH:
        top_k       = MIN + (1−Q)·(MAX−MIN)        — sharp→focused, wide→shadows
      ROTATION (paradigm shift / escape repetition):
        frequency_penalty = (1−Q)·MAX              — wide cone, anti-recursion
        presence_penalty  = (1−Q)·MAX              — wide cone, explore new tokens

    Sharp narrow cone (high Q — laser, code): low temp, high top_p, small top_k,
    zero penalties (crystal precision). Wide cone (low Q — brainstorm / DMN, and
    where the substrate drifts when stuck): high temp, larger top_k, penalties up
    (rotate the beam, explore the periphery). Used by `LLMGateway.chat` when
    `LLMConfig.substrate_modulation=True`.
    """
    p = max(0.0, min(1.0, float(q_factor_value)))
    wide = 1.0 - p  # wide-cone / exploratory factor
    temperature = max(_LLM_TEMP_MIN, min(_LLM_TEMP_MAX, 1.0 - p))
    top_p = max(_LLM_TOP_P_MIN, min(_LLM_TOP_P_MAX, 0.5 + 0.5 * p))
    top_k = int(round(_LLM_TOP_K_MIN + wide * (_LLM_TOP_K_MAX - _LLM_TOP_K_MIN)))
    return {
        "temperature": round(temperature, 3),
        "top_p": round(top_p, 3),
        "top_k": top_k,
        "frequency_penalty": round(wide * _LLM_FREQ_PENALTY_MAX, 3),
        "presence_penalty": round(wide * _LLM_PRES_PENALTY_MAX, 3),
    }


def russell_emotion(state) -> dict:
    """Russell's circumplex of affect + Mehrabian VAD — substrate's emotion
    как 2D continuous projection (3D с dominance).

    Per docs/world-model.md mapping: Russell+Mehrabian уже baked into
    substrate primitives — это existing-projection surface, не new
    abstraction.
      • valence  ≡ aux[0] (chem-side affect, learned via chat_feedback)
      • arousal  ≡ chem[2] aperture (NE)
      • dominance ≡ aux[1] agency (Mehrabian's 3rd axis)

    Each axis normalised к [-1, +1] около neutral midpoint. Cartesian
    (valence, arousal) yields angle на circumplex; magnitude shows
    distance от neutral center. Quadrant + 8-segment label provide
    Russell's standard emotion regions без adding new state.

    Anti-paradigm guard: this is а DERIVED label («где substrate сейчас
    на 2D affect map»), не imposed categorical emotion. Substrate's
    actual behavior driven by chem axes; emotion label is observation
    layer для UI / Habr accessibility / LLM context. См. docs/world-
    model.md § «Что это НЕ» — координаты остаются координатами,
    label = derivation, не primary state.
    """
    # Valence — aux[0] hovers around 0 (substrate default), range
    # [-0.95, 1.45] от denoising_step clamp. Use directly с clamp [-1, +1].
    valence = max(-1.0, min(1.0, float(state.aux[0])))
    # Arousal — chem[2] aperture, baseline 0.5, range [0.05, 1.45]. Normalise
    # вокруг midpoint 0.5 → [-1, +1].
    arousal = max(-1.0, min(1.0, (float(state.chem[2]) - 0.5) * 2.0))
    # Dominance — aux[1] agency, range [-0.95, 1.45], baseline 0.
    dominance = max(-1.0, min(1.0, float(state.aux[1])))

    # Polar coords (valence as east axis, arousal as north). Angle 0°
    # = pure pleasure, 90° = pure arousal-no-pleasure, 180° = displeasure,
    # 270° = sleepiness. Standard Russell orientation.
    angle = math.degrees(math.atan2(arousal, valence))
    if angle < 0:
        angle += 360.0
    magnitude = math.sqrt(valence ** 2 + arousal ** 2)

    # 8-segment standard Russell labels (each segment ±22.5° wide).
    # Magnitude < 0.15 → центр circumplex = «нейтрально» (no commitment
    # к а specific emotion).
    segments_ru = (
        (0,   "удовольствие"),    # +V, ~0 A
        (45,  "восторг"),          # +V, +A
        (90,  "возбуждение"),      # ~0 V, +A
        (135, "напряжение"),       # -V, +A
        (180, "недовольство"),     # -V, ~0 A
        (225, "уныние"),           # -V, -A
        (270, "сонливость"),       # ~0 V, -A
        (315, "умиротворение"),    # +V, -A
    )
    label_ru = "нейтрально"
    if magnitude >= 0.15:
        best_diff = 360.0
        for seg_angle, seg_label in segments_ru:
            diff = abs(angle - seg_angle)
            if diff > 180:
                diff = 360 - diff
            if diff < best_diff:
                best_diff = diff
                label_ru = seg_label

    # Quadrant simple (4-way) — useful для broad classification.
    if valence >= 0 and arousal >= 0:
        quadrant = "joy"          # high V + high A
    elif valence < 0 and arousal >= 0:
        quadrant = "tense"        # low V + high A
    elif valence < 0 and arousal < 0:
        quadrant = "sad"          # low V + low A
    else:
        quadrant = "calm"         # high V + low A

    return {
        "valence": round(valence, 4),
        "arousal": round(arousal, 4),
        "dominance": round(dominance, 4),
        "angle_deg": round(angle, 1),
        "magnitude": round(magnitude, 4),
        "quadrant": quadrant,
        "label_ru": label_ru,
    }


def dopamine_serotonin_profile(state) -> dict:
    """Substrate's DA × 5HT quadrant — 4 behavioural profiles.

    Reads chem[0] (DA / gain) and chem[1] (5HT / hyst). Split each
    axis at midpoint 0.5 → quadrant ∈ {optimist, adventurer,
    conservative, pessimist}. Igor's external LLM design 2026-05-18:

      High DA + High 5HT  → Оптимист       (motivated + confident — Flow)
      High DA + Low 5HT   → Авантюрист     (motivated + uncertain — Risk)
      Low DA + High 5HT   → Консерватор    (settled + confident — Stable)
      Low DA + Low 5HT    → Пессимист      (no drive + doubting — Pause)

    Also answers Igor's «преобладают приоры или сенсорика?» — high
    5HT (chem[1]) means substrate's learned posteriors dominate (priors
    layer), low 5HT means substrate listens к fresh sensors (likelihood
    layer). Quadrant captures both belief AND motivation in one chip.

    Returns {profile, profile_label_ru, da, _5ht, da_band, _5ht_band,
    advice_ru} — full readout for state prefix + UI surfacing.
    """
    import numpy as _np
    chem = _np.asarray(state.chem, dtype=float)
    da = float(chem[0])
    sht = float(chem[1])
    midpoint = 0.5
    da_high = da >= midpoint
    sht_high = sht >= midpoint
    if da_high and sht_high:
        pid, label = "optimist", "Оптимист"
        advice = "deep analysis, confident phrasing"
    elif da_high and not sht_high:
        pid, label = "adventurer", "Авантюрист"
        advice = "risky associations, explore novelty"
    elif not da_high and sht_high:
        pid, label = "conservative", "Консерватор"
        advice = "use proven patterns, structured reply"
    else:
        pid, label = "pessimist", "Пессимист"
        advice = "pause, ask clarifying questions"
    return {
        "profile": pid,
        "profile_label_ru": label,
        "da": round(da, 4),
        "_5ht": round(sht, 4),
        "da_band": "high" if da_high else "low",
        "_5ht_band": "high" if sht_high else "low",
        "advice_ru": advice,
    }


def tempo_scale(frequency_prox: dict) -> dict | None:
    """HRV carrier balance → Стабильный темп ↔ Спайки (radar axis F).

    Composes on `frequency_proximities` (already computed for the frequency
    regime). `long_wave` = relaxed/tonic carrier; `short_wave` = aroused/
    phasic. Position = short − long ∈ [−1, +1]: high `long_wave` pulls
    toward the «Стабильный темп» pole, high `short_wave` toward «Спайки».

    Returns None when there is no HRV signal (`frequency_prox` empty) —
    the radar render falls back к the placeholder for axis F until a sensor
    is wired.
    """
    if not frequency_prox:
        return None
    long_w = float(frequency_prox.get("long_wave", 0.0))
    short_w = float(frequency_prox.get("short_wave", 0.0))
    position = short_w - long_w
    return _scale_dict(
        key="tempo",
        label="Стабильный темп ↔ Спайки",
        left={
            "key": "tonic", "label": "Стабильный темп", "emoji": "🌀",
            "advice": "Полезно немного дискретности — короткие спайки активности освежают.",
        },
        right={
            "key": "phasic", "label": "Спайки", "emoji": "⚡",
            "advice": "Полезно tonic-окно — длинная стабильная фаза для consolidation.",
        },
        position=position,
    )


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


# ── Biological time — the substrate's living heart + breath ─────────────────
# Expressed rhythm modulated by chem (a living heart, not a fixed clock). These
# are EXPRESSED rates (Hz / per-minute) — the SDE/body integration stays at the
# regular tick (gotcha: tick ≠ heartbeat); the avatar beats/breathes at these.
_HR_BPM_BASE, _HR_BPM_SPAN = 56.0, 56.0          # ~56 calm … ~112 aroused
_BREATH_PM_BASE, _BREATH_PM_SPAN = 7.0, 11.0     # ~7 calm/deep … ~18 aroused


def bio_rhythm(state: StateVector) -> dict:
    """Heart + breath rate — biological time, modulated by arousal (NE).

    Aroused (high NE) → faster heart + breath; calm → slower (recovery / GABA
    damps the rate a touch). «drive» ∈ [0,1] = arousal minus a recovery brake.
    Returns BPM + per-minute breath + the Hz the avatar animates at. Pure
    projection — no new axis, no integration change (tick ≠ heartbeat).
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


def autonomic_tone(state: StateVector) -> dict:
    """Sympathetic ↔ parasympathetic lean — a PROJECTION (not a new axis).

    Sympathetic = aroused + low recovery (fight/flight, the R2_Stress region);
    parasympathetic = calm + high recovery (rest/digest, B3_Recovery). The duality
    is already in the chem axes: NE (arousal) pushes sympathetic, GABA (recovery)
    pushes parasympathetic. value ∈ [−1, +1]: + sympathetic, − parasympathetic.
    """
    ne = float(state.chem[2])
    gaba = float(state.chem[4])
    value = max(-1.0, min(1.0, ne - gaba))
    if value > 0.2:
        tone, tone_ru = "sympathetic", "симпатика"
    elif value < -0.2:
        tone, tone_ru = "parasympathetic", "парасимпатика"
    else:
        tone, tone_ru = "balanced", "баланс"
    return {"value": round(value, 3), "tone": tone, "tone_ru": tone_ru}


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
