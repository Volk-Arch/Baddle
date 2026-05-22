"""V1 loop_engine port — 4-loop competitive activation engine.

Per Igor's «5 волн в отношениях» insight + V1 `v1/src/capacity/loop_engine.py`.
4 main loops (R1_Flow / R2_Stress / B1_Homeostasis / B3_Recovery) compete
для substrate's «dominant operating mode». Each loop = product of fuzzy
memberships over multiple substrate signals (posterior means, capacity
pressure, frequency proximities, named_state proximities, sync error,
balance). Argmax с lateral inhibition. Welford adaptive weight calibration
(identity до CLT_MIN, autonomic after — per `feedback_auto_calibration_pattern`).

Paradigm-clean adaptation of V1 design:
- V1 used weighted linear sum + tanh squash → V2 uses product of fuzzy
  memberships (each ∈ [0, 1], product naturally bounded). No magic weights.
- V1 weights carried domain insight as multipliers; V2 encodes same insight
  as RULE STRUCTURE (which factors appear in formula) — explicit, auditable.
- Welford calibration retained для autonomic identity-to-data transition.

Replaces V2's current bucket-composition `dominant_loop` projection с
competitive activation. Substrate's loop becomes paradigm-derived signal
от multi-axis substrate state, не cascading discrete labels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

from core.projections import BALANCE_LOG_CORRIDOR
from core.suppression_posterior import CLT_MIN_EVIDENCE

if TYPE_CHECKING:  # pragma: no cover
    from api.runtime import Runtime


MAIN_LOOPS = ("R1_Flow", "R2_Stress", "B1_Homeostasis", "B3_Recovery")

# Lateral inhibition gap — top must beat second by this margin else
# fallback к B1_Homeostasis. Domain choice (V1 carryover) — paradigm-
# orthogonal UI smoothing convention.
_LATERAL_INHIBITION_GAP = 0.10

# Dominance floor — top activation must clear this else fallback к
# B1_Homeostasis. Domain calibration.
_DOMINANCE_FLOOR = 0.15

# Calibration learning rate — gentle correction к avoid oscillation.
_LOOP_CAL_LEARNING_RATE = 0.1
_LOOP_CAL_MULTIPLIER_MIN = 0.5   # floor — loop never fully disabled
_LOOP_CAL_MULTIPLIER_MAX = 2.0   # cap — avoid runaway feedback


def _near(x: float, target: float) -> float:
    """Fuzzy «x около target» — triangle peak, ∈ [0, 1]."""
    return max(0.0, 1.0 - 2.0 * abs(float(x) - float(target)))


def _near_balance_log(balance_log_val: float) -> float:
    """Homeostasis membership for `balance`, compared in LOG space ∈ [0, 1].

    `balance` is a product ratio `(DA·NE·ACh)/(5HT·GABA)`, so «near healthy 1.0»
    belongs in log space: the old `_near(balance, 1.0)` (linear corridor [0.5, 1.5])
    scored multiplicatively-equal excursions unequally (×1.5 → 0 but ÷1.5 → 0.33).
    `_near` on `ln(balance)` is symmetric — reaches 0 at the corridor edge
    balance∈{0.5, 2.0} (±ln2). See core.projections.balance_log.
    """
    return max(0.0, 1.0 - abs(float(balance_log_val)) / BALANCE_LOG_CORRIDOR)


# ── Substrate read — gather signals для loop activations ───────────────


def _read_substrate(rt: "Runtime") -> dict[str, float]:
    """Snapshot substrate signals — loop activations consume these.

    Reads slow signals (posterior means — kernel-bank weighted) and
    instantaneous projections (capacity_pressure / freq_proximities /
    named_state_proximities / balance / sync_error proxy).
    """
    from core.projections import (
        balance, balance_log, named_state_proximities, frequency_proximities,
    )

    posteriors = rt.substrate.posteriors

    def _post_mean(name: str, default: float = 0.5) -> float:
        p = posteriors.get(name)
        return float(p.mean) if p is not None else default

    # Posterior means (slow — kernel-bank-weighted centres or prior fallback)
    drive       = _post_mean("gain")        # DA — drive / engagement
    stability   = _post_mean("hyst")        # 5HT
    arousal     = _post_mean("aperture")    # NE
    plasticity  = _post_mean("plasticity")  # ACh
    recovery    = _post_mean("damping")     # GABA
    valence     = _post_mean("valence")
    agency      = _post_mean("agency")
    burnout     = _post_mean("burnout", 0.0)

    # Capacity pressure — max-contour (worst-axis-wins)
    cp = rt._smoothed_capacity_pressure() or {}
    capacity_pressure = max(
        float(cp.get("phys", 0.0)),
        float(cp.get("affect", 0.0)),
        float(cp.get("cogload", 0.0)),
    )

    # Frequency proximities (HRV carrier)
    hrv = rt._latest_hrv()
    freq_prox = frequency_proximities(
        hrv.get("hrv_coherence"), hrv.get("hrv_rmssd"),
        ne=float(rt.loop.state.chem[2]),
    )
    long_wave = float(freq_prox.get("long_wave", 0.0))
    short_wave = float(freq_prox.get("short_wave", 0.0))

    # Named-state proximities
    ns = rt._smoothed_named_state_proximities() or {}
    ns_flow = float(ns.get("flow", 0.0))
    ns_overload = float(ns.get("overload", 0.0))
    ns_burnout = float(ns.get("burnout", 0.0))
    ns_apathy = float(ns.get("apathy", 0.0))

    # Sync error — generator's PE mean (instantaneous prediction error proxy)
    pe_hist = rt.generator.pe_history()
    sync_err = (
        sum(pe_hist[-10:]) / max(1, len(pe_hist[-10:]))
        if pe_hist else 0.0
    )
    sync_err = min(1.0, sync_err)

    return {
        "drive": drive, "stability": stability, "arousal": arousal,
        "plasticity": plasticity, "recovery": recovery,
        "valence": valence, "agency": agency, "burnout": burnout,
        "capacity_pressure": capacity_pressure,
        "long_wave": long_wave, "short_wave": short_wave,
        "ns_flow": ns_flow, "ns_overload": ns_overload,
        "ns_burnout": ns_burnout, "ns_apathy": ns_apathy,
        "sync_err": sync_err,
        "balance": float(balance(rt.loop.state)),
        "balance_log": float(balance_log(rt.loop.state)),
    }


# ── Loop activation functions — fuzzy product formulas ─────────────────


def _activate_r1_flow(s: dict) -> float:
    """R1_Flow: stable progress + drive + low pressure + low PE.

    Sugeno additive: substrate в flow when agency balanced + drive
    present + parasympathetic carrier + no capacity pressure + low
    prediction error + named_state flow region. Mean of 6 fuzzy
    memberships, ∈ [0, 1].
    """
    factors = [
        _near(s["agency"], 0.5),
        s["drive"],
        s["long_wave"],
        1.0 - s["capacity_pressure"],
        1.0 - s["sync_err"],
        s["ns_flow"],
    ]
    return sum(factors) / len(factors)


def _activate_r2_stress(s: dict) -> float:
    """R2_Stress: sympathetic carrier + arousal spike + PE + overload.

    Sugeno additive: stressed when short_wave dominates + arousal high
    + sustained PE + named_state overload + low recovery available.
    Mean of 5 fuzzy memberships.
    """
    factors = [
        s["short_wave"],
        s["arousal"],
        s["sync_err"],
        s["ns_overload"],
        1.0 - s["recovery"],
    ]
    return sum(factors) / len(factors)


def _activate_b1_homeostasis(s: dict) -> float:
    """B1_Homeostasis: default attractor — peaks при absence of deviation.

    Sugeno additive: homeostasis when balance ≈ 1.0 + no capacity
    pressure + low PE + agency / arousal centred. The «default» — always
    moderately active, fallback когда other loops don't dominate.
    """
    factors = [
        _near_balance_log(s["balance_log"]),
        1.0 - s["capacity_pressure"],
        1.0 - s["sync_err"],
        _near(s["agency"], 0.5),
        _near(s["arousal"], 0.5),
    ]
    return sum(factors) / len(factors)


def _activate_b3_recovery(s: dict) -> float:
    """B3_Recovery: burnout / low balance / capacity exhaustion.

    Sugeno additive: recovery when pressure high + burnout high +
    balance below healthy + named_state burnout/apathy + low drive
    (depletion). Mean of 5 fuzzy memberships.
    """
    factors = [
        s["capacity_pressure"],
        (s["burnout"] + s["ns_burnout"] + s["ns_apathy"]) / 3.0,
        1.0 - _near_balance_log(s["balance_log"]),
        1.0 - s["drive"],
        s["ns_burnout"],  # weight burnout-region recognition explicitly
    ]
    return sum(factors) / len(factors)


# ── Welford adaptive weight calibration ─────────────────────────────────


@dataclass
class LoopCalibration:
    """Welford running stats over `activation × Δsync_err` per loop.

    Per `feedback_auto_calibration_pattern`: identity-before-data (multiplier
    = 1.0 до CLT_MIN samples), autonomic after — loops correlating с
    sync_error REDUCTION (negative contribution_mean) get multiplier
    boost, loops correlating с INCREASE get suppression.
    """
    n: int = 0
    contribution_mean: float = 0.0
    M2: float = 0.0

    def observe(self, activation: float, delta_sync_err: float) -> None:
        x = float(activation) * float(delta_sync_err)
        self.n += 1
        delta = x - self.contribution_mean
        self.contribution_mean += delta / self.n
        self.M2 += delta * (x - self.contribution_mean)

    def weight_multiplier(self) -> float:
        """Adaptive multiplier; identity 1.0 до CLT_MIN."""
        if self.n < CLT_MIN_EVIDENCE:
            return 1.0
        raw = 1.0 - _LOOP_CAL_LEARNING_RATE * self.contribution_mean
        return max(_LOOP_CAL_MULTIPLIER_MIN,
                   min(_LOOP_CAL_MULTIPLIER_MAX, raw))


def make_calibrations() -> dict[str, LoopCalibration]:
    """Fresh per-loop calibration state. Runtime owns these."""
    return {name: LoopCalibration() for name in MAIN_LOOPS}


# ── Public API ──────────────────────────────────────────────────────────


def activate_loops(rt: "Runtime") -> dict[str, float]:
    """Compute 4-loop activations + apply adaptive weight multipliers.

    Side-effect: updates Welford calibrations based on observed Δsync_err
    от previous tick's activations. Returns dict {loop_name: activation
    ∈ [0, 1]}.
    """
    s = _read_substrate(rt)
    cals = getattr(rt, "_loop_calibrations", None)
    if cals is None:
        cals = make_calibrations()
        rt._loop_calibrations = cals

    # Welford observe от previous tick.
    prev_acts = getattr(rt, "_prev_loop_activations", None)
    prev_sync = getattr(rt, "_prev_loop_sync_err", None)
    current_sync = s["sync_err"]
    if prev_acts is not None and prev_sync is not None:
        delta = current_sync - prev_sync
        for name, cal in cals.items():
            cal.observe(prev_acts.get(name, 0.0), delta)

    raw = {
        "R1_Flow":        _activate_r1_flow(s),
        "R2_Stress":      _activate_r2_stress(s),
        "B1_Homeostasis": _activate_b1_homeostasis(s),
        "B3_Recovery":    _activate_b3_recovery(s),
    }
    rt._prev_loop_activations = dict(raw)
    rt._prev_loop_sync_err = current_sync

    return {
        name: max(0.0, min(1.0, cals[name].weight_multiplier() * value))
        for name, value in raw.items()
    }


def select_dominant(activations: dict[str, float]) -> str:
    """Argmax с lateral inhibition. Fallback B1_Homeostasis если top
    близко к runner-up или below floor."""
    main = {k: v for k, v in activations.items() if k in MAIN_LOOPS}
    if not main:
        return "B1_Homeostasis"
    sorted_acts = sorted(main.items(), key=lambda kv: -kv[1])
    top, top_v = sorted_acts[0]
    second_v = sorted_acts[1][1] if len(sorted_acts) > 1 else 0.0
    if top_v - second_v < _LATERAL_INHIBITION_GAP:
        return "B1_Homeostasis"
    if top_v < _DOMINANCE_FLOOR:
        return "B1_Homeostasis"
    return top
