"""5 stateless петель определяют доминирующий режим substrate (Slice 5).

Каждый tick: substrate observables (РГК personal posteriors + capacity
pressure + frequency proximities + named_state proximities + sync_error +
balance) → linear weighted sum → tanh squash → activation ∈ [0, 1].

`select_dominant` берёт argmax с lateral inhibition (close runner-up →
fallback B1_Homeostasis). `B4_Calibration` не competing — параллельный
always-on signal пропорциональный sync_error_slow; `is_calibrating`
exposes его как boolean для caller integration.

См. `planning/loop-engine-design.md` для математики и обоснования весов.
"""
from __future__ import annotations

import math


# ── Substrate reader ────────────────────────────────────────────────────────


def _read_substrate(rgk) -> dict[str, float]:
    """Снимок substrate observables на текущий tick.

    Возвращает scalars нужные для loop activations. Stateless — каждый
    вызов читает текущие mean'ы posteriors + project() projections.
    """
    p = rgk.personal
    cap = rgk.project("capacity")
    freq = rgk.frequency_proximities()
    ns = (rgk.project("named_state") or {}).get("proximities") or {}
    return {
        # Personal posteriors (mean values ∈ [0, 1])
        "drift":            p["agency"].mean - 0.5,
        "interest_drive":   p["gain"].mean,
        "stability":        p["hyst"].mean,
        "arousal":          p["aperture"].mean,
        "plasticity":       p["plasticity"].mean,
        "recovery":         p["damping"].mean,
        "valence":          p["valence"].mean,
        "agency":           p["agency"].mean,
        "burnout":          p["burnout"].mean,
        # Capacity pressure (Slice 1)
        "capacity_pressure": float(cap["pressure"]),
        "phys_pressure":     float(cap["phys_pressure"]),
        "affect_pressure":   float(cap["affect_pressure"]),
        "cogload_pressure":  float(cap["cogload_pressure"]),
        # Frequency proximities (Slice 2)
        "short_wave_p": float(freq.get("short_wave", 0.0)),
        "long_wave_p":  float(freq.get("long_wave", 0.0)),
        # Named-state proximities (Slice 3); default 0.0 если ключ отсутствует
        "ns_overload":  float(ns.get("overload", 0.0)),
        "ns_apathy":    float(ns.get("apathy", 0.0)),
        "ns_burnout":   float(ns.get("burnout", 0.0)),
        "ns_flow":      float(ns.get("flow", 0.0)),
        "ns_focus":     float(ns.get("focus", 0.0)),
        # Sync error (Friston PE driver)
        "sync_err_slow": float(rgk.sync_slow.value),
        "sync_err_fast": float(rgk.sync_fast.value),
        # User balance (от projection)
        "balance":       float(rgk.user.balance()),
    }


# ── Activation functions ────────────────────────────────────────────────────


def _tanh01(raw: float, scale: float) -> float:
    """tanh squash (raw / scale) shifted в [0, 1]; centered 0.5 при raw=0."""
    return 0.5 + 0.5 * math.tanh(raw / scale)


def _activate_r1_flow(s: dict) -> float:
    """Stable progress + resource + long horizon."""
    raw = (
        2.0 * s["drift"]                            # [-1, +1]
        + 1.0 * (s["interest_drive"] - 0.5) * 2.0   # [-1, +1]
        + 1.5 * s["long_wave_p"]                    # [0, 1.5]
        - 1.0 * s["capacity_pressure"]              # [-1, 0]
        - 1.5 * min(1.0, s["sync_err_slow"])        # [-1.5, 0]
        + 1.0 * s["ns_flow"]                        # [0, 1]
    )
    return _tanh01(raw, 3.0)


def _activate_r2_stress(s: dict) -> float:
    """Narrow aperture + sync error spike."""
    raw = (
        1.5 * s["short_wave_p"]                     # [0, 1.5]
        + 1.5 * (s["arousal"] - 0.5) * 2.0          # [-1.5, +1.5]
        + 2.0 * min(1.0, s["sync_err_slow"])        # [0, 2]
        + 1.5 * s["ns_overload"]                    # [0, 1.5]
        - 1.0 * s["recovery"]                       # [-1, 0]
    )
    return _tanh01(raw, 3.0)


def _activate_b1_homeostasis(s: dict) -> float:
    """Default attractor — peaks при отсутствии extreme deviations."""
    deviation_sum = (
        abs(s["balance"] - 1.0)
        + s["capacity_pressure"]
        + min(1.0, s["sync_err_slow"])
        + abs(s["drift"]) * 2.0
    )
    raw = 2.5 - 1.5 * deviation_sum
    return _tanh01(raw, 2.5)


def _activate_b3_recovery(s: dict) -> float:
    """Burnout / low balance / capacity exhaustion."""
    raw = (
        1.5 * s["capacity_pressure"]                # [0, 1.5]
        + 1.0 * s["burnout"]                        # [0, 1]
        + 1.5 * max(0.0, 0.5 - s["balance"])        # [0, ~0.75]
        + 1.0 * s["ns_burnout"]                     # [0, 1]
        + 1.0 * s["ns_apathy"]                      # [0, 1]
        - 0.5 * s["recovery"]                       # [-0.5, 0]
    )
    return _tanh01(raw, 2.5)


def _activate_b4_calibration(s: dict) -> float:
    """Proportional к sync_error_slow — runs alongside main loops."""
    raw = 2.5 * min(1.0, s["sync_err_slow"]) - 0.5
    return _tanh01(raw, 1.5)


# ── Public API ──────────────────────────────────────────────────────────────


_MAIN_LOOPS = ("R1_Flow", "R2_Stress", "B1_Homeostasis", "B3_Recovery")
_LATERAL_INHIBITION_GAP = 0.10
_DOMINANCE_FLOOR = 0.45
_CALIBRATION_THRESHOLD = 0.5


def activate_loops(rgk) -> dict[str, float]:
    """Все 5 петель → activation ∈ [0, 1]. Stateless — пересчитывается каждый tick."""
    s = _read_substrate(rgk)
    return {
        "R1_Flow":         _activate_r1_flow(s),
        "R2_Stress":       _activate_r2_stress(s),
        "B1_Homeostasis":  _activate_b1_homeostasis(s),
        "B3_Recovery":     _activate_b3_recovery(s),
        "B4_Calibration":  _activate_b4_calibration(s),
    }


def select_dominant(activations: dict[str, float]) -> str:
    """Argmax с lateral inhibition. B4 не competing.

    Возвращает name петли которая «дома» — её policy идёт в dispatcher.
    Fallback `B1_Homeostasis` если top близко к runner-up или ниже floor.
    """
    main = {k: v for k, v in activations.items() if k in _MAIN_LOOPS}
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


def is_calibrating(activations: dict[str, float]) -> bool:
    """B4_Calibration above neutral → calibration mode active.

    Не competing с dominant_loop — может быть True parallel с любым main.
    """
    return activations.get("B4_Calibration", 0.0) > _CALIBRATION_THRESHOLD
