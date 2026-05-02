"""5 stateless петель определяют доминирующий режим substrate (Slice 5).

Каждый tick: substrate observables (РГК personal posteriors + capacity
pressure + frequency proximities + named_state proximities + sync_error +
balance) → linear weighted sum → tanh squash → activation ∈ [0, 1].

`select_dominant` берёт argmax с lateral inhibition (close runner-up →
fallback B1_Homeostasis). `B4_Calibration` не competing — параллельный
always-on signal пропорциональный sync_error_slow; `is_calibrating`
exposes его как boolean для caller integration.

Slice 5b (B4 adaptive weight calibration): `LoopCalibration` — Welford
running stats per main loop (`activation × Δsync_err`). После CLT minimum
(30 observations) `weight_multiplier()` адаптирует raw activation: loops
которые систематически снижали sync_error получают boost, увеличивавшие —
suppression. До CLT — multiplier=1.0 (identity behavior).

См. `docs/loop-engine.md` для математики и обоснования весов.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional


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

# Slice 5b — B4 adaptive weight calibration (LoopCalibration constants).
# Identity behavior до CLT minimum (30 observations) — same approach как
# safe_ci_width / SensorCorrelationTracker (Open Q #6/#7 pattern).
_LOOP_CAL_CLT_MIN = 30
_LOOP_CAL_LEARNING_RATE = 0.1   # gentle correction — avoid oscillation
_LOOP_CAL_MULTIPLIER_MIN = 0.5  # floor — loop never fully disabled
_LOOP_CAL_MULTIPLIER_MAX = 2.0  # cap — avoid runaway feedback


@dataclass
class LoopCalibration:
    """Welford running mean/var над `activation × Δsync_err` per loop.

    Negative `contribution_mean` (loop activation correlated с sync_err
    reduction) → positive multiplier boost. Positive (correlated с
    increase) → suppression. Identity (1.0) до CLT minimum.

    Slice 5b implementation Open Q pattern (Rule 9 § auto-calibration):
    infrastructure активна с tick 0, behavior identity накопления — нет
    отдельной phase, нет stored constants. Floor от identity multiplier
    (`max(_MIN, ...)`) — loop никогда не disabled полностью.
    """
    n: int = 0
    contribution_mean: float = 0.0  # E[activation × Δsync_err]
    M2: float = 0.0                  # для variance (диагностика)

    def observe(self, activation: float, delta_sync_err: float) -> None:
        """Welford online update — numerically stable streaming."""
        x = float(activation) * float(delta_sync_err)
        self.n += 1
        delta = x - self.contribution_mean
        self.contribution_mean += delta / self.n
        self.M2 += delta * (x - self.contribution_mean)

    def attribute_outcome(self, outcome: float,
                            attribution_strength: float = 1.0) -> None:
        """Slice 5c: explicit positive/negative outcome attribution.

        Outcome > 0 = loop helped (e.g. user accepted) → contribution_mean
        drift'ит negative → multiplier boost.
        Outcome < 0 = loop hurt (e.g. user rejected) → contribution_mean
        drift'ит positive → multiplier suppress.

        Equivalent к `observe(activation=attribution_strength,
        delta_sync_err=-outcome)` — re-uses Welford accumulator. Default
        attribution_strength=1.0 = full credit к currently-dominant loop.
        Sub-1.0 — partial credit (для actions с indirect contribution).
        """
        self.observe(float(attribution_strength), -float(outcome))

    def weight_multiplier(self,
                           learning_rate: float = _LOOP_CAL_LEARNING_RATE,
                           clt_min: int = _LOOP_CAL_CLT_MIN) -> float:
        """Adaptive multiplier; identity (1.0) до CLT minimum samples.

        Sign convention: contribution_mean < 0 — loop helped (Δsync_err
        был negative когда активация была high) → boost. > 0 — hurt →
        reduce. Bounded `[_MIN, _MAX]` — loop никогда не fully disabled,
        runaway feedback prevented.
        """
        if self.n < clt_min:
            return 1.0
        raw = 1.0 - learning_rate * self.contribution_mean
        return max(_LOOP_CAL_MULTIPLIER_MIN, min(_LOOP_CAL_MULTIPLIER_MAX, raw))

    def to_dict(self) -> dict:
        return {"n": self.n, "contribution_mean": self.contribution_mean,
                "M2": self.M2}

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "LoopCalibration":
        if not d:
            return cls()
        return cls(
            n=int(d.get("n", 0)),
            contribution_mean=float(d.get("contribution_mean", 0.0)),
            M2=float(d.get("M2", 0.0)),
        )


def make_loop_calibrations() -> dict[str, LoopCalibration]:
    """Fresh calibration per main loop. РГК owns these."""
    return {name: LoopCalibration() for name in _MAIN_LOOPS}


def observe_loop_outcome(calibrations: dict[str, "LoopCalibration"],
                          activations: dict[str, float],
                          delta_sync_err: float) -> None:
    """Apply observation to all main loop calibrations.

    Caller вызывает каждый tick (или N-tick batch) с current activations
    и `Δsync_err = sync_err_slow_now - sync_err_slow_prev`. Negative delta
    = improvement; positive = degradation.
    """
    for name in _MAIN_LOOPS:
        cal = calibrations.get(name)
        if cal is None:
            continue
        cal.observe(activations.get(name, 0.0), delta_sync_err)


def activate_loops(rgk) -> dict[str, float]:
    """Все 5 петель → activation ∈ [0, 1]. Stateless по substrate read —
    но Slice 5b добавляет calibration update side-effect:

    1. Если у RGK есть `_prev_loop_activations` + `_prev_sync_err_slow` от
       previous tick → observe outcome (`Δsync_err = current - prev`,
       attribute к prev activations через LoopCalibration.observe).
    2. Compute current raw activations, apply per-loop weight_multiplier
       (identity 1.0 до CLT minimum, observed correction после).
    3. Store current raw + sync_err для next tick observation.

    B4_Calibration не calibrated — сама feedback signal (proportional
    sync_err).
    """
    s = _read_substrate(rgk)
    cals = getattr(rgk, "_loop_calibrations", None) or {}

    # Slice 5b observe hook — outcome от previous tick.
    prev_acts = getattr(rgk, "_prev_loop_activations", None)
    prev_sync = getattr(rgk, "_prev_sync_err_slow", None)
    current_sync = s["sync_err_slow"]
    if prev_acts is not None and prev_sync is not None and cals:
        observe_loop_outcome(cals, prev_acts, current_sync - prev_sync)

    raw = {
        "R1_Flow":         _activate_r1_flow(s),
        "R2_Stress":       _activate_r2_stress(s),
        "B1_Homeostasis":  _activate_b1_homeostasis(s),
        "B3_Recovery":     _activate_b3_recovery(s),
        "B4_Calibration":  _activate_b4_calibration(s),
    }

    # Store raw activations + sync_err для next tick observe.
    if hasattr(rgk, "_prev_loop_activations"):
        rgk._prev_loop_activations = dict(raw)
    if hasattr(rgk, "_prev_sync_err_slow") or prev_sync is None:
        rgk._prev_sync_err_slow = current_sync

    out = {}
    for name, value in raw.items():
        if name in _MAIN_LOOPS and name in cals:
            multiplier = cals[name].weight_multiplier()
            # Bound to [0, 1] после multiplier — может выйти за range.
            out[name] = max(0.0, min(1.0, multiplier * value))
        else:
            out[name] = value
    return out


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
