"""Fragility index — critical-slowing-down early warning over the substrate's
5 chem axes.

The stall predictor (`capacity_forecast`) asks «where is the contour heading»
(value + velocity·horizon). This asks a DEEPER, earlier question: «how brittle is
the system right now» — its sensitivity to a push. Per the critical-slowing-down
literature (Scheffer; early-warning-signals; Per Bak's self-organized criticality),
a system approaching a transition takes LONGER to recover from small perturbations,
which shows as RISING lag-1 autocorrelation + RISING variance of the (detrended)
fluctuations — the system «remembers» its state longer, forgets slower.

Fragility is a THIRD quantity, separate from value (balance) and velocity (phase
trajectory). The signal is a TREND that's COORDINATED across several axes, never a
single threshold (one axis twitching = noise; 3-4 axes slowing together = a real
precursor).

No longer observe-only (the docstring said so long after it stopped being true). The signal ACTS,
gently, in two places: a «хрупко» band raises `converge_K`'s severity (api/runtime — phase coupling
firms up before the cone collapses), and a rising `hyst` (5HT) axis pulls the mood-recovery urge UP
BEFORE the dip lands (process/autonomic._urge_mood_recovery) — allostasis, not homeostasis. Still
probabilistic, never deterministic: «похоже, копится хрупкость», never «срыв через N тиков».
Critical slowing down catches gradually-creeping crises (burnout/overload), not sharp shocks.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from utils.swallow import swallowed

if TYPE_CHECKING:  # pragma: no cover
    from api.runtime import Runtime


# chem axes order (core.state_vector): gain DA · hyst 5HT · aperture NE ·
# plasticity ACh · damping GABA. RU = the balance-driver vocabulary.
AXES = ("gain", "hyst", "aperture", "plasticity", "damping")
AXES_RU = {
    "gain": "драйв", "hyst": "стабильность", "aperture": "возбуждение",
    "plasticity": "обучаемость", "damping": "восстановление",
}

# 5 Hz ticks are massively over-correlated (the SDE step is tiny) → decimate to
# ~1 s spacing so lag-1 autocorrelation reflects a meaningful recovery timescale.
_DECIMATE = 5
_N_BLOCKS = 6              # consecutive blocks → the EWS trend across them
_MIN_PER_BLOCK = 18
_AC_TREND_MIN = 0.01      # AC slope/block below this = noise, not a real rise
_AC_TREND_REF = 0.06      # AC slope/block that counts as a full «rising» score
_REC_TREND_MIN = 0.05     # recovery-time slope/block that corroborates a rise
_MIN_RISING = 2           # coordinated rise needs at least this many axes
_EPS = 1e-9


def _slope(values: list) -> float:
    """Least-squares slope over evenly-spaced samples (per step)."""
    n = len(values)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = sum(values) / n
    num = sum((i - mx) * (v - my) for i, v in enumerate(values))
    den = sum((i - mx) ** 2 for i in range(n))
    return (num / den) if den else 0.0


def _lag1_autocorr(x: np.ndarray) -> float:
    """Lag-1 autocorrelation ∈ [-1, 1] — high = slow to forget (critical slowing)."""
    x = np.asarray(x, dtype=float)
    if x.size < 3:
        return 0.0
    x = x - x.mean()
    den = float(np.dot(x, x))
    if den <= _EPS:
        return 0.0
    return float(np.dot(x[1:], x[:-1]) / den)


def _detrend(x: np.ndarray) -> np.ndarray:
    """Linear detrend — EWS measure the FLUCTUATIONS, not the slow drift."""
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 3:
        return x - (x.mean() if n else 0.0)
    idx = np.arange(n)
    return x - np.polyval(np.polyfit(idx, x, 1), idx)


def _recovery_time(residuals: np.ndarray) -> float:
    """Mean steps for a detrended series to return inside its corridor after an
    excursion — the literal «за сколько тиков ось вернулась». The USER is the
    perturbation source, so this measures how slowly baddle comes back from a
    push; rising over time = critical slowing down. 0 = no excursions (fast)."""
    x = np.asarray(residuals, dtype=float)
    sigma = float(np.std(x))
    if x.size < 4 or sigma <= _EPS:
        return 0.0
    push, back = sigma, 0.5 * sigma
    times: list = []
    i, n = 1, x.size
    while i < n:
        if abs(x[i]) > push:                 # a push out of the corridor
            j = i + 1
            while j < n and abs(x[j]) > back:  # …count until it's back inside
                j += 1
            if j < n:
                times.append(j - i)
            i = j + 1
        else:
            i += 1
    return float(np.mean(times)) if times else 0.0


def fragility_index(
    window, decimate: int = _DECIMATE, n_blocks: int = _N_BLOCKS,
    min_per_block: int = _MIN_PER_BLOCK,
) -> dict | None:
    """Critical-slowing-down fragility from a recent chem window.

    `window` = (N, 5) chem samples, oldest→newest. Splits into `n_blocks`
    consecutive blocks; per axis measures lag-1 autocorrelation + variance of the
    detrended fluctuations in each block, then the TREND (slope) across blocks. An
    axis is «rising» when BOTH its autocorrelation AND its variance trend upward.
    The index is non-zero only on a COORDINATED rise (≥ `_MIN_RISING` axes).

    Returns {index ∈ [0,1], band, n_rising, rising_axes, per_axis} or None when
    there isn't enough data yet.
    """
    arr = np.asarray(window, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < len(AXES):
        return None
    if decimate > 1:
        arr = arr[::decimate]
    n = arr.shape[0]
    if n < n_blocks * min_per_block:
        return None
    bsize = n // n_blocks
    blocks = [arr[i * bsize:(i + 1) * bsize] for i in range(n_blocks)]

    per_axis: dict = {}
    rising: list = []
    for k, name in enumerate(AXES):
        resid = [_detrend(b[:, k]) for b in blocks]
        ac_series = [_lag1_autocorr(r) for r in resid]
        var_series = [float(np.var(r)) for r in resid]
        rec_series = [_recovery_time(r) for r in resid]
        ac_level = float(np.mean(ac_series[-2:]))
        ac_trend = _slope(ac_series)
        var_trend = _slope(var_series)
        rec_level = float(np.mean(rec_series[-2:]))
        rec_trend = _slope(rec_series)
        # Recovery slowing corroborates variance — both are «slow to return».
        rec_rising = rec_trend > _REC_TREND_MIN
        is_rising = (ac_trend > _AC_TREND_MIN) and ((var_trend > _EPS) or rec_rising)
        strength = max(0.0, min(1.0, ac_trend / _AC_TREND_REF))
        if rec_rising:                       # recovery also slowing → stronger signal
            strength = min(1.0, strength * 1.25)
        per_axis[name] = {
            "ru": AXES_RU[name],
            "autocorr": round(ac_level, 3),
            "ac_trend": round(ac_trend, 4),
            "var_trend": round(var_trend, 6),
            "recovery": round(rec_level, 2),
            "rec_trend": round(rec_trend, 4),
            "rising": bool(is_rising),
            "strength": round(strength, 3),
        }
        if is_rising:
            rising.append(name)

    n_rising = len(rising)
    if n_rising >= _MIN_RISING:
        mean_strength = sum(per_axis[a]["strength"] for a in rising) / n_rising
        # coordination weight: ramps 0 (at _MIN_RISING) → 1 (all axes rising)
        coord_w = (n_rising - _MIN_RISING) / max(1, len(AXES) - _MIN_RISING)
        index = max(0.0, min(1.0, mean_strength * (0.5 + 0.5 * coord_w)))
    else:
        index = 0.0
    band = "хрупко" if index > 0.6 else "копится" if index > 0.3 else "спокойно"
    return {
        "index": round(index, 3),
        "band": band,
        "n_rising": n_rising,
        "rising_axes": [AXES_RU[a] for a in rising],
        "per_axis": per_axis,
    }


# Coarse — fragility creeps over minutes; recomputing every tick is wasteful and
# the chem window barely changes. ~100 ticks ≈ 20 s between assessments.
_ASSESS_EVERY_N_TICKS = 100
_WINDOW_TICKS = 1500          # ~5 min of per-tick chem (pre-decimation)
_COOLDOWN_SEC = 20 * 60


def maybe_assess_fragility(rt: "Runtime", force: bool = False) -> dict | None:
    """Per-tick hook (self-gated to a coarse interval). Reads the chem trajectory,
    computes the fragility index, caches it for the UI, and — on a coordinated rise
    past cooldown — emits a `fragility` signal. Observe-only. Best-effort."""
    if not force:
        try:
            if rt.loop.tick_count % _ASSESS_EVERY_N_TICKS != 0:
                return None
        except Exception:
            return None
    try:
        traj = [c for _, c in list(getattr(rt, "_chem_trajectory", []))[-_WINDOW_TICKS:]]
    except Exception:
        return None
    result = fragility_index(traj)
    rt._fragility_latest = result      # live status for the UI (may be None early)
    if not result or result["index"] <= 0.0:
        return result
    now = float(getattr(getattr(rt, "loop", None), "ts", 0.0) or 0.0)
    if not force and (
        now - float(getattr(rt, "_last_fragility_ts", 0.0)) < _COOLDOWN_SEC
    ):
        return result
    rt._last_fragility_ts = now
    try:
        rt._emit_event("fragility", {
            "index": result["index"],
            "band": result["band"],
            "rising_axes": result["rising_axes"],
            "n_rising": result["n_rising"],
        })
    except Exception:
        swallowed()
    return result
