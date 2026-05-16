"""Projection-smoothing pre-work tests (docs/diffusion-paradigm.md
§ Pre-work). EMA over named_state proximities + capacity_pressure,
hysteresis на sync_regime, smoothed dominant_loop inherits from above.
"""

from __future__ import annotations

import numpy as np

from core.projections import dominant_loop, named_state_proximities, sync_regime
from core.state_vector import StateVector
from process.projection_smoothing import (
    DEFAULT_EMA_ALPHA,
    SYNC_REGIME_HYSTERESIS_TICKS,
    _ema_dict,
    maybe_smooth_projections,
)


def _state(da=0.5, hyst=0.5, ne=0.5, ach=0.5, gaba=0.5,
           valence=0.5, agency=0.5, burnout=0.0) -> StateVector:
    return StateVector(
        chem=np.array([da, hyst, ne, ach, gaba]),
        aux=np.array([valence, agency, burnout]),
        body=np.zeros(3),
    )


# ── EMA helper ─────────────────────────────────────────────────────────


def test_ema_dict_empty_prev_returns_observed():
    obs = {"flow": 0.5, "focus": 0.3, "stable": 0.2}
    assert _ema_dict({}, obs, 0.25) == obs


def test_ema_dict_blends_with_alpha():
    prev = {"flow": 1.0, "focus": 0.0}
    obs = {"flow": 0.0, "focus": 1.0}
    out = _ema_dict(prev, obs, 0.5)
    # 0.5 * new + 0.5 * prev
    assert out["flow"] == 0.5
    assert out["focus"] == 0.5


def test_ema_dict_missing_keys_default_to_other_side():
    """A key present in `prev` but not `observed` keeps decaying toward
    its own value (no jump к 0)."""
    prev = {"flow": 1.0, "focus": 0.5}
    obs = {"flow": 0.5}  # focus missing
    out = _ema_dict(prev, obs, 0.25)
    assert "focus" in out
    # focus default fills from prev side, so it stays at 0.5
    assert out["focus"] == 0.5


def test_ema_dict_alpha_zero_keeps_prev():
    prev = {"a": 1.0}
    obs = {"a": 0.0}
    assert _ema_dict(prev, obs, 0.0)["a"] == 1.0


def test_ema_dict_alpha_one_replaces_with_observed():
    prev = {"a": 1.0}
    obs = {"a": 0.0}
    assert _ema_dict(prev, obs, 1.0)["a"] == 0.0


# ── EMA buffer wiring on Runtime ───────────────────────────────────────


def test_runtime_ema_buffers_start_empty():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    assert rt._named_state_prox_ema == {}
    assert rt._capacity_pressure_ema == {}
    assert rt._sync_regime_pending is None
    assert rt._sync_regime_pending_ticks == 0


def test_runtime_smoothed_named_state_falls_back_to_live_when_empty():
    """Cold-start (before any tick) → smoothed methods return live values."""
    from core.projections import named_state
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt.loop.state = _state()
    # No tick yet — EMA buffer empty, fallback should match live computation.
    assert rt._smoothed_named_state() == named_state(rt.loop.state)
    smoothed_prox = rt._smoothed_named_state_proximities()
    live_prox = named_state_proximities(rt.loop.state)
    assert smoothed_prox == live_prox


def test_runtime_tick_populates_ema_buffers():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt.tick(1)
    # After 1 tick, both EMA buffers have observed entries.
    assert rt._named_state_prox_ema  # non-empty dict
    assert rt._capacity_pressure_ema
    assert set(rt._named_state_prox_ema.keys()) == set(
        named_state_proximities(rt.loop.state).keys()
    )


def test_runtime_ema_stabilises_under_small_perturbations():
    """100 small random perturbations around stable region — EMA absorbs
    them, smoothed named_state stays mostly stable (drift fix proof)."""
    from api.runtime import Runtime
    rng = np.random.default_rng(seed=42)
    rt = Runtime(auto_load=False)
    # Sit at a region where two anchors are close (focus / stable boundary)
    rt.loop.state = _state(da=0.55, hyst=0.6, ne=0.5, ach=0.55, gaba=0.55)
    # Warm-up the EMA с initial observation
    maybe_smooth_projections(rt)
    initial = rt._smoothed_named_state()
    flips = 0
    last = initial
    for _ in range(100):
        # Tiny perturbation (≈ ±0.04 per axis)
        rt.loop.state = StateVector(
            chem=rt.loop.state.chem + rng.normal(0, 0.04, 5),
            aux=rt.loop.state.aux.copy(),
            body=rt.loop.state.body.copy(),
        )
        maybe_smooth_projections(rt)
        current = rt._smoothed_named_state()
        if current != last:
            flips += 1
            last = current
    # Smoothing should hold the label dramatically — well under 20% flips
    # even with adversarial random walk.
    assert flips < 20, f"smoothed label flipped {flips} times (should be < 20)"


def test_runtime_reset_clears_ema_buffers():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt.tick(2)
    assert rt._named_state_prox_ema
    rt.reset()
    assert rt._named_state_prox_ema == {}
    assert rt._capacity_pressure_ema == {}
    assert rt._sync_regime_pending is None
    assert rt._sync_regime_pending_ticks == 0


# ── State snapshot uses smoothed projections ───────────────────────────


def test_state_snapshot_named_state_uses_smoothed():
    """Snapshot's `named_state` key reflects EMA-smoothed argmax, not raw."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt.tick(1)
    snap = rt.state_snapshot()
    assert snap["named_state"] == rt._smoothed_named_state()
    assert snap["named_state_proximities"] == (
        rt._smoothed_named_state_proximities()
    )


def test_state_snapshot_capacity_pressure_uses_smoothed():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt.tick(1)
    snap = rt.state_snapshot()
    assert snap["capacity_pressure"] == rt._smoothed_capacity_pressure()


def test_state_snapshot_dominant_loop_inherits_smoothing():
    """`dominant_loop` derives from smoothed named_state — change в smoothed
    label should affect the loop label через override path."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt.tick(1)
    snap = rt.state_snapshot()
    # Snapshot's dominant_loop matches what _current_dominant_loop computes,
    # which uses _smoothed_named_state.
    assert snap["dominant_loop"] == rt._current_dominant_loop()


# ── sync_regime hysteresis ──────────────────────────────────────────────


def test_sync_regime_hysteresis_blocks_single_tick_transition():
    """A single tick at PROTECT region does not flip the regime — needs
    SYNC_REGIME_HYSTERESIS_TICKS consecutive observations."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    overload = _state(da=0.5, hyst=0.2, ne=1.0, ach=0.5, gaba=0.15)
    rt.loop.state = overload
    rt.tick(1)
    assert rt._last_sync_regime == "FLOW"  # not flipped yet
    assert rt._sync_regime_pending == "PROTECT"
    assert rt._sync_regime_pending_ticks == 1


def test_sync_regime_hysteresis_blocks_brief_excursion():
    """Brief excursion into PROTECT region (fewer than hysteresis ticks) →
    no transition, pending cleared when state returns к FLOW. Wave events
    accumulate dissonance during overload pin что can independently trigger
    PROTECT — clear `_recent_events` before the return tick к isolate the
    hysteresis behaviour from dissonance-count shortcut."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    overload = _state(da=0.5, hyst=0.2, ne=1.0, ach=0.5, gaba=0.15)
    neutral = _state()  # FLOW region
    # Spend < hysteresis ticks в overload
    brief = SYNC_REGIME_HYSTERESIS_TICKS - 2
    for _ in range(brief):
        rt.loop.state = overload
        rt.tick(1)
    # Clear accumulated dissonance events так that sync_regime computation
    # depends only on state, not on event-count shortcut к PROTECT.
    rt._recent_events.clear()
    # Return к neutral
    rt.loop.state = neutral
    rt.tick(1)
    assert rt._last_sync_regime == "FLOW"
    assert rt._sync_regime_pending is None
    assert rt._sync_regime_pending_ticks == 0


def test_sync_regime_hysteresis_commits_on_sustained_target():
    """N consecutive ticks at PROTECT → transition fires after N-th tick."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    overload = _state(da=0.5, hyst=0.2, ne=1.0, ach=0.5, gaba=0.15)
    for i in range(SYNC_REGIME_HYSTERESIS_TICKS):
        rt.loop.state = overload
        rt.tick(1)
    assert rt._last_sync_regime == "PROTECT"
    assert rt._sync_regime_pending is None


def test_sync_regime_hysteresis_resets_pending_on_target_change():
    """Different target each tick — pending counter never accumulates,
    no transition ever fires."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    overload = _state(da=0.5, hyst=0.2, ne=1.0, ach=0.5, gaba=0.15)
    rest = _state(da=0.55, hyst=0.2, ne=0.2, ach=0.55, gaba=0.2)
    # Alternate targets — pending resets each tick
    for i in range(SYNC_REGIME_HYSTERESIS_TICKS * 2):
        rt.loop.state = overload if i % 2 == 0 else rest
        rt.tick(1)
    assert rt._last_sync_regime == "FLOW"


# ── dominant_loop named_state override (step 4) ────────────────────────


def test_dominant_loop_override_takes_precedence_over_raw_state():
    """`named_state_override` arg overrides re-derivation от state.chem."""
    # State that raw `named_state` reads as 'stable' (default chem ~0.5)
    s = _state()
    # Override forces interpretation as 'overload' → R2_Stress
    out = dominant_loop(s, "mixed", "FLOW", named_state_override="overload")
    assert out == "R2_Stress"


def test_dominant_loop_no_override_uses_raw_named_state():
    """Backward compat — без override, behaviour identical to pre-change."""
    s = _state(da=0.5, hyst=0.2, ne=1.0, ach=0.5, gaba=0.15)  # raw overload
    out = dominant_loop(s, "mixed", "FLOW")
    assert out == "R2_Stress"
