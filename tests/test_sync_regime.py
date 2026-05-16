"""R-C sync_regime alignment tests.

Per `docs/resonance-model.md` § «Две роли одного резонатора»:
4 regimes — FLOW / REST / PROTECT / CONFESS.
"""

from __future__ import annotations

import numpy as np

from core.projections import SYNC_REGIMES, sync_regime
from core.state_vector import StateVector


def _state(
    da=0.5, hyst=0.5, ne=0.5, ach=0.5, gaba=0.5,
    valence=0.5, agency=0.5, burnout=0.0,
) -> StateVector:
    return StateVector(
        chem=np.array([da, hyst, ne, ach, gaba]),
        aux=np.array([valence, agency, burnout]),
        body=np.zeros(3),
    )


# ── Regime classification ─────────────────────────────────────────────────


def test_flow_regime_default_balanced_state():
    """Default neutral state с chem ~0.5 → balance 0.5, activity light."""
    s = _state()
    # activity_zone='light' (sum=2.5), named_state='stable' → FLOW
    assert sync_regime(s) == "FLOW"


def test_protect_when_overload_named_state():
    """8-region named_state 'overload' → PROTECT regime."""
    # the `overload` anchor (DA, 5HT, NE, ACh, GABA)
    s = _state(da=0.5, hyst=0.2, ne=1.0, ach=0.5, gaba=0.15)
    assert sync_regime(s) == "PROTECT"


def test_protect_when_sustained_dissonance():
    """Recent dissonance events ≥ threshold → PROTECT regardless of state."""
    s = _state()  # would be FLOW
    assert sync_regime(s, recent_dissonance_count=3) == "PROTECT"


def test_protect_dissonance_below_threshold_keeps_flow():
    s = _state()
    assert sync_regime(s, recent_dissonance_count=2,
                       dissonance_threshold=3) == "FLOW"


def test_rest_regime_low_activation():
    """chem_sum < 1.8 → rest zone → REST regime (named_state not in the
    overload / burnout / apathy alarm set)."""
    # sum = 1.70 → rest zone; nearest 8-region anchor is `explore`
    s = _state(da=0.55, hyst=0.2, ne=0.2, ach=0.55, gaba=0.2)
    assert sync_regime(s) == "REST"


def test_confess_regime_apathy():
    """named_state='apathy' (currently не directly mapped в named_state
    function; flow/burnout/focus/stable only). MVP needs apathy classifier
    — fall to FLOW для states не в overload/burnout/apathy/rest list.

    This test documents: if `named_state` returned 'apathy', regime would
    be CONFESS. Current named_state doesn't classify apathy, но extension
    point preserved."""
    # Verify CONFESS pre-classified case. Skip until named_state supports apathy.
    # Direct test через monkey-patching:
    from core import projections
    real_named_state = projections.named_state
    projections.named_state = lambda s: "apathy"
    try:
        assert sync_regime(_state()) == "CONFESS"
    finally:
        projections.named_state = real_named_state


def test_flow_explicitly_for_focus_state():
    """named_state='focus' (high activation) → FLOW (Baddle amplifies)."""
    # activation > 0.8 → focus
    s = _state(da=0.6, ne=0.5)  # activation=1.1, calm=1.0 → focus
    assert sync_regime(s) == "FLOW"


def test_sync_regimes_constant():
    assert SYNC_REGIMES == ("FLOW", "REST", "PROTECT", "CONFESS")


# ── Runtime integration ───────────────────────────────────────────────────


def test_runtime_initial_regime_flow():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    assert rt._last_sync_regime == "FLOW"


def test_runtime_state_snapshot_exposes_sync_regime():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    snap = rt.state_snapshot()
    assert "sync_regime" in snap
    assert "sync_regime_change_ts" in snap
    assert snap["sync_regime"] in SYNC_REGIMES


def _hold_state(rt, st, ticks):
    """Hold the substrate at `st` across `ticks` ticks — tick(1) advances
    Langevin which will pull chem back к ~0.5; re-clamp each tick so the
    sync_regime watcher sees the held state long enough к pass hysteresis.
    """
    for _ in range(ticks):
        rt.loop.state = st
        rt.tick(1)


def test_runtime_regime_transition_recorded():
    """When state holds at PROTECT region, regime commits after hysteresis
    window (pre-work § projection smoothing — N consecutive ticks)."""
    from api.runtime import Runtime
    from process.projection_smoothing import SYNC_REGIME_HYSTERESIS_TICKS
    rt = Runtime(auto_load=False)
    overload = _state(da=0.5, hyst=0.2, ne=1.0, ach=0.5, gaba=0.15)
    _hold_state(rt, overload, SYNC_REGIME_HYSTERESIS_TICKS)
    assert rt._last_sync_regime == "PROTECT"
    assert rt._last_sync_regime_change_ts > 0


def test_runtime_regime_change_event_emitted():
    """Subscriber sees sync_regime event once hysteresis confirms transition."""
    import queue as _queue
    from api.runtime import Runtime
    from process.projection_smoothing import SYNC_REGIME_HYSTERESIS_TICKS
    rt = Runtime(auto_load=False)
    q: _queue.Queue = _queue.Queue()
    rt._event_subscribers.append(q)
    overload = _state(da=0.5, hyst=0.2, ne=1.0, ach=0.5, gaba=0.15)
    _hold_state(rt, overload, SYNC_REGIME_HYSTERESIS_TICKS)
    events = []
    while not q.empty():
        events.append(q.get_nowait())
    regime_events = [e for e in events if e.get("kind") == "sync_regime"]
    assert len(regime_events) == 1
    assert regime_events[0]["to"] == "PROTECT"
    assert regime_events[0]["from"] == "FLOW"


def test_runtime_reset_resets_regime():
    from api.runtime import Runtime
    from process.projection_smoothing import SYNC_REGIME_HYSTERESIS_TICKS
    rt = Runtime(auto_load=False)
    overload = _state(da=0.5, hyst=0.2, ne=1.0, ach=0.5, gaba=0.15)
    _hold_state(rt, overload, SYNC_REGIME_HYSTERESIS_TICKS)
    assert rt._last_sync_regime == "PROTECT"
    rt.reset()
    assert rt._last_sync_regime == "FLOW"
    assert rt._last_sync_regime_change_ts == 0.0
    assert rt._sync_regime_pending is None
    assert rt._sync_regime_pending_ticks == 0
