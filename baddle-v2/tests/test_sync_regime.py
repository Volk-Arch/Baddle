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
    """High activation + high calm → named_state не overload immediately,
    но high activation alone reaches focus → FLOW. Need true overload."""
    # named_state overload condition: not currently mapped — flow/focus/stable
    # only have direct triggers. Let's use burnout (named_state='burnout').
    # named_state 'burnout': activation < 0.6 AND calm > 1.2
    s = _state(da=0.2, ne=0.2, hyst=0.7, gaba=0.7)
    # activation = 0.2+0.2 = 0.4 < 0.6; calm = 0.7+0.7 = 1.4 > 1.2 → burnout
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
    """chem_sum < 1.8 → rest zone → REST regime (unless overload/apathy)."""
    s = _state(da=0.2, hyst=0.3, ne=0.3, ach=0.3, gaba=0.3)
    # sum = 1.4 < 1.8 → rest
    # named_state: activation=0.5, calm=0.6 — neither rule matches → stable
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


def test_runtime_regime_transition_recorded():
    """When state shifts к PROTECT region, regime updates after tick."""
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    # Force burnout state directly
    rt.loop.state = _state(da=0.2, ne=0.2, hyst=0.7, gaba=0.7)
    # Run tick — regime computed at end of tick
    rt.tick(1)
    assert rt._last_sync_regime == "PROTECT"
    assert rt._last_sync_regime_change_ts > 0


def test_runtime_regime_change_event_emitted():
    """Subscriber sees sync_regime event when transition fires."""
    import queue as _queue
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    q: _queue.Queue = _queue.Queue()
    rt._event_subscribers.append(q)
    # Force regime change
    rt.loop.state = _state(da=0.2, ne=0.2, hyst=0.7, gaba=0.7)
    rt.tick(1)
    # Drain queue, look for sync_regime event by kind
    events = []
    while not q.empty():
        events.append(q.get_nowait())
    regime_events = [e for e in events if e.get("kind") == "sync_regime"]
    assert len(regime_events) >= 1
    assert regime_events[0]["to"] == "PROTECT"
    assert regime_events[0]["from"] == "FLOW"


def test_runtime_reset_resets_regime():
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt.loop.state = _state(da=0.2, ne=0.2, hyst=0.7, gaba=0.7)
    rt.tick(1)
    assert rt._last_sync_regime == "PROTECT"
    rt.reset()
    assert rt._last_sync_regime == "FLOW"
    assert rt._last_sync_regime_change_ts == 0.0
