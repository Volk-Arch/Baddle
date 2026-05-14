"""Distinctness metric + projection chips (activity_zone, origin, horizon)."""

import numpy as np

from core.phase_dynamics import distinctness, kuramoto_order_parameter
from core.projections import activity_zone
from core.state_vector import StateVector


# ── Distinctness ────────────────────────────────────────────────────


def test_distinctness_aligned_phases_near_zero():
    """Identical phases → sin(diff) = 0 → distinctness = 0."""
    phases = np.full(5, 1.2)
    assert distinctness(phases) < 1e-9


def test_distinctness_uniform_phases_around_half():
    """Uniformly spread phases → mean sin² ≈ 0.5."""
    phases = np.linspace(0, 2 * np.pi, 100, endpoint=False)
    d = distinctness(phases)
    assert 0.45 < d < 0.55


def test_distinctness_antipodal_two_phases():
    """Two opposing phases (0, π) → sin(π) = 0 → distinctness = 0."""
    phases = np.array([0.0, np.pi])
    assert distinctness(phases) < 1e-9


def test_distinctness_quadrature_two_phases():
    """Two quadrature phases (0, π/2) → sin(π/2)² = 1 → distinctness = 1."""
    phases = np.array([0.0, np.pi / 2])
    assert abs(distinctness(phases) - 1.0) < 1e-9


def test_distinctness_complementary_to_coherence():
    """Coherence high + distinctness low = collapsed sync.
    Coherence varies independently из patterns."""
    # All same → R=1, D=0
    p1 = np.full(10, 0.5)
    assert kuramoto_order_parameter(p1) > 0.99
    assert distinctness(p1) < 0.01
    # Uniform spread → R~0, D~0.5
    p2 = np.linspace(0, 2 * np.pi, 10, endpoint=False)
    assert kuramoto_order_parameter(p2) < 0.05
    assert 0.4 < distinctness(p2) < 0.6


def test_distinctness_empty_or_single():
    assert distinctness(np.array([])) == 0.0
    assert distinctness(np.array([1.0])) == 0.0


# ── activity_zone ──────────────────────────────────────────────────


def test_activity_zone_rest():
    """Low chem activation → rest."""
    state = StateVector(chem=np.full(5, 0.3))
    assert activity_zone(state) == "rest"


def test_activity_zone_light_at_baseline():
    """Default 0.5 sum=2.5 → light boundary."""
    state = StateVector(chem=np.full(5, 0.4))  # sum=2.0
    assert activity_zone(state) == "light"


def test_activity_zone_active():
    state = StateVector(chem=np.full(5, 0.55))  # sum=2.75
    assert activity_zone(state) == "active"


def test_activity_zone_intense():
    state = StateVector(chem=np.full(5, 0.7))  # sum=3.5
    assert activity_zone(state) == "intense"


# ── State snapshot exposes everything ───────────────────────────────


def test_state_snapshot_includes_chips_metrics():
    from api.runtime import Runtime
    rt = Runtime()
    snap = rt.state_snapshot()
    assert "activity_zone" in snap
    assert "origin" in snap
    assert "horizon" in snap
    assert "coherence_R" in snap
    assert "distinctness" in snap
    assert snap["origin"] in (
        "init", "user_input", "sensor", "hrv", "autonomous",
        "feedback", "decay",
    )


def test_origin_changes_on_chat_mark():
    from api.runtime import Runtime
    rt = Runtime()
    assert rt.state_snapshot()["origin"] == "init"
    rt._mark_origin("user_input")
    assert rt.state_snapshot()["origin"] == "user_input"


def test_origin_decays_after_threshold():
    from api.runtime import Runtime
    rt = Runtime()
    rt.origin_decay_seconds = 1.0
    rt._mark_origin("user_input")
    rt.loop.ts = 5.0  # 4s past last input
    rt._last_origin_ts = 0.0
    assert rt.state_snapshot()["origin"] == "decay"


def test_horizon_chip_returns_axis_direction():
    from api.runtime import Runtime
    rt = Runtime()
    # Boost gain → horizon should mention gain
    rt.loop.state.chem[0] = 0.9
    horizon = rt.state_snapshot()["horizon"]
    assert "-" in horizon  # axis-direction format
