"""Long-run stability — state остаётся bounded под continuous auto-tick.

Regression for blow-up: с lr=0.0005 Hebbian + continuous 5 Hz auto-tick,
state.units accumulated к NaN после ~few minutes. Fix: clamp chem/aux
в langevin_step + NaN-guard + reduced Hebbian lr 5e-4 → 1e-5.
"""

import numpy as np

from api.runtime import Runtime
from core.langevin import langevin_step
from core.state_vector import AUX_AXES, CHEM_AXES, StateVector


# ── State amplitudes stay bounded ─────────────────────────────────────


def test_chem_aux_clamped_after_extreme_gradient():
    """Even с pathologically high coupling, state stays в bounds."""
    state = StateVector(chem=np.full(5, 0.5))
    from core.couplings import CouplingMatrix
    couplings = CouplingMatrix(n_units=StateVector.n_units(), seed=0)
    # Force runaway coupling
    couplings.w = np.ones_like(couplings.w) * 0.95
    np.fill_diagonal(couplings.w, 0)
    rng = np.random.default_rng(0)
    for _ in range(200):
        state = langevin_step(state, couplings, dt=0.05, sigma=0.1, rng=rng)
    assert np.all(state.chem >= 0.0)
    assert np.all(state.chem <= 1.5)
    assert np.all(state.aux >= -1.0)
    assert np.all(state.aux <= 1.5)
    assert np.all(np.isfinite(state.chem))
    assert np.all(np.isfinite(state.aux))


def test_langevin_recovers_from_nan_input():
    """If state arrives NaN, langevin reseeds к neutral instead of propagating."""
    from core.couplings import CouplingMatrix
    couplings = CouplingMatrix(n_units=StateVector.n_units(), seed=0)
    # Inject NaN via huge coupling magnitude
    couplings.w = np.full_like(couplings.w, np.inf)
    np.fill_diagonal(couplings.w, 0)
    state = StateVector()
    rng = np.random.default_rng(0)
    state = langevin_step(state, couplings, dt=0.05, sigma=0.0, rng=rng)
    # Should reset к neutral, not NaN
    assert np.all(np.isfinite(state.chem))
    assert np.all(np.isfinite(state.aux))


# ── Runtime long-run без auto-tick thread (deterministic) ─────────────


def test_runtime_5000_ticks_no_blow_up():
    """5000 ticks (~16 min real time at 5 Hz) keep state finite + bounded."""
    rt = Runtime()
    rt.tick(5000)
    s = rt.state_snapshot()
    chem = np.asarray(s["chem"])
    aux = np.asarray(s["aux"])
    assert np.all(np.isfinite(chem))
    assert np.all(np.isfinite(aux))
    assert np.all(chem >= 0.0) and np.all(chem <= 1.5)
    assert np.all(aux >= -1.0) and np.all(aux <= 1.5)
    # Couplings should also stay в bounds
    w = rt.substrate.couplings.w
    assert np.all(np.isfinite(w))
    assert np.all(np.abs(w) <= 1.0 + 1e-9)


def test_state_snapshot_finite_after_long_run():
    """All exposed fields в state_snapshot are JSON-safe (no NaN/inf)."""
    import math
    rt = Runtime()
    rt.tick(1000)
    snap = rt.state_snapshot()
    # All numeric values finite
    for key in ("balance", "coherence_R", "distinctness"):
        v = snap.get(key)
        assert v is None or math.isfinite(v), f"{key} = {v}"
    for k, p in snap["posteriors"].items():
        assert math.isfinite(p["mean"]), f"posterior {k}.mean = {p['mean']}"
        assert math.isfinite(p["variance"]), f"posterior {k}.variance"


# ── Mode Blender NaN guard ────────────────────────────────────────────


def test_mode_blender_render_handles_nan_weight():
    """render_blend skips components с NaN weight instead of crashing."""
    from process.mode_blender import BlendComponent, render_blend
    comps = [
        BlendComponent(axis="gain", direction="high", weight=0.5, fragment="OK"),
        BlendComponent(axis="hyst", direction="low", weight=float("nan"), fragment="bad"),
    ]
    out = render_blend(comps)
    assert "50%" in out
    assert "OK" in out
    assert "bad" not in out
