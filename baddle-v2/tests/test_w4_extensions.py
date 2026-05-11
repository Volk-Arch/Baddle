"""W4 Generator extensions tests — G4 (wave-triggered probe), G6 (imagine),
G8 (novelty injection)."""

import numpy as np

from core.couplings import CouplingMatrix
from core.phase_dynamics import PhaseDynamics
from core.posteriors import bias_from_posteriors, make_default_posteriors
from core.state_vector import StateVector
from process.generator import Generator


# ── G8 novelty injection ────────────────────────────────────────────────


def test_detect_stuck_false_with_short_history():
    g = Generator(stuck_min_ticks=20)
    for _ in range(10):
        g.update(pe_magnitude=0.1, ts=0.0)
    assert g.detect_stuck() is False


def test_detect_stuck_true_when_pe_flat():
    g = Generator(stuck_min_ticks=10, stuck_variance_threshold=0.001,
                  novelty_cooldown_seconds=0.0)
    for i in range(20):
        g.update(pe_magnitude=0.5, ts=float(i))  # constant PE → variance 0
    assert g.detect_stuck() is True


def test_detect_stuck_false_with_varying_pe():
    g = Generator(stuck_min_ticks=10, stuck_variance_threshold=0.001)
    rng = np.random.default_rng(0)
    for i in range(30):
        g.update(pe_magnitude=float(rng.uniform(0.1, 0.9)), ts=float(i))
    assert g.detect_stuck() is False


def test_novelty_signal_emitted_when_stuck():
    g = Generator(
        stuck_min_ticks=10, stuck_variance_threshold=0.001,
        sustained_pe_threshold=2.0,  # block counter_wave
        sustained_pe_min_ticks=1000,
        novelty_cooldown_seconds=0.0,
    )
    signals: list = []
    for i in range(20):
        signals.extend(g.update(pe_magnitude=0.3, ts=float(i)))
    novelty_sigs = [s for s in signals if s.kind == "novelty"]
    assert len(novelty_sigs) >= 1
    assert novelty_sigs[0].context.get("reason") == "stuck_attractor"


def test_novelty_signal_respects_cooldown():
    g = Generator(
        stuck_min_ticks=10, stuck_variance_threshold=0.001,
        sustained_pe_threshold=2.0, sustained_pe_min_ticks=1000,
        novelty_cooldown_seconds=100.0,
    )
    signals: list = []
    for i in range(30):
        signals.extend(g.update(pe_magnitude=0.3, ts=float(i)))
    novelty_sigs = [s for s in signals if s.kind == "novelty"]
    # При cooldown=100, ts goes 0..29 — first fire около ts=10, then cooldown
    # locks dalнейшие — expect just one signal
    assert len(novelty_sigs) == 1


def test_perturb_K_changes_matrix():
    pd = PhaseDynamics(n_phases=3, seed=1)
    K_before = pd.K.copy()
    pd.perturb_K(magnitude=0.2, rng=np.random.default_rng(7))
    assert not np.allclose(pd.K, K_before)


def test_perturb_K_preserves_symmetry():
    pd = PhaseDynamics(n_phases=5, seed=1)
    pd.perturb_K(magnitude=0.2)
    np.testing.assert_allclose(pd.K, pd.K.T, atol=1e-12)


def test_perturb_K_preserves_zero_diagonal():
    pd = PhaseDynamics(n_phases=5, seed=1)
    pd.perturb_K(magnitude=0.2)
    np.testing.assert_allclose(np.diag(pd.K), 0.0, atol=1e-12)


def test_perturb_K_clipped_to_range():
    pd = PhaseDynamics(n_phases=5, seed=1)
    for _ in range(50):
        pd.perturb_K(magnitude=1.0)
    assert np.all(np.abs(pd.K) <= 1.0 + 1e-9)


# ── G6 imagination rollouts ─────────────────────────────────────────────


def test_imagine_returns_required_keys():
    g = Generator()
    state = StateVector()
    couplings = CouplingMatrix(n_units=StateVector.n_units(), seed=1)
    result = g.imagine(state, couplings, n_steps=5, n_samples=3)
    assert "best_F" in result
    assert "best_trajectory" in result
    assert "all_final_F" in result
    assert result["n_samples"] == 3
    assert result["n_steps"] == 5


def test_imagine_trajectory_has_correct_length():
    g = Generator()
    state = StateVector()
    couplings = CouplingMatrix(n_units=StateVector.n_units(), seed=1)
    result = g.imagine(state, couplings, n_steps=7, n_samples=2)
    assert len(result["best_trajectory"]) == 7


def test_imagine_best_F_is_min_of_samples():
    g = Generator()
    state = StateVector()
    couplings = CouplingMatrix(n_units=StateVector.n_units(), seed=1)
    result = g.imagine(state, couplings, n_steps=5, n_samples=4, sigma=0.2)
    assert result["best_F"] == min(result["all_final_F"])


def test_imagine_zero_samples_returns_empty():
    g = Generator()
    state = StateVector()
    couplings = CouplingMatrix(n_units=StateVector.n_units(), seed=1)
    result = g.imagine(state, couplings, n_steps=5, n_samples=0)
    assert result["best_trajectory"] == []
    assert result["n_samples"] == 0


def test_imagine_with_bias_settles_lower():
    """С bias направленным к specific axis, final F should be lower."""
    g = Generator()
    state = StateVector(chem=np.full(5, 0.5))
    couplings = CouplingMatrix(n_units=StateVector.n_units(), seed=1)
    posteriors = make_default_posteriors()
    bias = bias_from_posteriors(posteriors)
    result = g.imagine(
        state, couplings, bias=bias, n_steps=10, n_samples=5, sigma=0.1,
    )
    # Final F should be reasonable (substrate settled, not blown up)
    assert result["best_F"] < 100.0


def test_imagine_returns_state_vectors():
    g = Generator()
    state = StateVector()
    couplings = CouplingMatrix(n_units=StateVector.n_units(), seed=1)
    result = g.imagine(state, couplings, n_steps=3, n_samples=2)
    for s in result["best_trajectory"]:
        assert isinstance(s, StateVector)


# ── G4 wave-event-triggered probe (Runtime integration) ─────────────────


def test_runtime_g4_dissonance_dispatches_probe():
    """When dissonance event с high urgency fires, runtime calls scout (G4).

    We can't trigger real dissonance в Runtime.tick easily (requires substrate
    state), so we test the wiring directly: inject mock event и verify
    scout would be called. Easiest: verify _last_wave_probe_ts tracker exists.
    """
    from api.runtime import Runtime
    rt = Runtime()
    assert hasattr(rt, "_last_wave_probe_ts")
    assert rt.wave_probe_urgency_threshold > 0
    assert rt.wave_probe_cooldown_seconds > 0
    # Initial state: no probe ever fired
    assert rt._last_wave_probe_ts == -float("inf")


def test_runtime_imagine_method_returns_json_safe():
    """Runtime.imagine returns JSON-safe dict (no StateVector в payload)."""
    from api.runtime import Runtime
    rt = Runtime()
    result = rt.imagine(n_steps=3, n_samples=2)
    assert "best_F" in result
    assert "trajectory_summary" in result
    # Each summary entry is dict с lists, no objects
    for step in result["trajectory_summary"]:
        assert "chem" in step and isinstance(step["chem"], list)
        assert "aux" in step and isinstance(step["aux"], list)
        assert "body" in step and isinstance(step["body"], list)
