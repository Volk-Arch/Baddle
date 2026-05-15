"""Substrate soul roundtrip tests."""

import json
from pathlib import Path

import numpy as np

from core.couplings import CouplingMatrix
from core.phase_dynamics import PhaseDynamics
from core.posteriors import BaddleAxisPosterior
from core.soul import SOUL_VERSION, Substrate
from core.state_vector import StateVector
from core.wave_observer import WaveObserver


def test_fresh_substrate_has_all_components():
    s = Substrate.fresh()
    assert isinstance(s.posteriors, dict)
    assert "gain" in s.posteriors
    assert isinstance(s.couplings, CouplingMatrix)
    assert isinstance(s.phase_dynamics, PhaseDynamics)
    assert isinstance(s.wave_observer, WaveObserver)


def test_to_dict_includes_version():
    s = Substrate.fresh()
    d = s.to_dict()
    assert d["version"] == SOUL_VERSION


def test_save_load_roundtrip(tmp_path: Path):
    """save → load preserves structural / learned fields. Operating state
    (wave_observer counters etc.) resets per paradigm «substrate re-settles
    в landscape» rule — см. memory `project_wave_persistence_violation_
    20260515`."""
    s = Substrate.fresh()
    s.posteriors["gain"].update({"engagement_signal": 0.7})
    s.couplings.w[0, 1] = 0.5
    s.couplings.w[1, 0] = 0.5
    s.phase_dynamics.omega[0] = 0.7
    s.wave_observer._consecutive_focus = 2

    path = tmp_path / "soul.json"
    s.save(path)
    assert path.exists()

    s2 = Substrate.load(path)
    assert s2.posteriors["gain"].mean == s.posteriors["gain"].mean
    assert s2.posteriors["gain"].evidence_count == 1
    np.testing.assert_allclose(s2.couplings.w, s.couplings.w)
    np.testing.assert_allclose(s2.phase_dynamics.omega, s.phase_dynamics.omega)
    np.testing.assert_allclose(s2.phase_dynamics.K, s.phase_dynamics.K)
    # Operating state — reset, NOT preserved (paradigm re-settle).
    assert s2.wave_observer._consecutive_focus == 0


def test_save_atomic_no_partial_file(tmp_path: Path):
    """Atomic write — no .tmp leftover after successful save."""
    s = Substrate.fresh()
    path = tmp_path / "soul.json"
    s.save(path)
    leftovers = list(tmp_path.glob("*.tmp"))
    assert leftovers == [], f"Tmp files leftover: {leftovers}"


def test_load_rejects_version_mismatch(tmp_path: Path):
    path = tmp_path / "soul.json"
    bad_data = {
        "version": "999.0",
        "posteriors": {},
        "couplings": {"w": [[0]]},
        "phase_dynamics": {"omega": [], "K": [[]]},
        "wave_observer": {},
        "timewaves": {},
    }
    path.write_text(json.dumps(bad_data), encoding="utf-8")
    try:
        Substrate.load(path)
        assert False, "Expected ValueError для version mismatch"
    except ValueError as e:
        assert "version" in str(e).lower()


def test_save_creates_parent_dirs(tmp_path: Path):
    s = Substrate.fresh()
    nested = tmp_path / "nested" / "subdir" / "soul.json"
    s.save(nested)
    assert nested.exists()


def test_couplings_dict_roundtrip_preserves_invariants():
    c = CouplingMatrix(n_units=14, seed=1)
    d = c.to_dict()
    c2 = CouplingMatrix.from_dict(d)
    np.testing.assert_allclose(c2.w, c.w)
    np.testing.assert_allclose(c2.w, c2.w.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(c2.w), 0.0, atol=1e-12)


def test_phase_dynamics_dict_roundtrip():
    pd = PhaseDynamics(n_phases=4, seed=3)
    d = pd.to_dict()
    pd2 = PhaseDynamics.from_dict(d)
    np.testing.assert_allclose(pd2.omega, pd.omega)
    np.testing.assert_allclose(pd2.K, pd.K)


def test_wave_observer_dict_roundtrip_resets_operating_state():
    """Roundtrip preserves config thresholds; resets operating state
    (`_coh_history` / `_consecutive_focus` per paradigm «substrate re-
    settles в landscape» rule). См. memory
    `project_wave_persistence_violation_20260515`."""
    obs = WaveObserver(focus_persist_count=3)
    aligned = np.full(10, np.pi / 3)
    obs.observe(aligned, ts=1.0)
    obs.observe(aligned, ts=2.0)
    assert obs._consecutive_focus > 0  # observed accumulates
    assert len(obs._coh_history) > 0
    d = obs.to_dict()
    obs2 = WaveObserver.from_dict(d)
    # Config preserved.
    assert obs2.focus_persist_count == 3
    # Operating state reset.
    assert obs2._consecutive_focus == 0
    assert obs2._coh_history == []


def test_phase_memory_persists_across_save_load(tmp_path: Path):
    s = Substrate.fresh()
    # Different shapes (not uniform shifts — circular_similarity sees those
    # as same Kuramoto pattern and would merge them).
    s.phase_memory.add(
        np.array([0.0, 0.0, 0.0]), ts=10.0, context={"kind": "test"},
    )
    s.phase_memory.add(np.array([0.0, np.pi, 0.0]), ts=20.0)
    path = tmp_path / "soul.json"
    s.save(path)
    s2 = Substrate.load(path)
    assert len(s2.phase_memory) == 2
    snap = s2.phase_memory._snapshots[0]
    assert snap.ts == 10.0
    assert snap.context["kind"] == "test"


def test_loaded_observer_wired_to_loaded_memory(tmp_path: Path):
    """After load, wave_observer.memory points к the loaded phase_memory instance."""
    s = Substrate.fresh()
    path = tmp_path / "soul.json"
    s.save(path)
    s2 = Substrate.load(path)
    assert s2.wave_observer.memory is s2.phase_memory
