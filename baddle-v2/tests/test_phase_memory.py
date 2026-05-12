"""PhaseMemory tests."""

import numpy as np

from core.phase_memory import PhaseMemory, PhaseSnapshot


def test_init_empty():
    m = PhaseMemory()
    assert len(m) == 0


def test_add_increases_size():
    m = PhaseMemory()
    m.add(np.array([0.0, 1.0, 2.0]), ts=1.0)
    assert len(m) == 1


def test_max_size_evicts_oldest():
    m = PhaseMemory(max_size=3)
    for i in range(5):
        m.add(np.array([float(i)]), ts=float(i))
    assert len(m) == 3


def test_retrieve_empty_returns_empty():
    m = PhaseMemory()
    assert m.retrieve(np.array([0.0])) == []


def test_retrieve_perfect_match():
    m = PhaseMemory()
    phases = np.array([1.0, 2.0, 3.0])
    m.add(phases, ts=10.0)
    results = m.retrieve(phases, min_similarity=0.99)
    assert len(results) == 1
    idx, sim, snap = results[0]
    assert sim > 0.99
    assert snap.ts == 10.0


def test_retrieve_phase_periodicity():
    """φ и φ+2π represent same phase → similarity ≈ 1."""
    m = PhaseMemory()
    m.add(np.array([0.5, 1.0]), ts=10.0)
    # Same phase via wrap-around
    results = m.retrieve(np.array([0.5 + 2 * np.pi, 1.0 + 2 * np.pi]),
                          min_similarity=0.99)
    assert len(results) == 1


def test_retrieve_dissimilar_filtered():
    """V1 circular_similarity: dissimilar = phase differences spread evenly
    around unit circle (no coherent pattern shift). Uniform shift (a vs a+π)
    is treated as similar — это recognition of «same pattern translated»."""
    m = PhaseMemory()
    m.add(np.array([0.0, 0.0, 0.0, 0.0]), ts=10.0)
    # Phase diffs spread {0, π/2, π, 3π/2} → exp sum к 0 → sim → 0
    results = m.retrieve(
        np.array([0.0, np.pi / 2, np.pi, 3 * np.pi / 2]),
        min_similarity=0.5,
    )
    assert results == []


def test_retrieve_sorted_desc():
    m = PhaseMemory()
    m.add(np.array([0.0, 0.0]), ts=1.0)         # similar к [0.1, 0.1]
    m.add(np.array([np.pi, np.pi]), ts=2.0)     # far
    m.add(np.array([0.05, 0.05]), ts=3.0)        # closer к [0.1, 0.1]
    results = m.retrieve(np.array([0.1, 0.1]), min_similarity=0.0)
    sims = [s for _, s, _ in results]
    assert sims == sorted(sims, reverse=True)


def test_retrieve_top_k_limit():
    m = PhaseMemory()
    for i in range(10):
        m.add(np.array([float(i) * 0.01]), ts=float(i))
    results = m.retrieve(np.array([0.0]), top_k=3, min_similarity=0.0)
    assert len(results) == 3


def test_retrieve_min_age_filter():
    """Skip snapshots newer than min_age_seconds."""
    m = PhaseMemory()
    m.add(np.array([0.0]), ts=10.0)
    m.add(np.array([0.0]), ts=20.0)
    m.add(np.array([0.0]), ts=99.0)  # "now"
    results = m.retrieve(
        np.array([0.0]), top_k=10,
        min_similarity=0.0,
        min_age_seconds=50.0,
        now=100.0,
    )
    # Only first two snapshots (ts=10, 20) >= 50s old
    tss = [snap.ts for _, _, snap in results]
    assert 99.0 not in tss
    assert 10.0 in tss
    assert 20.0 in tss


def test_retrieve_mismatched_shape_skipped():
    m = PhaseMemory()
    m.add(np.array([0.0, 1.0]), ts=10.0)
    results = m.retrieve(np.array([0.0, 1.0, 2.0]), min_similarity=0.0)
    assert results == []


def test_to_dict_from_dict_roundtrip():
    """Loaded max_size never shrinks below current default — older bundles
    с max_size=1000 hydrate в раскрытые up to default (currently 10000),
    keeping substrate's memory capacity growing across version bumps.
    """
    m = PhaseMemory(max_size=100)
    m.add(np.array([0.5, 1.5]), ts=10.0, context={"kind": "test"})
    m.add(np.array([2.5, 3.5]), ts=20.0)
    d = m.to_dict()
    m2 = PhaseMemory.from_dict(d)
    assert len(m2) == 2
    assert m2.max_size >= 100
    snap = m2._snapshots[0]
    np.testing.assert_allclose(snap.phases, [0.5, 1.5])
    assert snap.context["kind"] == "test"


def test_from_dict_preserves_explicit_larger_cap():
    """Saved cap larger than current default — preserve it (никогда не shrink)."""
    m = PhaseMemory(max_size=50000)
    m.add(np.array([0.5]), ts=1.0)
    d = m.to_dict()
    m2 = PhaseMemory.from_dict(d)
    assert m2.max_size == 50000


def test_clear():
    m = PhaseMemory()
    m.add(np.array([0.0]), ts=1.0)
    m.add(np.array([1.0]), ts=2.0)
    m.clear()
    assert len(m) == 0
