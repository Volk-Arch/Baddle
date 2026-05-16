"""PhaseMemory tests.

NB: circular_similarity на 1-D phase vectors mathematically degenerate
(|exp(1j·diff)| ≡ 1.0 для single element), поэтому tests use ≥3-D phases
where similarity is informative.
"""

import numpy as np

from core.phase_memory import PhaseMemory, PhaseSnapshot, phase_proximity


def test_init_empty():
    m = PhaseMemory()
    assert len(m) == 0


def test_add_dissimilar_appends():
    """Patterns с разными shapes (not just uniform shifts) → separate entries.
    Uniform shifts have circular_similarity=1.0 (Kuramoto recognizes pattern
    translation), so dissimilarity requires shape variation."""
    m = PhaseMemory()
    m.add(np.array([0.0, 0.0, 0.0]), ts=1.0)
    m.add(np.array([0.0, np.pi, 0.0]), ts=2.0)
    m.add(np.array([0.0, np.pi / 2, np.pi]), ts=3.0)
    assert len(m) == 3


def test_add_similar_merges_not_appends():
    """Repeat similar pattern → single entry, weight grows."""
    m = PhaseMemory(merge_threshold=0.85)
    m.add(np.array([0.0, 1.0, 2.0]), ts=1.0)
    m.add(np.array([0.05, 1.05, 2.05]), ts=2.0)
    m.add(np.array([0.02, 0.98, 2.01]), ts=3.0)
    assert len(m) == 1
    assert m._snapshots[0].weight == 3.0
    # ts refreshed к newest
    assert m._snapshots[0].ts == 3.0


def test_merge_blocked_by_text_collision():
    """Similar phases но different text → don't merge (semantic distinct)."""
    m = PhaseMemory(merge_threshold=0.85)
    m.add(np.array([0.0, 1.0, 2.0]), ts=1.0, context={"text": "привет"})
    m.add(np.array([0.02, 1.02, 2.02]), ts=2.0, context={"text": "пока"})
    assert len(m) == 2


def test_observer_noise_never_absorbed_by_text_bound():
    """Text-bound entries protected — similar untexted observation creates
    new entry, не absorbs into text-bound (no weight inflation от noise)."""
    m = PhaseMemory(merge_threshold=0.85)
    m.add(np.array([0.0, 1.0, 2.0]), ts=1.0, context={"text": "звёзды"})
    m.add(np.array([0.02, 1.01, 2.0]), ts=2.0)  # observer, no text
    assert len(m) == 2
    text_bound = [s for s in m._snapshots if s.context.get("text")][0]
    assert text_bound.weight == 1.0


def test_merge_circular_mean_respects_periodicity():
    """Two phases near 0 / 2π wrap should mean ≈ 0, not π."""
    m = PhaseMemory(merge_threshold=0.85)
    m.add(np.array([0.1, 0.1, 0.1]), ts=1.0)
    m.add(np.array([6.18, 6.18, 6.18]), ts=2.0)  # ≈ 2π - 0.1
    assert len(m) == 1
    merged = m._snapshots[0].phases
    # mean angle near 0 (or 2π) — not the naive ≈π
    diff_from_zero = np.abs((merged + np.pi) % (2 * np.pi) - np.pi)
    assert np.all(diff_from_zero < 0.5)


def test_retrieve_empty_returns_empty():
    m = PhaseMemory()
    assert m.retrieve(np.array([0.0, 1.0, 2.0])) == []


def test_retrieve_perfect_match():
    m = PhaseMemory()
    phases = np.array([1.0, 2.0, 3.0])
    m.add(phases, ts=10.0)
    results = m.retrieve(phases, min_similarity=0.99)
    assert len(results) == 1
    _idx, sim, snap = results[0]
    assert sim > 0.99
    assert snap.ts == 10.0


def test_retrieve_phase_periodicity():
    """φ и φ+2π represent same phase → similarity ≈ 1."""
    m = PhaseMemory()
    m.add(np.array([0.5, 1.0, 1.5]), ts=10.0)
    results = m.retrieve(
        np.array([0.5 + 2 * np.pi, 1.0 + 2 * np.pi, 1.5 + 2 * np.pi]),
        min_similarity=0.99,
    )
    assert len(results) == 1


def test_retrieve_dissimilar_filtered():
    """V1 circular_similarity: dissimilar = phase differences spread evenly
    around unit circle (no coherent pattern shift)."""
    m = PhaseMemory()
    m.add(np.array([0.0, 0.0, 0.0, 0.0]), ts=10.0)
    # Phase diffs spread {0, π/2, π, 3π/2} → exp sum к 0 → sim → 0
    results = m.retrieve(
        np.array([0.0, np.pi / 2, np.pi, 3 * np.pi / 2]),
        min_similarity=0.5,
    )
    assert results == []


def test_retrieve_sorted_desc():
    m = PhaseMemory(merge_threshold=0.99)  # avoid merging unrelated entries
    m.add(np.array([0.0, 0.0, 0.0]), ts=1.0)
    m.add(np.array([np.pi, np.pi, np.pi]), ts=2.0)
    m.add(np.array([0.05, 0.05, 0.05]), ts=3.0)
    results = m.retrieve(np.array([0.1, 0.1, 0.1]), min_similarity=0.0)
    sims = [s for _, s, _ in results]
    assert sims == sorted(sims, reverse=True)


def test_retrieve_top_k_limit():
    m = PhaseMemory(merge_threshold=0.999)  # force separate entries
    for i in range(10):
        m.add(
            np.array([float(i) * 0.3, float(i) * 0.4, float(i) * 0.5]),
            ts=float(i),
        )
    results = m.retrieve(
        np.array([0.0, 0.0, 0.0]), top_k=3, min_similarity=0.0,
    )
    assert len(results) == 3


def test_retrieve_min_age_filter():
    """Skip snapshots newer than min_age_seconds."""
    m = PhaseMemory()
    m.add(np.array([0.0, 0.0, 0.0]), ts=10.0)
    m.add(np.array([0.0, np.pi, 0.0]), ts=20.0)
    m.add(np.array([0.0, np.pi / 2, np.pi]), ts=99.0)
    results = m.retrieve(
        np.array([0.1, np.pi - 0.05, 0.0]), top_k=10,
        min_similarity=0.0,
        min_age_seconds=50.0,
        now=100.0,
    )
    tss = [snap.ts for _, _, snap in results]
    assert 99.0 not in tss
    assert 10.0 in tss
    assert 20.0 in tss


def test_retrieve_mismatched_shape_skipped():
    m = PhaseMemory()
    m.add(np.array([0.0, 1.0, 2.0]), ts=10.0)
    results = m.retrieve(np.array([0.0, 1.0]), min_similarity=0.0)
    assert results == []


def test_eviction_drops_lowest_weight():
    """Low-weight entries evicted first; reinforced patterns retained."""
    m = PhaseMemory(max_size=3)
    # Four distinct shapes (not uniform shifts — Kuramoto would merge those)
    p1 = np.array([0.0, 0.0, 0.0])
    p2 = np.array([0.0, np.pi, 0.0])
    p3 = np.array([0.0, np.pi / 2, np.pi])
    p4 = np.array([np.pi, np.pi / 2, 0.0])
    m.add(p1, ts=1.0)
    m.add(p1, ts=2.0)  # reinforce p1 → weight 2
    m.add(p2, ts=3.0)
    m.add(p3, ts=4.0)
    assert len(m) == 3
    # Now full — p2, p3 weight 1, p1 weight 2. p4 evicts one of {p2,p3}.
    m.add(p4, ts=5.0)
    weights = sorted(s.weight for s in m._snapshots)
    assert weights == [1.0, 1.0, 2.0]
    # p1 attractor still present
    results = m.retrieve(p1, min_similarity=0.9, top_k=1)
    assert len(results) == 1


def test_eviction_tie_broken_by_oldest():
    """All equal weight → oldest evicted."""
    m = PhaseMemory(max_size=3)
    p1 = np.array([0.0, 0.0, 0.0])
    p2 = np.array([0.0, np.pi, 0.0])
    p3 = np.array([0.0, np.pi / 2, np.pi])
    p4 = np.array([np.pi, np.pi / 2, 0.0])
    m.add(p1, ts=1.0)
    m.add(p2, ts=2.0)
    m.add(p3, ts=3.0)
    m.add(p4, ts=4.0)
    tss = sorted(s.ts for s in m._snapshots)
    assert tss == [2.0, 3.0, 4.0]


def test_to_dict_from_dict_roundtrip():
    m = PhaseMemory(max_size=100, merge_threshold=0.9)
    m.add(np.array([0.0, 0.0, 0.0]), ts=10.0, context={"kind": "test"})
    m.add(np.array([0.0, np.pi, 0.0]), ts=20.0, context={"kind": "other"})
    # Reinforce first (same shape, tiny noise)
    m.add(np.array([0.02, -0.01, 0.03]), ts=30.0, context={"kind": "test"})
    d = m.to_dict()
    m2 = PhaseMemory.from_dict(d)
    assert len(m2) == 2
    assert m2.max_size >= 100
    assert m2.merge_threshold == 0.9
    by_kind = {s.context.get("kind"): s for s in m2._snapshots}
    assert by_kind["test"].weight == 2.0


def test_from_dict_preserves_explicit_larger_cap():
    """Saved cap larger than current default — preserve it."""
    m = PhaseMemory(max_size=50000)
    m.add(np.array([0.5, 0.6, 0.7]), ts=1.0)
    d = m.to_dict()
    m2 = PhaseMemory.from_dict(d)
    assert m2.max_size == 50000


def test_from_dict_defaults_weight_for_legacy():
    """Bundle без weight field — load as weight=1.0."""
    legacy = {
        "max_size": 100,
        "snapshots": [
            {"phases": [0.1, 0.2, 0.3], "ts": 1.0, "context": {}},
        ],
    }
    m = PhaseMemory.from_dict(legacy)
    assert m._snapshots[0].weight == 1.0


def test_clear():
    m = PhaseMemory()
    m.add(np.array([0.0, 0.1, 0.2]), ts=1.0)
    m.add(np.array([1.0, 1.1, 1.2]), ts=2.0)
    m.clear()
    assert len(m) == 0


# ── phase_proximity (time-keyed metric, см. time_reverse_experiment.py) ───


def test_phase_proximity_identical_is_one():
    p = np.array([0.3, 1.1, 2.7])
    assert phase_proximity(p, p) == pytest_approx(1.0)


def test_phase_proximity_opposite_is_minus_one():
    a = np.array([0.0, 1.0, 2.0])
    b = a + np.pi
    assert phase_proximity(a, b) == pytest_approx(-1.0)


def test_phase_proximity_quarter_turn_near_zero():
    a = np.array([0.0, 1.0, 2.0])
    b = a + np.pi / 2
    assert abs(phase_proximity(a, b)) < 1e-9


def test_phase_proximity_periodicity():
    """φ and φ+2π are the same phase → proximity ≈ 1."""
    a = np.array([0.5, 1.0, 1.5])
    b = a + 2 * np.pi
    assert phase_proximity(a, b) == pytest_approx(1.0)


def test_phase_proximity_NOT_shift_invariant():
    """The whole point: a uniform shift LOWERS phase_proximity, whereas
    circular_similarity stays 1.0 (shift-invariant). This is why timewave
    retrieval must use phase_proximity, not circular_similarity."""
    from core.phase_memory import circular_similarity
    a = np.array([0.0, 1.0, 2.0])
    b = a + 0.5  # uniform shift
    assert circular_similarity(a, b) == pytest_approx(1.0)
    assert phase_proximity(a, b) == pytest_approx(float(np.cos(0.5)))
    assert phase_proximity(a, b) < 1.0


def test_phase_proximity_shape_mismatch_returns_zero():
    assert phase_proximity(np.array([0.0, 1.0]), np.array([0.0, 1.0, 2.0])) == 0.0


def test_phase_proximity_empty_returns_zero():
    assert phase_proximity(np.array([]), np.array([])) == 0.0


def pytest_approx(expected: float, abs_tol: float = 1e-9):
    """Lightweight approx comparator — mirrors test_graph.py helper."""
    class _Approx:
        def __eq__(self, other):
            return abs(float(other) - expected) <= abs_tol
    return _Approx()
