"""PhaseMemory.retrieve — adaptive threshold + replay-strengthens-weight.

Two behaviours added 2026-05-26 (primitive-integrity sweep continuation):
1. Adaptive cutoff = max(min_similarity, mean+2σ over candidates). Raises the
   bar above background noise когда the distribution has clear outliers.
2. Replay boost: returned snapshots accumulate weight, mirroring Hebbian
   consolidation. Frequently-recalled survive eviction longer.
"""

from __future__ import annotations

import numpy as np

from core.phase_memory import (
    PhaseMemory,
    _ADAPTIVE_MIN_SAMPLES,
    circular_similarity,
)


def _seed_uniform(memory: PhaseMemory, n: int, seed: int = 0) -> None:
    """Drop n snapshots with random phases — broad similarity distribution."""
    rng = np.random.default_rng(seed)
    for i in range(n):
        memory.add(
            phases=rng.uniform(0, 2 * np.pi, 8),
            ts=float(i),
            context={"text": f"noise-{i}"},
        )


# ── Adaptive threshold ─────────────────────────────────────────────────────


def test_adaptive_raises_floor_when_one_outlier_resonates():
    """Sharp resonance: one near-perfect match + 19 noise → adaptive raises the
    floor toward the outlier, the noise floor is excluded."""
    mem = PhaseMemory(max_size=100)
    query = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 0.0, 1.0, 2.0])
    # Identical к query (sim = 1.0)
    mem.add(phases=query.copy(), ts=0.0, context={"text": "match"})
    # 19 random noise patterns (sim ≈ 0.3 ± 0.15 typical)
    _seed_uniform(mem, 19, seed=1)

    # With adaptive=False + min_similarity=0.0 — everything passes ranked
    raw = mem.retrieve(query, top_k=20, min_similarity=0.0,
                       adaptive=False, replay_boost=0.0)
    assert len(raw) == 20
    # With adaptive=True — only the outlier survives the noise floor
    hits = mem.retrieve(query, top_k=20, min_similarity=0.0,
                        adaptive=True, replay_boost=0.0)
    assert len(hits) < 20             # filter kicked in
    assert hits[0][2].context["text"] == "match"
    assert hits[0][1] == 1.0          # the outlier stayed


def test_adaptive_skips_when_too_few_samples():
    """Statistics need ≥10 samples; below that adaptive doesn't kick in."""
    mem = PhaseMemory(max_size=100)
    query = np.zeros(8)
    # Only 5 snapshots — below _ADAPTIVE_MIN_SAMPLES.
    for i in range(_ADAPTIVE_MIN_SAMPLES - 5):
        mem.add(phases=np.full(8, i * 0.1), ts=float(i), context={"text": f"s{i}"})
    assert len(mem) < _ADAPTIVE_MIN_SAMPLES

    # With min_similarity=0.5: must respect that floor and that floor only.
    hits = mem.retrieve(query, top_k=10, min_similarity=0.5,
                        adaptive=True, replay_boost=0.0)
    # All returned hits must respect the caller's min — adaptive didn't raise it.
    for _, sim, _ in hits:
        assert sim >= 0.5


def test_confidence_modulates_adaptive_strictness():
    """Substrate's 5HT axis (confidence) modulates sigma_k. High confidence
    → looser threshold (more hits pass); low → stricter (fewer pass)."""
    mem = PhaseMemory(max_size=100)
    query = np.zeros(8)
    # Spread distribution — broad similarities, gives σ что-то к work c.
    mem.add(phases=query.copy(), ts=0.0, context={"text": "perfect"})
    _seed_uniform(mem, 19, seed=2)

    # Low confidence — stricter (sigma_k ≈ 3): few hits.
    low_hits = mem.retrieve(query, top_k=20, min_similarity=0.0,
                            adaptive=True, confidence=0.0, replay_boost=0.0)
    # High confidence — looser (sigma_k ≈ 1): more hits.
    high_hits = mem.retrieve(query, top_k=20, min_similarity=0.0,
                             adaptive=True, confidence=1.0, replay_boost=0.0)
    assert len(high_hits) >= len(low_hits), (
        f"high-confidence ({len(high_hits)}) should pass ≥ low-conf "
        f"({len(low_hits)}) hits"
    )
    # The outlier (perfect match, sim=1.0) should pass both.
    assert any(h[1] == 1.0 for h in low_hits)
    assert any(h[1] == 1.0 for h in high_hits)


def test_adaptive_never_lowers_min_similarity():
    """Adaptive can only RAISE the floor — caller's min_similarity stays a hard
    minimum. If the distribution mean+2σ falls below it, min_similarity wins."""
    mem = PhaseMemory(max_size=100)
    query = np.zeros(8)
    # All similar к query → high mean, low σ → adaptive ≈ mean+2σ near 1.0
    # but well above any reasonable min_similarity.
    for i in range(15):
        mem.add(phases=np.full(8, 0.05 * i), ts=float(i),
                context={"text": f"close-{i}"})

    # Set a strict floor (0.9) — even if adaptive computed lower, this stays.
    hits = mem.retrieve(query, top_k=20, min_similarity=0.9,
                        adaptive=True, replay_boost=0.0)
    for _, sim, _ in hits:
        assert sim >= 0.9


# ── Replay-strengthens-weight ──────────────────────────────────────────────


def test_replay_boost_increases_weight():
    """Each retrieve adds `replay_boost` к the returned snapshot's weight."""
    mem = PhaseMemory(max_size=100)
    query = np.array([0.5] * 8)
    mem.add(phases=query.copy(), ts=0.0, context={"text": "recalled"})
    snap = mem._snapshots[0]
    assert snap.weight == 1.0

    # 5 retrieves, default boost=0.1 → weight grows к 1.5
    for _ in range(5):
        mem.retrieve(query, top_k=1, min_similarity=0.0, adaptive=False,
                     replay_boost=0.1)
    assert abs(snap.weight - 1.5) < 1e-9


def test_replay_zero_disables_boost():
    mem = PhaseMemory(max_size=100)
    query = np.array([0.5] * 8)
    mem.add(phases=query.copy(), ts=0.0, context={"text": "untouched"})

    for _ in range(10):
        mem.retrieve(query, top_k=1, min_similarity=0.0, adaptive=False,
                     replay_boost=0.0)
    assert mem._snapshots[0].weight == 1.0


def test_replay_protects_against_eviction():
    """A frequently-recalled snapshot survives когда capacity overflows."""
    mem = PhaseMemory(max_size=5)
    query = np.array([1.0] * 8)
    # Five distinct snapshots, all weight 1.0
    for i in range(5):
        mem.add(
            phases=np.full(8, 0.1 * i + 1.0),
            ts=float(i),
            # Different texts prevent merge collapse — each stays a distinct snap.
            context={"text": f"slot-{i}"},
        )
    # Boost slot-0 heavily через repeated recall (different unique phases to
    # avoid mergers; query close к slot-0's phases)
    slot0 = mem._snapshots[0]
    for _ in range(20):
        mem.retrieve(slot0.phases, top_k=1, min_similarity=0.0,
                     adaptive=False, replay_boost=0.1)
    assert slot0.weight > 2.0    # boosted way above default 1.0

    # Now add 5 new snapshots — eviction picks lowest-weight first.
    for i in range(5, 10):
        mem.add(phases=np.full(8, 0.1 * i + 5.0), ts=float(i),
                context={"text": f"slot-{i}"})

    # slot-0 should still be в memory (its weight survived eviction).
    surviving_texts = {(s.context or {}).get("text") for s in mem._snapshots}
    assert "slot-0" in surviving_texts
