"""ActionLog tests — capped episodic log + Markov transitions + episodic K-NN.

NB: circular_similarity на ≥3-D phase vectors (1-D degenerate ≡ 1.0), so
tests use multi-channel signatures where similarity is informative.
"""

import numpy as np

from core.action_log import DEFAULT_MAX_SIZE, ActionLog, ActionLogEntry


# ── Construction + record ────────────────────────────────────────────────


def test_init_empty():
    log = ActionLog()
    assert len(log) == 0
    assert log.max_size == DEFAULT_MAX_SIZE


def test_record_appends():
    log = ActionLog()
    log.record(tick=1, ts=10.0, action="intervention:counter_wave")
    log.record(tick=2, ts=11.0, action="stuck:novelty")
    assert len(log) == 2


def test_record_returns_populated_entry():
    log = ActionLog()
    entry = log.record(
        tick=5, ts=50.0, action="chat",
        phase_signature=np.array([0.1, 0.2, 0.3]),
        sync_regime="PROTECT", pattern_health=0.4, outcome_rpe=-0.2,
    )
    assert isinstance(entry, ActionLogEntry)
    assert entry.tick == 5
    assert entry.action == "chat"
    assert entry.sync_regime == "PROTECT"
    assert entry.pattern_health == 0.4
    assert entry.outcome_rpe == -0.2
    assert entry.phase_signature == [0.1, 0.2, 0.3]


def test_record_phase_signature_none_stores_empty_list():
    log = ActionLog()
    entry = log.record(tick=1, ts=1.0, action="x", phase_signature=None)
    assert entry.phase_signature == []


def test_record_caps_at_max_size_fifo():
    log = ActionLog(max_size=3)
    for i in range(5):
        log.record(tick=i, ts=float(i), action=f"a{i}")
    assert len(log) == 3
    # oldest (a0, a1) evicted — newest three remain
    ticks = [e.tick for e in log.recent(limit=10)]
    assert ticks == [4, 3, 2]


# ── query_similar ────────────────────────────────────────────────────────


def test_query_similar_empty_probe_returns_empty():
    log = ActionLog()
    log.record(tick=1, ts=1.0, action="x", phase_signature=[0.1, 0.2, 0.3])
    assert log.query_similar(np.array([])) == []


def test_query_similar_skips_entries_without_signature():
    log = ActionLog()
    log.record(tick=1, ts=1.0, action="no_sig")
    log.record(tick=2, ts=2.0, action="has_sig",
               phase_signature=[0.1, 0.2, 0.3])
    results = log.query_similar(np.array([0.1, 0.2, 0.3]), min_similarity=0.0)
    assert len(results) == 1
    assert results[0][2].action == "has_sig"


def test_query_similar_skips_shape_mismatch():
    log = ActionLog()
    log.record(tick=1, ts=1.0, action="x", phase_signature=[0.1, 0.2])
    results = log.query_similar(np.array([0.1, 0.2, 0.3]), min_similarity=0.0)
    assert results == []


def test_query_similar_circular_ranks_match_first():
    log = ActionLog()
    log.record(tick=1, ts=1.0, action="far",
               phase_signature=[0.0, np.pi / 2, np.pi, 3 * np.pi / 2])
    log.record(tick=2, ts=2.0, action="near",
               phase_signature=[0.1, 0.2, 0.3, 0.4])
    results = log.query_similar(
        np.array([0.1, 0.2, 0.3, 0.4]), metric="circular", min_similarity=0.0,
    )
    assert results[0][2].action == "near"
    assert results[0][1] > results[1][1]


def test_query_similar_proximity_distinguishes_uniform_shift():
    """phase_proximity penalises a uniform shift; circular_similarity does
    not (shift-invariant). Demonstrates why the metric choice matters."""
    log = ActionLog()
    log.record(tick=1, ts=1.0, action="same_moment",
               phase_signature=[0.12, 0.08, 0.11])
    log.record(tick=2, ts=2.0, action="shifted",
               phase_signature=[0.1 + np.pi, 0.1 + np.pi, 0.1 + np.pi])
    probe = np.array([0.1, 0.1, 0.1])
    # proximity: shifted entry scores ≈ -1.0 → filtered by default cutoff
    prox = log.query_similar(probe, metric="proximity", min_similarity=0.0)
    assert len(prox) == 1
    assert prox[0][2].action == "same_moment"
    # circular: shift-invariant → both score ≈ 1.0, both pass
    circ = log.query_similar(probe, metric="circular", min_similarity=0.0)
    assert len(circ) == 2


def test_query_similar_exclude_recent():
    log = ActionLog()
    log.record(tick=1, ts=1.0, action="old", phase_signature=[0.1, 0.2, 0.3])
    log.record(tick=2, ts=2.0, action="recent",
               phase_signature=[0.1, 0.2, 0.3])
    results = log.query_similar(
        np.array([0.1, 0.2, 0.3]), exclude_recent=1, min_similarity=0.0,
    )
    actions = [e.action for _, _, e in results]
    assert "recent" not in actions
    assert "old" in actions


def test_query_similar_top_k():
    log = ActionLog()
    for i in range(10):
        log.record(tick=i, ts=float(i), action=f"a{i}",
                   phase_signature=[0.1 * i, 0.2 * i, 0.3 * i])
    results = log.query_similar(
        np.array([0.0, 0.0, 0.0]), k=3, min_similarity=0.0,
    )
    assert len(results) == 3


# ── Markov transitions ───────────────────────────────────────────────────


def test_action_transitions_counts_bigrams():
    log = ActionLog()
    for action in ["a", "b", "a", "b", "c"]:
        log.record(tick=0, ts=0.0, action=action)
    t = log.action_transitions()
    assert t["a"]["b"] == 2
    assert t["b"]["a"] == 1
    assert t["b"]["c"] == 1


def test_action_transitions_empty_log():
    assert ActionLog().action_transitions() == {}


def test_most_likely_next_picks_mode():
    log = ActionLog()
    for action in ["a", "b", "a", "b", "a", "c"]:
        log.record(tick=0, ts=0.0, action=action)
    # after "a": b, b, c → b is most likely
    assert log.most_likely_next("a") == "b"


def test_most_likely_next_unseen_returns_none():
    log = ActionLog()
    log.record(tick=0, ts=0.0, action="solo")
    assert log.most_likely_next("never") is None
    # "solo" appears only as the final entry → no outgoing transition
    assert log.most_likely_next("solo") is None


# ── recent / clear ───────────────────────────────────────────────────────


def test_recent_newest_first():
    log = ActionLog()
    for i in range(5):
        log.record(tick=i, ts=float(i), action=f"a{i}")
    recent = log.recent(limit=3)
    assert [e.tick for e in recent] == [4, 3, 2]


def test_recent_zero_limit():
    log = ActionLog()
    log.record(tick=1, ts=1.0, action="x")
    assert log.recent(limit=0) == []


def test_clear():
    log = ActionLog()
    log.record(tick=1, ts=1.0, action="x")
    log.record(tick=2, ts=2.0, action="y")
    log.clear()
    assert len(log) == 0


# ── Persistence ──────────────────────────────────────────────────────────


def test_entry_to_dict_from_dict_roundtrip():
    e = ActionLogEntry(
        tick=7, ts=70.0, action="chat",
        phase_signature=[0.1, 0.2], sync_regime="REST",
        pattern_health=0.6, outcome_rpe=0.3,
    )
    e2 = ActionLogEntry.from_dict(e.to_dict())
    assert e2 == e


def test_entry_from_dict_handles_none_rpe():
    e = ActionLogEntry.from_dict(
        {"tick": 1, "ts": 1.0, "action": "x", "outcome_rpe": None},
    )
    assert e.outcome_rpe is None


def test_to_dict_from_dict_roundtrip():
    log = ActionLog(max_size=500)
    log.record(tick=1, ts=10.0, action="intervention:counter_wave",
               phase_signature=np.array([0.1, 0.2, 0.3]),
               sync_regime="FLOW", pattern_health=0.9)
    log.record(tick=2, ts=11.0, action="stuck:novelty",
               sync_regime="PROTECT", pattern_health=0.3, outcome_rpe=-0.4)
    log2 = ActionLog.from_dict(log.to_dict())
    assert len(log2) == 2
    assert log2.max_size == 500
    entries = log2.recent(limit=10)  # newest-first
    assert entries[0].action == "stuck:novelty"
    assert entries[0].outcome_rpe == -0.4
    assert entries[1].action == "intervention:counter_wave"
    assert entries[1].phase_signature == [0.1, 0.2, 0.3]


def test_from_dict_empty():
    log = ActionLog.from_dict({})
    assert len(log) == 0
    assert log.max_size == DEFAULT_MAX_SIZE


def test_from_dict_preserves_max_size():
    log = ActionLog.from_dict({"max_size": 12345, "entries": []})
    assert log.max_size == 12345
