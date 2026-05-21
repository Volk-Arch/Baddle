"""EventCompressor primitive — fold / salience / ring / persistence tests."""

from __future__ import annotations

import pytest

from core.event_compressor import EventCompressor


@pytest.fixture()
def ec():
    return EventCompressor()


# ── Fold events ─────────────────────────────────────────────────────────


def test_fold_events_tallies_by_kind(ec):
    evicted = [
        {"kind": "recall", "coherence": 0.7, "text": "x", "similarity": 0.8},
        {"kind": "recall", "coherence": 0.6, "text": "y", "similarity": 0.9},
        {"kind": "focus", "coherence": 0.5},
        {"kind": "dissonance", "coherence": 0.3},
    ]
    ec.fold_events(evicted, day_iso="2026-05-19")
    days = ec.recent_days(days=1, today="2026-05-19")
    assert len(days) == 1
    d = days[0]
    assert d["events_total"] == 4
    assert d["events_by_kind"] == {"recall": 2, "focus": 1, "dissonance": 1}
    # coherence mean over all 4 (0.7+0.6+0.5+0.3)/4 = 0.525
    assert d["coherence_mean"] == pytest.approx(0.525, abs=1e-3)


def test_fold_lifecycle_kinds_for_own_week(ec):
    # The own-week overlay reads per-day events_by_kind for inner-life kinds —
    # confirm lifecycle events fold into the same cold tier as wave events.
    evicted = [
        {"kind": "self_goal_set", "ts": 1.0},
        {"kind": "self_goal_resolved", "ts": 2.0},
        {"kind": "mood_recovery", "ts": 3.0},
        {"kind": "self_goal_set", "ts": 4.0},
    ]
    ec.fold_events(evicted, day_iso="2026-05-21")
    d = ec.recent_days(days=1, today="2026-05-21")[0]
    assert d["events_by_kind"] == {
        "self_goal_set": 2, "self_goal_resolved": 1, "mood_recovery": 1,
    }


def test_fold_events_empty_noop(ec):
    ec.fold_events([], day_iso="2026-05-19")
    assert ec.recent_days(days=1, today="2026-05-19") == []


def test_recall_with_high_similarity_ranks_notable(ec):
    evicted = [
        {"kind": "recall", "coherence": 0.7, "text": "important memory", "similarity": 0.95},
        {"kind": "focus", "coherence": 0.5},  # low salience
        {"kind": "dissonance", "coherence": 0.5},  # mid coherence → 0 salience
    ]
    ec.fold_events(evicted, day_iso="2026-05-19")
    d = ec.recent_days(days=1, today="2026-05-19")[0]
    assert len(d["notable"]) >= 1
    top = d["notable"][0]
    assert top["kind"] == "recall"
    assert "important memory" in top["text"]


def test_notable_capped_per_day(ec):
    ec.notable_per_day = 3
    evicted = [
        {"kind": "recall", "coherence": 0.7, "text": f"m{i}", "similarity": 0.5 + i * 0.05}
        for i in range(10)
    ]
    ec.fold_events(evicted, day_iso="2026-05-19")
    d = ec.recent_days(days=1, today="2026-05-19")[0]
    assert len(d["notable"]) == 3
    # Highest-similarity kept (descending salience).
    sims = [n["similarity"] for n in d["notable"]]
    assert sims == sorted(sims, reverse=True)


def test_low_coherence_dissonance_is_salient(ec):
    """Coherence < 0.2 → dissonance/focus gains salience (extreme state)."""
    ec.fold_events([{"kind": "dissonance", "coherence": 0.1}], day_iso="2026-05-19")
    d = ec.recent_days(days=1, today="2026-05-19")[0]
    assert len(d["notable"]) == 1


# ── Fold interventions ──────────────────────────────────────────────────


def test_fold_interventions_tallies_by_reason(ec):
    evicted = [
        {"kind": "outcome_complete", "reason": "task_complete", "urgency": 0.4},
        {"kind": "novelty", "reason": "outcome_miss", "urgency": 0.85},
        {"kind": "4f_attribution", "reason": "4f_flight", "urgency": 0.3},
    ]
    ec.fold_interventions(evicted, day_iso="2026-05-19")
    d = ec.recent_days(days=1, today="2026-05-19")[0]
    assert d["interventions_total"] == 3
    assert d["interventions_by_reason"]["outcome_miss"] == 1
    assert d["interventions_by_reason"]["4f_flight"] == 1


def test_salient_interventions_become_notable(ec):
    evicted = [
        {"reason": "outcome_miss", "urgency": 0.85},      # salient
        {"reason": "4f_flight", "urgency": 0.3},          # salient
        {"reason": "task_complete", "urgency": 0.4},      # not in salient set
    ]
    ec.fold_interventions(evicted, day_iso="2026-05-19")
    d = ec.recent_days(days=1, today="2026-05-19")[0]
    reasons = {n["kind"] for n in d["notable"]}
    assert "intervention:outcome_miss" in reasons
    assert "intervention:4f_flight" in reasons
    assert "intervention:task_complete" not in reasons


# ── Mixed fold + multi-day ──────────────────────────────────────────────


def test_events_and_interventions_same_day_bucket(ec):
    ec.fold_events([{"kind": "recall", "coherence": 0.8, "similarity": 0.9, "text": "a"}],
                   day_iso="2026-05-19")
    ec.fold_interventions([{"reason": "outcome_miss", "urgency": 0.9}],
                          day_iso="2026-05-19")
    days = ec.recent_days(days=1, today="2026-05-19")
    assert len(days) == 1
    d = days[0]
    assert d["events_total"] == 1
    assert d["interventions_total"] == 1
    # Both salient items in notable.
    assert len(d["notable"]) == 2


def test_multi_day_window_filter(ec):
    ec.fold_events([{"kind": "focus", "coherence": 0.5}], day_iso="2026-05-10")
    ec.fold_events([{"kind": "focus", "coherence": 0.5}], day_iso="2026-05-19")
    # Window of 3 days от 2026-05-19 excludes 05-10.
    recent = ec.recent_days(days=3, today="2026-05-19")
    dates = {d["date"] for d in recent}
    assert dates == {"2026-05-19"}
    # Wider window includes both.
    recent_all = ec.recent_days(days=30, today="2026-05-19")
    assert {d["date"] for d in recent_all} == {"2026-05-10", "2026-05-19"}


def test_recent_days_newest_first(ec):
    for day in ("2026-05-15", "2026-05-16", "2026-05-17"):
        ec.fold_events([{"kind": "focus", "coherence": 0.5}], day_iso=day)
    recent = ec.recent_days(days=7, today="2026-05-17")
    assert [d["date"] for d in recent] == ["2026-05-17", "2026-05-16", "2026-05-15"]


# ── Ring buffer cap ─────────────────────────────────────────────────────


def test_max_days_evicts_oldest(ec):
    ec.max_days = 5
    import datetime as _dt
    base = _dt.date(2026, 5, 1)
    for i in range(10):
        day = (base + _dt.timedelta(days=i)).isoformat()
        ec.fold_events([{"kind": "focus", "coherence": 0.5}], day_iso=day)
    assert len(ec.days) == 5
    # Oldest (05-01..05-05) evicted; 05-06..05-10 retained.
    dates = [b["date"] for b in ec.days]
    assert dates[0] == "2026-05-06"
    assert dates[-1] == "2026-05-10"


# ── Persistence round-trip ──────────────────────────────────────────────


def test_round_trip_preserves_buckets(ec):
    ec.fold_events([
        {"kind": "recall", "coherence": 0.7, "text": "mem", "similarity": 0.9},
        {"kind": "focus", "coherence": 0.6},
    ], day_iso="2026-05-19")
    ec.fold_interventions([{"reason": "4f_flight", "urgency": 0.5}],
                          day_iso="2026-05-19")

    ec2 = EventCompressor.from_dict(ec.to_dict())
    d1 = ec.recent_days(days=1, today="2026-05-19")[0]
    d2 = ec2.recent_days(days=1, today="2026-05-19")[0]
    assert d1["events_total"] == d2["events_total"]
    assert d1["events_by_kind"] == d2["events_by_kind"]
    assert d1["coherence_mean"] == pytest.approx(d2["coherence_mean"])
    assert d1["interventions_by_reason"] == d2["interventions_by_reason"]
    assert len(d1["notable"]) == len(d2["notable"])


def test_round_trip_empty():
    ec = EventCompressor.from_dict({})
    assert ec.days == []
    assert ec.recent_days(days=7) == []


def test_coherence_mean_none_when_no_values(ec):
    """Events без coherence value → coherence_mean None."""
    ec.fold_events([{"kind": "focus"}, {"kind": "recall", "similarity": 0.5}],
                   day_iso="2026-05-19")
    d = ec.recent_days(days=1, today="2026-05-19")[0]
    assert d["coherence_mean"] is None
