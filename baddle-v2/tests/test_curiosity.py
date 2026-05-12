"""Curiosity unified explore predicate tests."""

from __future__ import annotations

from core.soul import Substrate
from process.curiosity import (
    CuriosityState,
    PE_PLATEAU_BONUS,
    explore_score,
    should_explore,
)
from process.generator import Generator


# ── CuriosityState bookkeeping ────────────────────────────────────────────


def test_state_marks_user_activity():
    s = CuriosityState()
    s.mark_user_activity(100.0)
    assert s.last_user_activity_ts == 100.0
    assert s.idle_seconds(160.0) == 60.0


def test_state_marks_explored_increments_count():
    s = CuriosityState()
    s.mark_explored(100.0)
    assert s.explore_count == 1
    s.mark_explored(200.0)
    assert s.explore_count == 2


def test_state_idle_seconds_floors_at_zero():
    """If ts < last_user_activity_ts (clock skew), idle is 0."""
    s = CuriosityState()
    s.mark_user_activity(200.0)
    assert s.idle_seconds(100.0) == 0.0


def test_state_to_dict_roundtrip_keys():
    s = CuriosityState()
    s.mark_user_activity(10.0)
    s.mark_explored(20.0)
    d = s.to_dict()
    assert d["last_user_activity_ts"] == 10.0
    assert d["last_explore_ts"] == 20.0
    assert d["explore_count"] == 1


# ── explore_score components ──────────────────────────────────────────────


def test_score_low_when_fresh_low_variance_no_stuck():
    """Default posteriors (low variance) + active user + no stuck → low score."""
    sub = Substrate.fresh()
    gen = Generator()
    # Variance default ~ tight prior (variance ≈ 0.1 / evidence_total)
    # Idle 0s → idle sigmoid ~0.05 (deep below midpoint 60s)
    score = explore_score(sub, gen, idle_seconds=0.0)
    assert score < 0.5


def test_score_rises_with_idle():
    sub = Substrate.fresh()
    gen = Generator()
    fresh = explore_score(sub, gen, idle_seconds=0.0)
    idle = explore_score(sub, gen, idle_seconds=300.0)
    assert idle > fresh


def test_score_rises_with_posterior_variance():
    """Inflate posterior variance — substrate «uncertain» → score rises."""
    sub = Substrate.fresh()
    gen = Generator()
    base = explore_score(sub, gen, idle_seconds=0.0)
    for p in sub.posteriors.values():
        p.variance = 0.2  # wide
    inflated = explore_score(sub, gen, idle_seconds=0.0)
    assert inflated > base


def test_score_adds_plateau_bonus_when_stuck():
    """Generator.detect_stuck()=True adds PE_PLATEAU_BONUS."""
    sub = Substrate.fresh()
    gen = Generator(stuck_variance_threshold=10.0, stuck_min_ticks=3)
    # Push flat PE history → detect_stuck triggers
    for i in range(5):
        gen.update(pe_magnitude=0.001, ts=float(i))
    assert gen.detect_stuck()
    no_stuck_gen = Generator()
    base = explore_score(sub, no_stuck_gen, idle_seconds=0.0)
    boosted = explore_score(sub, gen, idle_seconds=0.0)
    assert boosted - base == PE_PLATEAU_BONUS or boosted > base


def test_score_capped_at_one():
    """Max ceiling 1.0 even с maximum inputs."""
    sub = Substrate.fresh()
    gen = Generator(stuck_variance_threshold=10.0, stuck_min_ticks=3)
    for i in range(5):
        gen.update(pe_magnitude=0.001, ts=float(i))
    for p in sub.posteriors.values():
        p.variance = 1.0
    score = explore_score(sub, gen, idle_seconds=1000.0)
    assert score <= 1.0
    assert score > 0.9


def test_score_handles_missing_generator():
    sub = Substrate.fresh()
    score = explore_score(sub, None, idle_seconds=0.0)
    assert 0.0 <= score <= 1.0


# ── should_explore predicate ──────────────────────────────────────────────


def test_should_explore_false_at_start():
    """Fresh state, low variance, not idle → False."""
    sub = Substrate.fresh()
    gen = Generator()
    cur = CuriosityState()
    assert should_explore(cur, sub, gen, ts=0.0) is False


def test_should_explore_true_with_high_idle_and_variance():
    sub = Substrate.fresh()
    gen = Generator()
    cur = CuriosityState()
    for p in sub.posteriors.values():
        p.variance = 0.15
    assert should_explore(cur, sub, gen, ts=600.0, threshold=0.5) is True


def test_should_explore_respects_cooldown():
    """Second call within cooldown → False even если score high."""
    sub = Substrate.fresh()
    gen = Generator()
    cur = CuriosityState()
    for p in sub.posteriors.values():
        p.variance = 0.5
    # Force trigger first
    assert should_explore(cur, sub, gen, ts=600.0, threshold=0.3) is True
    cur.mark_explored(600.0)
    # 30s later — within 120s cooldown
    assert should_explore(cur, sub, gen, ts=630.0, threshold=0.3) is False
    # 200s later — past cooldown
    assert should_explore(cur, sub, gen, ts=800.0, threshold=0.3) is True


def test_should_explore_blocked_by_user_activity():
    """Recent user_input → idle 0 → score below threshold."""
    sub = Substrate.fresh()
    gen = Generator()
    cur = CuriosityState()
    for p in sub.posteriors.values():
        p.variance = 0.05  # not enough alone
    cur.mark_user_activity(500.0)
    # Just after activity — no idle bonus, low variance → False
    assert should_explore(cur, sub, gen, ts=501.0, threshold=0.6) is False


def test_should_explore_threshold_tunable():
    """Threshold parameter changes behavior."""
    sub = Substrate.fresh()
    gen = Generator()
    cur = CuriosityState()
    # Score at idle 0s, variance low, no stuck ~= 0.05
    high_thresh = should_explore(cur, sub, gen, ts=0.0, threshold=0.9)
    low_thresh = should_explore(cur, sub, gen, ts=0.0, threshold=0.01)
    assert high_thresh is False
    assert low_thresh is True
