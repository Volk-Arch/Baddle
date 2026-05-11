"""Slice 0e: Task feedback loop → personal posteriors.

complete_task / abandon_task / update_task_complexity emit observations в
РГК.personal + per-category BaddleAxisPosterior. Bias calibration теперь живёт
в posterior, не в data/calibration.json.
"""
import pytest

from src.storage import tasks, activity_log
from src.storage.calibration import (
    adjusted_complexity,
    get_bias_for_category,
)
from src.substrate import get_global_rgk


pytestmark = pytest.mark.usefixtures("temp_data_dir")


# ── complete_task observations ────────────────────────────────────────────


def test_complete_task_emits_completion_event():
    tid = tasks.add_task("a", category="work")
    tasks.complete_task(tid)
    rgk = get_global_rgk()
    # task_completion_event sensor → gain (0.4) + agency (0.5)
    assert rgk.personal["agency"].evidence_count >= 1
    assert rgk.personal["gain"].evidence_count >= 1


def test_complete_task_no_duration_no_accuracy():
    """Task без estimated_duration_min → no accuracy/ratio observation."""
    tid = tasks.add_task("a", category="work")
    tasks.complete_task(tid)
    rgk = get_global_rgk()
    # No per-category posterior (нет task_estimation_ratio)
    assert "work" not in rgk.personal_categories or \
           rgk.personal_categories["work"].evidence_count == 0


def _craft_completed_task(category: str, estimated_min: int,
                            actual_min: int, ts_base: float = 1000.0) -> str:
    """Helper: crafts task + activity_log events с custom timestamps,
    omitting time.time() races. Returns task_id."""
    tid = tasks.add_task("t", category=category,
                          estimated_duration_min=estimated_min)
    aid = f"aid-{tid}"
    activity_log._append({
        "action": "start", "id": aid, "name": "t",
        "category": category, "task_id": tid, "ts": ts_base,
    })
    activity_log._append({
        "action": "stop", "id": aid, "reason": "manual",
        "ts": ts_base + actual_min * 60,
    })
    tasks._append({"action": "start", "id": tid, "activity_id": aid})
    return tid


def test_complete_task_with_actual_duration_feeds_category_posterior():
    """estimated 30 min, actual 45 min → ratio 1.5 → category posterior shifts."""
    tid = _craft_completed_task("work", 30, 45)
    tasks.complete_task(tid)
    rgk = get_global_rgk()
    state = rgk.personal_categories.get("work")
    assert state is not None
    assert state.evidence_count >= 1
    # ratio=1.5 → ratio_normalized = 0.75 → posterior pulled above 0.5
    assert state.mean > 0.5


def test_complete_task_perfect_accuracy_ratio_centers():
    """Estimated == actual → ratio=1.0 → ratio_normalized=0.5 → posterior stays near 0.5."""
    tid = _craft_completed_task("health", 20, 20)
    tasks.complete_task(tid)
    rgk = get_global_rgk()
    state = rgk.personal_categories.get("health")
    assert state is not None
    # Mean stays close to 0.5 prior (perfect calibration evidence)
    assert 0.45 < state.mean < 0.55


# ── abandon_task ──────────────────────────────────────────────────────────


def test_abandon_task_feeds_burnout_posterior():
    tid = tasks.add_task("a", category="work")
    tasks.abandon_task(tid, reason="changed mind")
    rgk = get_global_rgk()
    # task_abandon_event → burnout (0.4) + gain (0.3)
    assert rgk.personal["burnout"].evidence_count >= 1
    assert rgk.personal["burnout"].mean > 0.0


# ── update_task_complexity (revision) ────────────────────────────────────


def test_update_complexity_emits_revision_signal():
    """Revision = explicit user evidence про calibration mismatch."""
    tid = tasks.add_task("a", category="work", estimated_complexity=0.3)
    tasks.update_task_complexity(tid, 0.7)   # 0.4 delta → strong miss-est evidence
    rgk = get_global_rgk()
    # task_complexity_revision sensor → plasticity (0.5) + gain (0.3)
    state = rgk.personal_categories.get("work")
    # Revision feeds per-category posterior (weight 0.7)
    assert state is not None and state.evidence_count >= 1


def test_update_complexity_no_old_value_no_signal():
    """Создание без complexity → revision не emit'ится (нет previous value)."""
    tid = tasks.add_task("a", category="work")
    rgk_before_evidence = get_global_rgk().personal["plasticity"].evidence_count
    tasks.update_task_complexity(tid, 0.5)   # first-ever value
    rgk_after = get_global_rgk().personal["plasticity"].evidence_count
    assert rgk_after == rgk_before_evidence


# ── Per-category bias accumulation ────────────────────────────────────────


def test_multiple_completions_converge_per_category():
    """5 tasks с 1.5x bias → posterior сходится → adjusted_complexity reflects."""
    rgk = get_global_rgk()
    initial_bias = get_bias_for_category("work")
    assert initial_bias is None  # cold start

    for i in range(5):
        tid = _craft_completed_task("work", 30, 45, ts_base=1000.0 + i * 10000)
        tasks.complete_task(tid)

    state = rgk.personal_categories.get("work")
    assert state is not None
    assert state.evidence_count >= 5
    # Posterior mean shifted up (under-estimating)
    assert state.mean > 0.55
    # Bias should be > 1.0 (correction factor for under-est)
    bias = get_bias_for_category("work")
    assert bias is not None
    assert bias > 1.0


# ── adjusted_complexity (posterior-based) ─────────────────────────────────


def test_adjusted_complexity_no_calibration_returns_raw():
    assert adjusted_complexity(0.5, "work") == 0.5
    assert adjusted_complexity(None, "work") == 0.5


def test_adjusted_complexity_after_completions_applies_bias():
    """После N completed tasks с bias > 1.0 — adjusted_complexity scales up."""
    for i in range(8):
        tid = _craft_completed_task("work", 30, 45, ts_base=2000.0 + i * 1000)
        tasks.complete_task(tid)
    bias = get_bias_for_category("work")
    assert bias is not None and bias > 1.0
    # 0.5 × bias > 0.5
    adj = adjusted_complexity(0.5, "work")
    assert adj > 0.5


def test_adjusted_complexity_clamped():
    """High consistent under-estimation → bias hits cap, adjusted clamps к 1.0."""
    # 5x ratio (15min vs 75min actual) → posterior шифт sharp
    for i in range(8):
        tid = _craft_completed_task("work", 15, 75, ts_base=3000.0 + i * 1000)
        tasks.complete_task(tid)
    # 0.9 × bias_max=2.0 = 1.8 → clamp 1.0
    assert adjusted_complexity(0.9, "work") == 1.0


# ── Showcase: granny-vs-guy через task lifecycle ─────────────────────────


def test_per_category_posterior_personal_to_user():
    """Two users with different bias patterns → posteriors diverge."""
    from src.substrate import reset_global_rgk

    # User 1: under-estimates work (45 actual / 30 est = 1.5x)
    for i in range(8):
        tid = _craft_completed_task("work", 30, 45, ts_base=1000.0 + i * 1000)
        tasks.complete_task(tid)
    user1_bias = get_bias_for_category("work")

    # Reset для User 2: over-estimates work (15 actual / 30 est = 0.5x)
    reset_global_rgk()
    tasks._store.path.unlink(missing_ok=True)
    activity_log._store.path.unlink(missing_ok=True)
    for i in range(8):
        tid = _craft_completed_task("work", 30, 15, ts_base=5000.0 + i * 1000)
        tasks.complete_task(tid)
    user2_bias = get_bias_for_category("work")

    assert user1_bias is not None and user1_bias > 1.0
    assert user2_bias is not None and user2_bias < 1.0
    assert user1_bias > user2_bias


# ── Slice 5d: per-category recovery tracking ─────────────────────────────


class TestCategoryRecoveryTracking:
    def test_emit_task_completion_first_call_no_gap(self):
        from src.substrate.rgk import РГК
        rgk = РГК()
        rgk.emit_task_completion("work", ts=1000.0)
        state = rgk._category_recovery_state["work"]
        assert state["last_completion_ts"] == 1000.0
        assert len(state["gaps"]) == 0  # Нет previous → gap не накопилось

    def test_emit_task_completion_accumulates_gaps(self):
        from src.substrate.rgk import РГК
        rgk = РГК()
        for ts in [1000.0, 1300.0, 1700.0, 2100.0]:
            rgk.emit_task_completion("work", ts=ts)
        gaps = list(rgk._category_recovery_state["work"]["gaps"])
        assert gaps == [300.0, 400.0, 400.0]

    def test_recovery_factor_no_data_returns_one(self):
        from src.substrate.rgk import РГК
        rgk = РГК()
        # Категория не tracked
        assert rgk.category_recovery_factor("work", now=1000.0) == 1.0

    def test_recovery_factor_below_min_samples_returns_one(self):
        """До CLT-light minimum (3 gaps) — identity behavior."""
        from src.substrate.rgk import РГК
        rgk = РГК()
        rgk.emit_task_completion("work", ts=1000.0)
        rgk.emit_task_completion("work", ts=1300.0)
        # Только 1 gap — below minimum (3)
        assert rgk.category_recovery_factor("work", now=1500.0) == 1.0

    def test_recovery_factor_after_min_samples_uses_median(self):
        """После 3+ gaps — median tau, factor = elapsed / tau."""
        from src.substrate.rgk import РГК
        rgk = РГК()
        # 4 completions с gaps 300, 400, 400 → median = 400
        for ts in [1000.0, 1300.0, 1700.0, 2100.0]:
            rgk.emit_task_completion("work", ts=ts)
        # 200s после last completion → elapsed/tau = 200/400 = 0.5
        assert rgk.category_recovery_factor("work", now=2300.0) == pytest.approx(0.5)
        # Полный recovery — elapsed >= tau
        assert rgk.category_recovery_factor("work", now=2500.0) == 1.0

    def test_recovery_factor_capped_at_one(self):
        """elapsed >> tau → factor=1.0 (full recovery, не overshoot)."""
        from src.substrate.rgk import РГК
        rgk = РГК()
        for ts in [0.0, 100.0, 200.0, 300.0]:
            rgk.emit_task_completion("work", ts=ts)
        # Tau = 100; elapsed = 1000s после last = 10×tau
        assert rgk.category_recovery_factor("work", now=1300.0) == 1.0

    def test_recovery_factor_per_category_independence(self):
        """Recovery state per category — independent."""
        from src.substrate.rgk import РГК
        rgk = РГК()
        # work: 4 completions
        for ts in [0.0, 300.0, 600.0, 900.0]:
            rgk.emit_task_completion("work", ts=ts)
        # health: тоже tracking, но other timestamps
        for ts in [500.0, 700.0]:
            rgk.emit_task_completion("health", ts=ts)
        assert rgk.category_recovery_factor("work", now=1000.0) < 1.0  # tau=300, elapsed=100
        # health < min_samples → identity
        assert rgk.category_recovery_factor("health", now=1000.0) == 1.0

    def test_complete_task_hooks_recovery_tracker(self, temp_data_dir):
        """tasks.complete_task → rgk.emit_task_completion вызывается."""
        from src.storage import tasks
        from src.substrate import get_global_rgk, reset_global_rgk
        reset_global_rgk()
        rgk = get_global_rgk()
        tid = tasks.add_task("t1", category="work")
        tasks.complete_task(tid)
        # Recovery state populated
        assert "work" in rgk._category_recovery_state
        assert rgk._category_recovery_state["work"]["last_completion_ts"] is not None

    def test_select_tasks_for_briefing_biases_against_recently_completed(
            self, temp_data_dir, monkeypatch):
        """select_tasks_for_briefing prefers categories с higher recovery factor."""
        from src.storage import tasks
        from src.substrate.rgk import РГК
        rgk = РГК()
        # Pre-populate: work category — recently completed (low recovery)
        for ts in [0.0, 100.0, 200.0, 290.0]:
            rgk.emit_task_completion("work", ts=ts)
        # health category — long ago (full recovery)
        for ts in [0.0, 100.0, 200.0, 295.0]:
            rgk.emit_task_completion("health", ts=ts)
        # Mock category_recovery_factor для controlled outcome
        def fake_factor(category, now=None):
            return {"work": 0.2, "health": 1.0}.get(category, 1.0)
        monkeypatch.setattr(rgk, "category_recovery_factor", fake_factor)

        # Add tasks both categories
        tasks.add_task("work-task", category="work", estimated_complexity=0.3)
        tasks.add_task("health-task", category="health", estimated_complexity=0.3)
        for t in tasks.list_backlog_for_day():
            tasks.schedule_task(t["id"])

        result = tasks.select_tasks_for_briefing(pressure=0.0, max_count=2, rgk=rgk)
        # Health must come первой (higher recovery factor)
        assert len(result) >= 1
        assert result[0]["category"] == "health"


# ── Power inputs auto-inference: per-category interest estimate ──────────


class TestCategoryInterestEstimate:
    def test_no_data_returns_prior(self):
        from src.substrate.rgk import РГК
        rgk = РГК()
        assert rgk.category_interest_estimate("work") == 0.5
        assert rgk.category_interest_estimate("work", prior=0.7) == 0.7

    def test_below_min_samples_returns_prior(self):
        """До 3 outcomes — identity behavior (prior wins)."""
        from src.substrate.rgk import РГК
        rgk = РГК()
        rgk.emit_task_outcome("work", "complete")
        rgk.emit_task_outcome("work", "complete")
        # 2 < 3 → still prior
        assert rgk.category_interest_estimate("work", prior=0.5) == 0.5

    def test_after_min_samples_complete_fraction(self):
        """≥3 outcomes → complete / total."""
        from src.substrate.rgk import РГК
        rgk = РГК()
        for _ in range(3):
            rgk.emit_task_outcome("work", "complete")
        assert rgk.category_interest_estimate("work") == pytest.approx(1.0)

    def test_mixed_outcomes_partial(self):
        from src.substrate.rgk import РГК
        rgk = РГК()
        for _ in range(3):
            rgk.emit_task_outcome("work", "complete")
        rgk.emit_task_outcome("work", "abandon")
        # 3 / 4 = 0.75
        assert rgk.category_interest_estimate("work") == pytest.approx(0.75)

    def test_only_abandons_returns_zero(self):
        from src.substrate.rgk import РГК
        rgk = РГК()
        for _ in range(3):
            rgk.emit_task_outcome("work", "abandon")
        assert rgk.category_interest_estimate("work") == 0.0

    def test_empty_or_invalid_outcome_no_op(self):
        from src.substrate.rgk import РГК
        rgk = РГК()
        rgk.emit_task_outcome("", "complete")           # empty category
        rgk.emit_task_outcome("work", "weird")          # invalid outcome
        rgk.emit_task_outcome(None, "complete")         # None category
        assert "work" not in rgk._category_outcomes

    def test_per_category_independence(self):
        from src.substrate.rgk import РГК
        rgk = РГК()
        for _ in range(3):
            rgk.emit_task_outcome("work", "complete")
        for _ in range(3):
            rgk.emit_task_outcome("health", "abandon")
        assert rgk.category_interest_estimate("work") == 1.0
        assert rgk.category_interest_estimate("health") == 0.0
        assert rgk.category_interest_estimate("food", prior=0.5) == 0.5

    def test_complete_task_hooks_outcome(self, temp_data_dir):
        """tasks.complete_task → rgk.emit_task_outcome вызывается."""
        from src.storage import tasks
        from src.substrate import get_global_rgk, reset_global_rgk
        reset_global_rgk()
        rgk = get_global_rgk()
        for _ in range(3):
            tid = tasks.add_task("t", category="work")
            tasks.complete_task(tid)
        assert rgk._category_outcomes["work"]["complete"] == 3

    def test_abandon_task_hooks_outcome(self, temp_data_dir):
        from src.storage import tasks
        from src.substrate import get_global_rgk, reset_global_rgk
        reset_global_rgk()
        rgk = get_global_rgk()
        for _ in range(3):
            tid = tasks.add_task("t", category="work")
            tasks.abandon_task(tid)
        assert rgk._category_outcomes["work"]["abandon"] == 3

    def test_serialize_load_roundtrip(self):
        from src.substrate.rgk import РГК
        rgk = РГК()
        for _ in range(3):
            rgk.emit_task_outcome("work", "complete")
        rgk.emit_task_outcome("work", "abandon")
        dump = rgk.serialize_user()
        rgk2 = РГК()
        rgk2.load_user(dump)
        assert rgk2._category_outcomes["work"]["complete"] == 3
        assert rgk2._category_outcomes["work"]["abandon"] == 1
        assert rgk2.category_interest_estimate("work") == pytest.approx(0.75)
