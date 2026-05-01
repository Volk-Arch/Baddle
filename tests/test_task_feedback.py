"""Slice 0e: Task feedback loop → personal posteriors.

complete_task / abandon_task / update_task_complexity emit observations в
РГК.personal + per-category PersonalState. Bias calibration теперь живёт
в posterior, не в data/calibration.json.
"""
import pytest

from src.storage import tasks, activity_log
from src.storage.calibration import (
    adjusted_complexity,
    get_bias_for_category,
    has_calibration,
    set_initial_bias,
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


def test_adjusted_complexity_with_seeded_bias():
    """set_initial_bias seeds posterior → adjusted_complexity uses bias."""
    set_initial_bias("work", [(0.6, 0.4), (0.4, 0.25), (0.8, 0.5)])
    bias = get_bias_for_category("work")
    assert bias is not None and 1.4 < bias < 1.7
    adj = adjusted_complexity(0.5, "work")
    # 0.5 × ~1.5 ≈ 0.75
    assert 0.7 < adj < 0.85


def test_adjusted_complexity_clamped():
    """Sensible upper-bound даже после high bias."""
    set_initial_bias("work", [(0.9, 0.45), (0.8, 0.4), (0.7, 0.35)])  # bias=2.0
    # 0.9 × 2.0 = 1.8 → clamp 1.0
    assert adjusted_complexity(0.9, "work") == 1.0


def test_has_calibration_after_seed():
    assert has_calibration("food") is False
    set_initial_bias("food", [(0.4, 0.5), (0.6, 0.7), (0.2, 0.3)])
    assert has_calibration("food") is True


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
