"""W12 part А — tasks layer tests."""
import time
from datetime import date

import pytest

from src.storage import tasks
from src.storage.tasks import (
    STATUS_BACKLOG, STATUS_SCHEDULED, STATUS_IN_PROGRESS,
    STATUS_DONE, STATUS_DEFERRED, STATUS_ABANDONED,
)


# temp_data_dir fixture (conftest.py) — изолированный tmp_path/tasks.jsonl
# на каждый тест. Применяем module-wide через usefixtures.
pytestmark = pytest.mark.usefixtures("temp_data_dir")


# ── add_task ──────────────────────────────────────────────────────────────


def test_add_task_minimal_returns_id():
    tid = tasks.add_task("buy bread")
    assert isinstance(tid, str)
    assert len(tid) == 12
    t = tasks.get_task(tid)
    assert t["text"] == "buy bread"
    assert t["status"] == STATUS_BACKLOG
    assert t["touched_today"] is False
    assert t["category"] is None
    assert t["estimated_complexity"] is None


def test_add_task_full_fields():
    deadline = time.time() + 3600
    tid = tasks.add_task(
        "write report",
        category="work",
        estimated_complexity=0.7,
        estimated_duration_min=45,
        deadline=deadline,
        parent_goal_ids=["goal-abc"],
    )
    t = tasks.get_task(tid)
    assert t["text"] == "write report"
    assert t["category"] == "work"
    assert t["estimated_complexity"] == 0.7
    assert t["estimated_duration_min"] == 45
    assert t["deadline"] == deadline
    assert t["parent_goal_ids"] == ["goal-abc"]


def test_add_task_complexity_clamped_to_unit_range():
    t1 = tasks.get_task(tasks.add_task("a", estimated_complexity=2.0))
    t2 = tasks.get_task(tasks.add_task("b", estimated_complexity=-0.5))
    assert t1["estimated_complexity"] == 1.0
    assert t2["estimated_complexity"] == 0.0


def test_add_task_multi_goal_links():
    """parent_goal_ids accept list, deduplicates, drops empty."""
    tid = tasks.add_task(
        "приготовить ужин",
        category="food",
        parent_goal_ids=["goal-eat-3x", "goal-healthy-food"],
    )
    t = tasks.get_task(tid)
    assert t["parent_goal_ids"] == ["goal-eat-3x", "goal-healthy-food"]


def test_add_task_no_goals_empty_list():
    tid = tasks.add_task("solo", parent_goal_ids=None)
    assert tasks.get_task(tid)["parent_goal_ids"] == []
    tid2 = tasks.add_task("solo2", parent_goal_ids=[])
    assert tasks.get_task(tid2)["parent_goal_ids"] == []


def test_add_task_dedups_and_strips_goals():
    tid = tasks.add_task(
        "x",
        parent_goal_ids=["g1", "g1", "  g2  ", "", None, 42, "g2"],
    )
    assert tasks.get_task(tid)["parent_goal_ids"] == ["g1", "g2"]


def test_set_task_goals_replaces_links():
    tid = tasks.add_task("x", parent_goal_ids=["g1", "g2"])
    assert tasks.set_task_goals(tid, ["g3"]) is True
    assert tasks.get_task(tid)["parent_goal_ids"] == ["g3"]
    # empty list = unlink all
    tasks.set_task_goals(tid, [])
    assert tasks.get_task(tid)["parent_goal_ids"] == []


def test_set_task_goals_unknown_id():
    assert tasks.set_task_goals("nope", ["g1"]) is False


def test_find_active_task_fuzzy_matches_close_text():
    tid = tasks.add_task("ужин с семьёй", category="food")
    # Exact miss → fuzzy hit
    assert tasks.find_active_task_by_text("приготовил ужин") is None
    assert tasks.find_active_task_fuzzy("приготовил ужин с семьёй") == tid


def test_find_active_task_fuzzy_below_threshold_returns_none():
    tasks.add_task("сделать вёрстку", category="work")
    # Очень разные тексты — no match
    assert tasks.find_active_task_fuzzy("позвонить маме") is None


def test_find_active_task_fuzzy_skips_done_tasks():
    tid = tasks.add_task("вёрстка проекта", category="work")
    tasks.complete_task(tid)
    # Done task не выдаётся даже на 100% match
    assert tasks.find_active_task_fuzzy("вёрстка проекта") is None


def test_find_active_task_fuzzy_picks_best():
    """Из нескольких живых task выбирает best score."""
    tid1 = tasks.add_task("позвонить маме", category="social")
    tid2 = tasks.add_task("позвонить врачу", category="health")
    # Запрос ближе к врачу
    assert tasks.find_active_task_fuzzy("позвонить врачу сегодня") == tid2
    # Запрос ближе к маме
    assert tasks.find_active_task_fuzzy("позвонить маме сейчас") == tid1


def test_replay_tolerant_to_legacy_single_field(monkeypatch):
    """Existing jsonl events с `parent_goal_id` (single string) — должны
    нормализоваться в `parent_goal_ids` list при replay. Backward read-only,
    write всегда новый формат."""
    # Manually инжектируем legacy event через _store API
    tid = "legacy12hex01"
    tasks._store.append({
        "action": "create",
        "id": tid,
        "text": "old task",
        "parent_goal_id": "legacy-goal",
    })
    t = tasks.get_task(tid)
    assert t is not None
    assert t["parent_goal_ids"] == ["legacy-goal"]
    # Legacy update event with parent_goal_id field
    tasks._store.append({
        "action": "update",
        "id": tid,
        "fields": {"parent_goal_id": "another-legacy"},
    })
    assert tasks.get_task(tid)["parent_goal_ids"] == ["another-legacy"]


def test_add_task_strips_whitespace():
    tid = tasks.add_task("   spaced text   ")
    assert tasks.get_task(tid)["text"] == "spaced text"


def test_add_task_empty_text_raises():
    with pytest.raises(ValueError):
        tasks.add_task("")
    with pytest.raises(ValueError):
        tasks.add_task("   ")


# ── schedule / defer / abandon / complete ─────────────────────────────────


def test_schedule_task_default_today():
    tid = tasks.add_task("a")
    tasks.schedule_task(tid)
    t = tasks.get_task(tid)
    assert t["status"] == STATUS_SCHEDULED
    assert t["scheduled_for"] == date.today().isoformat()


def test_schedule_task_explicit_date():
    tid = tasks.add_task("a")
    tasks.schedule_task(tid, "2030-01-15")
    assert tasks.get_task(tid)["scheduled_for"] == "2030-01-15"


def test_complete_task():
    tid = tasks.add_task("a")
    tasks.complete_task(tid)
    t = tasks.get_task(tid)
    assert t["status"] == STATUS_DONE
    assert t["completed_at"] is not None


def test_defer_task_with_new_deadline():
    tid = tasks.add_task("a", deadline=1000.0)
    tasks.defer_task(tid, new_deadline=5000.0)
    t = tasks.get_task(tid)
    assert t["status"] == STATUS_DEFERRED
    assert t["deadline"] == 5000.0
    assert t["deferred_at"] is not None


def test_abandon_task_with_reason():
    tid = tasks.add_task("a")
    tasks.abandon_task(tid, reason="changed priorities")
    t = tasks.get_task(tid)
    assert t["status"] == STATUS_ABANDONED
    assert t["abandon_reason"] == "changed priorities"


def test_touch_task_returns_to_backlog_with_flag():
    tid = tasks.add_task("a")
    # Симулируем что task был in_progress
    tasks._append({"action": "start", "id": tid, "activity_id": "fake-aid"})
    assert tasks.get_task(tid)["status"] == STATUS_IN_PROGRESS
    tasks.touch_task(tid)
    t = tasks.get_task(tid)
    assert t["status"] == STATUS_BACKLOG
    assert t["touched_today"] is True


def test_reset_touched_flags_clears_all():
    tid_a = tasks.add_task("a")
    tid_b = tasks.add_task("b")
    tasks.touch_task(tid_a)
    tasks.touch_task(tid_b)
    assert tasks.get_task(tid_a)["touched_today"] is True
    tasks.reset_touched_flags()
    assert tasks.get_task(tid_a)["touched_today"] is False
    assert tasks.get_task(tid_b)["touched_today"] is False


# ── start_task / activity_log integration ────────────────────────────────


def test_start_task_creates_activity_link():
    from src.storage import activity_log
    tid = tasks.add_task("write code", category="work")
    aid = tasks.start_task(tid)
    assert aid is not None
    t = tasks.get_task(tid)
    assert t["status"] == STATUS_IN_PROGRESS
    assert t["activity_id"] == aid
    # Activity записан с task_id
    act = activity_log.get_active()
    assert act["id"] == aid
    assert act["task_id"] == tid


def test_start_task_returns_none_for_done_or_abandoned():
    tid = tasks.add_task("a")
    tasks.complete_task(tid)
    assert tasks.start_task(tid) is None
    tid2 = tasks.add_task("b")
    tasks.abandon_task(tid2)
    assert tasks.start_task(tid2) is None


def test_start_task_returns_none_for_unknown_id():
    assert tasks.start_task("nonexistent-id") is None


def test_activity_log_switch_touches_linked_task():
    """Auto-stop предыдущей activity при start новой → touch_task для linked."""
    from src.storage import activity_log
    tid_a = tasks.add_task("first task", category="work")
    tasks.start_task(tid_a)
    assert tasks.get_task(tid_a)["status"] == STATUS_IN_PROGRESS

    tid_b = tasks.add_task("second task", category="work")
    tasks.start_task(tid_b)
    # Switch: первый task получил touch (через activity_log auto-switch)
    a = tasks.get_task(tid_a)
    assert a["status"] == STATUS_BACKLOG
    assert a["touched_today"] is True


def test_activity_log_stop_with_day_end_touches_task():
    from src.storage import activity_log
    tid = tasks.add_task("evening unfinished")
    tasks.start_task(tid)
    activity_log.stop_activity(reason="day_end")
    t = tasks.get_task(tid)
    # status переход in_progress → backlog с touched_today
    assert t["status"] == STATUS_BACKLOG
    assert t["touched_today"] is True


def test_activity_log_manual_stop_no_touch():
    """Manual stop НЕ должен touch'ать task — это explicit user action,
    скорее всего готовится done через UI confirmation."""
    from src.storage import activity_log
    tid = tasks.add_task("done by user")
    tasks.start_task(tid)
    activity_log.stop_activity(reason="manual")
    t = tasks.get_task(tid)
    # task остаётся в in_progress (status не менялся, manual stop —
    # explicit action, UI должен спросить done?)
    assert t["status"] == STATUS_IN_PROGRESS
    assert t["touched_today"] is False


# ── list_tasks / list_backlog_for_day / get_touched_today ────────────────


def test_list_tasks_filters_by_status():
    tasks.add_task("a")
    tid_b = tasks.add_task("b")
    tasks.complete_task(tid_b)
    backlog = tasks.list_tasks(status=STATUS_BACKLOG)
    done = tasks.list_tasks(status=STATUS_DONE)
    assert len(backlog) == 1
    assert backlog[0]["text"] == "a"
    assert len(done) == 1
    assert done[0]["text"] == "b"


def test_list_tasks_filters_by_category():
    tasks.add_task("work-a", category="work")
    tasks.add_task("food-a", category="food")
    work = tasks.list_tasks(category="work")
    assert len(work) == 1
    assert work[0]["text"] == "work-a"


def test_list_backlog_for_day_excludes_done_and_abandoned():
    tasks.add_task("alive-a")
    tid_b = tasks.add_task("done-b")
    tasks.complete_task(tid_b)
    tid_c = tasks.add_task("abandoned-c")
    tasks.abandon_task(tid_c)
    backlog = tasks.list_backlog_for_day()
    texts = {t["text"] for t in backlog}
    assert texts == {"alive-a"}


def test_list_backlog_for_day_priority_deadline_urgent_first():
    """Tasks с deadline <48h приоритетнее обычных backlog."""
    tasks.add_task("plain-old")
    urgent = tasks.add_task("urgent-deadline", deadline=time.time() + 3600)
    backlog = tasks.list_backlog_for_day()
    assert backlog[0]["id"] == urgent


def test_list_backlog_for_day_touched_priority():
    """Touched_today priority выше plain backlog."""
    tasks.add_task("plain-old")
    tid_t = tasks.add_task("was-touched")
    tasks.touch_task(tid_t)
    backlog = tasks.list_backlog_for_day()
    assert backlog[0]["id"] == tid_t


def test_list_backlog_excludes_other_day_scheduled():
    tasks.add_task("today-task")
    tid_other = tasks.add_task("other-day")
    tasks.schedule_task(tid_other, "2030-01-01")
    backlog = tasks.list_backlog_for_day(date.today().isoformat())
    texts = {t["text"] for t in backlog}
    assert "other-day" not in texts


def test_get_touched_today_returns_only_flagged():
    tid_a = tasks.add_task("a")
    tasks.add_task("b")
    tasks.touch_task(tid_a)
    touched = tasks.get_touched_today()
    assert len(touched) == 1
    assert touched[0]["id"] == tid_a


# ── select_tasks_for_briefing — capacity-aware matching ──────────────────


def test_select_for_briefing_full_pressure_empty():
    """pressure 1.0 → max_count = 0 → empty."""
    tasks.add_task("a")
    tasks.add_task("b")
    selected = tasks.select_tasks_for_briefing(pressure=1.0)
    assert selected == []


def test_select_for_briefing_mid_pressure_filters_complexity():
    """pressure 0.7 → max_complexity = 1 - 0.7×0.7 = 0.51 → light only."""
    for i in range(3):
        tasks.add_task(f"light-{i}", category=f"c{i}",
                        estimated_complexity=0.3)
    for i in range(2):
        tasks.add_task(f"heavy-{i}", category=f"h{i}",
                        estimated_complexity=0.8)
    selected = tasks.select_tasks_for_briefing(pressure=0.7)
    # max_complexity ≈ 0.51, max_count = round(4×0.3) = 1
    assert len(selected) <= 2
    for t in selected:
        assert (t["estimated_complexity"] or 0.5) <= 0.51


def test_select_for_briefing_zero_pressure_caps_at_4():
    """pressure 0.0 → max_count = 4, max_complexity = 1.0."""
    for i in range(6):
        tasks.add_task(f"task-{i}", category=f"c{i}",
                        estimated_complexity=0.9)
    selected = tasks.select_tasks_for_briefing(pressure=0.0)
    assert len(selected) == 4


def test_select_for_briefing_diversifies_by_category():
    """Diversification: при равных priority — разные categories first."""
    for i in range(3):
        tasks.add_task(f"work-{i}", category="work", estimated_complexity=0.3)
    tasks.add_task("food-a", category="food", estimated_complexity=0.3)
    # mid-pressure: max_count=2 → diverse expected
    selected = tasks.select_tasks_for_briefing(pressure=0.5, max_count=2)
    cats = [t["category"] for t in selected]
    assert "food" in cats
    assert "work" in cats


def test_select_for_briefing_none_complexity_treated_as_05():
    """None complexity → 0.5 default. mid-pressure (max_complexity 0.65) admits."""
    tasks.add_task("a", category="work")
    tasks.add_task("b", category="food")
    selected = tasks.select_tasks_for_briefing(pressure=0.5)
    assert len(selected) == 2


# ── find_active_task_by_text + auto-link ────────────────────────────────


def test_find_active_task_by_text_exact_match():
    tid = tasks.add_task("Buy bread")
    assert tasks.find_active_task_by_text("buy bread") == tid
    assert tasks.find_active_task_by_text("BUY BREAD") == tid
    assert tasks.find_active_task_by_text("  buy bread  ") == tid


def test_find_active_task_by_text_no_match():
    tasks.add_task("a")
    assert tasks.find_active_task_by_text("b") is None


def test_find_active_task_by_text_skips_done_abandoned():
    tid = tasks.add_task("X")
    tasks.complete_task(tid)
    assert tasks.find_active_task_by_text("X") is None
    tid2 = tasks.add_task("Y")
    tasks.abandon_task(tid2)
    assert tasks.find_active_task_by_text("Y") is None


def test_find_active_task_by_text_empty_query():
    tasks.add_task("a")
    assert tasks.find_active_task_by_text("") is None
    assert tasks.find_active_task_by_text("   ") is None


# ── update_task_complexity + list_needing_estimate ──────────────────────


def test_update_task_complexity_applied():
    tid = tasks.add_task("a")
    assert tasks.get_task(tid)["estimated_complexity"] is None
    assert tasks.update_task_complexity(tid, 0.7) is True
    assert tasks.get_task(tid)["estimated_complexity"] == 0.7


def test_update_task_complexity_clamps():
    tid = tasks.add_task("a")
    tasks.update_task_complexity(tid, 2.0)
    assert tasks.get_task(tid)["estimated_complexity"] == 1.0
    tasks.update_task_complexity(tid, -0.5)
    assert tasks.get_task(tid)["estimated_complexity"] == 0.0


def test_update_task_complexity_unknown_id_returns_false():
    assert tasks.update_task_complexity("nope", 0.5) is False


def test_list_needing_estimate_today_only():
    """Tasks без estimate, созданные сегодня — в списке. Done/abandoned + с
    estimate'ом — нет."""
    tid_a = tasks.add_task("needs-est")
    tasks.add_task("has-est", estimated_complexity=0.5)
    tid_done = tasks.add_task("done-task")
    tasks.complete_task(tid_done)
    needing = tasks.list_needing_estimate()
    ids = {t["id"] for t in needing}
    assert tid_a in ids
    assert len(ids) == 1


def test_list_needing_estimate_excludes_other_dates():
    tasks.add_task("today-no-est")
    needing_other = tasks.list_needing_estimate("2030-01-01")
    assert needing_other == []


# ── Power inputs (V / U / interest / contours) — data layer 2026-05-01 ───


def test_add_task_with_power_inputs():
    tid = tasks.add_task(
        "deep work",
        category="work",
        volume=0.8,
        uncertainty=0.6,
        interest=0.9,
        contours={"phys": 0.05, "affect": 0.15, "cogload": 0.8},
    )
    t = tasks.get_task(tid)
    assert t["volume"] == 0.8
    assert t["uncertainty"] == 0.6
    assert t["interest"] == 0.9
    assert t["contours"] == {"phys": 0.05, "affect": 0.15, "cogload": 0.8}


def test_add_task_power_inputs_default_none():
    tid = tasks.add_task("plain")
    t = tasks.get_task(tid)
    assert t["volume"] is None
    assert t["uncertainty"] is None
    assert t["interest"] is None
    assert t["contours"] is None


def test_add_task_power_inputs_clamped_to_unit():
    tid = tasks.add_task("a", volume=2.0, uncertainty=-0.5, interest=1.5)
    t = tasks.get_task(tid)
    assert t["volume"] == 1.0
    assert t["uncertainty"] == 0.0
    assert t["interest"] == 1.0


def test_add_task_contours_normalized_to_sum_one():
    """Юзер может дать ratio (1,1,1) — нормализуется в (1/3,1/3,1/3)."""
    tid = tasks.add_task("a", contours={"phys": 1.0, "affect": 1.0, "cogload": 1.0})
    c = tasks.get_task(tid)["contours"]
    assert abs(sum(c.values()) - 1.0) < 1e-6
    assert all(abs(v - 1.0/3) < 1e-6 for v in c.values())


def test_add_task_contours_missing_key_rejected():
    tid = tasks.add_task("a", contours={"phys": 0.5, "cogload": 0.5})  # affect missing
    assert tasks.get_task(tid)["contours"] is None


def test_add_task_contours_negative_rejected():
    tid = tasks.add_task(
        "a",
        contours={"phys": -0.1, "affect": 0.5, "cogload": 0.6},
    )
    assert tasks.get_task(tid)["contours"] is None


def test_add_task_contours_non_dict_rejected():
    tid = tasks.add_task("a", contours=[0.3, 0.3, 0.4])
    assert tasks.get_task(tid)["contours"] is None


def test_add_task_contours_zero_total_rejected():
    tid = tasks.add_task("a", contours={"phys": 0.0, "affect": 0.0, "cogload": 0.0})
    assert tasks.get_task(tid)["contours"] is None


def test_update_task_estimates_partial():
    tid = tasks.add_task("a", volume=0.5)
    assert tasks.update_task_estimates(tid, uncertainty=0.7) is True
    t = tasks.get_task(tid)
    assert t["volume"] == 0.5  # untouched
    assert t["uncertainty"] == 0.7


def test_update_task_estimates_all_fields():
    tid = tasks.add_task("a")
    assert tasks.update_task_estimates(
        tid,
        volume=0.4, uncertainty=0.3, interest=0.6,
        estimated_complexity=0.5,
        contours={"phys": 0.2, "affect": 0.3, "cogload": 0.5},
    ) is True
    t = tasks.get_task(tid)
    assert t["volume"] == 0.4
    assert t["uncertainty"] == 0.3
    assert t["interest"] == 0.6
    assert t["estimated_complexity"] == 0.5
    assert t["contours"] == {"phys": 0.2, "affect": 0.3, "cogload": 0.5}


def test_update_task_estimates_none_args_returns_false():
    tid = tasks.add_task("a")
    assert tasks.update_task_estimates(tid) is False


def test_update_task_estimates_unknown_id_false():
    assert tasks.update_task_estimates("nope", volume=0.5) is False


def test_update_task_estimates_invalid_contours_skipped():
    """Invalid contours не прерывает остальные fields."""
    tid = tasks.add_task("a")
    assert tasks.update_task_estimates(
        tid, volume=0.7, contours={"phys": 0.5},  # missing keys
    ) is True
    t = tasks.get_task(tid)
    assert t["volume"] == 0.7
    assert t["contours"] is None


def test_list_needing_estimate_field_param():
    tasks.add_task("has-vol", volume=0.5)
    tid_no_vol = tasks.add_task("no-vol")
    needing = tasks.list_needing_estimate(field="volume")
    ids = {t["id"] for t in needing}
    assert tid_no_vol in ids
    assert len(ids) == 1


def test_list_needing_estimate_invalid_field_raises():
    with pytest.raises(ValueError):
        tasks.list_needing_estimate(field="not_a_power_input")


def test_list_missing_power_inputs_reports_all_missing():
    tid_a = tasks.add_task("a", volume=0.5)  # missing U/interest/complexity
    tid_b = tasks.add_task(
        "b", volume=0.5, uncertainty=0.5, interest=0.5,
        estimated_complexity=0.5,
    )  # nothing missing
    missing = tasks.list_missing_power_inputs()
    by_id = {t["id"]: t for t in missing}
    assert tid_a in by_id
    assert tid_b not in by_id
    assert set(by_id[tid_a]["_missing"]) == {
        "uncertainty", "interest", "estimated_complexity",
    }


def test_list_missing_power_inputs_excludes_done():
    tid = tasks.add_task("a")
    tasks.complete_task(tid)
    missing = tasks.list_missing_power_inputs()
    assert missing == []
