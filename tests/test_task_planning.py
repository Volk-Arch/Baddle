"""Task day-splitting — rhythm-weighted multi-day plan (pure, no runtime)."""

import datetime as _dt

from process.task_planning import (
    WORKDAY_DRIVE_FLOOR_RATIO,
    forecast_day_drive,
    plan_portfolio,
    plan_task_across_days,
    rebuild_plan,
)


def _is_weekend(date_iso: str) -> bool:
    return _dt.date.fromisoformat(date_iso).weekday() >= 5


def test_plan_sums_to_total_when_fits():
    p = plan_task_across_days(600)  # 10h, open-ended → always fits
    assert p["fits"] is True
    assert p["planned_minutes"] == p["total_minutes"] == 600
    assert p["days"] >= 1


def test_sessions_sorted_ascending():
    p = plan_task_across_days(600)
    dates = [s["date"] for s in p["sessions"]]
    assert dates == sorted(dates)


def test_weekends_skipped_without_deadline():
    # Weekends sit in the infradian trough (ratio < floor) → no work unless a
    # deadline forces it. Emergent, not hardcoded — assert via the outcome.
    p = plan_task_across_days(600)  # no deadline
    assert p["weekend_override"] is False
    assert not any(_is_weekend(s["date"]) for s in p["sessions"])


def test_deadline_unlocks_weekend():
    # 14h that can't fit in the weekdays before a 5-day deadline → override
    # pulls weekend days in.
    deadline = (_dt.datetime.now() + _dt.timedelta(days=5)).timestamp()
    p = plan_task_across_days(840, deadline_ts=deadline)
    if not p["fits"]:
        # Even with weekends it doesn't fit — still must have tried override.
        assert p["weekend_override"] is True
    else:
        assert p["weekend_override"] is True
        assert any(_is_weekend(s["date"]) for s in p["sessions"])


def test_impossible_deadline_flags_not_fits():
    deadline = (_dt.datetime.now() + _dt.timedelta(days=1)).timestamp()
    p = plan_task_across_days(3000, deadline_ts=deadline)  # 50h by tomorrow
    assert p["fits"] is False
    assert p["planned_minutes"] < p["total_minutes"]


def test_zero_total_is_empty_plan():
    p = plan_task_across_days(0)
    assert p["sessions"] == []
    assert p["fits"] is True


def test_forecast_drive_in_range():
    today = _dt.date.today()
    for i in range(7):
        d = forecast_day_drive(today + _dt.timedelta(days=i))
        assert 0.0 <= d <= 1.0


# ── Portfolio scheduler ────────────────────────────────────────────────────


def _ptasks():
    return [
        {"id": 1, "text": "big", "remaining_minutes": 480, "interest": 0.8},
        {"id": 2, "text": "mid", "remaining_minutes": 300, "interest": 0.6},
    ]


def test_portfolio_concentrate_mostly_one_per_day():
    p = plan_portfolio(_ptasks(), concentrate=True)
    assert p["schedule"]
    multi = [d for d in p["schedule"] if len(d["items"]) > 1]
    assert len(multi) <= 1  # only the task-finish boundary day may have 2


def test_portfolio_spread_multiple_per_day():
    p = plan_portfolio(_ptasks(), concentrate=False)
    assert p["schedule"]
    assert any(len(d["items"]) >= 2 for d in p["schedule"])


def test_portfolio_allocations_not_exceed_remaining():
    tasks = _ptasks()
    p = plan_portfolio(tasks, concentrate=True)
    per_task = {}
    for d in p["schedule"]:
        for it in d["items"]:
            per_task[it["id"]] = per_task.get(it["id"], 0) + it["minutes"]
    for t in tasks:
        assert per_task.get(t["id"], 0) <= t["remaining_minutes"] + 5  # round slack


def test_portfolio_weekends_skipped_default():
    p = plan_portfolio(_ptasks(), concentrate=True)
    assert p["weekend_override"] is False
    assert not any(_is_weekend(d["date"]) for d in p["schedule"])


def test_portfolio_deadline_prioritized():
    dl = (_dt.datetime.now() + _dt.timedelta(days=2)).timestamp()
    tasks = [
        {"id": 1, "text": "big-no-dl", "remaining_minutes": 480, "interest": 0.9},
        {"id": 2, "text": "urgent", "remaining_minutes": 60,
         "deadline_ts": dl, "interest": 0.1},
    ]
    p = plan_portfolio(tasks, concentrate=True)
    first_day_ids = [it["id"] for it in p["schedule"][0]["items"]]
    assert 2 in first_day_ids  # urgent scheduled day 1 despite low interest


def test_portfolio_at_risk_flagged():
    dl = (_dt.datetime.now() + _dt.timedelta(days=1)).timestamp()
    tasks = [{"id": 1, "text": "huge", "remaining_minutes": 3000,
              "deadline_ts": dl, "interest": 0.5}]
    p = plan_portfolio(tasks, concentrate=True)
    assert any(a["id"] == 1 for a in p["at_risk"])


def test_atom_weekend_ok_uses_weekends():
    # Start on a Saturday so the (weekend_ok-eligible) weekend day is filled first
    # — deterministic regardless of which weekday the suite runs on. Was flaky:
    # from a Mon-start a short task finishes in weekdays before reaching a weekend.
    p = plan_task_across_days(
        600, weekend_ok=True, start_date=_dt.date(2026, 5, 23))  # 2026-05-23 = Sat
    assert any(_is_weekend(s["date"]) for s in p["sessions"])


def test_portfolio_weekend_only_for_weekend_ok_tasks():
    tasks = [
        {"id": 1, "text": "work", "remaining_minutes": 2000, "interest": 0.5},
        {"id": 2, "text": "life", "remaining_minutes": 400, "interest": 0.5,
         "weekend_ok": True},
    ]
    p = plan_portfolio(tasks, concentrate=False)
    for d in p["schedule"]:
        if _is_weekend(d["date"]):
            assert all(it["id"] == 2 for it in d["items"])  # only life on weekends


def test_blocks_never_exceed_90():
    p = plan_task_across_days(600)
    for s in p["sessions"]:
        for b in s["blocks"]:
            assert b <= 90


def test_rebuild_plan_sorts_drops_invalid_blocks():
    sessions = [
        {"date": "2026-05-22", "minutes": 120},
        {"date": "2026-05-20", "minutes": 90},   # out of order
        {"date": "2026-05-21", "minutes": 0},     # zero → dropped
        {"date": "bad-date", "minutes": 60},      # invalid → dropped
    ]
    p = rebuild_plan(sessions, total_minutes=210)
    assert p["user_adjusted"] is True
    assert [s["date"] for s in p["sessions"]] == ["2026-05-20", "2026-05-22"]
    assert p["planned_minutes"] == 210
    assert p["fits"] is True
    for s in p["sessions"]:
        for b in s["blocks"]:
            assert b <= 90


def test_weekend_drive_below_workday_floor():
    # The wave's weekend trough must actually fall below the rest-day floor —
    # this is what makes weekends emerge as days off.
    today = _dt.date.today()
    drives = {}
    for i in range(7):
        d = today + _dt.timedelta(days=i)
        drives[d.weekday()] = forecast_day_drive(d)
    peak = max(drives.values())
    # Sat (5) and Sun (6) ratios should be under the floor.
    for wd in (5, 6):
        if wd in drives:
            assert drives[wd] / peak < WORKDAY_DRIVE_FLOOR_RATIO
