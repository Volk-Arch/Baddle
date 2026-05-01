"""Slice 5 Phase D: vector cost projection per task + can_take_task gate.

Verifies Power inputs (V/U/interest/contours) → 3-tuple cost; gate против
текущего capacity_pressure per контур. select_tasks_for_briefing с rgk
filter'ит tasks которые перегрузят bottleneck.
"""
import pytest

from src.storage.tasks import (
    _default_contours_for_category,
    _project_task_cost,
    can_take_task,
    select_tasks_for_briefing,
)


# ── _default_contours_for_category ─────────────────────────────────────────


def test_default_contours_known_categories():
    work = _default_contours_for_category("work")
    assert work["cogload"] == 0.80
    assert work["phys"] == 0.05
    health = _default_contours_for_category("health")
    assert health["phys"] == 0.70
    social = _default_contours_for_category("social")
    assert social["affect"] == 0.70


def test_default_contours_unknown_category_falls_back():
    custom = _default_contours_for_category("custom_unknown")
    assert custom == {"phys": 0.20, "affect": 0.30, "cogload": 0.50}


def test_default_contours_none_category_falls_back():
    none_c = _default_contours_for_category(None)
    assert none_c == {"phys": 0.20, "affect": 0.30, "cogload": 0.50}


def test_default_contours_returns_fresh_dict():
    """Mutation одного результата не должна влиять на следующие."""
    a = _default_contours_for_category("work")
    a["phys"] = 99.0
    b = _default_contours_for_category("work")
    assert b["phys"] == 0.05


# ── _project_task_cost ──────────────────────────────────────────────────────


def test_project_task_cost_uses_explicit_contours():
    """Custom contours overrides category default."""
    task = {
        "category": "work",  # default cogload=0.80
        "volume": 0.5, "uncertainty": 0.3, "interest": 0.5,
        "contours": {"phys": 0.5, "affect": 0.5, "cogload": 0.0},
    }
    phys, affect, cogload = _project_task_cost(task)
    # base = 0.5 × 0.65 × 1.5 = 0.4875; cogload×0 → 0
    assert cogload == pytest.approx(0.0, abs=1e-9)
    assert phys > 0.0
    assert affect > 0.0


def test_project_task_cost_falls_back_to_category_contours():
    task = {"category": "work"}  # all Power inputs None → defaults
    phys, affect, cogload = _project_task_cost(task)
    # base = 0.5 × 0.65 × 1.5 = 0.4875; cogload = base × 0.80 = 0.39
    assert cogload == pytest.approx(0.4875 * 0.80, abs=1e-3)
    assert phys == pytest.approx(0.4875 * 0.05, abs=1e-3)


def test_project_task_cost_high_v_u_low_interest_high_base():
    """High V + high U + low interest → base ~1.0 (clamped)."""
    task = {
        "category": "work",
        "volume": 1.0, "uncertainty": 1.0, "interest": 0.0,
    }
    # base = 1.0 × 1.0 × 2.0 = 2.0 → clamped 1.0
    phys, affect, cogload = _project_task_cost(task)
    assert cogload == pytest.approx(0.80, abs=1e-3)


def test_project_task_cost_low_v_low_u_high_interest_low_base():
    """Low V + low U + high interest → near-zero base."""
    task = {
        "category": "work",
        "volume": 0.1, "uncertainty": 0.0, "interest": 1.0,
    }
    # base = 0.1 × 0.5 × 1.0 = 0.05
    _, _, cogload = _project_task_cost(task)
    assert cogload < 0.05


def test_project_task_cost_clamps_out_of_range_inputs():
    task = {"category": "work", "volume": -0.5, "uncertainty": 5.0, "interest": -10.0}
    # V clamped 0.0; U clamped 1.0; interest clamped 0.0
    # base = 0.0 × ... = 0.0
    phys, affect, cogload = _project_task_cost(task)
    assert phys == 0.0
    assert affect == 0.0
    assert cogload == 0.0


# ── can_take_task ───────────────────────────────────────────────────────────


class _FakeRGK:
    """Minimal rgk stub возвращающий заранее заданное capacity projection."""

    def __init__(self, phys_p=0.0, affect_p=0.0, cogload_p=0.0):
        self._cap = {
            "phys_pressure":    phys_p,
            "affect_pressure":  affect_p,
            "cogload_pressure": cogload_p,
            "pressure": max(phys_p, affect_p, cogload_p),
        }

    def project(self, domain):
        if domain == "capacity":
            return dict(self._cap)
        return {}


def test_can_take_task_passes_with_full_headroom():
    rgk = _FakeRGK(phys_p=0.0, affect_p=0.0, cogload_p=0.0)
    task = {"category": "work", "volume": 0.5, "uncertainty": 0.3, "interest": 0.5}
    ok, blocking = can_take_task(task, rgk)
    assert ok is True
    assert blocking is None


def test_can_take_task_blocks_overloaded_contour():
    """Heavy work task в high cogload pressure → blocked on cogload."""
    rgk = _FakeRGK(phys_p=0.0, affect_p=0.0, cogload_p=0.8)
    task = {
        "category": "work",   # cogload=0.80 default
        "volume": 1.0, "uncertainty": 0.7, "interest": 0.3,
    }
    # base = 1.0 × 0.85 × 1.7 = 1.445 → clamped 1.0
    # cogload_cost = 1.0 × 0.80 = 0.80 > headroom 0.2 → block
    ok, blocking = can_take_task(task, rgk)
    assert ok is False
    assert blocking == "cogload"


def test_can_take_task_blocks_phys_for_health_task_under_phys_pressure():
    rgk = _FakeRGK(phys_p=0.85, affect_p=0.0, cogload_p=0.0)
    task = {
        "category": "health",  # phys=0.70 default
        "volume": 1.0, "uncertainty": 0.5, "interest": 0.4,
    }
    ok, blocking = can_take_task(task, rgk)
    assert ok is False
    assert blocking == "phys"


def test_can_take_task_blocks_affect_for_social_task_under_affect_pressure():
    rgk = _FakeRGK(phys_p=0.0, affect_p=0.85, cogload_p=0.0)
    task = {
        "category": "social",  # affect=0.70 default
        "volume": 1.0, "uncertainty": 0.5, "interest": 0.4,
    }
    ok, blocking = can_take_task(task, rgk)
    assert ok is False
    assert blocking == "affect"


def test_can_take_task_light_task_passes_under_moderate_pressure():
    """Light interest-positive task проходит даже при moderate pressure."""
    rgk = _FakeRGK(phys_p=0.0, affect_p=0.0, cogload_p=0.5)
    task = {
        "category": "work",
        "volume": 0.2, "uncertainty": 0.1, "interest": 0.9,
    }
    # base = 0.2 × 0.55 × 1.1 = 0.121; cogload_cost = 0.121 × 0.80 = 0.097
    # headroom cogload = 0.5; 0.097 < 0.5 → pass
    ok, blocking = can_take_task(task, rgk)
    assert ok is True
    assert blocking is None


# ── select_tasks_for_briefing с vector cost ─────────────────────────────────


def test_select_tasks_filters_heavy_when_rgk_pressed(temp_data_dir):
    """Heavy work-task под cogload pressure → отфильтрован при rgk= задан."""
    from src.storage.tasks import add_task
    from src.substrate.rgk import РГК

    # Heavy work task
    heavy_id = add_task(
        text="Heavy refactor",
        category="work",
        estimated_complexity=0.4,  # пройдёт complexity filter
        volume=1.0, uncertainty=0.7, interest=0.3,
    )
    # Light work task
    light_id = add_task(
        text="Tweak comment",
        category="work",
        estimated_complexity=0.2,
        volume=0.1, uncertainty=0.0, interest=0.9,
    )

    # RGK с high cogload pressure через high cogload load.
    # cogload_pressure derived from cognitive_load_today vs threshold;
    # проще создать FakeRGK-like wrapper. Используем real РГК() + manually
    # set cognitive_load_today.
    rgk = РГК()
    rgk.cognitive_load_today = 0.9  # высокий cogload → cogload_pressure ~1.0

    # pressure=0.5 → max_complexity 0.65 → both tasks pass complexity
    selected = select_tasks_for_briefing(pressure=0.5, rgk=rgk)
    selected_ids = [t["id"] for t in selected]
    assert heavy_id not in selected_ids
    assert light_id in selected_ids


def test_select_tasks_no_rgk_keeps_backward_compat(temp_data_dir):
    """rgk=None → vector cost filter skip'ается; complexity filter работает."""
    from src.storage.tasks import add_task

    add_task(text="t1", category="work",
             estimated_complexity=0.3,
             volume=1.0, uncertainty=1.0, interest=0.0)
    add_task(text="t2", category="work",
             estimated_complexity=0.3,
             volume=0.1, uncertainty=0.0, interest=0.9)

    # Без rgk — vector cost не applied
    selected = select_tasks_for_briefing(pressure=0.0)
    # Both pass complexity, не больше cap=4. Ожидаем 2.
    assert len(selected) == 2


def test_select_tasks_with_rgk_no_pressure_keeps_all(temp_data_dir):
    """rgk с zero pressure → headroom 1.0 на всех контурах → всё проходит."""
    from src.storage.tasks import add_task
    from src.substrate.rgk import РГК

    add_task(text="t1", category="work",
             estimated_complexity=0.3,
             volume=1.0, uncertainty=1.0, interest=0.0)
    add_task(text="t2", category="health",
             estimated_complexity=0.3,
             volume=0.5, uncertainty=0.5, interest=0.5)

    rgk = РГК()
    # default pressure ~0 (clean state)
    selected = select_tasks_for_briefing(pressure=0.0, rgk=rgk)
    assert len(selected) == 2
