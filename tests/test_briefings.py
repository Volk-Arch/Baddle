"""Morning briefing — regime-driven task selection + RU template (Phase 3f chunk 1)."""

import pytest

import api.app as api_app
from api.app import app
from api.runtime import Runtime
from memory.graph import ActionGraph
from process.briefings import render_briefing, select_tasks_for_briefing
from process.goals import add_goal


# Pressure dicts — fresh substrate has headroom; a high-cogload pin blocks.
_NO_PRESSURE = {"phys": 0.0, "affect": 0.0, "cogload": 0.0}


def _heavy(g):
    """A goal that fails the gate under PROTECT (cogload cost = 1.0)."""
    return add_goal(
        g, "глубокий рефакторинг", v=1.0, u=1.0, interest=0.0,
        contours={"phys": 0.0, "affect": 0.0, "cogload": 1.0},
    )


def _light(g):
    """A goal that fits any regime (tiny cost)."""
    return add_goal(g, "ответить на письмо", v=0.1, u=0.0, interest=1.0)


# ── select_tasks_for_briefing ─────────────────────────────────────────────


def test_rest_regime_skips():
    g = ActionGraph()
    _light(g)
    sel = select_tasks_for_briefing(
        [g.get_node(0)], "REST", None, _NO_PRESSURE,
    )
    assert sel["skip"] is True
    assert sel["tasks"] == []
    assert sel["regime"] == "REST"


def test_flow_orders_heaviest_first():
    g = ActionGraph()
    light_id = _light(g)
    heavy_id = _heavy(g)
    goals = [g.get_node(light_id), g.get_node(heavy_id)]
    sel = select_tasks_for_briefing(goals, "FLOW", None, _NO_PRESSURE)
    assert sel["skip"] is False
    # ambitious — heaviest first
    assert sel["tasks"][0]["goal_id"] == heavy_id
    assert sel["tasks"][1]["goal_id"] == light_id


def test_protect_flags_failing_task_for_decompose():
    g = ActionGraph()
    heavy_id = _heavy(g)
    light_id = _light(g)
    goals = [g.get_node(heavy_id), g.get_node(light_id)]
    sel = select_tasks_for_briefing(goals, "PROTECT", None, _NO_PRESSURE)
    assert sel["regime"] == "PROTECT"
    by_id = {it["goal_id"]: it for it in sel["tasks"]}
    # heavy task fails the PROTECT gate → decompose flagged
    assert by_id[heavy_id]["fits"] is False
    assert by_id[heavy_id]["decompose"] is True
    assert by_id[heavy_id]["blocking_contour"] == "cogload"
    # light task fits → no decompose
    assert by_id[light_id]["fits"] is True
    assert by_id[light_id]["decompose"] is False
    # gentle ordering — fitting task first
    assert sel["tasks"][0]["goal_id"] == light_id


def test_confess_also_flags_decompose():
    g = ActionGraph()
    heavy_id = _heavy(g)
    sel = select_tasks_for_briefing(
        [g.get_node(heavy_id)], "CONFESS", None, _NO_PRESSURE,
    )
    assert sel["tasks"][0]["decompose"] is True


def test_flow_under_r2_stress_loop_refines_to_protect():
    g = ActionGraph()
    _heavy(g)
    sel = select_tasks_for_briefing(
        [g.get_node(0)], "FLOW", "R2_Stress", _NO_PRESSURE,
    )
    # capacity_policy refines FLOW + R2_Stress → PROTECT
    assert sel["regime"] == "PROTECT"
    assert sel["tasks"][0]["decompose"] is True


def test_flow_with_benign_loop_stays_flow():
    g = ActionGraph()
    _light(g)
    sel = select_tasks_for_briefing(
        [g.get_node(0)], "FLOW", "R1_Flow", _NO_PRESSURE,
    )
    assert sel["regime"] == "FLOW"


def test_empty_goals_not_skipped_outside_rest():
    sel = select_tasks_for_briefing([], "FLOW", None, _NO_PRESSURE)
    assert sel["skip"] is False
    assert sel["tasks"] == []


# ── render_briefing ───────────────────────────────────────────────────────


def test_render_skip_is_opener_only():
    text = render_briefing({"regime": "REST", "skip": True, "tasks": []})
    assert text == "Отдых. Сегодня без задач."


def test_render_empty_tasks_notes_no_goals():
    text = render_briefing({"regime": "FLOW", "skip": False, "tasks": []})
    assert "Активных целей нет" in text


def test_render_lists_tasks_with_decompose_marker():
    selection = {
        "regime": "PROTECT", "skip": False,
        "tasks": [
            {"goal_id": 0, "text": "лёгкая задача", "cost": {},
             "fits": True, "blocking_contour": None, "decompose": False},
            {"goal_id": 1, "text": "тяжёлая задача", "cost": {},
             "fits": False, "blocking_contour": "cogload", "decompose": True},
        ],
    }
    text = render_briefing(selection)
    assert "лёгкая задача" in text
    assert "тяжёлая задача" in text
    assert "⚠" in text             # decompose marker
    assert "разбей на шаги" in text


# ── Runtime.morning_briefing ──────────────────────────────────────────────


def test_runtime_morning_briefing_shape():
    rt = Runtime()
    add_goal(rt.graph, "написать главу")
    briefing = rt.morning_briefing()
    assert set(briefing.keys()) == {"text", "regime", "skip", "tasks"}
    assert isinstance(briefing["text"], str)
    assert briefing["regime"] in ("FLOW", "REST", "PROTECT", "CONFESS")


# ── /api/briefing/morning ─────────────────────────────────────────────────


@pytest.fixture
def client():
    api_app._runtime = None
    with app.test_client() as c:
        yield c
    api_app._runtime = None


def test_api_briefing_morning_returns_shape(client):
    client.post("/api/goals", json={"text": "активная цель"})
    r = client.get("/api/briefing/morning")
    assert r.status_code == 200
    d = r.get_json()
    assert set(d.keys()) == {"text", "regime", "skip", "tasks"}
