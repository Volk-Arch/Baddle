"""P8 — circadian-triggered briefings."""

import math

import pytest

from api.app import app
import api.app as api_app
from core.soul import Substrate
from core.state_vector import StateVector
from core.timewaves import TimeWaves
from memory.graph import ActionGraph
from process.briefing import (
    EVENING_PHASE,
    MORNING_PHASE,
    collect_briefing_context,
    generate_briefing,
    list_briefings,
    phase_in_window,
    should_generate_briefing,
)
from process.goals import add_goal, complete_goal
from process.tasks import add_task, complete_task


class _FakeGateway:
    def __init__(self, responses):
        self._responses = list(responses)
        self.call_count = 0

    def chat(self, user_message, substrate, state, **kwargs):
        self.call_count += 1
        if not self._responses:
            return ""
        return self._responses.pop(0)


# ── phase windows ────────────────────────────────────────────────────


def test_phase_in_window_exact():
    assert phase_in_window(MORNING_PHASE, MORNING_PHASE) is True


def test_phase_in_window_within_tolerance():
    assert phase_in_window(MORNING_PHASE + 0.1, MORNING_PHASE) is True


def test_phase_in_window_outside():
    assert phase_in_window(MORNING_PHASE + 0.5, MORNING_PHASE) is False


def test_phase_in_window_wraps_around_midnight():
    # phase 0.05 and target 2π - 0.05 should both be «near 0» modulo 2π
    near_midnight = 2 * math.pi - 0.05
    assert phase_in_window(0.05, near_midnight, window=0.2) is True


# ── should_generate_briefing ──────────────────────────────────────────


def test_should_generate_morning_when_phase_match():
    tw = TimeWaves()
    # Push t_seconds so circadian phase = MORNING_PHASE
    # phase = (t / period) * 2π → t = phase * period / (2π)
    tw.t_seconds = MORNING_PHASE * 86400 / (2 * math.pi)
    assert should_generate_briefing(
        tw, "morning",
        last_briefing_ts=-float("inf"),
        current_ts=tw.t_seconds,
    ) is True


def test_should_not_generate_under_cooldown():
    tw = TimeWaves()
    tw.t_seconds = MORNING_PHASE * 86400 / (2 * math.pi)
    assert should_generate_briefing(
        tw, "morning",
        last_briefing_ts=tw.t_seconds - 3600,  # 1h ago — well under 18h
        current_ts=tw.t_seconds,
    ) is False


def test_should_not_generate_outside_window():
    tw = TimeWaves()
    tw.t_seconds = 12 * 3600  # noon — between morning и evening windows
    assert should_generate_briefing(
        tw, "morning",
        last_briefing_ts=-float("inf"),
        current_ts=tw.t_seconds,
    ) is False


def test_evening_kind_uses_evening_phase():
    tw = TimeWaves()
    tw.t_seconds = EVENING_PHASE * 86400 / (2 * math.pi)
    assert should_generate_briefing(
        tw, "evening",
        last_briefing_ts=-float("inf"),
        current_ts=tw.t_seconds,
    ) is True


# ── collect_briefing_context ──────────────────────────────────────────


def test_collect_context_aggregates_closed_tasks_goals():
    g = ActionGraph()
    g1 = add_goal(g, "ship")
    t1 = add_task(g, "draft outline")
    complete_task(g, t1)
    complete_goal(g, g1)
    ctx = collect_briefing_context(g)
    assert "draft outline" in ctx["completed_tasks"]
    assert "ship" in ctx["completed_goals"]


def test_collect_context_counts_chat():
    g = ActionGraph()
    g.add_node("привет", node_type="user_message")
    g.add_node("hello back", node_type="baddle_response")
    ctx = collect_briefing_context(g)
    assert ctx["chat_count"] == 2


def test_collect_context_includes_thoughts():
    g = ActionGraph()
    g.add_node("scout idea", node_type="scout_seed")
    g.add_node("pump elaboration", node_type="pump_thought")
    g.add_node("consolidated synthesis", node_type="consolidated")
    ctx = collect_briefing_context(g)
    assert len(ctx["autonomous_thoughts"]) == 3


# ── generate_briefing ─────────────────────────────────────────────────


def test_generate_morning_adds_node():
    g = ActionGraph()
    add_task(g, "test task")
    gw = _FakeGateway(["Утро началось спокойно. Открыто 1 задача."])
    nid = generate_briefing(
        g, gw, Substrate.fresh(), StateVector(), kind="morning",
    )
    assert nid is not None
    n = g.get_node(nid)
    assert n.type == "briefing"
    assert n.topic == "briefing"
    assert n.extras["kind"] == "morning"
    assert "context_summary" in n.extras


def test_generate_evening_adds_node():
    g = ActionGraph()
    gw = _FakeGateway(["Вечерний разбор: всё прошло ровно."])
    nid = generate_briefing(g, gw, Substrate.fresh(), StateVector(), kind="evening")
    assert g.get_node(nid).extras["kind"] == "evening"


def test_generate_returns_none_on_empty_llm():
    g = ActionGraph()
    gw = _FakeGateway([""])  # empty response
    assert generate_briefing(g, gw, Substrate.fresh(), StateVector()) is None


def test_generate_returns_none_on_llm_failure():
    g = ActionGraph()

    class FailingGW:
        def chat(self, *a, **kw):
            raise RuntimeError("LLM down")

    assert generate_briefing(g, FailingGW(), Substrate.fresh(), StateVector()) is None


# ── list_briefings ────────────────────────────────────────────────────


def test_list_briefings_sorts_desc():
    g = ActionGraph()
    gw = _FakeGateway(["1st", "2nd"])
    a = generate_briefing(g, gw, Substrate.fresh(), StateVector(), kind="morning")
    b = generate_briefing(g, gw, Substrate.fresh(), StateVector(), kind="evening")
    items = list_briefings(g)
    assert items[0].id == b  # most recent first


def test_list_briefings_filters_by_kind():
    g = ActionGraph()
    gw = _FakeGateway(["m1", "e1"])
    generate_briefing(g, gw, Substrate.fresh(), StateVector(), kind="morning")
    generate_briefing(g, gw, Substrate.fresh(), StateVector(), kind="evening")
    morning_only = list_briefings(g, kind="morning")
    assert len(morning_only) == 1
    assert morning_only[0].extras["kind"] == "morning"


# ── API integration ──────────────────────────────────────────────────


@pytest.fixture
def client():
    api_app._runtime = None
    with app.test_client() as c:
        yield c
    api_app._runtime = None


def test_api_list_empty(client):
    r = client.get("/api/briefings")
    assert r.status_code == 200
    assert r.get_json()["briefings"] == []


def test_api_trigger_invalid_kind_returns_400(client):
    r = client.post("/api/briefings/bogus")
    assert r.status_code == 400


def test_api_runtime_briefing_method_returns_none_without_llm():
    """Without configured LLM, briefing returns None gracefully."""
    from api.runtime import Runtime
    rt = Runtime()
    rt.llm_gateway.config.api_url = ""  # disable
    # Will try to call urllib → fail → generate_briefing returns None
    result = rt.briefing(kind="morning")
    assert result is None


def test_api_runtime_tracks_cooldown_on_success():
    """Successful briefing updates last_*_briefing_ts."""
    from api.runtime import Runtime
    rt = Runtime()
    # Replace gateway with fake
    rt.llm_gateway = _FakeGateway(["morning text"])
    before = rt._last_morning_briefing_ts
    nid = rt.briefing(kind="morning")
    assert nid is not None
    assert rt._last_morning_briefing_ts > before
