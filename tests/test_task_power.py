"""Task Power — V/U/interest cost projection + capacity gating (Phase 3e chunk 1).

Pure functions: power_base / power_cost / estimate_task_cost / can_take_task
+ the capacity_pressure projection + the add_goal Power-vector extension.
"""

from types import SimpleNamespace

import pytest

from api.runtime import Runtime
from core.projections import capacity_pressure
from memory.graph import ActionGraph, Node
from process.goals import add_goal, complete_goal
from process.task_power import (
    DEFAULT_CONTOURS,
    DEFAULT_INTEREST,
    DEFAULT_U,
    DEFAULT_V,
    can_take_task,
    estimate_task_cost,
    normalize_contours,
    power_base,
    power_cost,
    task_power_fields,
)


# ── power_base ────────────────────────────────────────────────────────────


def test_power_base_midrange():
    # 0.5 × (0.5 + 0.5×0.3) × (2 − 0.5) = 0.5 × 0.65 × 1.5 = 0.4875
    assert power_base(0.5, 0.3, 0.5) == pytest.approx(0.4875)


def test_power_base_clamps_at_one():
    # 1 × 1 × 2 = 2 → clamp 1.0
    assert power_base(1.0, 1.0, 0.0) == 1.0


def test_power_base_zero_volume_is_zero():
    assert power_base(0.0, 1.0, 0.0) == 0.0


def test_power_base_high_interest_lowers_cost():
    assert power_base(0.6, 0.5, 1.0) < power_base(0.6, 0.5, 0.0)


def test_power_base_clamps_inputs():
    assert power_base(2.0, 0.0, 0.0) == 1.0   # v clamped to 1: 1×0.5×2
    assert power_base(-1.0, 0.5, 0.5) == 0.0


# ── normalize_contours ────────────────────────────────────────────────────


def test_normalize_contours_defaults_when_none():
    assert normalize_contours(None) == DEFAULT_CONTOURS


def test_normalize_contours_fills_missing_keys():
    out = normalize_contours({"phys": 0.9})
    assert out["phys"] == 0.9
    assert out["affect"] == DEFAULT_CONTOURS["affect"]
    assert out["cogload"] == DEFAULT_CONTOURS["cogload"]


def test_normalize_contours_drops_extra_keys_and_clamps():
    out = normalize_contours({"phys": 1.5, "affect": -0.2, "bogus": 9})
    assert set(out.keys()) == {"phys", "affect", "cogload"}
    assert out["phys"] == 1.0
    assert out["affect"] == 0.0


# ── power_cost ────────────────────────────────────────────────────────────


def test_power_cost_distributes_base_over_contours():
    cost = power_cost(0.5, 0.3, 0.5)  # base = 0.4875, default contours
    assert cost["phys"] == pytest.approx(0.4875 * 0.2, abs=1e-3)
    assert cost["affect"] == pytest.approx(0.4875 * 0.3, abs=1e-3)
    assert cost["cogload"] == pytest.approx(0.4875 * 0.5, abs=1e-3)


def test_power_cost_custom_contours():
    cost = power_cost(
        1.0, 1.0, 0.0, contours={"phys": 1.0, "affect": 0.0, "cogload": 0.0},
    )
    assert cost["phys"] == 1.0  # base clamps to 1.0, all weight on phys
    assert cost["affect"] == 0.0
    assert cost["cogload"] == 0.0


# ── task_power_fields / estimate_task_cost ────────────────────────────────


def _goal_node(extras=None):
    return Node(id=0, text="task", type="goal", extras=extras or {})


def test_task_power_fields_defaults_on_bare_node():
    f = task_power_fields(_goal_node())
    assert f["v"] == DEFAULT_V
    assert f["u"] == DEFAULT_U
    assert f["interest"] == DEFAULT_INTEREST
    assert f["contours"] == DEFAULT_CONTOURS


def test_task_power_fields_reads_extras():
    node = _goal_node({
        "V": 0.9, "U": 0.8, "interest": 0.1,
        "contours": {"phys": 0.5, "affect": 0.3, "cogload": 0.2},
    })
    f = task_power_fields(node)
    assert (f["v"], f["u"], f["interest"]) == (0.9, 0.8, 0.1)
    assert f["contours"]["phys"] == 0.5


def test_estimate_task_cost_matches_power_cost():
    node = _goal_node({"V": 0.5, "U": 0.3, "interest": 0.5})
    assert estimate_task_cost(node) == power_cost(0.5, 0.3, 0.5)


# ── can_take_task ─────────────────────────────────────────────────────────


def test_can_take_task_fits_when_pressure_zero():
    cost = {"phys": 0.3, "affect": 0.3, "cogload": 0.5}
    ok, blk = can_take_task(cost, {"phys": 0.0, "affect": 0.0, "cogload": 0.0})
    assert ok is True
    assert blk is None


def test_can_take_task_blocks_on_pressured_contour():
    cost = {"phys": 0.1, "affect": 0.1, "cogload": 0.5}
    ok, blk = can_take_task(cost, {"phys": 0.0, "affect": 0.0, "cogload": 0.7})
    assert ok is False
    assert blk == "cogload"


def test_can_take_task_returns_worst_margin_contour():
    cost = {"phys": 0.6, "affect": 0.1, "cogload": 0.9}
    # phys headroom 0.5 → margin 0.1; cogload headroom 0.5 → margin 0.4
    ok, blk = can_take_task(cost, {"phys": 0.5, "affect": 0.0, "cogload": 0.5})
    assert ok is False
    assert blk == "cogload"


def test_can_take_task_protect_regime_is_stricter():
    cost = {"phys": 0.0, "affect": 0.0, "cogload": 0.4}
    pressure = {"phys": 0.0, "affect": 0.0, "cogload": 0.3}
    # FLOW: headroom (1−0.3)×1.0 = 0.7 → 0.4 fits
    assert can_take_task(cost, pressure, "FLOW") == (True, None)
    # PROTECT: headroom (1−0.3)×0.5 = 0.35 → 0.4 blocks
    assert can_take_task(cost, pressure, "PROTECT") == (False, "cogload")


def test_can_take_task_unknown_regime_full_headroom():
    cost = {"phys": 0.0, "affect": 0.0, "cogload": 0.9}
    assert can_take_task(cost, {"cogload": 0.0}, "BOGUS") == (True, None)


# ── capacity_pressure projection ──────────────────────────────────────────


def _posteriors(**means):
    return {name: SimpleNamespace(mean=m) for name, m in means.items()}


def test_capacity_pressure_keys():
    assert set(capacity_pressure(_posteriors()).keys()) == {
        "phys", "affect", "cogload",
    }


def test_capacity_pressure_phys_from_burnout_without_hrv():
    assert capacity_pressure(_posteriors(burnout=0.8))["phys"] == 0.8


def test_capacity_pressure_phys_blends_hrv():
    # burnout 0.4, hrv 0.2 → 0.5×0.4 + 0.5×(1−0.2) = 0.6
    out = capacity_pressure(_posteriors(burnout=0.4), hrv_coherence=0.2)
    assert out["phys"] == pytest.approx(0.6)


def test_capacity_pressure_affect_low_when_axes_high():
    out = capacity_pressure(_posteriors(valence=1.0, hyst=1.0, gain=1.0))
    assert out["affect"] == 0.0


def test_capacity_pressure_affect_high_when_axes_low():
    out = capacity_pressure(_posteriors(valence=0.0, hyst=0.0, gain=0.0))
    assert out["affect"] == 1.0


def test_capacity_pressure_cogload_worst_of_residue_and_system2():
    a = capacity_pressure(_posteriors(), focus_residue=0.6, cognition_pressure=0.2)
    assert a["cogload"] == 0.6
    b = capacity_pressure(_posteriors(), focus_residue=0.1, cognition_pressure=0.9)
    assert b["cogload"] == 0.9


def test_capacity_pressure_missing_posteriors_use_defaults():
    # burnout default 0.0, valence/hyst/gain default 0.5
    out = capacity_pressure({})
    assert out["phys"] == 0.0
    assert out["affect"] == pytest.approx(0.5)
    assert out["cogload"] == 0.0


# ── add_goal Power-vector extension ───────────────────────────────────────


def test_add_goal_seeds_default_power_vector():
    g = ActionGraph()
    extras = g.get_node(add_goal(g, "написать главу")).extras
    assert extras["V"] == DEFAULT_V
    assert extras["U"] == DEFAULT_U
    assert extras["interest"] == DEFAULT_INTEREST
    assert extras["contours"] == DEFAULT_CONTOURS


def test_add_goal_accepts_explicit_power_vector():
    g = ActionGraph()
    gid = add_goal(
        g, "марафон", v=1.0, u=0.2, interest=0.9,
        contours={"phys": 0.8, "affect": 0.1, "cogload": 0.1},
    )
    extras = g.get_node(gid).extras
    assert extras["V"] == 1.0
    assert extras["contours"]["phys"] == 0.8


def test_add_goal_normalizes_contours():
    g = ActionGraph()
    contours = g.get_node(
        add_goal(g, "task", contours={"phys": 2.0}),
    ).extras["contours"]
    assert contours["phys"] == 1.0
    assert set(contours.keys()) == {"phys", "affect", "cogload"}


def test_add_goal_power_vector_round_trips_through_estimate():
    g = ActionGraph()
    gid = add_goal(g, "task", v=0.8, u=0.6, interest=0.3)
    assert estimate_task_cost(g.get_node(gid)) == power_cost(
        0.8, 0.6, 0.3, DEFAULT_CONTOURS,
    )


# ── complete_goal records realized cost ───────────────────────────────────


def test_complete_goal_records_realized_cost():
    g = ActionGraph()
    gid = add_goal(g, "task", v=0.8, u=0.6, interest=0.3)
    complete_goal(g, gid)  # no substrate — pure path still records cost
    node = g.get_node(gid)
    assert node.extras["realized_cost"] == estimate_task_cost(node)


# ── Runtime wiring ────────────────────────────────────────────────────────


def test_capacity_pressure_method_returns_three_contours():
    rt = Runtime()
    out = rt._capacity_pressure()
    assert set(out.keys()) == {"phys", "affect", "cogload"}


def test_capacity_pressure_method_reflects_focus_residue():
    rt = Runtime()
    rt.focus_residue.value = 0.7
    assert rt._capacity_pressure()["cogload"] >= 0.7


def test_task_capacity_check_returns_shape():
    rt = Runtime()
    gid = add_goal(rt.graph, "написать раздел")
    check = rt.task_capacity_check(gid)
    # strain + bucket added 2026-05-15 (V1 task_state_match.py port)
    assert set(check.keys()) == {
        "ok", "blocking_contour", "cost", "pressure", "sync_regime",
        "strain", "bucket",
    }
    assert check["cost"] == estimate_task_cost(rt.graph.get_node(gid))
    # strain has the expected sub-shape; bucket is a coarse category
    assert set(check["strain"].keys()) == {"warn", "severity", "reasons"}
    assert check["bucket"] in {"green", "yellow", "red"}


def test_task_capacity_check_rejects_non_goal():
    rt = Runtime()
    nid = rt.graph.add_node("обычная мысль", node_type="thought")
    assert rt.task_capacity_check(nid)["ok"] is False
    assert rt.task_capacity_check(9999)["ok"] is False


def test_task_capacity_check_blocks_under_high_residue():
    rt = Runtime()
    rt.focus_residue.value = 0.95  # cogload pressure pinned high
    gid = add_goal(rt.graph, "глубокая задача")  # default contours: cogload 0.5
    check = rt.task_capacity_check(gid)
    assert check["ok"] is False
    assert check["blocking_contour"] == "cogload"


def test_complete_goal_bumps_focus_residue():
    rt = Runtime()
    gid = add_goal(rt.graph, "task")
    before = rt.focus_residue.value
    assert rt.complete_goal(gid) is True
    assert rt.focus_residue.value > before


def test_state_snapshot_includes_capacity_pressure():
    rt = Runtime()
    snap = rt.state_snapshot()
    assert set(snap["capacity_pressure"].keys()) == {
        "phys", "affect", "cogload",
    }


# ── /api/goals Power endpoints ────────────────────────────────────────────


@pytest.fixture
def client():
    import api.app as api_app
    from api.app import app
    api_app._runtime = None
    with app.test_client() as c:
        yield c
    api_app._runtime = None


def test_api_goals_add_accepts_power_vector(client):
    r = client.post("/api/goals", json={
        "text": "марафон", "v": 1.0, "u": 0.2, "interest": 0.9,
        "contours": {"phys": 0.8, "affect": 0.1, "cogload": 0.1},
    })
    assert r.status_code == 200
    gid = r.get_json()["goal_id"]
    goal = next(
        g for g in client.get("/api/goals").get_json()["goals"]
        if g["id"] == gid
    )
    assert goal["V"] == 1.0
    assert goal["contours"]["phys"] == 0.8


def test_api_goals_list_includes_cost(client):
    client.post("/api/goals", json={"text": "написать главу"})
    goal = client.get("/api/goals").get_json()["goals"][0]
    assert set(goal["cost"].keys()) == {"phys", "affect", "cogload"}


def test_api_goals_list_active_goal_has_capacity(client):
    client.post("/api/goals", json={"text": "активная цель"})
    goal = client.get("/api/goals").get_json()["goals"][0]
    assert set(goal["capacity"].keys()) == {
        "ok", "blocking_contour", "cost", "pressure", "sync_regime",
        "strain", "bucket",
    }
