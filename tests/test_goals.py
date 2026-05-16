"""Goals predictive primitive tests."""

from __future__ import annotations

import time

import numpy as np

from core.soul import Substrate
from core.state_vector import StateVector
from memory.graph import ActionGraph
from process.goals import (
    DEFAULT_ALPHA,
    DEFAULT_BETA,
    add_goal,
    apply_outcome_hebbian,
    check_deadlines,
    complete_goal,
    get_goal,
    goal_belief,
    goal_stats,
    list_goals,
    miss_goal,
)


# ── add / list / get ──────────────────────────────────────────────────────


def test_add_goal_creates_node_with_prior():
    g = ActionGraph()
    gid = add_goal(g, "ship release")
    n = get_goal(g, gid)
    assert n is not None
    assert n.text == "ship release"
    assert n.type == "goal"
    assert n.extras["status"] == "active"
    assert n.extras["alpha"] == DEFAULT_ALPHA
    assert n.extras["beta"] == DEFAULT_BETA


def test_add_goal_with_deadline_and_custom_delta():
    g = ActionGraph()
    custom = {"valence": 0.8, "burnout": 0.3}
    gid = add_goal(g, "deep work", deadline_ts=1700_000_000.0,
                    completion_delta=custom)
    n = get_goal(g, gid)
    assert n.extras["deadline_ts"] == 1700_000_000.0
    assert n.extras["completion_delta"] == custom


def test_list_goals_filters_by_status():
    g = ActionGraph()
    g1 = add_goal(g, "a")
    g2 = add_goal(g, "b")
    g3 = add_goal(g, "c")
    complete_goal(g, g1)
    miss_goal(g, g2)
    actives = list_goals(g, status="active")
    dones = list_goals(g, status="done")
    misseds = list_goals(g, status="missed")
    assert [n.id for n in actives] == [g3]
    assert [n.id for n in dones] == [g1]
    assert [n.id for n in misseds] == [g2]


def test_list_goals_skips_deleted():
    g = ActionGraph()
    gid = add_goal(g, "a")
    g.nodes[gid].scope = "deleted"
    assert list_goals(g) == []


# ── complete_goal ─────────────────────────────────────────────────────────


def test_complete_goal_increments_alpha():
    g = ActionGraph()
    gid = add_goal(g, "task")
    initial = get_goal(g, gid).extras["alpha"]
    ok = complete_goal(g, gid)
    assert ok is True
    assert get_goal(g, gid).extras["alpha"] == initial + 1.0
    assert get_goal(g, gid).extras["status"] == "done"


def test_complete_goal_returns_false_when_already_done():
    g = ActionGraph()
    gid = add_goal(g, "task")
    assert complete_goal(g, gid) is True
    assert complete_goal(g, gid) is False  # second call no-op


def test_complete_goal_returns_false_for_unknown_id():
    g = ActionGraph()
    assert complete_goal(g, 9999) is False


def test_complete_goal_applies_substrate_delta():
    """Completion nudges valence + agency posteriors toward delta targets."""
    g = ActionGraph()
    substrate = Substrate.fresh()
    initial_valence = substrate.posteriors["valence"].mean
    initial_agency = substrate.posteriors["agency"].mean
    gid = add_goal(g, "task")
    complete_goal(g, gid, substrate=substrate)
    # Default delta has valence=0.65, agency=0.65 — both rise (priors near 0.5)
    assert substrate.posteriors["valence"].mean > initial_valence
    assert substrate.posteriors["agency"].mean > initial_agency
    assert substrate.posteriors["valence"].evidence_count >= 1


def test_complete_goal_no_substrate_ok():
    """Completion без substrate just updates goal extras."""
    g = ActionGraph()
    gid = add_goal(g, "task")
    ok = complete_goal(g, gid, substrate=None)
    assert ok is True


# ── miss_goal ─────────────────────────────────────────────────────────────


def test_miss_goal_increments_beta():
    g = ActionGraph()
    gid = add_goal(g, "task")
    initial = get_goal(g, gid).extras["beta"]
    miss_goal(g, gid)
    assert get_goal(g, gid).extras["beta"] == initial + 1.0
    assert get_goal(g, gid).extras["status"] == "missed"


def test_miss_goal_applies_negative_delta():
    """Miss inverts delta — valence/agency dip below initial."""
    g = ActionGraph()
    substrate = Substrate.fresh()
    initial_valence = substrate.posteriors["valence"].mean
    gid = add_goal(g, "task")
    miss_goal(g, gid, substrate=substrate)
    # Inverted delta: 1 - 0.65 = 0.35 target → valence drops below 0.5 prior
    assert substrate.posteriors["valence"].mean < initial_valence


def test_miss_goal_after_complete_returns_false():
    g = ActionGraph()
    gid = add_goal(g, "task")
    complete_goal(g, gid)
    assert miss_goal(g, gid) is False


# ── check_deadlines ──────────────────────────────────────────────────────


def test_check_deadlines_misses_past_goals():
    g = ActionGraph()
    past = time.time() - 1000.0
    future = time.time() + 1000.0
    gid_past = add_goal(g, "expired", deadline_ts=past)
    gid_future = add_goal(g, "still alive", deadline_ts=future)
    gid_none = add_goal(g, "no deadline")
    missed_ids = check_deadlines(g)
    assert missed_ids == [gid_past]
    assert get_goal(g, gid_past).extras["status"] == "missed"
    assert get_goal(g, gid_future).extras["status"] == "active"
    assert get_goal(g, gid_none).extras["status"] == "active"


def test_check_deadlines_applies_substrate_delta_on_miss():
    g = ActionGraph()
    substrate = Substrate.fresh()
    initial = substrate.posteriors["valence"].mean
    add_goal(g, "expired", deadline_ts=time.time() - 1000.0)
    check_deadlines(g, substrate=substrate)
    assert substrate.posteriors["valence"].mean < initial


def test_check_deadlines_idempotent_after_miss():
    g = ActionGraph()
    add_goal(g, "expired", deadline_ts=time.time() - 1000.0)
    first = check_deadlines(g)
    second = check_deadlines(g)
    assert len(first) == 1
    assert second == []


def test_check_deadlines_accepts_explicit_now_ts():
    g = ActionGraph()
    gid = add_goal(g, "future", deadline_ts=2000.0)
    # Now passed explicitly past deadline
    missed = check_deadlines(g, now_ts=3000.0)
    assert missed == [gid]


# ── goal_belief / goal_stats ─────────────────────────────────────────────


def test_goal_belief_default_prior_mean_near_half():
    g = ActionGraph()
    gid = add_goal(g, "task")
    belief = goal_belief(get_goal(g, gid))
    assert 0.4 < belief["mean"] < 0.6
    assert belief["ci_lower"] < belief["mean"] < belief["ci_upper"]


def test_goal_belief_rises_after_complete():
    g = ActionGraph()
    gid = add_goal(g, "task")
    initial = goal_belief(get_goal(g, gid))["mean"]
    complete_goal(g, gid)
    final = goal_belief(get_goal(g, gid))["mean"]
    assert final > initial


def test_goal_belief_falls_after_miss():
    g = ActionGraph()
    gid = add_goal(g, "task")
    initial = goal_belief(get_goal(g, gid))["mean"]
    miss_goal(g, gid)
    final = goal_belief(get_goal(g, gid))["mean"]
    assert final < initial


def test_goal_stats_summary():
    g = ActionGraph()
    g1 = add_goal(g, "a")
    g2 = add_goal(g, "b")
    g3 = add_goal(g, "c")
    add_goal(g, "d")  # remains active
    complete_goal(g, g1)
    complete_goal(g, g2)
    miss_goal(g, g3)
    s = goal_stats(g)
    assert s["total"] == 4
    assert s["by_status"]["active"] == 1
    assert s["by_status"]["done"] == 2
    assert s["by_status"]["missed"] == 1
    # 2 done / 3 settled = 0.667
    assert abs(s["completion_rate"] - 0.667) < 0.01


def test_goal_stats_empty_graph():
    g = ActionGraph()
    s = goal_stats(g)
    assert s["total"] == 0
    assert s["completion_rate"] == 0.0
    assert s["mean_active_confidence"] == 0.5


# ── Layer 4 outcome-attributed Hebbian ─────────────────────────────────────


def _make_state_off_baseline() -> StateVector:
    """State с chem axes pushed away от 0.5 baseline so mean-centered
    Hebbian has non-zero update direction."""
    return StateVector(
        chem=np.array([0.8, 0.3, 0.7, 0.4, 0.6]),
        aux=np.array([0.2, 0.8, 0.5]),
        body=np.zeros(3),
    )


def test_complete_goal_applies_outcome_hebbian():
    """complete_goal(..., state=...) updates substrate.couplings.w."""
    g = ActionGraph()
    substrate = Substrate.fresh()
    initial_w = substrate.couplings.w.copy()
    gid = add_goal(g, "task")
    state = _make_state_off_baseline()
    complete_goal(g, gid, substrate=substrate, state=state)
    assert not np.allclose(substrate.couplings.w, initial_w), (
        "couplings should shift after outcome Hebbian"
    )


def test_complete_goal_no_hebbian_without_state():
    """Legacy callers without state — couplings untouched (back-compat)."""
    g = ActionGraph()
    substrate = Substrate.fresh()
    initial_w = substrate.couplings.w.copy()
    gid = add_goal(g, "task")
    complete_goal(g, gid, substrate=substrate)  # no state arg
    assert np.allclose(substrate.couplings.w, initial_w), (
        "couplings should NOT change без state arg"
    )


def test_miss_goal_no_outcome_hebbian():
    """Per spec: miss MUST NOT apply Hebbian (don't reinforce failure)."""
    g = ActionGraph()
    substrate = Substrate.fresh()
    initial_w = substrate.couplings.w.copy()
    gid = add_goal(g, "task")
    miss_goal(g, gid, substrate=substrate)
    assert np.allclose(substrate.couplings.w, initial_w), (
        "miss must not reinforce failure pattern via Hebbian"
    )


def test_apply_outcome_hebbian_clamps_couplings():
    """Hebbian update keeps weights within [-1, 1] + diagonal zero."""
    substrate = Substrate.fresh()
    state = _make_state_off_baseline()
    # Apply with absurdly high lr to push toward clamp
    apply_outcome_hebbian(substrate, state, lr=10.0)
    assert substrate.couplings.w.max() <= 1.0
    assert substrate.couplings.w.min() >= -1.0
    np.testing.assert_array_equal(
        np.diag(substrate.couplings.w),
        np.zeros(substrate.couplings.w.shape[0]),
    )


def test_apply_outcome_hebbian_noop_without_substrate():
    """No-op when substrate or state missing — safe fallback."""
    state = _make_state_off_baseline()
    apply_outcome_hebbian(None, state)  # no exception
    apply_outcome_hebbian(Substrate.fresh(), None)  # no exception
