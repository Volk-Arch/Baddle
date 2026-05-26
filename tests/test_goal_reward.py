"""Goal outcome reward is RPE-scaled (Schultz/Montague): the posterior nudge is
∝ the prediction error (outcome − prior belief), not a fixed 0.65/0.35 target."""
import pytest

from memory.graph import ActionGraph
from process.goals import _apply_substrate_delta, add_goal, complete_goal, miss_goal


class _FakePost:
    def __init__(self):
        self.absorbed = []

    def absorb(self, t):
        self.absorbed.append(float(t))


class _FakeSub:
    def __init__(self):
        self.posteriors = {"valence": _FakePost(), "agency": _FakePost()}


def test_rpe_maps_target_around_neutral():
    # axis_target (0.65) is the reward at MAX surprise; an expected outcome → ~neutral.
    sub = _FakeSub()
    _apply_substrate_delta(sub, {"valence": 0.65}, rpe=1.0)
    assert sub.posteriors["valence"].absorbed[-1] == pytest.approx(0.65)
    _apply_substrate_delta(sub, {"valence": 0.65}, rpe=0.0)      # expected → no lift
    assert sub.posteriors["valence"].absorbed[-1] == pytest.approx(0.5)
    _apply_substrate_delta(sub, {"valence": 0.65}, rpe=-1.0)     # max negative surprise
    assert sub.posteriors["valence"].absorbed[-1] == pytest.approx(0.35)


def test_doubted_completion_rewards_more_than_expected():
    g = ActionGraph()
    sub_d, sub_c = _FakeSub(), _FakeSub()
    doubted = add_goal(g, "d", alpha=1.0, beta=9.0)     # prior belief 0.1
    confident = add_goal(g, "c", alpha=9.0, beta=1.0)   # prior belief 0.9
    complete_goal(g, doubted, substrate=sub_d)
    complete_goal(g, confident, substrate=sub_c)
    # Completing a doubted goal is the bigger surprise → stronger valence lift.
    assert (sub_d.posteriors["valence"].absorbed[-1]
            > sub_c.posteriors["valence"].absorbed[-1])


def test_missing_an_expected_goal_dips_valence():
    g = ActionGraph()
    sub = _FakeSub()
    expected = add_goal(g, "e", alpha=9.0, beta=1.0)    # prior belief 0.9 (sure thing)
    miss_goal(g, expected, substrate=sub)
    # outcome 0 vs a high belief → strongly negative rpe → valence target below neutral.
    assert sub.posteriors["valence"].absorbed[-1] < 0.5
