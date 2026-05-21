"""Self-goal loop — character / attention coupling / set / resolve.

Stub runtime (no sentence-transformer) but a REAL ActionGraph so add_goal /
list_goals / complete_goal / miss_goal exercise the true graph path.
"""

import time as _time

import process.self_goals as sg
from memory.graph import ActionGraph
from process.goals import list_goals
from process.tasks import ORIGIN_SUBSTRATE


# ── Stubs ──────────────────────────────────────────────────────────────────


class _State:
    def __init__(self, chem=None):
        # chem all 1.0 → balance (g·a·p)/(h·d) = 1.0 → balance_off = 0.
        self.chem = chem if chem is not None else [1.0, 1.0, 1.0, 1.0, 1.0]
        self.units = None


class _Sub:
    def __init__(self, valence=0.1, energy=0.7, assertiveness=0.5):
        self.valence = valence
        self.energy = energy
        self.assertiveness = assertiveness
        self.posteriors = {}   # empty → _apply_substrate_delta is a no-op
        self.couplings = None  # None → apply_outcome_hebbian is a no-op


class _Loop:
    def __init__(self, chem=None):
        self.ts = 1000.0
        self.state = _State(chem)


class _RT:
    def __init__(self, valence=0.1, energy=0.7, origin_window=None,
                 last_user_ts=None, chem=None, assertiveness=0.5, pressure=None):
        self.graph = ActionGraph()
        self.substrate = _Sub(valence, energy, assertiveness)
        self.loop = _Loop(chem)
        self._origin_window = origin_window
        self._last_user_activity_ts = (
            last_user_ts if last_user_ts is not None else _time.time()
        )
        self._last_self_goal_ts = 0.0
        self._last_user_action_ts = 0.0
        self._pressure = pressure or {"phys": 0.0, "affect": 0.0, "cogload": 0.0}
        self.events = []

    def _emit_event(self, kind, payload):
        self.events.append((kind, payload))

    def _smoothed_capacity_pressure(self):
        return self._pressure

    def stage_draft(self, content, kind="observation_suggestion", reason="",
                    confidence=0.5):
        from memory.workspace import stage
        return stage(self.graph, content, kind=kind, reason=reason)


# ── Character (mirror) ─────────────────────────────────────────────────────


def test_character_mirrors_explorer_to_growth():
    rt = _RT(origin_window=["autonomous"] * 70)  # DMN-dominant user
    w = sg.character_weights(rt)
    assert w["source"] == "radar"
    assert w["growth"] > 0.7          # explorer → growth-leaning baddle
    assert w["self_preservation"] < 0.5


def test_character_defaults_cold_start():
    rt = _RT(origin_window=None)       # radar buffer not hot
    w = sg.character_weights(rt)
    assert w["source"] == "default"
    assert w["growth"] == 0.5


# ── Attention coupling ─────────────────────────────────────────────────────


def test_understimulation_cold_start_and_recent_are_zero():
    assert sg.understimulation_level(_RT(last_user_ts=0.0)) == 0.0      # newborn
    assert sg.understimulation_level(_RT(last_user_ts=_time.time())) == 0.0


def test_understimulation_saturates_and_dips_valence():
    rt = _RT(last_user_ts=_time.time() - 100 * 3600)  # 100h alone
    assert sg.understimulation_level(rt) == 1.0
    assert sg.understimulation_offset(rt) < 0          # neglect lowers mood


# ── Set (volition) ─────────────────────────────────────────────────────────


def test_neglect_sets_recovery_goal_attributed_to_neglect():
    rt = _RT(valence=0.1, energy=0.7, last_user_ts=_time.time() - 100 * 3600)
    gid = sg.maybe_set_own_goal(rt)
    assert gid is not None
    active = list_goals(rt.graph, status="active", origin=ORIGIN_SUBSTRATE)
    assert len(active) == 1
    assert active[0].extras["self_goal_kind"] == "recovery"
    assert active[0].extras["attribution"] == "neglect"
    assert rt.events and rt.events[0][0] == "self_goal_set"


def test_cooldown_blocks_second_set():
    rt = _RT(last_user_ts=_time.time() - 100 * 3600)
    assert sg.maybe_set_own_goal(rt) is not None
    assert sg.maybe_set_own_goal(rt) is None  # cooldown


def test_no_goal_when_calm_and_present():
    rt = _RT(valence=0.3, energy=0.8, last_user_ts=_time.time())
    assert sg.maybe_set_own_goal(rt) is None
    assert not list_goals(rt.graph, origin=ORIGIN_SUBSTRATE)


def test_corridor_balance_no_spurious_recovery():
    # balance = 0.5 (chem all 0.5) sits на the corridor edge [0.5,1.5] = healthy.
    # A calm, present, well-rested substrate must NOT set a recovery goal just
    # because balance ≠ 1.0 (cold-start false-positive guard).
    rt = _RT(valence=0.2, energy=0.7, last_user_ts=_time.time(),
             chem=[0.5, 0.5, 0.5, 0.5, 0.5])
    assert sg.maybe_set_own_goal(rt) is None


def test_cap_blocks_when_max_active():
    rt = _RT(last_user_ts=_time.time() - 100 * 3600)
    # Pre-seed cap with substrate goals.
    from process.goals import add_goal
    for _ in range(sg._MAX_ACTIVE_SUBSTRATE_GOALS):
        add_goal(rt.graph, "x", origin=ORIGIN_SUBSTRATE)
    assert sg.maybe_set_own_goal(rt) is None


# ── Resolve (RPE close) ────────────────────────────────────────────────────


def test_neglect_recovery_completes_on_contact():
    # Set by neglect → resolves when CONTACT resumes (the originating drive),
    # not on valence. set ↔ resolve mirror.
    rt = _RT(valence=0.05, energy=0.6, last_user_ts=_time.time() - 100 * 3600)
    gid = sg.maybe_set_own_goal(rt)
    assert gid is not None
    assert rt.graph.get_node(gid).extras["attribution"] == "neglect"
    rt._last_user_activity_ts = _time.time()   # contact resumed → neglect gone
    resolved = sg.maybe_resolve_own_goals(rt)
    assert gid in resolved
    assert rt.graph.get_node(gid).extras["status"] == "done"


def test_depletion_recovery_completes_when_energy_restored():
    # Set by depletion → resolves when ENERGY recovers, not on valence.
    rt = _RT(valence=0.1, energy=0.1, last_user_ts=_time.time())  # present, drained
    gid = sg.maybe_set_own_goal(rt)
    assert gid is not None
    assert rt.graph.get_node(gid).extras["attribution"] == "depletion"
    rt.substrate.energy = 0.7                  # energy restored → drive relieved
    resolved = sg.maybe_resolve_own_goals(rt)
    assert gid in resolved
    assert rt.graph.get_node(gid).extras["status"] == "done"


def test_depletion_recovery_does_not_close_on_valence_alone():
    # The old bug: an energy-set goal closing on valence. Must NOT happen now.
    rt = _RT(valence=0.1, energy=0.1, last_user_ts=_time.time())
    gid = sg.maybe_set_own_goal(rt)
    assert rt.graph.get_node(gid).extras["attribution"] == "depletion"
    rt.substrate.valence = 0.9                 # mood great but STILL drained
    assert gid not in sg.maybe_resolve_own_goals(rt)
    assert rt.graph.get_node(gid).extras["status"] == "active"


def test_recovery_misses_on_deadline_if_still_low():
    rt = _RT(valence=0.0, last_user_ts=_time.time() - 100 * 3600)
    gid = sg.maybe_set_own_goal(rt)
    assert gid is not None
    g = rt.graph.get_node(gid)
    g.extras["deadline_ts"] = _time.time() - 10  # deadline in the past
    rt.substrate.valence = -0.1                   # never recovered
    resolved = sg.maybe_resolve_own_goals(rt)
    assert gid in resolved
    assert rt.graph.get_node(gid).extras["status"] == "missed"


# ── Action over the user's world (assertiveness step 2) ────────────────────

_DEPLETED = {"phys": 0.7, "affect": 0.3, "cogload": 0.1}


def test_act_creates_rest_task_when_depleted_and_assertive():
    rt = _RT(assertiveness=0.7, pressure=_DEPLETED)  # 0.7 → «speak» → firm
    assert sg.maybe_act_for_user(rt) == "created"
    from process.tasks import ORIGIN_USER, list_tasks
    tasks = list_tasks(rt.graph, origin=ORIGIN_USER)
    assert len(tasks) == 1
    assert tasks[0].extras["suggested_by"] == "baddle"
    assert tasks[0].extras["baddle_reason"] == "rest"


def test_act_drafts_at_low_assertiveness():
    rt = _RT(assertiveness=0.4, pressure=_DEPLETED)  # 0.4 → «chip» → soft
    assert sg.maybe_act_for_user(rt) == "drafted"
    from memory.workspace import pending
    assert any(n.type == "rest_suggestion" for n in pending(rt.graph))


def test_act_silent_when_assertiveness_off():
    rt = _RT(assertiveness=0.1, pressure=_DEPLETED)  # < 0.25 → silent
    assert sg.maybe_act_for_user(rt) is None


def test_act_skips_when_not_depleted():
    rt = _RT(assertiveness=0.9, pressure={"phys": 0.2, "affect": 0.1})
    assert sg.maybe_act_for_user(rt) is None


def test_act_cooldown_and_dedup():
    rt = _RT(assertiveness=0.7, pressure=_DEPLETED)
    assert sg.maybe_act_for_user(rt) == "created"
    # cooldown + dedup both block an immediate repeat
    assert sg.maybe_act_for_user(rt) is None


# ── Behaviour bias (self-goals as behaviour drivers) ───────────────────────


def _add_arc(rt, topic="wave dynamics"):
    from process.goals import add_goal
    gid = add_goal(rt.graph, f"explore {topic}", origin=ORIGIN_SUBSTRATE)
    rt.graph.get_node(gid).extras.update(
        {"self_goal_kind": "arc", "arc_topic": topic}
    )
    return gid


def _add_recovery(rt):
    from process.goals import add_goal
    gid = add_goal(rt.graph, "recover", origin=ORIGIN_SUBSTRATE)
    rt.graph.get_node(gid).extras["self_goal_kind"] = "recovery"
    return gid


def test_behaviour_bias_neutral_when_no_goals():
    assert sg.behaviour_bias(_RT()) == {
        "arc_topic": None, "rest": False, "rest_cooldown_factor": 1.0,
    }


def test_behaviour_bias_arc_surfaces_topic():
    rt = _RT()
    _add_arc(rt, "phase resonance")
    b = sg.behaviour_bias(rt)
    assert b["arc_topic"] == "phase resonance"
    assert b["rest"] is False
    assert b["rest_cooldown_factor"] == 1.0


def test_behaviour_bias_recovery_requests_rest():
    rt = _RT()
    _add_recovery(rt)
    b = sg.behaviour_bias(rt)
    assert b["rest"] is True
    assert b["rest_cooldown_factor"] > 1.0      # scouts rarer while recovering
    assert b["arc_topic"] is None


def test_behaviour_bias_arc_and_recovery_compose():
    rt = _RT()
    _add_arc(rt, "x topic")
    _add_recovery(rt)
    b = sg.behaviour_bias(rt)
    assert b["arc_topic"] == "x topic"
    assert b["rest"] is True


def test_behaviour_bias_ignores_resolved_arc():
    rt = _RT()
    gid = _add_arc(rt, "done topic")
    rt.graph.get_node(gid).extras["status"] = "done"   # no longer active
    assert sg.behaviour_bias(rt)["arc_topic"] is None


# ── Self-normalizing drives (no magic scales) ──────────────────────────────


def test_tail_pressure_cold_start_uses_prior():
    # No history → newborn prior: how far below `anchor` over `prior_span`.
    assert abs(sg._tail_pressure(0.0, [], anchor=0.1, prior_span=0.5) - 0.2) < 1e-9
    assert sg._tail_pressure(0.5, [], anchor=0.1, prior_span=0.5) == 0.0  # above


def test_tail_pressure_self_normalizes_when_hot():
    # 120 samples, mean 0.5, std 0.1 → pressure measured in the substrate's OWN
    # sigma, not the fixed prior (which would give 0.4 at value 0.3).
    samples = [0.4, 0.6] * sg._DRIVE_MIN_SAMPLES
    assert sg._tail_pressure(0.3, samples, anchor=0.1, prior_span=0.5) == 1.0  # ~2σ
    assert sg._tail_pressure(0.5, samples, anchor=0.1, prior_span=0.5) == 0.0  # mean
    assert sg._tail_pressure(0.7, samples, anchor=0.1, prior_span=0.5) == 0.0  # above


def test_tail_pressure_above_norm_for_spare():
    # below=False → pressure when ABOVE the norm (growth/spare capacity).
    samples = [0.4, 0.6] * sg._DRIVE_MIN_SAMPLES         # mean 0.5, std 0.1
    f = lambda v: sg._tail_pressure(v, samples, anchor=0.5, prior_span=0.5,
                                    below=False)
    assert f(0.7) == 1.0     # 2σ above → full spare
    assert f(0.5) == 0.0     # at the mean
    assert f(0.3) == 0.0     # below the mean → no spare


# ── On-topic arc progress ──────────────────────────────────────────────────


def test_arc_completes_on_topic_progress():
    rt = _RT()
    gid = _add_arc(rt, "phase resonance")
    for i in range(sg._ARC_PROGRESS_NODES):       # on-topic nodes (biased scout)
        rt.graph.add_node(f"thought {i}", node_type="scout_seed",
                          extras={"arc_pursuit": "phase resonance"})
    resolved = sg.maybe_resolve_own_goals(rt)
    assert gid in resolved
    assert rt.graph.get_node(gid).extras["status"] == "done"


def test_arc_not_complete_with_offtopic_nodes():
    rt = _RT()
    gid = _add_arc(rt, "phase resonance")
    for i in range(sg._ARC_PROGRESS_NODES):       # work on a DIFFERENT topic
        rt.graph.add_node(f"other {i}", node_type="scout_seed",
                          extras={"arc_pursuit": "different topic"})
    assert gid not in sg.maybe_resolve_own_goals(rt)
    assert rt.graph.get_node(gid).extras["status"] == "active"


# ── Lifecycle change-log (Slice 1) ─────────────────────────────────────────


def test_lifecycle_log_filters_and_shapes_newest_first():
    class _R:
        _emitted_events = [
            {"kind": "self_goal_set", "ts": 1.0, "text": "Хочу разобраться: X"},
            {"kind": "wave_search", "ts": 2.0},                # not lifecycle
            {"kind": "user_action", "ts": 3.0, "action": "created", "text": "Отдохни"},
            {"kind": "self_goal_resolved", "ts": 4.0, "outcome": "completed", "text": "X"},
        ]
    log = sg.lifecycle_log(_R(), limit=10)
    assert len(log) == 3                              # wave_search filtered out
    assert log[0]["text"].startswith("закрыл: X")     # newest first
    assert log[0]["icon"] == "✓"
    assert {e["icon"] for e in log} == {"✓", "→", "◊"}


def test_lifecycle_log_respects_limit():
    class _R:
        _emitted_events = [{"kind": "self_goal_set", "ts": float(i), "text": f"g{i}"}
                          for i in range(10)]
    assert len(sg.lifecycle_log(_R(), limit=3)) == 3


def test_lifecycle_log_empty_when_no_buffer():
    class _R:
        pass
    assert sg.lifecycle_log(_R()) == []
