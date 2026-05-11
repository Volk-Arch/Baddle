"""End-to-end wave cycle test — exercises все substrate primitives как единое
целое, документирует full helper loop.

Cycle walked:
1. TimeWaves drive intrinsic phase channels
2. State settles в landscape (Langevin + Kuramoto)
3. WaveObserver emits focus / dissonance / recall events
4. PhaseMemory stores snapshots; recall on similarity match
5. Generator tracks PE → counter_wave + novelty signals
6. CounterWaveLayer applies bias offset на most-deviated axis
7. PhaseDynamics.perturb_K randomizes coupling on novelty signal
8. Chat round → graph node + posterior nudge via feedback
9. Substrate hook on task complete → agency/valence nudge
10. P8 Briefing aggregates activity → LLM summary node
"""

import numpy as np
import pytest

from api.app import app
import api.app as api_app
from api.runtime import Runtime
from core.phase_dynamics import distinctness, kuramoto_order_parameter
from core.phase_memory import PhaseMemory
from core.state_vector import StateVector
from core.wave_observer import WaveObserver
from process.dispatcher import Signal
from process.generator import Generator


class _FakeGateway:
    def __init__(self, responses):
        self._responses = list(responses)

    def chat(self, user_message, substrate, state, **kwargs):
        return self._responses.pop(0) if self._responses else "(stub response)"

    def chat_and_record(self, user_message, substrate, state, graph, text_encoder, **kwargs):
        user_nid = text_encoder.to_graph_node(
            graph, user_message, node_type="user_message", topic="chat",
        )
        response = self.chat(user_message, substrate, state)
        response_nid = text_encoder.to_graph_node(
            graph, response, node_type="baddle_response", topic="chat",
        )
        graph.add_edge(user_nid, response_nid, "followed_by")
        return user_nid, response_nid, response


# ── 1. TimeWaves: intrinsic oscillators ──────────────────────────────


def test_timewaves_supply_three_phase_channels():
    """V1 had circadian/ultradian/infradian биологические ритмы. V2 mirror."""
    rt = Runtime()
    phases = rt.substrate.timewaves.phases()
    assert phases.shape == (3,)
    # All phases в [0, 2π)
    assert np.all((phases >= 0) & (phases < 2 * np.pi))


def test_timewaves_advance_with_ticks():
    rt = Runtime()
    initial = rt.substrate.timewaves.t_seconds
    rt.tick(20)
    assert rt.substrate.timewaves.t_seconds > initial


# ── 2-3. Phase memory + WaveObserver: storage, recall, focus, dissonance


def test_phase_memory_records_and_retrieves_pattern():
    """Stored phase pattern recall'ится при близкой phase configuration."""
    memory = PhaseMemory(max_size=100)
    pattern = np.array([1.0, 2.0, 0.5])
    memory.add(pattern, ts=0.0, context={"label": "test"})

    # Identical query → similarity 1.0
    results = memory.retrieve(pattern, min_similarity=0.95)
    assert len(results) == 1
    assert results[0][1] > 0.99
    assert results[0][2].context["label"] == "test"


def test_phase_memory_min_age_filter():
    """min_age_seconds skips «just now» snapshots."""
    memory = PhaseMemory()
    pattern = np.array([1.0, 2.0])
    memory.add(pattern, ts=0.0)
    # Query 30s later, requesting min_age=60s → no recall (too fresh)
    results = memory.retrieve(pattern, min_age_seconds=60.0, now=30.0)
    assert results == []
    # Same query, 90s later → recall fires
    results = memory.retrieve(pattern, min_age_seconds=60.0, now=90.0)
    assert len(results) == 1


def test_wave_observer_emits_focus_on_sustained_high_coherence():
    """Стоячая волна — sustained high coherence для N consecutive ticks."""
    memory = PhaseMemory()
    obs = WaveObserver(
        focus_threshold=0.85, focus_persist_count=3,
        memory=memory, recall_min_similarity=0.99,
    )
    aligned_phases = np.full(5, 1.0)  # all identical → R = 1.0
    events_all = []
    for tick in range(10):
        events_all.extend(obs.observe(aligned_phases, ts=float(tick)))
    focus_events = [e for e in events_all if e.kind == "focus"]
    assert len(focus_events) >= 1
    assert focus_events[0].coherence > 0.99


def test_wave_observer_emits_dissonance_on_coherence_drop():
    obs = WaveObserver(
        dissonance_drop_threshold=0.3,
        window_size=5,
        memory=None, record_to_memory=False,
    )
    # First 5 ticks с aligned phases → high coherence
    aligned = np.full(4, 1.0)
    for t in range(5):
        obs.observe(aligned, ts=float(t))
    # Then scatter phases → coherence drops
    scattered = np.array([0.0, np.pi / 2, np.pi, 3 * np.pi / 2])
    events = []
    for t in range(5, 10):
        events.extend(obs.observe(scattered, ts=float(t)))
    diss_events = [e for e in events if e.kind == "dissonance"]
    assert len(diss_events) >= 1


def test_wave_observer_emits_recall_on_pattern_match():
    """Воспроизведение — current phases match stored snapshot (similarity >
    threshold) + min_age elapsed."""
    memory = PhaseMemory()
    obs = WaveObserver(
        memory=memory,
        recall_min_similarity=0.95,
        recall_min_age_seconds=1.0,
        record_to_memory=True,
    )
    pattern = np.array([0.5, 1.5, 2.5])
    obs.observe(pattern, ts=0.0)  # records snapshot
    # Run other patterns в between
    for t in range(1, 5):
        obs.observe(np.array([float(t), float(t + 1), float(t + 2)]), ts=float(t))
    # Replay pattern after age threshold
    events = obs.observe(pattern, ts=10.0)
    recall_events = [e for e in events if e.kind == "recall"]
    assert len(recall_events) >= 1
    assert recall_events[0].context["similarity"] > 0.95


# ── 4. Generator: PE → counter_wave + novelty signals ────────────────


def test_generator_emits_counter_wave_on_sustained_pe():
    """PE > threshold для N consecutive ticks → counter_wave Signal."""
    g = Generator(
        sustained_pe_threshold=0.3, sustained_pe_min_ticks=5,
        cooldown_seconds=0.0,
    )
    interventions = []
    for i in range(10):
        interventions.extend(g.update(pe_magnitude=0.6, ts=float(i)))
    cw = [s for s in interventions if s.kind == "counter_wave"]
    assert len(cw) >= 1
    assert cw[0].source == "generator"


def test_generator_emits_novelty_on_pe_plateau():
    """PE variance < threshold для N ticks → novelty Signal."""
    g = Generator(
        sustained_pe_threshold=2.0, sustained_pe_min_ticks=1000,  # disable cw
        stuck_variance_threshold=0.001, stuck_min_ticks=10,
        novelty_cooldown_seconds=0.0,
    )
    interventions = []
    for i in range(20):
        interventions.extend(g.update(pe_magnitude=0.3, ts=float(i)))
    nov = [s for s in interventions if s.kind == "novelty"]
    assert len(nov) >= 1


# ── 5. CounterWaveLayer: bias offset on most-deviated axis ──────────


def test_counter_wave_applies_bias_offset_on_signal():
    """Counter_wave Signal → bias offset opposite max-deviated axis."""
    rt = Runtime()
    # Manually deviate valence posterior from prior
    rt.substrate.posteriors["valence"].mean = 0.9
    signal = Signal(kind="counter_wave", ts=0.0, urgency=0.5)
    axis_idx = rt.counter_wave.apply_signal(signal, rt.substrate)
    assert axis_idx is not None
    # Bias offset should now be non-zero для axis_idx
    offset = rt.counter_wave.bias_offset()
    assert abs(offset[axis_idx]) > 0


def test_phase_K_perturb_changes_matrix_on_novelty():
    """G8 — PhaseDynamics.perturb_K should change K в response к novelty."""
    rt = Runtime()
    K_before = rt.substrate.phase_dynamics.K.copy()
    rt.substrate.phase_dynamics.perturb_K(magnitude=0.2,
                                           rng=np.random.default_rng(7))
    K_after = rt.substrate.phase_dynamics.K
    assert not np.allclose(K_before, K_after)


# ── 6. Chat + substrate hook end-to-end ─────────────────────────────


def test_chat_round_adds_graph_nodes_and_marks_origin():
    rt = Runtime()
    rt.llm_gateway = _FakeGateway(["Привет! Я слышу тебя."])
    rt._mark_origin("init")
    response, snap, nid = rt.chat("Test message")
    assert response == "Привет! Я слышу тебя."
    assert nid is not None
    assert rt.graph.get_node(nid).type == "baddle_response"
    assert snap["origin"] == "user_input"


def test_chat_feedback_updates_node_and_valence():
    rt = Runtime()
    nid = rt.graph.add_node(
        "test resp", node_type="baddle_response", topic="chat",
    )
    valence_before = rt.substrate.posteriors["valence"].mean
    result = rt.submit_chat_feedback(nid, "positive")
    assert result["ok"]
    assert rt.substrate.posteriors["valence"].mean > valence_before


def test_task_complete_nudges_agency_and_valence_posteriors():
    """Substrate hook — task completion → posterior nudge."""
    rt = Runtime()
    from process.tasks import add_task
    tid = add_task(rt.graph, "test task")
    agency_before = rt.substrate.posteriors["agency"].mean
    ok = rt.complete_task_with_substrate_hook(tid)
    assert ok
    assert rt.substrate.posteriors["agency"].mean > agency_before
    assert rt.substrate.posteriors["agency"].evidence_count == 1


# ── 7. P8 Briefing — full activity → LLM summary ────────────────────


def test_briefing_with_full_activity_creates_node():
    """End-to-end: tasks/goals/thoughts/chat → briefing summarizes."""
    rt = Runtime()
    rt.llm_gateway = _FakeGateway([
        "Утро началось спокойно. Закрыто 1 задача и 1 цель."
    ])
    from process.goals import add_goal, complete_goal
    from process.tasks import add_task, complete_task
    gid = add_goal(rt.graph, "ship release")
    tid = add_task(rt.graph, "draft outline")
    complete_task(rt.graph, tid)
    complete_goal(rt.graph, gid)
    rt.graph.add_node("autonomous probe", node_type="scout_seed", topic="scout")

    nid = rt.briefing(kind="morning")
    assert nid is not None
    n = rt.graph.get_node(nid)
    assert n.type == "briefing"
    assert n.extras["kind"] == "morning"
    cs = n.extras["context_summary"]
    assert cs["completed_tasks"] >= 1
    assert cs["completed_goals"] >= 1
    assert cs["autonomous_thoughts"] >= 1


# ── 8. Full cycle smoke — runs all phases в single tick chain ────────


def test_full_cycle_smoke():
    """Smoke: 100 ticks → substrate settles, PhaseMemory accumulates,
    distinctness/coherence available, all state_snapshot fields populated."""
    rt = Runtime()
    rt.llm_gateway = _FakeGateway([])  # avoid network

    # Capture initial
    snap0 = rt.state_snapshot()
    F_field_initial = snap0.get("posteriors", {}).get("valence", {}).get("mean")

    # Run 100 integrated ticks (predict + step + Generator + Dispatcher + DMN)
    rt.tick(100)

    snap1 = rt.state_snapshot()

    # 8.1 — State evolved
    assert snap1["tick"] == 100
    assert snap1["ts"] > 0

    # 8.2 — Wave metrics computable (no NaN)
    assert isinstance(snap1["coherence_R"], float)
    assert isinstance(snap1["distinctness"], float)
    assert 0.0 <= snap1["coherence_R"] <= 1.0

    # 8.3 — TimeWaves advanced
    assert rt.substrate.timewaves.t_seconds > 0

    # 8.4 — Chips populated (categorical state)
    assert snap1["named_state"] in {
        "flow", "focus", "stable", "explore",
        "overload", "apathy", "burnout", "insight",
    }
    assert snap1["activity_zone"] in {"rest", "light", "active", "intense"}
    assert "-" in snap1["horizon"] or snap1["horizon"] == "neutral"
    assert snap1["origin"] in {
        "init", "user_input", "sensor", "hrv", "autonomous", "feedback", "decay",
    }

    # 8.5 — Phase substrate (Kuramoto K) learned via Hebbian over 100 ticks
    K = rt.substrate.phase_dynamics.K
    assert np.any(np.abs(K) > 0.001)  # not all-zero

    # 8.6 — Couplings learned via Hebbian
    w_changed = np.abs(rt.substrate.couplings.w).sum()
    assert w_changed > 0

    # 8.7 — PE history accumulated (Generator tracking)
    assert len(rt.generator.pe_history()) > 0


# ── Pytest fixtures (Flask client for HTTP smoke) ───────────────────


@pytest.fixture
def client():
    api_app._runtime = None
    with app.test_client() as c:
        yield c
    api_app._runtime = None


def test_http_state_snapshot_has_all_fields(client):
    """HTTP endpoint exposes all metrics needed by UI."""
    r = client.get("/api/state")
    d = r.get_json()
    required = (
        "tick", "ts", "chem", "aux", "body", "balance",
        "named_state", "activity_zone", "origin", "horizon",
        "coherence_R", "distinctness", "flavor", "posteriors",
        "recent_events", "recent_interventions", "graph_nodes",
        "phase_memory", "dispatcher_signals", "counter_wave_active",
        "hrv_sim_enabled", "hrv_buffer", "dmn",
    )
    for key in required:
        assert key in d, f"missing key: {key}"


def test_http_metrics_aggregates_posteriors_and_stats(client):
    r = client.get("/api/metrics")
    d = r.get_json()
    assert "sync_error" in d
    assert "posteriors" in d
    assert "goals" in d
    assert "tasks_by_status" in d
    assert "interventions_by_kind" in d


def test_http_couplings_returns_matrices(client):
    r = client.get("/api/couplings")
    d = r.get_json()
    assert "w" in d
    assert "K" in d
    assert len(d["w"]) == StateVector.n_units()
    assert len(d["K"]) == 3  # 3 body phases
