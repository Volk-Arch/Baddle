"""Runtime persistence roundtrip — save/load/auto-load/reset.

Substrate + ActionGraph + loop snapshot bundled в single JSON file.
"""

import json
import time
from pathlib import Path

import numpy as np
import pytest

from api.runtime import Runtime, BUNDLE_VERSION


@pytest.fixture
def bundle_path(tmp_path: Path) -> Path:
    return tmp_path / "baddle.json"


def _fresh_runtime(path: Path | None = None, auto_load: bool = False) -> Runtime:
    """Runtime instance с persistence path (default tmp); LLM gateway gets
    no api_key so autonomic triggers stay quiet."""
    return Runtime(data_path=path, auto_load=auto_load)


# ── Bundle structure ─────────────────────────────────────────────────────


def test_save_creates_bundle_with_expected_sections(bundle_path: Path):
    rt = _fresh_runtime(bundle_path)
    result = rt.save()
    assert result["ok"] is True
    assert result["path"] == str(bundle_path)
    assert result["bytes"] > 0

    data = json.loads(bundle_path.read_text(encoding="utf-8"))
    assert data["version"] == BUNDLE_VERSION
    assert "saved_at" in data
    assert "soul" in data and "version" in data["soul"]
    assert "graph" in data and "nodes" in data["graph"]
    assert "loop" in data
    assert {"ts", "tick_count", "last_seen_ts"} <= set(data["loop"].keys())


def test_save_atomic_no_tmp_leftover(bundle_path: Path):
    rt = _fresh_runtime(bundle_path)
    rt.save()
    leftovers = list(bundle_path.parent.glob("*.tmp"))
    assert leftovers == [], f"Tmp files leftover: {leftovers}"


def test_save_creates_parent_dirs(tmp_path: Path):
    nested = tmp_path / "nested" / "subdir" / "baddle.json"
    rt = _fresh_runtime(nested)
    result = rt.save()
    assert result["ok"] is True
    assert nested.exists()


# ── Roundtrip preservation ───────────────────────────────────────────────


def test_load_restores_substrate_posteriors(bundle_path: Path):
    rt = _fresh_runtime(bundle_path)
    # Mutate substrate state
    rt.substrate.posteriors["gain"].update({"engagement_signal": 0.85})
    rt.substrate.couplings.w[0, 1] = 0.42
    rt.substrate.couplings.w[1, 0] = 0.42
    rt.substrate.phase_dynamics.omega[0] = 0.7
    saved_mean = rt.substrate.posteriors["gain"].mean
    rt.save()

    rt2 = _fresh_runtime(bundle_path)
    res = rt2.load()
    assert res["ok"] is True
    assert rt2.substrate.posteriors["gain"].mean == saved_mean
    assert rt2.substrate.posteriors["gain"].evidence_count == 1
    np.testing.assert_allclose(rt2.substrate.couplings.w[0, 1], 0.42)
    np.testing.assert_allclose(rt2.substrate.phase_dynamics.omega[0], 0.7)


def test_load_restores_graph_nodes_and_edges(bundle_path: Path):
    rt = _fresh_runtime(bundle_path)
    n1 = rt.graph.add_node("первая мысль", node_type="thought", confidence=0.7)
    n2 = rt.graph.add_node("вторая мысль", node_type="hypothesis", confidence=0.6)
    rt.graph.add_edge(n1, n2, relation="supports")
    rt.save()

    rt2 = _fresh_runtime(bundle_path)
    rt2.load()
    assert len(rt2.graph.nodes) == 2
    assert rt2.graph.nodes[0].text == "первая мысль"
    assert rt2.graph.nodes[1].type == "hypothesis"
    edges = rt2.graph.get_edges("supports")
    assert (n1, n2) in edges


def test_load_restores_loop_ts_and_tick_count(bundle_path: Path):
    rt = _fresh_runtime(bundle_path)
    rt.loop.ts = 123.456
    rt.loop.tick_count = 789
    rt.loop._last_seen_ts = 100.0
    rt.save()

    rt2 = _fresh_runtime(bundle_path)
    rt2.load()
    assert rt2.loop.ts == pytest.approx(123.456)
    assert rt2.loop.tick_count == 789
    assert rt2.loop._last_seen_ts == pytest.approx(100.0)


def test_load_preserves_phase_memory(bundle_path: Path):
    rt = _fresh_runtime(bundle_path)
    rt.substrate.phase_memory.add(
        np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0]),
        ts=10.0, context={"text": "море дышит", "source": "test"},
    )
    rt.save()

    rt2 = _fresh_runtime(bundle_path)
    rt2.load()
    assert len(rt2.substrate.phase_memory) == 1
    snap = rt2.substrate.phase_memory._snapshots[0]
    assert snap.context["text"] == "море дышит"


def test_load_preserves_wave_observer_wiring(bundle_path: Path):
    """After load, wave_observer.memory points к the loaded phase_memory."""
    rt = _fresh_runtime(bundle_path)
    rt.save()
    rt2 = _fresh_runtime(bundle_path)
    rt2.load()
    assert rt2.substrate.wave_observer.memory is rt2.substrate.phase_memory


# ── Failure modes ────────────────────────────────────────────────────────


def test_load_missing_file_returns_error(tmp_path: Path):
    rt = _fresh_runtime(tmp_path / "nonexistent.json")
    res = rt.load()
    assert res["ok"] is False
    assert "not found" in res["error"]


def test_load_corrupted_file_returns_error(bundle_path: Path):
    bundle_path.write_text("{not valid json", encoding="utf-8")
    rt = _fresh_runtime(bundle_path)
    res = rt.load()
    assert res["ok"] is False
    assert res["error"]


def test_load_version_mismatch_returns_error(bundle_path: Path):
    bundle_path.write_text(
        json.dumps({"version": "ancient-version", "soul": {}, "graph": {}}),
        encoding="utf-8",
    )
    rt = _fresh_runtime(bundle_path)
    res = rt.load()
    assert res["ok"] is False
    assert "version" in res["error"].lower()


# ── Auto-load on init ────────────────────────────────────────────────────


def test_auto_load_hydrates_when_file_exists(bundle_path: Path):
    """Runtime(auto_load=True, data_path=...) → загружает file at init."""
    seed_rt = _fresh_runtime(bundle_path)
    seed_rt.graph.add_node("посеяно", node_type="thought", confidence=0.8)
    seed_rt.loop.ts = 50.0
    seed_rt.save()

    hydrated = Runtime(data_path=bundle_path, auto_load=True)
    assert len(hydrated.graph.nodes) == 1
    assert hydrated.graph.nodes[0].text == "посеяно"
    assert hydrated.loop.ts == pytest.approx(50.0)


def test_auto_load_silent_on_missing_file(tmp_path: Path):
    """Missing file → fresh substrate, no exception, _last_save_error None."""
    path = tmp_path / "absent.json"
    rt = Runtime(data_path=path, auto_load=True)
    assert len(rt.graph.nodes) == 0
    assert rt.loop.ts == 0.0
    assert rt._last_save_error is None


def test_auto_load_falls_back_silently_on_corrupted(bundle_path: Path):
    """Corrupted bundle → fresh substrate, error captured в last_error."""
    bundle_path.write_text("{garbage", encoding="utf-8")
    rt = Runtime(data_path=bundle_path, auto_load=True)
    assert len(rt.graph.nodes) == 0
    assert rt.loop.ts == 0.0
    assert rt._last_save_error is not None


# ── Reset ────────────────────────────────────────────────────────────────


def test_reset_clears_substrate_and_graph():
    rt = Runtime()
    rt.graph.add_node("будет стёрто", node_type="thought")
    rt.loop.ts = 99.0
    rt.loop.tick_count = 42
    rt.substrate.couplings.w[0, 1] = 0.9
    rt.substrate.couplings.w[1, 0] = 0.9
    rt.reset()
    assert len(rt.graph.nodes) == 0
    assert rt.loop.ts == 0.0
    assert rt.loop.tick_count == 0
    # Fresh substrate has different (biology-init) couplings, not the 0.9 we set
    assert rt.substrate.couplings.w[0, 1] != 0.9


def test_reset_preserves_loop_substrate_wiring():
    """After reset, MainLoop.substrate still points к Runtime.substrate."""
    rt = Runtime()
    rt.reset()
    assert rt.loop.substrate is rt.substrate


def test_reset_preserves_dispatcher_graph_wiring():
    """After reset, Dispatcher.graph still points к Runtime.graph (new instance)."""
    rt = Runtime()
    rt.reset()
    assert rt.dispatcher.graph is rt.graph


# ── Persistence status ───────────────────────────────────────────────────


def test_persistence_status_reports_path_and_no_save_when_fresh(bundle_path: Path):
    rt = _fresh_runtime(bundle_path)
    s = rt.persistence_status()
    assert s["path"] == str(bundle_path)
    assert s["exists"] is False
    assert s["last_save_ts"] is None
    assert s["last_save_age_seconds"] is None


def test_persistence_status_after_save(bundle_path: Path):
    rt = _fresh_runtime(bundle_path)
    rt.save()
    s = rt.persistence_status()
    assert s["exists"] is True
    assert s["bytes"] > 0
    assert s["last_save_ts"] is not None
    assert s["last_save_age_seconds"] is not None
    assert 0 <= s["last_save_age_seconds"] < 5  # just saved


# ── Bundle continuity (the "friend opens 2nd time" scenario) ─────────────


def test_friend_continuity_scenario(bundle_path: Path):
    """End-to-end: session 1 chat + goal + advance → save → session 2 hydrates."""
    # Session 1: friend uses baddle, baddle learns something
    rt1 = _fresh_runtime(bundle_path)
    rt1.graph.add_node(
        "пользователь любит чай", node_type="thought", confidence=0.75,
    )
    rt1.substrate.posteriors["valence"].update({"engagement_signal": 0.8})
    rt1.loop.tick_count = 1500
    rt1.loop.ts = 300.0
    result = rt1.save()
    assert result["ok"]
    # Capture invariants
    saved_valence_mean = rt1.substrate.posteriors["valence"].mean
    saved_evidence = rt1.substrate.posteriors["valence"].evidence_count

    # Session 2: friend reopens — auto-load hydrates everything
    rt2 = Runtime(data_path=bundle_path, auto_load=True)
    assert len(rt2.graph.nodes) == 1
    assert rt2.graph.nodes[0].text == "пользователь любит чай"
    assert rt2.substrate.posteriors["valence"].mean == saved_valence_mean
    assert rt2.substrate.posteriors["valence"].evidence_count == saved_evidence
    assert rt2.loop.tick_count == 1500
    assert rt2.loop.ts == pytest.approx(300.0)


# ── Auto-save thread ─────────────────────────────────────────────────────


def test_auto_save_thread_starts_and_stops(bundle_path: Path):
    rt = _fresh_runtime(bundle_path)
    rt.start_auto_save(interval_seconds=10.0)
    s = rt.persistence_status()
    assert s["auto_save_running"] is True
    rt.stop_auto_save()
    # Thread is daemon — may not be immediately collected, но stop event set
    assert rt._save_thread is None


def test_auto_save_idempotent_double_start(bundle_path: Path):
    rt = _fresh_runtime(bundle_path)
    rt.start_auto_save(interval_seconds=10.0)
    first_thread = rt._save_thread
    rt.start_auto_save(interval_seconds=10.0)  # no-op
    assert rt._save_thread is first_thread
    rt.stop_auto_save()


# ── Action log persistence ───────────────────────────────────────────────


def test_save_bundle_includes_action_log(bundle_path: Path):
    rt = _fresh_runtime(bundle_path)
    rt.save()
    data = json.loads(bundle_path.read_text(encoding="utf-8"))
    assert "action_log" in data
    assert "entries" in data["action_log"]


def test_load_restores_action_log(bundle_path: Path):
    rt = _fresh_runtime(bundle_path)
    rt.action_log.record(
        tick=10, ts=5.0, action="intervention:counter_wave",
        phase_signature=np.array([0.1, 0.2, 0.3]),
        sync_regime="PROTECT", pattern_health=0.5,
    )
    rt.save()

    rt2 = _fresh_runtime(bundle_path)
    rt2.load()
    assert len(rt2.action_log) == 1
    entry = rt2.action_log.recent(limit=1)[0]
    assert entry.action == "intervention:counter_wave"
    assert entry.sync_regime == "PROTECT"
    assert entry.phase_signature == [0.1, 0.2, 0.3]


def test_load_legacy_bundle_without_action_log(bundle_path: Path):
    """Older bundle без the action_log key → empty log, no error."""
    rt = _fresh_runtime(bundle_path)
    rt.save()
    data = json.loads(bundle_path.read_text(encoding="utf-8"))
    del data["action_log"]
    bundle_path.write_text(json.dumps(data), encoding="utf-8")

    rt2 = _fresh_runtime(bundle_path)
    res = rt2.load()
    assert res["ok"] is True
    assert len(rt2.action_log) == 0


def test_reset_clears_action_log():
    rt = Runtime()
    rt.action_log.record(tick=1, ts=1.0, action="x")
    rt.reset()
    assert len(rt.action_log) == 0


# ── Chat continuation wiring ─────────────────────────────────────────────


def test_chat_continuation_links_turns():
    """Two wave-only chat turns → second user_message linked `followed_by` к
    the prior turn's last chat node (chat path wires link_chat_continuation
    in all 3 branches; wave_only now persists wave_response symmetrically с
    LLM-mode — so the «last chat node» is the wave_response, not the
    user_message)."""
    rt = Runtime()
    rt.chat("первое сообщение", wave_only=True)
    rt.chat("второе сообщение", wave_only=True)
    user_msgs = [n for n in rt.graph.nodes if n.type == "user_message"]
    wave_resps = [n for n in rt.graph.nodes if n.type == "wave_response"]
    assert len(user_msgs) == 2
    assert len(wave_resps) >= 1
    followed = rt.graph.get_edges("followed_by")
    # Turn 2 user → links back to last chat node от turn 1 = wave_response.
    assert (wave_resps[0].id, user_msgs[1].id) in followed
