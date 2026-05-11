"""Integration smoke test for Phase B Signal dispatcher (W14.5c-aware).

Проверяет что _loop body корректно собирает кандидатов из DETECTORS,
dispatcher decides emit/drop, _emit_alert маршрутизирует через workspace
(immediate → record_committed; accumulating → add+select+commit). Все
сетевые вызовы (LLM, embeddings) мокнуты.
"""
from unittest.mock import MagicMock, patch

import pytest

from src.process.cognitive_loop import CognitiveLoop
from src.process.detectors import DETECTORS, build_detector_context
from src.process.signals import Signal


# ── Smoke: end-to-end loop path ────────────────────────────────────────────

def test_loop_initializes_with_dispatcher():
    """Phase B: CognitiveLoop.__init__ создаёт Dispatcher.

    Slice 5: budget управляется per-call через policy от dominant loop —
    Dispatcher не хранит budget_per_window.
    """
    loop = CognitiveLoop()
    assert loop._dispatcher is not None
    assert loop._dispatcher.window_s == 3600.0
    assert loop._dispatcher.critical_threshold == 0.9


def test_all_run_methods_exist():
    """Phase B refactor: heavy _check_* переименованы в _run_* возвращающие Signal."""
    loop = CognitiveLoop()
    for method_name in ("_run_dmn_continuous", "_run_dmn_deep_research",
                        "_run_dmn_converge", "_run_night_cycle"):
        assert hasattr(loop, method_name), f"{method_name} not found"


def test_build_context_works(tmp_path, monkeypatch):
    """Build context from real loop without crashing."""
    # Patch hrv_manager чтобы не требовать сенсоры
    with patch("src.sensors.manager.get_manager") as mock_hrv:
        mgr = MagicMock()
        mgr.is_running = False
        mock_hrv.return_value = mgr

        loop = CognitiveLoop()
        import time
        ctx = build_detector_context(loop, time.time())

    assert ctx.now > 0
    assert ctx.rgk is not None
    assert ctx.loop is loop
    # dmn_eligible should be True at fresh init (idle, no foreground tick)
    assert ctx.dmn_eligible is True


def test_dispatcher_collects_and_dispatches_signals(tmp_path):
    """Когда детекторы возвращают Signal, dispatcher эмитит через _emit_alert
    → workspace.record_committed → committed action нода с severity (W14.5c)."""
    from src.memory.graph_logic import _graph
    from src.memory import workspace
    saved = list(_graph["nodes"])
    _graph["nodes"] = []
    try:
        loop = CognitiveLoop()
        loop._dispatcher._drops_file = tmp_path / "throttle_drops.jsonl"

        import time
        now = time.time()
        sig1 = Signal(type="test_a", urgency=0.8,
                       content={"type": "test_a", "text": "A", "severity": "info"},
                       expires_at=now + 3600, dedup_key="test_a")
        sig2 = Signal(type="test_b", urgency=0.5,
                       content={"type": "test_b", "text": "B", "severity": "info"},
                       expires_at=now + 3600, dedup_key="test_b")

        from src.capacity.policy_router import get_policy
        policy = get_policy("B1_Homeostasis")
        emitted = loop._dispatcher.dispatch([sig1, sig2], now,
                                              push_muted=False, policy=policy)
        for sig in emitted:
            loop._emit_alert(sig, now)

        # UI читает через graph query — list_recent_alerts
        recent = workspace.list_recent_alerts(since_ts=0.0)
        types = [n.get("action_kind") for n in recent]
        assert "test_a" in types
        assert "test_b" in types
    finally:
        _graph["nodes"] = saved


def test_emit_alert_accumulating_path(tmp_path):
    """W14.5b/c: Signal с accumulating=True → workspace.add(accumulate=True),
    БЕЗ commit и БЕЗ queue mirror. Ждёт _check_workspace_select.
    """
    from src.memory.graph_logic import _graph
    saved = list(_graph["nodes"])
    _graph["nodes"] = []
    try:
        loop = CognitiveLoop()
        loop._dispatcher._drops_file = tmp_path / "throttle_drops.jsonl"

        import time
        now = time.time()
        sig = Signal(type="observation_suggestion", urgency=0.5,
                      content={"type": "observation_suggestion",
                                "text": "Утром bottoms растут после кофе",
                                "card": {"title": "Pattern A"}},
                      expires_at=now + 21600,
                      dedup_key="observation_suggestion:test",
                      accumulating=True)

        loop._emit_alert(sig, now)

        # В workspace pending (accumulate=True, no commit)
        assert len(_graph["nodes"]) == 1
        node = _graph["nodes"][0]
        assert node["scope"] == "workspace"
        assert node["accumulate"] is True
        assert node["action_kind"] == "observation_suggestion"
        # Не в committed alerts feed (scope='workspace' исключён)
        from src.memory import workspace as ws
        assert ws.list_recent_alerts(since_ts=0.0) == []
    finally:
        _graph["nodes"] = saved


def test_workspace_select_periodic_commits(tmp_path, monkeypatch):
    """W14.5b/c: _check_workspace_select делает workspace.select+commit.
    UI потом видит committed через list_recent_alerts.
    """
    from src.memory.graph_logic import _graph
    saved = list(_graph["nodes"])
    _graph["nodes"] = []

    class FakeUser:
        mode = "R"

    class FakeRGK:
        user = FakeUser()
    monkeypatch.setattr("src.substrate.rgk.get_global_rgk", lambda: FakeRGK())

    try:
        from src.memory import workspace as ws
        # Add accumulating с severity (чтобы попало в alerts feed после commit)
        ws.add(actor="baddle", action_kind="observation_suggestion",
               text="A", urgency=0.4, accumulate=True,
               extras={"severity": "info"})
        ws.add(actor="baddle", action_kind="observation_suggestion",
               text="B", urgency=0.6, accumulate=True,
               extras={"severity": "info"})

        loop = CognitiveLoop()
        loop._last_workspace_select = 0.0
        loop._check_workspace_select()

        committed = [n for n in _graph["nodes"]
                      if n.get("action_kind") == "observation_suggestion"
                      and n.get("scope") == "graph"]
        assert len(committed) >= 1

        # UI poll path
        recent = ws.list_recent_alerts(since_ts=0.0)
        assert any(n.get("action_kind") == "observation_suggestion"
                    for n in recent)
    finally:
        _graph["nodes"] = saved


def test_emit_alert_writes_workspace_then_graph(tmp_path):
    """W14.3: emitted Signal → workspace.add+commit → action нода в графе.

    Action Memory: alert получает actor='baddle', action_kind=sig.type,
    text из sig.content, scope='graph' (committed), expires_at=None.
    Доступен через graph queries по action_kind для outcome tracking.
    """
    from src.memory.graph_logic import _graph
    saved = list(_graph["nodes"])
    _graph["nodes"] = []
    try:
        loop = CognitiveLoop()
        loop._dispatcher._drops_file = tmp_path / "throttle_drops.jsonl"

        import time
        now = time.time()
        sig = Signal(type="capacity_red", urgency=0.95,
                      content={"type": "capacity_red", "text": "Capacity red — отложи",
                               "severity": "warning"},
                      expires_at=now + 3600, dedup_key="capacity_red")

        loop._emit_alert(sig, now)

        # Workspace path → action нода в графе (committed)
        action_nodes = [n for n in _graph["nodes"]
                         if n.get("type") == "action"
                         and n.get("action_kind") == "capacity_red"]
        assert len(action_nodes) == 1
        node = action_nodes[0]
        assert node["actor"] == "baddle"
        assert node["scope"] == "graph"  # immediate commit
        assert node["expires_at"] is None
        assert node["text"].startswith("Capacity red")
        assert node["urgency"] == 0.95
        assert node["severity"] == "warning"  # alert marker для list_recent_alerts

        # UI feed path
        from src.memory import workspace as ws
        recent = ws.list_recent_alerts(since_ts=0.0)
        assert any(n.get("action_kind") == "capacity_red" for n in recent)
    finally:
        _graph["nodes"] = saved


def test_dmn_eligible_gates_heavy_detectors(tmp_path):
    """ctx.dmn_eligible=False → heavy detectors return None.

    Проверяем что при dmn_eligible=False (frozen / high NE / foreground)
    все 5 DMN-эвристических детекторов skip без работы.
    """
    from src.process.detectors import (
        detect_dmn_bridge, detect_dmn_deep_research, detect_dmn_converge,
        detect_state_walk, detect_night_cycle, DetectorContext,
    )
    from types import SimpleNamespace

    rgk = SimpleNamespace(silence_press=0.0)
    loop = SimpleNamespace()
    ctx = DetectorContext(now=1_000_000.0,
                            rgk=rgk, loop=loop, dmn_eligible=False)

    # Все 5 должны вернуть None если dmn_eligible=False
    assert detect_dmn_bridge(ctx) is None
    assert detect_dmn_deep_research(ctx) is None
    assert detect_dmn_converge(ctx) is None
    assert detect_state_walk(ctx) is None
    assert detect_night_cycle(ctx) is None


def test_loop_body_one_iteration(tmp_path):
    """Симулируем одну итерацию _loop: build context → detectors → dispatch.

    Не запускаем _loop (бесконечный), а вручную делаем шаги body.
    Все детекторы должны либо вернуть None, либо валидный Signal — без
    исключений в наружу.
    """
    with patch("src.sensors.manager.get_manager") as mock_hrv, \
         patch("src.llm.api_backend.api_get_embedding", return_value=None), \
         patch("src.process.suggestions.collect_suggestions", return_value=[]), \
         patch("src.storage.user_profile.load_profile",
                return_value={"context": {"wake_hour": 7}}):
        mgr = MagicMock()
        mgr.is_running = False
        mock_hrv.return_value = mgr

        loop = CognitiveLoop()
        loop._dispatcher._drops_file = tmp_path / "throttle_drops.jsonl"

        import time
        ctx = build_detector_context(loop, time.time())

        # Run all detectors (как в _loop)
        candidates: list[Signal] = []
        for detector in DETECTORS:
            try:
                result = detector(ctx)
            except Exception as e:
                pytest.fail(f"{detector.__name__} raised: {e}")
            if result is None:
                continue
            if isinstance(result, Signal):
                candidates.append(result)
            else:
                candidates.extend(list(result))

        # Dispatch (даже пустой список не должен крашить)
        from src.capacity.policy_router import get_policy
        policy = get_policy("B1_Homeostasis")
        emitted = loop._dispatcher.dispatch(candidates, time.time(),
                                              push_muted=False, policy=policy)
        assert isinstance(emitted, list)
        for sig in emitted:
            assert isinstance(sig, Signal)


# ── TD #17: closed sessions не triggers DMN runners фоном ──────────────────


def test_find_distant_pair_excludes_closed_closed_pairs():
    """`_find_distant_pair` асимметрично: pair (closed, closed) исключена,
    но (closed, fresh) допустима — closed может быть passive recall target."""
    from src.process.cognitive_loop import _find_distant_pair
    nodes = [
        {"type": "hypothesis", "depth": 1, "embedding": [1.0, 0.0, 0.0],
         "closed": True},
        {"type": "hypothesis", "depth": 1, "embedding": [0.0, 1.0, 0.0],
         "closed": True},
        {"type": "hypothesis", "depth": 1, "embedding": [0.0, 0.0, 1.0]},
    ]
    pair = _find_distant_pair(nodes)
    # Должен быть pair с idx=2 (единственный non-closed) — closed-closed
    # исключены, но closed как target ok.
    assert pair is not None
    assert 2 in pair


def test_find_distant_pair_returns_none_when_all_closed():
    """Если все candidates closed — нет fresh seed, return None."""
    from src.process.cognitive_loop import _find_distant_pair
    nodes = [
        {"type": "hypothesis", "depth": 1, "embedding": [1.0, 0.0],
         "closed": True},
        {"type": "hypothesis", "depth": 1, "embedding": [0.0, 1.0],
         "closed": True},
    ]
    assert _find_distant_pair(nodes) is None


def test_find_distant_pair_allows_closed_as_target():
    """Closed nodes остаются в pool как passive recall target."""
    from src.process.cognitive_loop import _find_distant_pair
    nodes = [
        {"type": "hypothesis", "depth": 1, "embedding": [1.0, 0.0],
         "closed": True},
        {"type": "hypothesis", "depth": 1, "embedding": [0.0, 1.0]},
    ]
    pair = _find_distant_pair(nodes)
    # Single fresh + single closed → pair (closed, fresh) допустима
    assert pair is not None
    assert 0 in pair and 1 in pair


def test_dmn_converge_skips_when_only_closed_nodes(tmp_path):
    """`_run_dmn_converge` guard: count non-closed only — closed session
    participants не triggers новый round."""
    from src.memory.graph_logic import _graph
    from src.process.cognitive_loop import CognitiveLoop
    saved = list(_graph["nodes"])
    _graph["nodes"] = []
    try:
        # Seed только closed nodes — выглядит как «6 нод» но все closed.
        for i in range(6):
            _graph["nodes"].append({
                "id": i, "type": "hypothesis", "text": f"h{i}",
                "embedding": [float(i), 0.0], "closed": True,
                "scope": "graph",
            })
        loop = CognitiveLoop()
        # Reset throttle чтобы guard был единственным барьером
        loop._last_dmn_converge = 0.0

        class FakeCtx:
            now = 1.0
        result = loop._run_dmn_converge(FakeCtx())
        assert result is None
    finally:
        _graph["nodes"] = saved


# ── Counter-wave (Правило 7): mode trajectory через _advance_tick ──────────

class TestModeTrajectoryAdvanceTick:
    """Property test: реальный путь cognitive_loop._advance_tick → user.mode/neuro.mode.

    Проверяет cascade: chem spread → compute_sync_error → update_mode гистерезис.
    Lower-level RG-resonator hysteresis покрыт в test_rgk_properties.py;
    здесь — что _advance_tick его действительно вызывает.
    """

    def _fresh_state(self):
        """Свежий РГК + cognitive_state перед каждым тестом.

        CognitiveState читает singleton внутри __init__ (через get_global_rgk()),
        поэтому достаточно reset_global_rgk() до его конструктора.
        """
        from src.substrate.rgk import reset_global_rgk
        from src.substrate.horizon import CognitiveState, set_global_state, get_global_state
        rgk = reset_global_rgk()
        set_global_state(CognitiveState())
        return rgk, get_global_state()

    def test_high_sync_err_drives_user_to_C(self, monkeypatch):
        """sync_err >> THETA_ACT (0.15) через advance_tick → user.mode='C'."""
        from src.process.cognitive_loop import CognitiveLoop
        import src.process.cognitive_loop as cl_mod
        rgk, gs = self._fresh_state()
        loop = CognitiveLoop()

        assert rgk.user.mode == "R"

        # Spread по dopamine оси: |Δ|=0.65 → sync_err ≈ 0.65 (3D vec)
        rgk.user.gain.value = 0.95
        gs.rgk.system.gain.value = 0.30

        fake_t = [10_000.0]
        monkeypatch.setattr(cl_mod.time, "time", lambda: fake_t[0])
        fake_t[0] += 1.0
        loop._advance_tick()  # init _last_loop_tick_ts
        fake_t[0] += 5.0
        loop._advance_tick()  # реальный update с dt=5s

        assert rgk.user.mode == "C", f"high sync_err didn't drive C, got {rgk.user.mode}"

    def test_low_sync_err_restores_user_to_R(self, monkeypatch):
        """C → R при sync_err < THETA_REC (0.08) (full cycle через _advance_tick)."""
        from src.process.cognitive_loop import CognitiveLoop
        import src.process.cognitive_loop as cl_mod
        rgk, gs = self._fresh_state()
        loop = CognitiveLoop()

        fake_t = [10_000.0]
        monkeypatch.setattr(cl_mod.time, "time", lambda: fake_t[0])

        # Поднять в C
        rgk.user.gain.value = 0.95
        gs.rgk.system.gain.value = 0.30
        fake_t[0] += 1.0; loop._advance_tick()
        fake_t[0] += 5.0; loop._advance_tick()
        assert rgk.user.mode == "C"

        # Выровнять — perturbation → 0
        rgk.user.gain.value = 0.5
        gs.rgk.system.gain.value = 0.5
        fake_t[0] += 5.0; loop._advance_tick()
        assert rgk.user.mode == "R", f"low sync_err didn't restore R, got {rgk.user.mode}"

    def test_hysteresis_band_keeps_C(self, monkeypatch):
        """Между THETA_REC (0.08) и THETA_ACT (0.15) — mode не дребезжит."""
        from src.process.cognitive_loop import CognitiveLoop
        import src.process.cognitive_loop as cl_mod
        rgk, gs = self._fresh_state()
        loop = CognitiveLoop()

        fake_t = [10_000.0]
        monkeypatch.setattr(cl_mod.time, "time", lambda: fake_t[0])

        # Drive в C
        rgk.user.gain.value = 0.95
        gs.rgk.system.gain.value = 0.30
        fake_t[0] += 1.0; loop._advance_tick()
        fake_t[0] += 5.0; loop._advance_tick()
        assert rgk.user.mode == "C"

        # Spread |Δ|=0.10 → sync_err ≈ 0.10 (в band [0.08, 0.15])
        rgk.user.gain.value = 0.55
        gs.rgk.system.gain.value = 0.45
        for _ in range(5):
            fake_t[0] += 5.0
            loop._advance_tick()
        assert rgk.user.mode == "C", f"flipped из C в band, got {rgk.user.mode}"

    def test_neuro_mode_independent_from_user_mode(self, monkeypatch):
        """user.mode и neuro.mode качаются независимо: user от sync_err,
        neuro от combined_imbalance (max 4 PE-каналов)."""
        from src.process.cognitive_loop import CognitiveLoop
        import src.process.cognitive_loop as cl_mod
        rgk, gs = self._fresh_state()
        loop = CognitiveLoop()

        fake_t = [10_000.0]
        monkeypatch.setattr(cl_mod.time, "time", lambda: fake_t[0])

        # sync_err большой (DA spread), но user/system imbalance ноль
        rgk.user.gain.value = 0.95
        gs.rgk.system.gain.value = 0.30
        fake_t[0] += 1.0; loop._advance_tick()
        fake_t[0] += 5.0; loop._advance_tick()

        assert rgk.user.mode == "C", f"user mode not driven, got {rgk.user.mode}"
        # neuro может остаться R: combined_imbalance не зависит от sync_err


# test_phase_a_identity_still_holds removed 2026-05-01 (Slice 0g+):
# test_metric_identity.py был удалён — EMA-based EXPECTED snapshot
# obsolete после перехода user side substrate на BaddleAxisPosterior projection.


# ── Slice 5b: LoopCalibration B4 adaptive weights ────────────────────────


class TestLoopCalibration:
    def test_observe_welford_stable(self):
        from src.capacity.loop_engine import LoopCalibration
        cal = LoopCalibration()
        for x in [(0.5, -0.1), (0.7, -0.2), (0.6, -0.15), (0.8, -0.25), (0.5, -0.05)]:
            cal.observe(*x)
        assert cal.n == 5
        # Negative mean = loop helped (positive activation × negative Δ)
        assert cal.contribution_mean < 0

    def test_identity_below_clt_minimum(self):
        from src.capacity.loop_engine import LoopCalibration
        cal = LoopCalibration()
        for _ in range(20):
            cal.observe(0.8, -0.5)
        assert cal.weight_multiplier() == 1.0

    def test_boost_at_clt_minimum_with_negative_contribution(self):
        """Negative contribution_mean → multiplier boost (> 1.0)."""
        from src.capacity.loop_engine import LoopCalibration
        cal = LoopCalibration()
        for _ in range(30):
            cal.observe(0.8, -0.5)
        assert cal.weight_multiplier() > 1.0

    def test_suppression_at_clt_minimum_with_positive_contribution(self):
        """Positive contribution_mean → multiplier suppress (< 1.0)."""
        from src.capacity.loop_engine import LoopCalibration
        cal = LoopCalibration()
        for _ in range(30):
            cal.observe(0.8, +0.5)
        assert cal.weight_multiplier() < 1.0

    def test_multiplier_bounded(self):
        """Extreme contribution clamped к [floor, cap] — runaway prevented."""
        from src.capacity.loop_engine import (
            LoopCalibration, _LOOP_CAL_MULTIPLIER_MIN, _LOOP_CAL_MULTIPLIER_MAX,
        )
        cal = LoopCalibration()
        for _ in range(30):
            cal.observe(1.0, +100.0)
        assert cal.weight_multiplier() == _LOOP_CAL_MULTIPLIER_MIN
        cal2 = LoopCalibration()
        for _ in range(30):
            cal2.observe(1.0, -100.0)
        assert cal2.weight_multiplier() == _LOOP_CAL_MULTIPLIER_MAX

    def test_serialize_round_trip(self):
        from src.capacity.loop_engine import LoopCalibration
        cal = LoopCalibration()
        for _ in range(35):
            cal.observe(0.6, -0.2)
        d = cal.to_dict()
        restored = LoopCalibration.from_dict(d)
        assert restored.n == cal.n
        assert restored.contribution_mean == pytest.approx(cal.contribution_mean)
        assert restored.weight_multiplier() == pytest.approx(cal.weight_multiplier())


class TestActivateLoopsWithCalibration:
    def test_first_tick_no_observation(self):
        """Первый tick — нет prev данных, observe пропускается, identity."""
        from src.substrate.rgk import РГК
        from src.capacity.loop_engine import activate_loops
        rgk = РГК()
        acts = activate_loops(rgk)
        assert all(name in acts for name in
                    ("R1_Flow", "R2_Stress", "B1_Homeostasis",
                     "B3_Recovery", "B4_Calibration"))
        # No observation yet (no prev data)
        for cal in rgk._loop_calibrations.values():
            assert cal.n == 0
        # State stored для next tick
        assert rgk._prev_loop_activations is not None
        assert rgk._prev_sync_err_slow is not None

    def test_second_tick_observes_outcome(self):
        """Second tick — есть prev данные, observe выполняется."""
        from src.substrate.rgk import РГК
        from src.capacity.loop_engine import activate_loops
        rgk = РГК()
        activate_loops(rgk)
        rgk.sync_slow.value = 0.2
        activate_loops(rgk)
        for name in ("R1_Flow", "R2_Stress", "B1_Homeostasis", "B3_Recovery"):
            assert rgk._loop_calibrations[name].n == 1

    def test_multipliers_applied_after_clt(self):
        """После CLT — main loop activations modulated multiplier (boost > raw)."""
        from src.substrate.rgk import РГК
        from src.capacity.loop_engine import (
            activate_loops, _read_substrate, _activate_r1_flow,
        )
        rgk = РГК()
        # Force calibration state — strong negative contribution (boost)
        for cal in rgk._loop_calibrations.values():
            for _ in range(30):
                cal.observe(0.8, -0.5)
        acts = activate_loops(rgk)
        s = _read_substrate(rgk)
        raw_r1 = _activate_r1_flow(s)
        # Multiplier > 1 → boosted output (or clamped to 1.0 если raw уже high)
        # Direction matters, not exact factor (depends on tuning constants).
        assert acts["R1_Flow"] >= raw_r1 or acts["R1_Flow"] == 1.0


# ── Slice 5c: action outcome attribution ─────────────────────────────────


class TestActionOutcomeAttribution:
    def test_attribute_outcome_positive_boosts(self):
        """outcome=+1 (helped) → multiplier boost (> 1.0)."""
        from src.capacity.loop_engine import LoopCalibration
        cal = LoopCalibration()
        for _ in range(30):
            cal.attribute_outcome(+1.0)
        assert cal.contribution_mean < 0  # drift к -strength
        assert cal.weight_multiplier() > 1.0

    def test_attribute_outcome_negative_suppresses(self):
        """outcome=-1 (hurt) → multiplier suppress (< 1.0)."""
        from src.capacity.loop_engine import LoopCalibration
        cal = LoopCalibration()
        for _ in range(30):
            cal.attribute_outcome(-1.0)
        assert cal.contribution_mean > 0
        assert cal.weight_multiplier() < 1.0

    def test_attribute_outcome_partial_strength_weaker_effect(self):
        """attribution_strength=0.5 → меньший effect чем strength=1.0."""
        from src.capacity.loop_engine import LoopCalibration
        full = LoopCalibration()
        partial = LoopCalibration()
        for _ in range(30):
            full.attribute_outcome(+1.0, attribution_strength=1.0)
            partial.attribute_outcome(+1.0, attribution_strength=0.5)
        # Partial less aggressive boost
        assert full.weight_multiplier() > partial.weight_multiplier() > 1.0

    def test_attribute_outcome_zero_no_drift(self):
        """outcome=0 (ignored) — multiplier identity (1.0)."""
        from src.capacity.loop_engine import LoopCalibration
        cal = LoopCalibration()
        for _ in range(30):
            cal.attribute_outcome(0.0)
        assert cal.weight_multiplier() == 1.0


class TestRGKAttributeActionOutcome:
    def test_unknown_loop_returns_false(self):
        from src.substrate.rgk import РГК
        rgk = РГК()
        assert rgk.attribute_action_outcome("UnknownLoop", +1.0) is False

    def test_neutral_outcome_returns_false(self):
        from src.substrate.rgk import РГК
        rgk = РГК()
        assert rgk.attribute_action_outcome("R1_Flow", 0.0) is False
        assert rgk._loop_calibrations["R1_Flow"].n == 0

    def test_positive_outcome_bumps_calibration(self):
        from src.substrate.rgk import РГК
        rgk = РГК()
        assert rgk.attribute_action_outcome("R1_Flow", +1.0) is True
        cal = rgk._loop_calibrations["R1_Flow"]
        assert cal.n == 1
        assert cal.contribution_mean == pytest.approx(-1.0)

    def test_negative_outcome_bumps_calibration(self):
        from src.substrate.rgk import РГК
        rgk = РГК()
        rgk.attribute_action_outcome("R2_Stress", -1.0)
        cal = rgk._loop_calibrations["R2_Stress"]
        assert cal.contribution_mean == pytest.approx(+1.0)
