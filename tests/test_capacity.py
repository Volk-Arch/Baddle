"""Unit tests для capacity helpers и `rgk.project("capacity")` (Phase C).

Spec: docs/capacity-design.md (3-zone модель). Phase C завершена 2026-04-25.
W10 closure (todo-20): UserState shim removed; tests читают РГК напрямую.
"""
import datetime as _dt

import pytest

from src.capacity.cognitive_load import compute_cognitive_load
from src.substrate.rgk import РГК
from src.substrate.user_dynamics import rollover_day, update_cognitive_load


# ── compute_cognitive_load ─────────────────────────────────────────────────

def test_cognitive_load_empty_day():
    assert compute_cognitive_load({}, 0.0) == 0.0


def test_cognitive_load_rough_day_high():
    """Все 3 положительных фактора на cap → load высокий (> 0.5)."""
    s = {"tasks_started": 8, "context_switches": 10, "complexity_sum": 3.0}
    assert compute_cognitive_load(s, 0.0) > 0.5


def test_cognitive_load_completions_reduce():
    """Completions reduce load по сравнению с тем же state без completions."""
    s_base = {"tasks_started": 8, "context_switches": 10, "complexity_sum": 3.0}
    s_with_completions = {**s_base, "tasks_completed": 5}
    assert compute_cognitive_load(s_with_completions, 0.0) < \
        compute_cognitive_load(s_base, 0.0)


def test_cognitive_load_improving_progress_reduces():
    """Negative progress_delta (sync улучшился) reduces load."""
    s = {"tasks_started": 8, "context_switches": 10, "complexity_sum": 3.0}
    assert compute_cognitive_load(s, -1.0) < compute_cognitive_load(s, 0.0)


def test_cognitive_load_worsening_progress_no_reduction():
    """Positive progress_delta (sync ухудшился) — load не reduced."""
    s = {"tasks_started": 8, "context_switches": 10, "complexity_sum": 3.0}
    assert compute_cognitive_load(s, 0.5) >= compute_cognitive_load(s, 0.0)


def test_cognitive_load_clamped_to_unit():
    """Load ∈ [0, 1] всегда — clamping work с extreme inputs."""
    s_huge = {"tasks_started": 100, "context_switches": 100,
              "complexity_sum": 100.0}
    high = compute_cognitive_load(s_huge, 0.0)
    assert 0.0 <= high <= 1.0
    s_low = {"tasks_completed": 5}
    low = compute_cognitive_load(s_low, -10.0)
    assert low == 0.0


def test_cognitive_load_handles_missing_keys():
    """Все ключи опциональны — partial state работает без errors."""
    result = compute_cognitive_load({"tasks_started": 4}, 0.0)
    # Single-factor state — load > 0 (есть что-то) и < full-day max.
    assert 0.0 < result < 0.5


# ── capacity projection ────────────────────────────────────────────────────

def _fresh_rgk(coherence=0.7, serotonin=0.5, dopamine=0.5,
               burnout=0.0, cogload=0.0):
    """РГК с заданными полями для тестов capacity projection."""
    rgk = РГК()
    rgk.user.gain.value = dopamine
    rgk.user.hyst.value = serotonin
    rgk.burnout.value = burnout
    rgk.hrv_coherence = coherence
    rgk.cognitive_load_today = cogload
    return rgk


def test_indicators_all_ok_green():
    rgk = _fresh_rgk(coherence=0.7, serotonin=0.5, dopamine=0.5,
                     burnout=0.0, cogload=0.2)
    ind = rgk.project("capacity")
    # Discrete labels (UI)
    assert ind["phys_ok"] is True
    assert ind["affect_ok"] is True
    assert ind["cogload_ok"] is True
    assert ind["reasons"] == []
    assert ind["zone"] == "green"
    # Slice 1: continuous pressure components present, all low
    assert ind["pressure"] < 0.5
    assert ind["phys_pressure"] < 0.5
    assert ind["affect_pressure"] < 0.5
    assert ind["cogload_pressure"] < 0.5


def test_indicators_low_coherence_phys_fail():
    rgk = _fresh_rgk(coherence=0.3)
    ind = rgk.project("capacity")
    assert ind["phys_ok"] is False
    assert "hrv_coherence_low" in ind["reasons"]


def test_indicators_high_burnout_phys_fail():
    rgk = _fresh_rgk(burnout=0.5)
    ind = rgk.project("capacity")
    assert ind["phys_ok"] is False
    assert "burnout_high" in ind["reasons"]


def test_indicators_no_hrv_uses_burnout_only():
    """coherence None → phys_ok зависит только от burnout."""
    rgk = _fresh_rgk(burnout=0.0)
    rgk.hrv_coherence = None
    ind = rgk.project("capacity")
    assert ind["phys_ok"] is True
    assert "hrv_coherence_low" not in ind["reasons"]


def test_indicators_low_serotonin_affect_fail():
    rgk = _fresh_rgk(serotonin=0.3)
    ind = rgk.project("capacity")
    assert ind["affect_ok"] is False
    assert "serotonin_low" in ind["reasons"]


def test_indicators_low_dopamine_affect_fail():
    rgk = _fresh_rgk(dopamine=0.3)
    ind = rgk.project("capacity")
    assert ind["affect_ok"] is False
    assert "dopamine_low" in ind["reasons"]


def test_indicators_high_cogload_fail():
    rgk = _fresh_rgk(cogload=0.7)
    ind = rgk.project("capacity")
    assert ind["cogload_ok"] is False
    assert "cogload_high" in ind["reasons"]


# ── capacity zone derivation ──────────────────────────────────────────────
# zone derivation 3-bool→{green,yellow,red} тестируется неявно через
# rgk.project("capacity") ниже + полный матрикс в test_rgk_properties.

def test_capacity_zone_green_default():
    rgk = РГК()
    rgk.hrv_coherence = 0.7
    # default chem axes 0.5, burnout 0.0, cogload 0.0 → green
    cap = rgk.project("capacity")
    assert cap["zone"] == "green"
    assert cap["reasons"] == []


def test_capacity_zone_red_multiple_fails():
    rgk = РГК()
    rgk.user.hyst.value = 0.3
    rgk.user.gain.value = 0.3
    rgk.burnout.value = 0.5
    rgk.cognitive_load_today = 0.8
    cap = rgk.project("capacity")
    assert cap["zone"] == "red"
    reasons = set(cap["reasons"])
    assert "burnout_high" in reasons
    assert "serotonin_low" in reasons
    assert "dopamine_low" in reasons
    assert "cogload_high" in reasons


# ── rollover_day ──────────────────────────────────────────────────────────

def test_rollover_resets_cognitive_load():
    rgk = РГК()
    rgk.cognitive_load_today = 0.5
    rollover_day(rgk)
    assert rgk.cognitive_load_today == 0.0


def test_rollover_persists_yesterday(monkeypatch):
    """Yesterday's day_summary получает finalized cognitive_load."""
    today = _dt.date(2026, 4, 25)
    yesterday_str = "2026-04-24"
    today_str = "2026-04-25"

    class _FakeDate:
        @classmethod
        def today(cls):
            return today
    monkeypatch.setattr(_dt, "date", _FakeDate)

    rgk = РГК()
    # Pre-existing yesterday entry from earlier in the day_summary
    rgk.day_summary[yesterday_str] = {"tasks_started": 5,
                                      "context_switches": 3}
    rgk.cognitive_load_today = 0.42

    rollover_day(rgk)

    # yesterday was updated with cognitive_load
    assert rgk.day_summary[yesterday_str]["cognitive_load"] == pytest.approx(
        0.42, abs=1e-3)
    # today was created with sync_error_at_dawn snapshot
    assert today_str in rgk.day_summary
    assert "sync_error_at_dawn" in rgk.day_summary[today_str]
    # cognitive_load_today reset
    assert rgk.cognitive_load_today == 0.0


def test_rollover_trims_history():
    """day_summary хранит максимум 30 дней."""
    rgk = РГК()
    today = _dt.date.today()
    for i in range(40):
        d = (today - _dt.timedelta(days=i)).strftime("%Y-%m-%d")
        rgk.day_summary[d] = {"cognitive_load": 0.5}
    rollover_day(rgk)
    assert len(rgk.day_summary) <= 30


# ── update_cognitive_load — pull из activity_log + sync_error ─────────────

def test_update_cognitive_load_empty_activity_log(tmp_path, monkeypatch):
    """Пустой activity_log → tasks_started=0, complexity_sum=0 → load=0."""
    from src.storage import paths
    from src.storage import activity_log
    monkeypatch.setattr(paths, "ACTIVITY_FILE", tmp_path / "act.jsonl")
    monkeypatch.setattr(activity_log, "_ACTIVITY_FILE", tmp_path / "act.jsonl")
    # W12 part Б: JsonlStore instance держит свою копию path
    monkeypatch.setattr(activity_log._store, "path", tmp_path / "act.jsonl")
    # Mock global state freeze.sync_error_ema_slow to be stable
    from unittest.mock import MagicMock
    fake_state = MagicMock()
    fake_state.rgk.sync_slow.value = 0.0
    monkeypatch.setattr("src.substrate.horizon.get_global_state", lambda: fake_state)

    rgk = РГК()
    update_cognitive_load(rgk)
    assert rgk.cognitive_load_today == 0.0


def test_update_cognitive_load_aggregates_from_activity_log(tmp_path, monkeypatch):
    """Реальные activity_log events → правильные aggregates → правильный load."""
    from src.storage import paths
    from src.storage import activity_log
    monkeypatch.setattr(paths, "ACTIVITY_FILE", tmp_path / "act.jsonl")
    monkeypatch.setattr(activity_log, "_ACTIVITY_FILE", tmp_path / "act.jsonl")
    # W12 part Б: JsonlStore instance держит свою копию path
    monkeypatch.setattr(activity_log._store, "path", tmp_path / "act.jsonl")

    # Фиксированные surprise значения через mock global rgk.imbalance
    from unittest.mock import MagicMock
    mock_rgk = MagicMock(); mock_rgk.project = lambda dom: {"imbalance": 0.5} if dom == "user_state" else {}
    monkeypatch.setattr("src.substrate.rgk.get_global_rgk",
                        lambda: mock_rgk)

    fake_state = MagicMock()
    fake_state.rgk.sync_slow.value = 0.1
    monkeypatch.setattr("src.substrate.horizon.get_global_state", lambda: fake_state)

    # Добавим 3 активности (одна — switch на следующую → context_switch)
    activity_log.start_activity("Task 1", category="work")
    activity_log.start_activity("Task 2", category="meeting")  # auto-switch
    activity_log.stop_activity(reason="manual")  # task 2 done

    # Теперь update_cognitive_load
    rgk = РГК()
    update_cognitive_load(rgk)

    today_str = _dt.date.today().strftime("%Y-%m-%d")
    summary = rgk.day_summary.get(today_str) or {}
    assert summary["tasks_started"] == 2
    assert summary["tasks_completed"] == 2   # обе завершены (switch + manual)
    assert summary["context_switches"] == 1   # только task 1 → switch
    assert summary["complexity_sum"] == pytest.approx(1.0, abs=1e-3)  # 0.5 + 0.5
    # Load > 0 (есть активность)
    assert rgk.cognitive_load_today > 0


def test_update_cognitive_load_progress_delta_from_dawn(tmp_path, monkeypatch):
    """progress_delta вычисляется как (sync_now − sync_at_dawn).
    Первый update в день фиксирует sync_at_dawn."""
    from src.storage import paths
    from src.storage import activity_log
    monkeypatch.setattr(paths, "ACTIVITY_FILE", tmp_path / "act.jsonl")
    monkeypatch.setattr(activity_log, "_ACTIVITY_FILE", tmp_path / "act.jsonl")
    # W12 part Б: JsonlStore instance держит свою копию path
    monkeypatch.setattr(activity_log._store, "path", tmp_path / "act.jsonl")

    from unittest.mock import MagicMock
    fake_state = MagicMock()
    fake_state.rgk.sync_slow.value = 0.5    # initial
    monkeypatch.setattr("src.substrate.horizon.get_global_state", lambda: fake_state)

    rgk = РГК()
    update_cognitive_load(rgk)
    today_str = _dt.date.today().strftime("%Y-%m-%d")
    # Первый раз: sync_at_dawn = sync_now = 0.5, delta = 0
    assert rgk.day_summary[today_str]["sync_error_at_dawn"] == pytest.approx(0.5)
    assert rgk.day_summary[today_str]["progress_delta"] == pytest.approx(0.0)

    # Час спустя sync улучшился (упал)
    fake_state.rgk.sync_slow.value = 0.3
    update_cognitive_load(rgk)
    # at_dawn остался 0.5 (зафиксирован), delta = 0.3 - 0.5 = -0.2
    assert rgk.day_summary[today_str]["sync_error_at_dawn"] == pytest.approx(0.5)
    assert rgk.day_summary[today_str]["progress_delta"] == pytest.approx(-0.2)


# ── Persistence serialize_user / load_user ────────────────────────────────

def test_capacity_in_serialize_user():
    rgk = РГК()
    rgk.cognitive_load_today = 0.33
    rgk.day_summary = {"2026-04-25": {"tasks_started": 3}}
    d = rgk.serialize_user()
    assert d["cognitive_load_today"] == pytest.approx(0.33, abs=1e-3)
    assert d["capacity_zone"] in ("green", "yellow", "red")
    assert isinstance(d["capacity_reason"], list)
    assert d["day_summary"] == {"2026-04-25": {"tasks_started": 3}}


def test_capacity_roundtrip_load_user():
    rgk = РГК()
    rgk.cognitive_load_today = 0.42
    rgk.day_summary = {"2026-04-25": {"tasks_started": 5,
                                      "cognitive_load": 0.4}}
    d = rgk.serialize_user()
    rgk2 = РГК()
    rgk2.load_user(d)
    assert rgk2.cognitive_load_today == pytest.approx(0.42, abs=1e-3)
    assert "2026-04-25" in rgk2.day_summary
    assert rgk2.day_summary["2026-04-25"]["tasks_started"] == 5


# ── activity_log surprise tracking (Phase C Шаг 2) ────────────────────────

def test_activity_log_records_surprise_at_start(tmp_path, monkeypatch):
    """start_activity снимает rgk.project("user_state")["imbalance"] в surprise_at_start."""
    from src.storage import paths
    from src.storage import activity_log
    monkeypatch.setattr(paths, "ACTIVITY_FILE", tmp_path / "act.jsonl")
    monkeypatch.setattr(activity_log, "_ACTIVITY_FILE", tmp_path / "act.jsonl")
    # W12 part Б: JsonlStore instance держит свою копию path
    monkeypatch.setattr(activity_log._store, "path", tmp_path / "act.jsonl")

    from unittest.mock import MagicMock
    mock_rgk = MagicMock(); mock_rgk.project = lambda dom: {"imbalance": 0.42} if dom == "user_state" else {}
    monkeypatch.setattr("src.substrate.rgk.get_global_rgk",
                        lambda: mock_rgk)

    activity_log.start_activity("Test task", category="work")
    rec = activity_log.get_active()
    assert rec is not None
    assert rec["surprise_at_start"] == pytest.approx(0.42, abs=1e-3)


def test_activity_log_computes_surprise_delta(tmp_path, monkeypatch):
    """stop_activity записывает surprise_at_stop, replay считает delta."""
    from src.storage import paths
    from src.storage import activity_log
    monkeypatch.setattr(paths, "ACTIVITY_FILE", tmp_path / "act.jsonl")
    monkeypatch.setattr(activity_log, "_ACTIVITY_FILE", tmp_path / "act.jsonl")
    # W12 part Б: JsonlStore instance держит свою копию path
    monkeypatch.setattr(activity_log._store, "path", tmp_path / "act.jsonl")

    from unittest.mock import MagicMock
    mock_rgk = MagicMock(); mock_rgk.project = lambda dom: {"imbalance": 0.3} if dom == "user_state" else {}
    monkeypatch.setattr("src.substrate.rgk.get_global_rgk",
                        lambda: mock_rgk)

    activity_log.start_activity("Test", category="work")
    mock_rgk.project = lambda dom: {"imbalance": 0.8} if dom == "user_state" else {}   # surprise grew
    done = activity_log.stop_activity()
    assert done["surprise_at_start"] == pytest.approx(0.3, abs=1e-3)
    assert done["surprise_at_stop"] == pytest.approx(0.8, abs=1e-3)
    assert done["surprise_delta"] == pytest.approx(0.5, abs=1e-3)


# ── assistant.py: capacity helpers + _get_context dict shape ──────────────

def test_capacity_reason_text_ru():
    from src.io.state import _capacity_reason_text
    txt = _capacity_reason_text(["hrv_coherence_low", "cogload_high"], "ru")
    assert "когерентность HRV" in txt
    assert "когнитивная нагрузка" in txt


def test_capacity_reason_text_en():
    from src.io.state import _capacity_reason_text
    txt = _capacity_reason_text(["burnout_high"], "en")
    assert txt == "burnout high"


def test_capacity_reason_text_empty():
    from src.io.state import _capacity_reason_text
    txt_ru = _capacity_reason_text([], "ru")
    assert "общая нагрузка" in txt_ru
    txt_en = _capacity_reason_text([], "en")
    assert "load is high" in txt_en


def test_capacity_reason_unknown_tag_passthrough():
    """Unknown reason tag должен сохраняться raw (для forward compat)."""
    from src.io.state import _capacity_reason_text
    txt = _capacity_reason_text(["new_unknown_reason"], "ru")
    assert "new_unknown_reason" in txt


def test_get_context_returns_capacity(tmp_path, monkeypatch):
    """_get_context добавляет capacity dict рядом с energy/hrv/state."""
    from unittest.mock import MagicMock
    monkeypatch.setattr("src.io.state._load_state",
                        lambda: {"last_reset_date": None})
    monkeypatch.setattr("src.io.state._save_state", lambda *a, **k: None)

    fake_hrv = MagicMock()
    fake_hrv.is_running = False
    monkeypatch.setattr("src.io.state.get_hrv_manager",
                        lambda: fake_hrv)

    from src.io.state import _get_context
    ctx = _get_context(reset_daily=False)
    assert "capacity" in ctx
    cap = ctx["capacity"]
    assert "zone" in cap
    assert cap["zone"] in ("green", "yellow", "red")
    assert isinstance(cap.get("reason"), list)
    assert "phys_ok" in cap and "affect_ok" in cap and "cogload_ok" in cap
    assert "cognitive_load_today" in cap


def test_activity_log_auto_switch_records_surprise(tmp_path, monkeypatch):
    """При auto-switch (start второй задачи) — первая получает surprise_delta."""
    from src.storage import paths
    from src.storage import activity_log
    monkeypatch.setattr(paths, "ACTIVITY_FILE", tmp_path / "act.jsonl")
    monkeypatch.setattr(activity_log, "_ACTIVITY_FILE", tmp_path / "act.jsonl")
    # W12 part Б: JsonlStore instance держит свою копию path
    monkeypatch.setattr(activity_log._store, "path", tmp_path / "act.jsonl")

    from unittest.mock import MagicMock
    mock_rgk = MagicMock(); mock_rgk.project = lambda dom: {"imbalance": 0.2} if dom == "user_state" else {}
    monkeypatch.setattr("src.substrate.rgk.get_global_rgk",
                        lambda: mock_rgk)

    aid1 = activity_log.start_activity("First", category="work")
    mock_rgk.project = lambda dom: {"imbalance": 0.7} if dom == "user_state" else {}
    aid2 = activity_log.start_activity("Second", category="meeting")

    # Replay — first task должна быть done с surprise_delta
    state = activity_log._replay()
    assert state[aid1]["status"] == "done"
    assert state[aid1]["surprise_delta"] == pytest.approx(0.5, abs=1e-3)
    assert state[aid2]["status"] == "active"
    assert state[aid2]["surprise_at_start"] == pytest.approx(0.7, abs=1e-3)
