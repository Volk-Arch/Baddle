"""Task × current state match — fatigue multiplier, strain warning,
overrun calibration tests.
"""
import pytest

from src.process.task_state_match import (
    OVERRUN_RATIO_THRESHOLD,
    cognitive_strain_warning,
    effective_duration_minutes,
    fatigue_multiplier,
    is_overrun,
    state_bucket,
    state_snapshot,
)
from src.substrate.rgk import РГК


pytestmark = pytest.mark.usefixtures("temp_data_dir")


# ── fatigue_multiplier ──────────────────────────────────────────────────


def _set_capacity(rgk, *, phys=0.0, affect=0.0, cogload=0.0,
                    overall=None):
    """Override project('capacity') return для теста — patch через monkey.

    Set chem axes так, чтобы capacity computation вышел в желаемые pressures.
    Простой shortcut: monkey-patch project method.
    """
    captured = {
        "phys_pressure": phys,
        "affect_pressure": affect,
        "cogload_pressure": cogload,
        "pressure": overall if overall is not None else max(phys, affect, cogload),
    }
    real_project = rgk.project

    def patched(domain):
        if domain == "capacity":
            return captured
        return real_project(domain)
    rgk.project = patched  # type: ignore[method-assign]


def test_fatigue_multiplier_green_state_returns_one():
    rgk = РГК()
    _set_capacity(rgk, phys=0.0, affect=0.0, cogload=0.0, overall=0.0)
    task = {"contours": {"phys": 0.2, "affect": 0.3, "cogload": 0.5}}
    mult = fatigue_multiplier(task, rgk)
    # Green = no penalty. Σ contours × 1.0 + 0 = 1.0
    assert 0.99 <= mult <= 1.01


def test_fatigue_multiplier_red_cogload_heavy_task_high_penalty():
    """Cogload-heavy task в red cogload зоне — significant slowdown."""
    rgk = РГК()
    _set_capacity(rgk, cogload=1.0, overall=1.0)
    task = {"contours": {"phys": 0.05, "affect": 0.15, "cogload": 0.80}}
    mult = fatigue_multiplier(task, rgk)
    # cogload 0.80 × (1 + 0.7 × 1.0) = 0.80 × 1.7 = 1.36
    # phys 0.05 × 1.0 + affect 0.15 × 1.0 = 0.20
    # total ≈ 1.56
    assert mult > 1.5


def test_fatigue_multiplier_phys_heavy_task_minor_penalty():
    """Phys-heavy task под high cogload — minimal slowdown."""
    rgk = РГК()
    _set_capacity(rgk, cogload=1.0, overall=1.0)
    task = {"contours": {"phys": 0.80, "affect": 0.10, "cogload": 0.10}}
    mult = fatigue_multiplier(task, rgk)
    # phys-heavy: cogload 0.10 × (1 + 0.7) + phys 0.80 × 1.0 + affect 0.10 = 0.17 + 0.80 + 0.10 = 1.07
    assert mult < 1.15


def test_fatigue_multiplier_clamped_to_max():
    rgk = РГК()
    _set_capacity(rgk, phys=1.0, affect=1.0, cogload=1.0, overall=1.0)
    task = {"contours": {"phys": 0.33, "affect": 0.33, "cogload": 0.34}}
    mult = fatigue_multiplier(task, rgk)
    assert mult <= 2.0


# ── effective_duration_minutes ──────────────────────────────────────────


def test_effective_duration_none_if_no_estimate():
    rgk = РГК()
    _set_capacity(rgk, overall=0.5)
    assert effective_duration_minutes({"estimated_duration_min": None}, rgk) is None


def test_effective_duration_grows_in_red_zone():
    rgk = РГК()
    _set_capacity(rgk, cogload=1.0, overall=1.0)
    task = {"estimated_duration_min": 30,
            "contours": {"phys": 0.05, "affect": 0.15, "cogload": 0.80}}
    eff = effective_duration_minutes(task, rgk)
    assert eff > 40  # ~30 × 1.55


# ── cognitive_strain_warning ─────────────────────────────────────────────


def test_strain_warning_silent_when_relaxed():
    rgk = РГК()
    _set_capacity(rgk)
    task = {"contours": {"phys": 0.2, "affect": 0.3, "cogload": 0.5}}
    w = cognitive_strain_warning(task, rgk)
    assert w["warn"] is False


def test_strain_warning_triggers_when_cogload_meets_pressure():
    rgk = РГК()
    _set_capacity(rgk, cogload=0.8)
    task = {"contours": {"phys": 0.1, "affect": 0.1, "cogload": 0.8}}
    w = cognitive_strain_warning(task, rgk)
    assert w["warn"] is True
    assert w["severity"] >= 0.6
    assert any("когнитив" in r.lower() for r in w["reasons"])


def test_strain_warning_phys_heavy_safe_in_cogload_red():
    """Phys-heavy task в red cogload — НЕ должна warn'ить."""
    rgk = РГК()
    _set_capacity(rgk, cogload=1.0)
    task = {"contours": {"phys": 0.9, "affect": 0.05, "cogload": 0.05}}
    w = cognitive_strain_warning(task, rgk)
    assert w["warn"] is False


# ── state_bucket / state_snapshot ────────────────────────────────────────


def test_state_bucket_green_yellow_red():
    rgk = РГК()
    _set_capacity(rgk, overall=0.10)
    assert state_bucket(rgk) == "green"
    _set_capacity(rgk, overall=0.50)
    assert state_bucket(rgk) == "yellow"
    _set_capacity(rgk, overall=0.80)
    assert state_bucket(rgk) == "red"


def test_state_snapshot_includes_pressure_and_bucket():
    rgk = РГК()
    _set_capacity(rgk, phys=0.4, affect=0.5, cogload=0.7, overall=0.7)
    snap = state_snapshot(rgk)
    assert snap["bucket"] == "red"
    assert snap["cogload_pressure"] == 0.7
    assert "balance" in snap


# ── is_overrun ──────────────────────────────────────────────────────────


def test_is_overrun_threshold():
    assert is_overrun(30, 30) is False
    assert is_overrun(30, 39) is False  # exactly at threshold (1.3)
    assert is_overrun(30, 40) is True
    assert is_overrun(30, 60) is True


def test_is_overrun_handles_none():
    assert is_overrun(None, 30) is False
    assert is_overrun(30, None) is False
    assert is_overrun(0, 30) is False


# ── RGK posterior ───────────────────────────────────────────────────────


def test_rgk_overrun_risk_identity_below_min_samples():
    rgk = РГК()
    rgk.emit_task_overrun("work", "red", True)
    rgk.emit_task_overrun("work", "red", True)
    # 2 < 3 min samples → prior 0.3
    assert rgk.category_overrun_risk("work", "red") == 0.3


def test_rgk_overrun_risk_after_min_samples():
    rgk = РГК()
    rgk.emit_task_overrun("work", "red", True)
    rgk.emit_task_overrun("work", "red", True)
    rgk.emit_task_overrun("work", "red", False)
    # 3 samples, 2/3 overrun
    assert rgk.category_overrun_risk("work", "red") == pytest.approx(2 / 3)


def test_rgk_overrun_per_bucket_independence():
    rgk = РГК()
    for _ in range(3):
        rgk.emit_task_overrun("work", "green", False)
    for _ in range(3):
        rgk.emit_task_overrun("work", "red", True)
    assert rgk.category_overrun_risk("work", "green") == 0.0
    assert rgk.category_overrun_risk("work", "red") == 1.0


def test_rgk_overrun_serialize_roundtrip():
    rgk = РГК()
    for _ in range(3):
        rgk.emit_task_overrun("work", "red", True)
    rgk.emit_task_overrun("work", "green", False)
    dump = rgk.serialize_user()
    rgk2 = РГК()
    rgk2.load_user(dump)
    assert rgk2._category_overrun_state["work"]["red"] == {
        "completed": 3, "overrun": 3,
    }
    assert rgk2.category_overrun_risk("work", "red") == 1.0


# ── Integration через storage hooks ─────────────────────────────────────


def test_start_task_writes_state_snapshot():
    from src.storage import tasks
    from src.substrate import get_global_rgk, reset_global_rgk
    reset_global_rgk()
    rgk = get_global_rgk()
    _set_capacity(rgk, phys=0.4, affect=0.5, cogload=0.7, overall=0.7)
    tid = tasks.add_task("Test", category="work")
    tasks.start_task(tid)
    t = tasks.get_task(tid)
    snap = t.get("state_snapshot_at_start")
    assert isinstance(snap, dict)
    assert snap.get("bucket") == "red"


def test_complete_task_emits_overrun_observation(monkeypatch):
    from src.storage import tasks, activity_log
    from src.substrate import get_global_rgk, reset_global_rgk
    reset_global_rgk()
    rgk = get_global_rgk()
    _set_capacity(rgk, cogload=0.8, overall=0.8)

    tid = tasks.add_task("Heavy", category="work",
                          estimated_duration_min=30)
    tasks.start_task(tid)
    # Mock _resolve_actual_duration_min → simulate 50min actual (> 1.3 × 30)
    monkeypatch.setattr(tasks, "_resolve_actual_duration_min",
                        lambda task: 50.0)
    tasks.complete_task(tid)
    # Bucket = red (cogload 0.8 → overall 0.8)
    state = rgk._category_overrun_state.get("work", {}).get("red")
    assert state is not None
    assert state["completed"] == 1
    assert state["overrun"] == 1


def test_complete_task_no_overrun_when_within_estimate(monkeypatch):
    from src.storage import tasks
    from src.substrate import get_global_rgk, reset_global_rgk
    reset_global_rgk()
    rgk = get_global_rgk()
    _set_capacity(rgk)  # green
    tid = tasks.add_task("Easy", category="work",
                          estimated_duration_min=30)
    tasks.start_task(tid)
    monkeypatch.setattr(tasks, "_resolve_actual_duration_min",
                        lambda task: 28.0)
    tasks.complete_task(tid)
    state = rgk._category_overrun_state.get("work", {}).get("green")
    assert state["completed"] == 1
    assert state["overrun"] == 0


# ── Briefing integration ────────────────────────────────────────────────


def test_briefing_tasks_card_shows_warning_chip_when_strained(monkeypatch):
    """cogload-heavy task под moderate cogload pressure (passes vector
    cost filter с low V) → strain warning triggers."""
    from src.process.briefings import _briefing_tasks
    from src.storage import tasks
    from src.substrate import get_global_rgk, reset_global_rgk
    reset_global_rgk()
    rgk = get_global_rgk()
    # cogload_pressure=0.6 → headroom 0.4; warn threshold 0.8*0.6=0.48 > 0.4
    _set_capacity(rgk, cogload=0.6, overall=0.3)

    tid = tasks.add_task("Cognitive heavy", category="work",
                          estimated_complexity=0.3,
                          estimated_duration_min=30,
                          # Low V → low cost → passes filter
                          volume=0.2, uncertainty=0.1, interest=0.6,
                          contours={"phys": 0.05, "affect": 0.15,
                                     "cogload": 0.80})
    tasks.schedule_task(tid)

    section = _briefing_tasks(loop=None)
    assert section is not None
    assert any(a.get("label", "").startswith("⚠")
                for a in section.get("actions", []))
    items = section.get("items") or []
    assert any(i.get("kind") == "violation" for i in items)


def test_briefing_tasks_no_warning_phys_heavy(monkeypatch):
    """Phys-heavy task под cogload_pressure — НЕ должна warn'иться."""
    from src.process.briefings import _briefing_tasks
    from src.storage import tasks
    from src.substrate import get_global_rgk, reset_global_rgk
    reset_global_rgk()
    rgk = get_global_rgk()
    _set_capacity(rgk, cogload=0.6, overall=0.3)

    tid = tasks.add_task("Walk", category="health",
                          estimated_complexity=0.2,
                          volume=0.2, uncertainty=0.1, interest=0.7,
                          contours={"phys": 0.85, "affect": 0.10,
                                     "cogload": 0.05})
    tasks.schedule_task(tid)
    section = _briefing_tasks(loop=None)
    assert section is not None
    assert not any(a.get("label", "").startswith("⚠")
                    for a in section.get("actions", []))
