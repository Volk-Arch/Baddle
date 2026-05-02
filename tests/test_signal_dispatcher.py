"""Unit tests для src/process/signals.py.

Проверяем contract Dispatcher: filter expired → urgency floor → dedup →
sort → budget gate с critical bypass + drop logging в JSONL формате.

Slice 5: budget + filter управляются `policy` per-call (Rule 10 — no
fallback default). Tests строят explicit policy bundles для каждого
testового сценария.
"""
import json
import pytest

from src.process.signals import Signal, Dispatcher


# ── Test policies ───────────────────────────────────────────────────────────
#
# POLICY_TABLE имеет 4 combinations (filter × budget_mode). Tests могут
# использовать custom combinations чтобы изолировать budget vs floor effects.
# Floor=loose (0.3) пропускает почти все urgency'и → testing budget gate.
# Budget=minimal (1) / recovery (0) → testing budget exhaustion.

def _policy(filter_mode: str = "loose", budget_mode: str = "expanded") -> dict:
    """Build Policy bundle. Defaults: loose + expanded (most permissive)."""
    return {
        "filter": filter_mode,
        "tone": "neutral",      # not tested by Dispatcher
        "suggest": "maintain",  # not tested by Dispatcher
        "budget_mode": budget_mode,
    }


LOOSE_EXPANDED = _policy("loose", "expanded")          # floor=0.3, budget=8
LOOSE_DERIVED = _policy("loose", "derived")            # floor=0.3, budget=5
LOOSE_MINIMAL = _policy("loose", "minimal")            # floor=0.3, budget=1
LOOSE_RECOVERY = _policy("loose", "recovery")          # floor=0.3, budget=0
ADAPTIVE_DERIVED = _policy("adaptive", "derived")      # floor=0.5, budget=5
STRICT_MINIMAL = _policy("strict", "minimal")          # floor=0.75, budget=1


# ── Helpers ────────────────────────────────────────────────────────────────

def _sig(type_: str, urgency: float = 0.5, *,
         expires_at: float = 1_000_000.0,
         dedup_key=None, source=None,
         accumulating: bool = False) -> Signal:
    """Build a Signal with sane defaults для test."""
    return Signal(
        type=type_,
        urgency=urgency,
        content={"type": type_, "severity": "info", "text": f"hello {type_}"},
        expires_at=expires_at,
        dedup_key=dedup_key,
        source=source,
        accumulating=accumulating,
    )


@pytest.fixture
def disp(tmp_path):
    """Dispatcher с window=1h, drops в tmp. Budget per call (Slice 5)."""
    return Dispatcher(
        window_s=3600.0,
        critical_threshold=0.9,
        drops_file=tmp_path / "throttle_drops.jsonl",
    )


def _read_drops(path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


# ── Signal dataclass ───────────────────────────────────────────────────────

def test_signal_construction_defaults():
    s = Signal(type="x", urgency=0.5, content={}, expires_at=100.0)
    assert s.dedup_key is None
    assert s.source is None
    assert s.type == "x"
    assert s.urgency == 0.5


def test_signal_full_construction():
    s = Signal(type="dmn_bridge", urgency=0.7,
               content={"text": "hi"}, expires_at=200.0,
               dedup_key="dmn_bridge:42", source="detect_dmn_bridge")
    assert s.dedup_key == "dmn_bridge:42"
    assert s.source == "detect_dmn_bridge"


# ── Dispatcher: empty / single ─────────────────────────────────────────────

def test_empty_candidates_returns_empty(disp):
    assert disp.dispatch([], now=100.0, push_muted=False, policy=LOOSE_EXPANDED) == []


def test_single_candidate_emitted(disp):
    s = _sig("morning_briefing", urgency=0.5)
    out = disp.dispatch([s], now=100.0, push_muted=False, policy=LOOSE_EXPANDED)
    assert out == [s]


# ── Filter expired ─────────────────────────────────────────────────────────

def test_expired_signal_dropped(disp, tmp_path):
    s = _sig("dmn_bridge", urgency=0.8, expires_at=99.0, source="detect_dmn_bridge")
    out = disp.dispatch([s], now=100.0, push_muted=False, policy=LOOSE_EXPANDED)
    assert out == []
    drops = _read_drops(tmp_path / "throttle_drops.jsonl")
    assert len(drops) == 1
    assert drops[0]["check"] == "dmn_bridge"
    assert drops[0]["ctx"]["reason"] == "expired"
    assert drops[0]["ctx"]["urgency"] == 0.8
    assert drops[0]["ctx"]["source"] == "detect_dmn_bridge"
    assert drops[0]["ctx"]["expires_in_s"] == -1.0


def test_expired_at_now_dropped(disp):
    """expires_at == now → expired (≤, не <)"""
    s = _sig("x", expires_at=100.0)
    assert disp.dispatch([s], now=100.0, push_muted=False, policy=LOOSE_EXPANDED) == []


def test_alive_signal_passes_filter(disp):
    s = _sig("x", expires_at=101.0)
    assert disp.dispatch([s], now=100.0, push_muted=False, policy=LOOSE_EXPANDED) == [s]


# ── Dedup ──────────────────────────────────────────────────────────────────

def test_same_dedup_key_in_window_blocked(disp, tmp_path):
    s1 = _sig("recurring_lag", urgency=0.4, dedup_key="recurring_lag:42")
    s2 = _sig("recurring_lag", urgency=0.4, dedup_key="recurring_lag:42")

    out1 = disp.dispatch([s1], now=100.0, push_muted=False, policy=LOOSE_EXPANDED)
    out2 = disp.dispatch([s2], now=200.0, push_muted=False, policy=LOOSE_EXPANDED)

    assert out1 == [s1]
    assert out2 == []
    drops = _read_drops(tmp_path / "throttle_drops.jsonl")
    assert any(d["ctx"]["reason"] == "dedup" for d in drops)


def test_dedup_expires_after_window(disp):
    s1 = _sig("recurring_lag", dedup_key="recurring_lag:42")
    s2 = _sig("recurring_lag", dedup_key="recurring_lag:42")

    disp.dispatch([s1], now=100.0, push_muted=False, policy=LOOSE_EXPANDED)
    out = disp.dispatch([s2], now=100.0 + 3601.0, push_muted=False, policy=LOOSE_EXPANDED)

    assert out == [s2]


def test_different_dedup_keys_pass_independently(disp):
    s1 = _sig("recurring_lag", dedup_key="recurring_lag:1")
    s2 = _sig("recurring_lag", dedup_key="recurring_lag:2")
    s3 = _sig("recurring_lag", dedup_key="recurring_lag:3")
    out = disp.dispatch([s1, s2, s3], now=100.0, push_muted=False, policy=LOOSE_EXPANDED)
    assert out == [s1, s2, s3]


def test_no_dedup_key_no_dedup(disp):
    """dedup_key=None → дедупликация выключена."""
    s1 = _sig("dmn_bridge")
    s2 = _sig("dmn_bridge")
    out = disp.dispatch([s1, s2], now=100.0, push_muted=False, policy=LOOSE_EXPANDED)
    assert len(out) == 2


# ── Sort by urgency desc ───────────────────────────────────────────────────

def test_sort_by_urgency_desc(disp):
    """3 сигнала в порядке urgency desc."""
    a = _sig("a", urgency=0.3)
    b = _sig("b", urgency=0.8)
    c = _sig("c", urgency=0.5)
    out = disp.dispatch([a, b, c], now=100.0, push_muted=False, policy=LOOSE_EXPANDED)
    assert [s.type for s in out] == ["b", "c", "a"]


def test_sort_stable_by_type_secondary(disp):
    """Same urgency → sort by type для повторяемости."""
    a = _sig("zzz", urgency=0.5)
    b = _sig("aaa", urgency=0.5)
    out = disp.dispatch([a, b], now=100.0, push_muted=False, policy=LOOSE_EXPANDED)
    assert [s.type for s in out] == ["aaa", "zzz"]


# ── Budget gate ────────────────────────────────────────────────────────────

def test_budget_limits_non_critical(disp, tmp_path):
    """LOOSE_MINIMAL (budget=1, floor=0.3) → top-1 emit, остальное в drops."""
    sigs = [_sig(f"t{i}", urgency=0.5) for i in range(3)]
    out = disp.dispatch(sigs, now=100.0, push_muted=False, policy=LOOSE_MINIMAL)
    assert len(out) == 1
    drops = _read_drops(tmp_path / "throttle_drops.jsonl")
    budget_drops = [d for d in drops if d["ctx"]["reason"] == "budget"]
    assert len(budget_drops) == 2


def test_critical_bypass_budget(disp):
    """urgency≥0.9 эмитится даже при пустом budget."""
    sigs = [_sig(f"t{i}", urgency=0.5) for i in range(1)]
    disp.dispatch(sigs, now=100.0, push_muted=False, policy=LOOSE_MINIMAL)
    # Теперь budget=0, но critical всё равно проходит
    crit = _sig("coherence_crit", urgency=0.95)
    out = disp.dispatch([crit], now=100.0, push_muted=False, policy=LOOSE_MINIMAL)
    assert out == [crit]


def test_critical_does_not_consume_budget(disp):
    """Critical signal не уменьшает budget для последующих non-critical."""
    crit = _sig("crit", urgency=0.95)
    disp.dispatch([crit], now=100.0, push_muted=False, policy=LOOSE_MINIMAL)
    # Critical не съедает budget=1
    sig = _sig("t0", urgency=0.5)
    out = disp.dispatch([sig], now=100.0, push_muted=False, policy=LOOSE_MINIMAL)
    assert len(out) == 1


def test_budget_resets_after_window(disp):
    sigs1 = [_sig(f"a{i}", urgency=0.5) for i in range(1)]
    disp.dispatch(sigs1, now=100.0, push_muted=False, policy=LOOSE_MINIMAL)
    # Budget exhausted
    sigs2 = [_sig("late", urgency=0.5)]
    assert disp.dispatch(sigs2, now=100.0, push_muted=False, policy=LOOSE_MINIMAL) == []
    # После window — budget восстанавливается
    out = disp.dispatch([_sig("after_window", urgency=0.5)],
                         now=100.0 + 3601.0, push_muted=False, policy=LOOSE_MINIMAL)
    assert len(out) == 1


def test_critical_at_threshold_exactly(disp):
    """urgency = critical_threshold (0.9) → bypass'ит budget."""
    sigs = [_sig(f"t{i}", urgency=0.5) for i in range(1)]
    disp.dispatch(sigs, now=100.0, push_muted=False, policy=LOOSE_MINIMAL)
    boundary = _sig("boundary", urgency=0.9)
    out = disp.dispatch([boundary], now=100.0, push_muted=False, policy=LOOSE_MINIMAL)
    assert out == [boundary]


# ── Drop log format ────────────────────────────────────────────────────────

def test_drop_log_format_compatible_with_legacy(disp, tmp_path):
    """Drops пишутся в backward-compat формате со старым `_log_throttle_drop`:
    `{"ts", "check", "ctx": {reason, ...}}`. Старые анализаторы работают.
    """
    sigs = [_sig(f"t{i}", urgency=0.5,
                 dedup_key=f"k{i}",
                 source=f"detect_t{i}")
            for i in range(3)]
    disp.dispatch(sigs, now=100.0, push_muted=False, policy=LOOSE_MINIMAL)

    drops = _read_drops(tmp_path / "throttle_drops.jsonl")
    assert len(drops) == 2  # budget=1 → 2 dropped

    for d in drops:
        assert "ts" in d
        assert "check" in d
        assert "ctx" in d
        assert "reason" in d["ctx"]
        assert "urgency" in d["ctx"]
        assert "dedup_key" in d["ctx"]
        assert "expires_in_s" in d["ctx"]
        assert "source" in d["ctx"]


def test_drop_log_no_file_when_none(tmp_path):
    """drops_file=None → ничего не пишется (graceful)."""
    disp = Dispatcher(drops_file=None)
    s = _sig("x", urgency=0.5)
    out = disp.dispatch([s], now=100.0, push_muted=False, policy=LOOSE_RECOVERY)
    # budget=0 → всё в drops, но drops_file=None → silent skip
    assert out == []


# ── Status / introspection ────────────────────────────────────────────────

def test_status_after_emissions(disp):
    sigs = [_sig(f"t{i}", urgency=0.5, dedup_key=f"k{i}") for i in range(2)]
    disp.dispatch(sigs, now=100.0, push_muted=False, policy=LOOSE_EXPANDED)
    s = disp.status(now=100.0)
    assert s["emitted_in_window"] == 2
    assert set(s["dedup_keys_active"]) == {"k0", "k1"}
    # Budget per-call (Slice 5) — нет single budget_remaining
    assert "budget_remaining" not in s
    assert "budget_per_window" not in s


def test_status_empty(disp):
    s = disp.status(now=100.0)
    assert s["emitted_in_window"] == 0
    assert s["dedup_keys_active"] == []


# ── Combined scenarios ─────────────────────────────────────────────────────

def test_mixed_scenario_critical_dedup_budget(disp, tmp_path):
    """Realistic scenario: critical + budget-fitted + dedup'd + expired.
    Все 4 ветки drop работают параллельно."""
    sigs = [
        _sig("coherence_crit", urgency=0.95),                    # critical → emit
        _sig("morning_briefing", urgency=0.8),                    # budget → emit
        _sig("recurring_lag", urgency=0.4, dedup_key="rec:1"),    # budget → emit
        _sig("dmn_bridge", urgency=0.6),                          # budget → emit
        _sig("evening_retro", urgency=0.7),                       # budget → emit (5th)
        _sig("expired_x", urgency=0.5, expires_at=99.0),          # expired → drop
    ]
    out = disp.dispatch(sigs, now=100.0, push_muted=False, policy=LOOSE_DERIVED)
    types = {s.type for s in out}
    assert "coherence_crit" in types
    assert "morning_briefing" in types
    assert "expired_x" not in types
    # 1 critical (bypass) + 4 non-critical (fit budget=5, expired drop)
    assert len(out) == 5


def test_recurring_lag_per_goal_dedup(disp):
    """Per-goal dedup: разные goals одного типа alert проходят, тот же goal
    дважды — нет."""
    g1_first = _sig("recurring_lag", dedup_key="recurring_lag:goal_1")
    g2_first = _sig("recurring_lag", dedup_key="recurring_lag:goal_2")
    g1_second = _sig("recurring_lag", dedup_key="recurring_lag:goal_1")

    out1 = disp.dispatch([g1_first, g2_first], now=100.0,
                          push_muted=False, policy=LOOSE_EXPANDED)
    out2 = disp.dispatch([g1_second], now=200.0,
                          push_muted=False, policy=LOOSE_EXPANDED)

    assert len(out1) == 2
    assert out2 == []


# ── Counter-wave (Правило 7) ───────────────────────────────────────────────

def test_counter_wave_reduces_push_urgency(disp):
    """push_muted=True понижает urgency push-style сигналов на 0.3."""
    sync_seeking = _sig("sync_seeking", urgency=0.95)
    out = disp.dispatch([sync_seeking], now=100.0,
                         push_muted=True, policy=LOOSE_EXPANDED)
    # Push-mute reduces urgency для push-style сигналов (direction matters,
    # exact penalty value structural — не pin).
    assert len(out) == 1
    assert out[0].urgency < sync_seeking.urgency


def test_counter_wave_does_not_affect_non_push(disp):
    """push_muted=True не трогает urgency не-push сигналов (dmn_bridge etc)."""
    bridge = _sig("dmn_bridge", urgency=0.6)
    out = disp.dispatch([bridge], now=100.0,
                         push_muted=True, policy=LOOSE_EXPANDED)
    assert len(out) == 1
    assert out[0].urgency == pytest.approx(0.6, abs=1e-6)


def test_counter_wave_default_mode_R_no_effect(disp):
    """push_muted=False — push-сигналы проходят без изменений."""
    sync = _sig("sync_seeking", urgency=0.7)
    out = disp.dispatch([sync], now=100.0,
                         push_muted=False, policy=LOOSE_EXPANDED)
    assert len(out) == 1
    assert out[0].urgency == pytest.approx(0.7, abs=1e-6)


def test_counter_wave_critical_loses_bypass(disp):
    """При push_muted=True даже critical sync_seeking (0.95→0.65) теряет bypass
    и попадает в budget gate."""
    fillers = [_sig("dmn_bridge", urgency=0.5, dedup_key=f"f{i}") for i in range(1)]
    disp.dispatch(fillers, now=100.0, push_muted=False, policy=LOOSE_MINIMAL)
    sync = _sig("sync_seeking", urgency=0.95)
    out = disp.dispatch([sync], now=101.0,
                         push_muted=True, policy=LOOSE_MINIMAL)
    assert out == []   # budget full + reduced urgency не bypass'ит


# ── W14.5c: accumulating bypass ────────────────────────────────────────────


def test_accumulating_bypasses_counter_wave(disp):
    """W14.5c: accumulating Signals не получают counter-wave penalty
    в Dispatcher (workspace.select применяет её позже)."""
    sig = _sig("observation_suggestion", urgency=0.7, accumulating=True)
    out = disp.dispatch([sig], now=100.0,
                         push_muted=True, policy=LOOSE_EXPANDED)
    assert len(out) == 1
    assert out[0].urgency == 0.7  # без −0.3 penalty


def test_accumulating_bypasses_budget(disp):
    """W14.5c: accumulating не считается в budget. 5 ноды → все 5 emitted
    несмотря на budget=1 у non-accumulating."""
    sigs = [_sig("observation_suggestion", urgency=0.5, dedup_key=f"o{i}",
                  accumulating=True) for i in range(5)]
    out = disp.dispatch(sigs, now=100.0, push_muted=False, policy=LOOSE_MINIMAL)
    assert len(out) == 5


def test_accumulating_keeps_dedup(disp):
    """W14.5c: accumulating всё ещё dedup'ятся в Dispatcher."""
    sig1 = _sig("observation_suggestion", urgency=0.5, dedup_key="same",
                 accumulating=True)
    sig2 = _sig("observation_suggestion", urgency=0.5, dedup_key="same",
                 accumulating=True)
    out1 = disp.dispatch([sig1], now=100.0, push_muted=False, policy=LOOSE_EXPANDED)
    out2 = disp.dispatch([sig2], now=101.0, push_muted=False, policy=LOOSE_EXPANDED)
    assert len(out1) == 1
    assert len(out2) == 0


def test_accumulating_drops_expired(disp):
    """W14.5c: expired filter работает для accumulating тоже."""
    sig = _sig("observation_suggestion", urgency=0.5,
                expires_at=99.0, accumulating=True)
    out = disp.dispatch([sig], now=100.0, push_muted=False, policy=LOOSE_EXPANDED)
    assert out == []


# ── Slice 5 Phase C: urgency floor (Rule 10 — policy required) ─────────────

def test_urgency_floor_drops_below_threshold(disp, tmp_path):
    """STRICT_MINIMAL: floor=0.75 → urgency=0.5 dropped on floor (не budget)."""
    sigs = [
        _sig("low", urgency=0.5),    # below 0.75 floor → drop
        _sig("high", urgency=0.8),   # above floor, fits budget=1
    ]
    out = disp.dispatch(sigs, now=100.0, push_muted=False, policy=STRICT_MINIMAL)
    assert len(out) == 1
    assert out[0].type == "high"
    drops = _read_drops(tmp_path / "throttle_drops.jsonl")
    floor_drops = [d for d in drops if d["ctx"]["reason"] == "urgency_floor"]
    assert len(floor_drops) == 1


def test_urgency_floor_critical_bypasses(disp):
    """Critical (≥0.9) bypass urgency floor regardless of policy."""
    crit = _sig("crit", urgency=0.95)
    low = _sig("low", urgency=0.5)
    out = disp.dispatch([crit, low], now=100.0,
                         push_muted=False, policy=STRICT_MINIMAL)
    # crit bypass'ит и floor (0.75) и budget (1); low ниже floor → drop
    assert len(out) == 1
    assert out[0].type == "crit"
