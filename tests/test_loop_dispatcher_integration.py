"""Slice 5 Phase C: Dispatcher.dispatch policy integration.

Verifies что policy override действительно меняет behavior dispatcher'а:
- BUDGET_MAP[budget_mode] заменяет default budget per call
- FILTER_URGENCY_FLOOR[filter] отбрасывает ниже-floor non-critical signals
- Critical signals (≥critical_threshold) bypass urgency floor
- policy=None — backward compat default behavior
"""
import json

import pytest

from src.capacity.policy_router import POLICY_TABLE, get_policy
from src.process.signals import Dispatcher, Signal


def _sig(type_: str, urgency: float, *,
         expires_at: float = 1_000_000.0,
         dedup_key=None) -> Signal:
    return Signal(
        type=type_,
        urgency=urgency,
        content={"type": type_, "text": "x"},
        expires_at=expires_at,
        dedup_key=dedup_key,
    )


@pytest.fixture
def disp(tmp_path):
    return Dispatcher(
        budget_per_window=5,
        window_s=3600.0,
        critical_threshold=0.9,
        drops_file=tmp_path / "throttle_drops.jsonl",
    )


def _read_drops(path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


# ── Backward compat (policy=None) ───────────────────────────────────────────


def test_dispatch_no_policy_uses_default_budget(disp):
    """policy=None → use self.budget_per_window (5), no urgency floor."""
    candidates = [
        _sig("a", 0.4, dedup_key="a"),
        _sig("b", 0.3, dedup_key="b"),
        _sig("c", 0.2, dedup_key="c"),
    ]
    emitted = disp.dispatch(candidates, now=1.0)
    # All under budget, no urgency floor — все 3 эмитятся
    assert len(emitted) == 3


# ── Budget override (Phase C) ───────────────────────────────────────────────


def test_r1_flow_expanded_budget(disp, tmp_path):
    """R1_Flow policy → expanded budget=8 (vs default 5)."""
    policy = get_policy("R1_Flow")
    # 7 candidates с urgency выше R1 floor (loose=0.3) → emit все 7
    candidates = [_sig(f"t{i}", 0.5, dedup_key=f"k{i}") for i in range(7)]
    emitted = disp.dispatch(candidates, now=1.0, policy=policy)
    assert len(emitted) == 7
    # 8th over budget — пишется в drops
    candidates2 = [_sig(f"u{i}", 0.5, dedup_key=f"q{i}") for i in range(3)]
    emitted2 = disp.dispatch(candidates2, now=2.0, policy=policy)
    # budget_used уже 7; expanded=8 → ещё 1 emit, остальные 2 в drops
    assert len(emitted2) == 1


def test_r2_stress_minimal_budget(tmp_path):
    """R2_Stress policy → minimal budget=1 (int(1.5)=1) + strict floor=0.75."""
    disp = Dispatcher(
        budget_per_window=5,
        window_s=3600.0,
        critical_threshold=0.9,
        drops_file=tmp_path / "throttle_drops.jsonl",
    )
    policy = get_policy("R2_Stress")
    # Mix: некоторые выше floor=0.75, некоторые ниже
    candidates = [
        _sig("noise1", 0.5, dedup_key="n1"),  # below floor → drop
        _sig("noise2", 0.6, dedup_key="n2"),  # below floor → drop
        _sig("alert1", 0.8, dedup_key="a1"),  # above floor, non-critical
        _sig("alert2", 0.78, dedup_key="a2"),  # above floor, non-critical
    ]
    emitted = disp.dispatch(candidates, now=1.0, policy=policy)
    # Floor отбрасывает 2 noise → 2 alerts pass; budget=1 → 1 emit (top urgency)
    assert len(emitted) == 1
    assert emitted[0].type == "alert1"
    drops = _read_drops(tmp_path / "throttle_drops.jsonl")
    floor_drops = [d for d in drops if d["ctx"]["reason"] == "urgency_floor"]
    budget_drops = [d for d in drops if d["ctx"]["reason"] == "budget"]
    assert len(floor_drops) == 2
    assert len(budget_drops) == 1


def test_b3_recovery_only_critical(tmp_path):
    """B3_Recovery policy → recovery budget=0 + rest_only floor=0.9.

    Только critical signals (urgency >= critical_threshold=0.9) пройдут.
    """
    disp = Dispatcher(
        budget_per_window=5,
        window_s=3600.0,
        critical_threshold=0.9,
        drops_file=tmp_path / "throttle_drops.jsonl",
    )
    policy = get_policy("B3_Recovery")
    candidates = [
        _sig("normal", 0.7, dedup_key="n"),       # ниже floor 0.9 → drop
        _sig("high", 0.85, dedup_key="h"),        # ниже floor 0.9 → drop
        _sig("critical", 0.95, dedup_key="c"),    # critical bypass floor + budget
    ]
    emitted = disp.dispatch(candidates, now=1.0, policy=policy)
    assert len(emitted) == 1
    assert emitted[0].type == "critical"


def test_critical_bypasses_urgency_floor(tmp_path):
    """Critical urgency (≥0.9) bypass urgency floor независимо от policy."""
    disp = Dispatcher(
        budget_per_window=5,
        window_s=3600.0,
        critical_threshold=0.9,
        drops_file=tmp_path / "throttle_drops.jsonl",
    )
    policy = get_policy("R2_Stress")  # floor=0.75
    candidates = [
        _sig("crit1", 0.95, dedup_key="c1"),   # critical
        _sig("crit2", 0.92, dedup_key="c2"),   # critical
    ]
    emitted = disp.dispatch(candidates, now=1.0, policy=policy)
    # Оба критические — bypass floor И budget
    assert len(emitted) == 2


# ── B1 default ──────────────────────────────────────────────────────────────


def test_b1_homeostasis_matches_default_behavior(tmp_path):
    """B1 derived budget=5, adaptive floor=0.5 — близко к pre-Slice 5 default."""
    disp = Dispatcher(
        budget_per_window=5,
        window_s=3600.0,
        critical_threshold=0.9,
        drops_file=tmp_path / "throttle_drops.jsonl",
    )
    policy = get_policy("B1_Homeostasis")
    # 4 signals выше floor=0.5 → эмитятся
    candidates = [_sig(f"t{i}", 0.6, dedup_key=f"k{i}") for i in range(4)]
    emitted = disp.dispatch(candidates, now=1.0, policy=policy)
    assert len(emitted) == 4


# ── Policy table coverage ───────────────────────────────────────────────────


def test_all_main_loops_have_policy_in_table():
    expected = {"R1_Flow", "R2_Stress", "B1_Homeostasis", "B3_Recovery"}
    assert set(POLICY_TABLE.keys()) == expected


def test_record_tick_accepts_loop_engine_fields(tmp_path, monkeypatch):
    """prime_directive.record_tick: dominant_loop + loop_activations пишутся в jsonl."""
    from src.storage import prime_directive

    monkeypatch.setattr(prime_directive, "_LOG_PATH", str(tmp_path / "pd.jsonl"))

    ok = prime_directive.record_tick(
        sync_error=0.3,
        sync_error_ema_fast=0.28,
        sync_error_ema_slow=0.25,
        imbalance_pressure=0.1,
        silence_pressure=0.05,
        conflict_accumulator=0.0,
        dominant_loop="R1_Flow",
        loop_activations={
            "R1_Flow": 0.78,
            "R2_Stress": 0.42,
            "B1_Homeostasis": 0.55,
            "B3_Recovery": 0.30,
            "B4_Calibration": 0.18,
        },
    )
    assert ok is True

    entries = prime_directive.read_all()
    assert len(entries) == 1
    assert entries[0]["dominant_loop"] == "R1_Flow"
    acts = entries[0]["loop_activations"]
    assert set(acts.keys()) == {
        "R1_Flow", "R2_Stress", "B1_Homeostasis", "B3_Recovery", "B4_Calibration",
    }
    assert acts["R1_Flow"] == 0.78


def test_record_tick_omits_loop_fields_when_none(tmp_path, monkeypatch):
    """Backward compat — старые callers без loop fields пишут entry без них."""
    from src.storage import prime_directive

    monkeypatch.setattr(prime_directive, "_LOG_PATH", str(tmp_path / "pd.jsonl"))

    ok = prime_directive.record_tick(
        sync_error=0.3,
        sync_error_ema_fast=0.28,
        sync_error_ema_slow=0.25,
        imbalance_pressure=0.1,
        silence_pressure=0.05,
        conflict_accumulator=0.0,
    )
    assert ok is True
    entries = prime_directive.read_all()
    assert "dominant_loop" not in entries[0]
    assert "loop_activations" not in entries[0]


def test_aggregate_dominant_loop_counts(tmp_path, monkeypatch):
    """aggregate() returns categorical distribution for dominant_loop."""
    from src.storage import prime_directive

    monkeypatch.setattr(prime_directive, "_LOG_PATH", str(tmp_path / "pd.jsonl"))

    for loop in ("R1_Flow", "R1_Flow", "B1_Homeostasis", "R2_Stress"):
        prime_directive.record_tick(
            sync_error=0.3,
            sync_error_ema_fast=0.28,
            sync_error_ema_slow=0.25,
            imbalance_pressure=0.1,
            silence_pressure=0.05,
            conflict_accumulator=0.0,
            dominant_loop=loop,
        )

    agg = prime_directive.aggregate()
    counts = agg["dominant_loop_counts"]
    assert counts == {"R1_Flow": 2, "B1_Homeostasis": 1, "R2_Stress": 1}
