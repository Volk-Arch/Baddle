"""Capacity policy tests — POLICY_TABLE + get_policy + budget cap + wiring.

Pure-table tests + runtime integration (policy in state_snapshot, the
sync_regime → think max_iter cap, cognition-load gating staying quiet when
System 2 is saturated).
"""

from core.projections import SYNC_REGIMES
from process.capacity_policy import (
    BUDGET_MAP,
    POLICY_TABLE,
    get_policy,
    policy_max_iter,
)


class _FakeGateway:
    """Mock LLMGateway — empty responses so thought_tools degrade к no-ops."""

    def chat(self, user_message, substrate, state, **kwargs):
        return ""


# ── POLICY_TABLE + BUDGET_MAP structure ──────────────────────────────────


def test_policy_table_covers_all_sync_regimes():
    assert set(POLICY_TABLE) == set(SYNC_REGIMES)


def test_policy_entries_have_required_fields():
    for regime, policy in POLICY_TABLE.items():
        assert "tone" in policy, regime
        assert "budget_mode" in policy, regime
        assert "filter_urgency_floor" in policy, regime
        assert 0.0 <= policy["filter_urgency_floor"] <= 1.0, regime


def test_budget_map_covers_every_used_budget_mode():
    used = {p["budget_mode"] for p in POLICY_TABLE.values()}
    assert used <= set(BUDGET_MAP), f"budget_mode without a BUDGET_MAP entry"


# ── get_policy ───────────────────────────────────────────────────────────


def test_get_policy_known_regime():
    p = get_policy("PROTECT")
    assert p["tone"] == "gentle"
    assert p["budget_mode"] == "minimal"


def test_get_policy_unknown_falls_back_to_flow():
    assert get_policy("NONSENSE") == get_policy("FLOW")


def test_get_policy_returns_a_copy():
    """Mutating the returned dict must not corrupt POLICY_TABLE."""
    p = get_policy("FLOW")
    p["tone"] = "MUTATED"
    assert POLICY_TABLE["FLOW"]["tone"] != "MUTATED"


def test_get_policy_accepts_reserved_dominant_loop_arg():
    assert get_policy("FLOW", dominant_loop="R1_Flow") == get_policy("FLOW")


# ── policy_max_iter — the deliberate-LLM budget cap ──────────────────────


def test_policy_max_iter_caps_by_regime():
    # FLOW (expanded=50) lets a 50-request through; PROTECT/REST clamp it.
    assert policy_max_iter("FLOW", 50) == 50
    assert policy_max_iter("PROTECT", 50) == BUDGET_MAP["minimal"]
    assert policy_max_iter("REST", 50) == BUDGET_MAP["recovery"]
    assert policy_max_iter("CONFESS", 50) == BUDGET_MAP["derived"]


def test_policy_max_iter_respects_lower_request():
    # A request below the cap is honoured as-is.
    assert policy_max_iter("FLOW", 3) == 3


def test_policy_max_iter_floors_at_one():
    assert policy_max_iter("FLOW", 0) == 1


# ── Runtime integration ──────────────────────────────────────────────────


def test_state_snapshot_includes_policy():
    from api.runtime import Runtime
    rt = Runtime()
    snap = rt.state_snapshot()
    assert "policy" in snap
    policy = snap["policy"]
    assert "tone" in policy
    assert "budget_mode" in policy
    assert "filter_urgency_floor" in policy


def test_runtime_think_budget_capped_by_regime():
    """REST regime caps the deliberate loop at BUDGET_MAP['recovery'] (5) —
    even when the caller asks for 50."""
    from api.runtime import Runtime
    rt = Runtime()
    rt.llm_gateway = _FakeGateway()
    rt._last_sync_regime = "REST"
    result = rt.think("вопрос для размышления", max_iter=50)
    assert result["iterations"] <= BUDGET_MAP["recovery"]
    assert result["stop_reason"] == "max_iter"


def test_cognition_gating_keeps_autonomic_quiet_when_saturated():
    """System 2 saturated → should_defer_llm True → autonomic LLM probes
    (curiosity_scout / g4_wave_probe) stay gated through a tick burst."""
    from api.runtime import Runtime
    rt = Runtime()
    for _ in range(15):  # well over System 2 capacity (7)
        rt.cognition_load.record_system2(ts=rt.loop.ts, kind="probe")
    assert rt.cognition_load.should_defer_llm(rt.loop.ts) is True
    rt.tick(5)
    kinds = rt.cognition_load.snapshot(rt.loop.ts).get("system2_kinds", {})
    assert "curiosity_scout" not in kinds
    assert "g4_wave_probe" not in kinds


# ── get_policy dominant_loop refinement (chunk 3) ────────────────────────


def test_get_policy_refines_flow_under_r2_stress():
    """FLOW chem-state + an R2_Stress loop (e.g. a short_wave HRV carrier)
    → policy refined down к PROTECT."""
    refined = get_policy("FLOW", dominant_loop="R2_Stress")
    protect = get_policy("PROTECT")
    assert refined["budget_mode"] == protect["budget_mode"]
    assert refined["tone"] == protect["tone"]
    assert refined["refined_from"] == "FLOW"


def test_get_policy_no_refine_for_non_flow_regime():
    """A non-FLOW regime already carries its own guard — not refined."""
    assert get_policy("REST", dominant_loop="R2_Stress") == get_policy("REST")
    assert "refined_from" not in get_policy(
        "PROTECT", dominant_loop="R2_Stress",
    )


def test_get_policy_no_refine_for_non_stress_loop():
    assert get_policy("FLOW", dominant_loop="R1_Flow") == get_policy("FLOW")
    assert get_policy(
        "FLOW", dominant_loop="B1_Homeostasis",
    ) == get_policy("FLOW")


def test_policy_max_iter_refined_by_dominant_loop():
    """FLOW alone allows 50, but an R2_Stress loop caps it к PROTECT's bracket."""
    assert policy_max_iter("FLOW", 50) == BUDGET_MAP["expanded"]
    assert policy_max_iter("FLOW", 50, dominant_loop="R2_Stress") == (
        BUDGET_MAP["minimal"]
    )
