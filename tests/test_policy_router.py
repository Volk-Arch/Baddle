"""Tests для src/capacity/policy_router.py — POLICY_TABLE + lookup helpers."""
from src.capacity.policy_router import (
    BUDGET_MAP,
    FILTER_URGENCY_FLOOR,
    POLICY_TABLE,
    get_budget,
    get_policy,
    get_urgency_floor,
)


def test_policy_table_covers_4_main_loops():
    expected = {"R1_Flow", "R2_Stress", "B1_Homeostasis", "B3_Recovery"}
    assert set(POLICY_TABLE.keys()) == expected
    # B4 не competing — не маппится в policy
    assert "B4_Calibration" not in POLICY_TABLE


def test_each_policy_has_4_fields():
    expected_keys = {"filter", "tone", "suggest", "budget_mode"}
    for loop, p in POLICY_TABLE.items():
        assert set(p.keys()) == expected_keys, loop


def test_get_budget_for_each_loop():
    # R1 expanded > B1 derived > R2 minimal > B3 recovery
    assert get_budget("R1_Flow") > get_budget("B1_Homeostasis")
    assert get_budget("B1_Homeostasis") > get_budget("R2_Stress")
    assert get_budget("R2_Stress") > get_budget("B3_Recovery")
    # B1 = 5.0 (current default)
    assert get_budget("B1_Homeostasis") == 5.0


def test_get_urgency_floor_for_each_loop():
    # rest_only highest, loose lowest
    assert get_urgency_floor("B3_Recovery") > get_urgency_floor("R2_Stress")
    assert get_urgency_floor("R2_Stress") > get_urgency_floor("B1_Homeostasis")
    assert get_urgency_floor("B1_Homeostasis") > get_urgency_floor("R1_Flow")


def test_get_policy_unknown_loop_falls_back_to_b1():
    assert get_policy("UnknownLoop") == POLICY_TABLE["B1_Homeostasis"]
    # B4 тоже fallback — не имеет своего mapping
    assert get_policy("B4_Calibration") == POLICY_TABLE["B1_Homeostasis"]


def test_budget_map_covers_all_used_modes():
    used_modes = {p["budget_mode"] for p in POLICY_TABLE.values()}
    assert used_modes <= set(BUDGET_MAP.keys())


def test_filter_urgency_floor_covers_all_used_modes():
    used = {p["filter"] for p in POLICY_TABLE.values()}
    assert used <= set(FILTER_URGENCY_FLOOR.keys())


def test_budget_map_values_descending_strictness():
    # expanded > derived > adaptive > minimal > recovery
    assert BUDGET_MAP["expanded"] > BUDGET_MAP["derived"]
    assert BUDGET_MAP["derived"] > BUDGET_MAP["adaptive"]
    assert BUDGET_MAP["adaptive"] > BUDGET_MAP["minimal"]
    assert BUDGET_MAP["minimal"] > BUDGET_MAP["recovery"]


def test_filter_urgency_floor_values_ascending_strictness():
    assert FILTER_URGENCY_FLOOR["loose"] < FILTER_URGENCY_FLOOR["adaptive"]
    assert FILTER_URGENCY_FLOOR["adaptive"] < FILTER_URGENCY_FLOOR["strict"]
    assert FILTER_URGENCY_FLOOR["strict"] < FILTER_URGENCY_FLOOR["rest_only"]
