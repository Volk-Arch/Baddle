"""Tests для src/capacity/loop_engine.py — 5 stateless петель + select_dominant.

Synthetic substrate dicts для activation functions (быстрые unit tests);
integration через РГК() для granny vs guy posterior demonstration.
"""
from src.capacity.loop_engine import (
    _activate_b1_homeostasis,
    _activate_b3_recovery,
    _activate_b4_calibration,
    _activate_r1_flow,
    _activate_r2_stress,
    activate_loops,
    is_calibrating,
    select_dominant,
)


# ── Substrate fixtures ──────────────────────────────────────────────────────


def _neutral_substrate() -> dict:
    """Все personals 0.5, no pressure, no sync error, no proximities, balance=1.0."""
    return {
        "drift":            0.0,
        "interest_drive":   0.5,
        "stability":        0.5,
        "arousal":          0.5,
        "plasticity":       0.5,
        "recovery":         0.5,
        "valence":          0.5,
        "agency":           0.5,
        "burnout":          0.0,
        "capacity_pressure": 0.0,
        "phys_pressure":     0.0,
        "affect_pressure":   0.0,
        "cogload_pressure":  0.0,
        "short_wave_p": 0.0,
        "long_wave_p":  0.0,
        "ns_overload":  0.0,
        "ns_apathy":    0.0,
        "ns_burnout":   0.0,
        "ns_flow":      0.0,
        "ns_focus":     0.0,
        "sync_err_slow": 0.0,
        "sync_err_fast": 0.0,
        "balance":       1.0,
    }


def _activations_from(s: dict) -> dict:
    return {
        "R1_Flow":         _activate_r1_flow(s),
        "R2_Stress":       _activate_r2_stress(s),
        "B1_Homeostasis":  _activate_b1_homeostasis(s),
        "B3_Recovery":     _activate_b3_recovery(s),
        "B4_Calibration":  _activate_b4_calibration(s),
    }


# ── Per-loop activation tests ───────────────────────────────────────────────


def test_b1_dominates_at_neutral_substrate():
    """Default attractor — neutral substrate selects B1_Homeostasis."""
    s = _neutral_substrate()
    acts = _activations_from(s)
    assert select_dominant(acts) == "B1_Homeostasis"
    # B1 above other main loops (relative comparison, не pin-value)
    assert acts["B1_Homeostasis"] > acts["R1_Flow"]
    assert acts["B1_Homeostasis"] > acts["R2_Stress"]
    assert acts["B1_Homeostasis"] > acts["B3_Recovery"]


def test_r1_dominates_in_flow():
    """Flow-condition substrate selects R1_Flow."""
    s = _neutral_substrate()
    s["drift"] = 0.3                # high positive (high agency)
    s["interest_drive"] = 0.85
    s["long_wave_p"] = 0.8
    s["ns_flow"] = 0.7
    s["sync_err_slow"] = 0.05
    s["capacity_pressure"] = 0.1
    acts = _activations_from(s)
    assert select_dominant(acts) == "R1_Flow"


def test_r2_dominates_in_stress():
    """Stress-condition substrate selects R2_Stress."""
    s = _neutral_substrate()
    s["short_wave_p"] = 0.85
    s["arousal"] = 0.9
    s["sync_err_slow"] = 0.5
    s["ns_overload"] = 0.7
    s["recovery"] = 0.2
    acts = _activations_from(s)
    assert select_dominant(acts) == "R2_Stress"


def test_b3_dominates_in_burnout():
    """Burnout-condition substrate selects B3_Recovery."""
    s = _neutral_substrate()
    s["capacity_pressure"] = 0.9
    s["burnout"] = 0.7
    s["balance"] = 0.3              # low balance triggers B3 weight
    s["ns_burnout"] = 0.6
    s["ns_apathy"] = 0.5
    s["recovery"] = 0.2
    acts = _activations_from(s)
    assert select_dominant(acts) == "B3_Recovery"


def test_b4_always_active_proportional_to_sync_error():
    """B4 monotonic to sync_err; не competing с main loops."""
    s_low = _neutral_substrate()
    s_low["sync_err_slow"] = 0.0
    s_high = _neutral_substrate()
    s_high["sync_err_slow"] = 1.0

    a_low = _activate_b4_calibration(s_low)
    a_high = _activate_b4_calibration(s_high)
    assert a_low < a_high  # monotonic direction
    # B4 не входит в select_dominant независимо от значения
    acts_high = _activations_from(s_high)
    assert select_dominant(acts_high) != "B4_Calibration"


def test_is_calibrating_when_sync_error_high():
    s_low = _neutral_substrate()
    s_high = _neutral_substrate()
    s_high["sync_err_slow"] = 0.8
    assert not is_calibrating(_activations_from(s_low))
    assert is_calibrating(_activations_from(s_high))


# ── select_dominant tests ───────────────────────────────────────────────────


def test_select_dominant_lateral_inhibition():
    # R1 и R2 близкие — gap < 0.10 → fallback B1
    activations = {
        "R1_Flow": 0.65,
        "R2_Stress": 0.62,
        "B1_Homeostasis": 0.5,
        "B3_Recovery": 0.4,
        "B4_Calibration": 0.5,
    }
    assert select_dominant(activations) == "B1_Homeostasis"


def test_select_dominant_clear_winner_above_floor():
    activations = {
        "R1_Flow": 0.85,
        "R2_Stress": 0.50,
        "B1_Homeostasis": 0.5,
        "B3_Recovery": 0.4,
        "B4_Calibration": 0.5,
    }
    assert select_dominant(activations) == "R1_Flow"


def test_select_dominant_below_floor():
    # No one above 0.45 → B1 default
    activations = {
        "R1_Flow": 0.42,
        "R2_Stress": 0.30,
        "B1_Homeostasis": 0.40,
        "B3_Recovery": 0.30,
        "B4_Calibration": 0.5,
    }
    assert select_dominant(activations) == "B1_Homeostasis"


def test_select_dominant_empty_activations_falls_back():
    assert select_dominant({}) == "B1_Homeostasis"


# ── Integration с РГК() ─────────────────────────────────────────────────────


def test_granny_vs_guy_loop_transitions():
    """Same code paths, different posteriors → different activations.

    Granny — низкий arousal/drive baseline → меньше R1, больше B-weights.
    Guy — высокий arousal/drive → больше R1.

    Smoke test: проверяет что activations dict заполняется + ordering ожидаемый.
    Не проверяет absolute thresholds — те зависят от баланса formula.
    """
    from src.substrate.rgk import РГК

    # Granny — slower baseline, lower arousal/drive
    rgk_granny = РГК()
    rgk_granny.personal["aperture"].mean = 0.35
    rgk_granny.personal["gain"].mean = 0.4
    rgk_granny.personal["agency"].mean = 0.45
    rgk_granny.personal["hyst"].mean = 0.55
    rgk_granny.personal["damping"].mean = 0.55

    # Guy — faster baseline, higher arousal/drive
    rgk_guy = РГК()
    rgk_guy.personal["aperture"].mean = 0.6
    rgk_guy.personal["gain"].mean = 0.7
    rgk_guy.personal["agency"].mean = 0.6
    rgk_guy.personal["hyst"].mean = 0.5
    rgk_guy.personal["damping"].mean = 0.5

    acts_granny = activate_loops(rgk_granny)
    acts_guy = activate_loops(rgk_guy)

    assert set(acts_granny.keys()) == set(acts_guy.keys())
    assert all(0.0 <= v <= 1.0 for v in acts_granny.values())
    assert all(0.0 <= v <= 1.0 for v in acts_guy.values())
    # Different posteriors → different R1 (guy higher из-за drift+drive)
    assert acts_guy["R1_Flow"] > acts_granny["R1_Flow"]


def test_activate_loops_returns_5_keys():
    from src.substrate.rgk import РГК
    rgk = РГК()
    acts = activate_loops(rgk)
    assert set(acts.keys()) == {
        "R1_Flow", "R2_Stress", "B1_Homeostasis",
        "B3_Recovery", "B4_Calibration",
    }
    assert all(0.0 <= v <= 1.0 for v in acts.values())
