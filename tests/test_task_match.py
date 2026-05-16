"""Task × substrate state match — fatigue / strain / bucket projections.

V1 `task_state_match.py` port (2026-05-15). Pure functions on dicts; no
Runtime needed. См. `process/task_match.py`.
"""

from process.task_match import (
    BUCKET_HIGH,
    BUCKET_LOW,
    DILATION_ALPHA,
    FATIGUE_MULT_MAX,
    FATIGUE_MULT_MIN,
    NAMED_STATE_PENALTY,
    STRAIN_WARN_THRESHOLD,
    cognitive_strain_warning,
    effective_duration_minutes,
    fatigue_multiplier,
    state_bucket,
)


# ── fatigue_multiplier ───────────────────────────────────────────────────


def test_fatigue_multiplier_min_when_no_load():
    """Zero cost = zero base term; no named_state penalty → MIN."""
    cost = {"phys": 0.0, "affect": 0.0, "cogload": 0.0}
    pressure = {"phys": 0.0, "affect": 0.0, "cogload": 0.0}
    assert fatigue_multiplier(cost, pressure) == FATIGUE_MULT_MIN


def test_fatigue_multiplier_clamps_max():
    """Heavy task + max pressure + max named_state penalties → clamped."""
    cost = {"phys": 1.0, "affect": 1.0, "cogload": 1.0}
    pressure = {"phys": 1.0, "affect": 1.0, "cogload": 1.0}
    ns = {"overload": 1.0, "burnout": 1.0, "apathy": 1.0}
    assert fatigue_multiplier(cost, pressure, ns) == FATIGUE_MULT_MAX


def test_fatigue_multiplier_cogload_most_sensitive():
    """α_cogload (0.7) > α_phys (0.6) — cogload dilation drives faster.
    Use cost=1.0 so result lifts above MIN clamp to see distinct values."""
    pressure_cog_only = {"phys": 0.0, "affect": 0.0, "cogload": 0.6}
    cost_cog = {"phys": 0.0, "affect": 0.0, "cogload": 1.0}
    pressure_phys_only = {"phys": 0.6, "affect": 0.0, "cogload": 0.0}
    cost_phys = {"phys": 1.0, "affect": 0.0, "cogload": 0.0}
    mult_cog = fatigue_multiplier(cost_cog, pressure_cog_only)
    mult_phys = fatigue_multiplier(cost_phys, pressure_phys_only)
    # cog-heavy task under cogload-pressure dilates more чем phys-heavy
    # task под same-magnitude phys-pressure
    assert mult_cog > mult_phys
    assert mult_cog > 1.0  # above MIN clamp
    assert mult_phys > 1.0


def test_fatigue_multiplier_named_state_penalty_additive():
    """named_state penalty adds к base (not clamped away). Base нужен >=
    1.0 (MIN clamp), penalty then shifts up within [1.0, 2.0]."""
    # Base = full cost-weighted dilation under zero pressure → exactly 1.0
    cost = {"phys": 0.33, "affect": 0.33, "cogload": 0.34}
    pressure = {"phys": 0.0, "affect": 0.0, "cogload": 0.0}
    base_only = fatigue_multiplier(cost, pressure)
    # sum cost = 1.0 → base = 1.0 (no dilation; pressure = 0)
    assert abs(base_only - 1.0) < 1e-9
    # Add overload proximity 1.0 → penalty 0.4 added к base
    ns_overload = {"overload": 1.0}
    with_penalty = fatigue_multiplier(cost, pressure, ns_overload)
    assert abs(with_penalty - (1.0 + NAMED_STATE_PENALTY["overload"])) < 1e-9


# ── effective_duration_minutes ───────────────────────────────────────────


def test_effective_duration_none_when_no_base():
    cost = {"cogload": 0.5}
    pressure = {"cogload": 0.5}
    assert effective_duration_minutes(None, cost, pressure) is None


def test_effective_duration_inflates_with_pressure():
    """30 min base × multiplier ≥ 30."""
    cost = {"phys": 0.0, "affect": 0.0, "cogload": 0.7}
    pressure = {"phys": 0.0, "affect": 0.0, "cogload": 0.8}
    eff = effective_duration_minutes(30, cost, pressure)
    assert eff is not None
    assert eff > 30


# ── cognitive_strain_warning ─────────────────────────────────────────────


def test_strain_no_warn_when_below_threshold():
    cost = {"cogload": 0.2, "affect": 0.2}
    pressure = {"cogload": 0.3, "affect": 0.3}
    result = cognitive_strain_warning(cost, pressure)
    assert result["warn"] is False
    assert result["severity"] < STRAIN_WARN_THRESHOLD


def test_strain_warn_when_cogload_strain_high():
    cost = {"cogload": 0.8, "affect": 0.2}
    pressure = {"cogload": 0.7, "affect": 0.2}
    result = cognitive_strain_warning(cost, pressure)
    assert result["warn"] is True
    assert result["severity"] >= STRAIN_WARN_THRESHOLD
    assert any("когнитивная" in r for r in result["reasons"])


def test_strain_warn_includes_named_state_when_overload():
    cost = {"cogload": 0.8, "affect": 0.2}
    pressure = {"cogload": 0.7, "affect": 0.2}
    ns = {"overload": 0.6}
    result = cognitive_strain_warning(cost, pressure, ns)
    assert result["warn"] is True
    assert any("overload" in r for r in result["reasons"])


def test_strain_phys_strain_ignored():
    """phys not part of strain (motor switching cheap per V1 spec)."""
    cost = {"phys": 1.0, "cogload": 0.0, "affect": 0.0}
    pressure = {"phys": 1.0, "cogload": 0.0, "affect": 0.0}
    assert cognitive_strain_warning(cost, pressure)["warn"] is False


# ── state_bucket ─────────────────────────────────────────────────────────


def test_state_bucket_green_when_low_pressure():
    pressure = {"phys": 0.2, "affect": 0.1, "cogload": 0.3}
    assert state_bucket(pressure) == "green"


def test_state_bucket_yellow_in_middle():
    # max pressure between LOW and HIGH thresholds
    peak = (BUCKET_LOW + BUCKET_HIGH) / 2
    pressure = {"phys": peak, "affect": 0.0, "cogload": 0.0}
    assert state_bucket(pressure) == "yellow"


def test_state_bucket_red_when_peak_high():
    pressure = {"phys": 0.1, "affect": 0.2, "cogload": 0.9}
    assert state_bucket(pressure) == "red"


def test_state_bucket_handles_empty():
    assert state_bucket({}) == "green"


# ── DILATION_ALPHA + NAMED_STATE_PENALTY constants smoke ────────────────


def test_dilation_alpha_cogload_highest():
    """V1 ordering preserved: cogload (0.7) > phys (0.6) > affect (0.5).
    Cogload most sensitive (cognitive degrades fastest under pressure);
    affect smallest dilation magnitude."""
    assert DILATION_ALPHA["cogload"] > DILATION_ALPHA["phys"] > DILATION_ALPHA["affect"]


def test_named_state_penalty_overload_largest():
    assert (
        NAMED_STATE_PENALTY["overload"]
        > NAMED_STATE_PENALTY["burnout"]
        > NAMED_STATE_PENALTY["apathy"]
    )
