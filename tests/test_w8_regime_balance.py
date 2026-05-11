"""W8: sync_regime as R/C projection + balance() as control signal.

Покрывает:
  - compute_sync_regime — таблица (user.mode, system.mode, levels) → label
  - is_push_muted — disjunction `mode == 'C'` ∨ `balance > 1.5`
  - is_apathic — `balance < 0.5`

См. docs/rgk-spec.md §6 #1 + #3.
"""
from __future__ import annotations

import pytest

from src.substrate.rgk import РГК
from src.substrate.baddle_observation import (
    compute_sync_regime,
    is_apathic,
    is_push_muted,
    FLOW,
    REST,
    PROTECT,
    CONFESS,
    HYPERRESONANCE_THRESHOLD,
    HYPOSTABILITY_THRESHOLD,
)


def _set_levels(r: РГК, *, u_gain: float, u_hyst: float,
                 s_gain: float, s_hyst: float) -> None:
    r.user.gain.value = u_gain
    r.user.hyst.value = u_hyst
    r.system.gain.value = s_gain
    r.system.hyst.value = s_hyst


# ── compute_sync_regime: R/R branch ────────────────────────────────────────

def test_regime_RR_both_low_returns_REST():
    r = РГК()
    r.user.mode, r.system.mode = "R", "R"
    _set_levels(r, u_gain=0.2, u_hyst=0.2, s_gain=0.2, s_hyst=0.2)
    assert compute_sync_regime(r) == REST


def test_regime_RR_active_returns_FLOW():
    r = РГК()
    r.user.mode, r.system.mode = "R", "R"
    _set_levels(r, u_gain=0.6, u_hyst=0.6, s_gain=0.6, s_hyst=0.6)
    assert compute_sync_regime(r) == FLOW


def test_regime_RR_asymmetric_levels_returns_FLOW():
    """RR + asymmetric levels: synced via mode bits → not PROTECT/CONFESS."""
    r = РГК()
    r.user.mode, r.system.mode = "R", "R"
    _set_levels(r, u_gain=0.2, u_hyst=0.2, s_gain=0.7, s_hyst=0.7)
    assert compute_sync_regime(r) == FLOW


# ── compute_sync_regime: R/C and C/R branches ──────────────────────────────

def test_regime_RC_returns_PROTECT():
    r = РГК()
    r.user.mode, r.system.mode = "R", "C"
    _set_levels(r, u_gain=0.5, u_hyst=0.5, s_gain=0.5, s_hyst=0.5)
    assert compute_sync_regime(r) == PROTECT


def test_regime_CR_returns_CONFESS():
    r = РГК()
    r.user.mode, r.system.mode = "C", "R"
    _set_levels(r, u_gain=0.5, u_hyst=0.5, s_gain=0.5, s_hyst=0.5)
    assert compute_sync_regime(r) == CONFESS


# ── compute_sync_regime: C/C branch (level-asymmetry decides flavor) ───────

def test_regime_CC_user_low_system_high_returns_PROTECT():
    r = РГК()
    r.user.mode, r.system.mode = "C", "C"
    _set_levels(r, u_gain=0.2, u_hyst=0.2, s_gain=0.7, s_hyst=0.7)
    assert compute_sync_regime(r) == PROTECT


def test_regime_CC_user_high_system_low_returns_CONFESS():
    r = РГК()
    r.user.mode, r.system.mode = "C", "C"
    _set_levels(r, u_gain=0.7, u_hyst=0.7, s_gain=0.2, s_hyst=0.2)
    assert compute_sync_regime(r) == CONFESS


def test_regime_CC_ambiguous_returns_FLOW():
    """CC + symmetric levels: mutual rebalance, no clear flavor."""
    r = РГК()
    r.user.mode, r.system.mode = "C", "C"
    _set_levels(r, u_gain=0.5, u_hyst=0.5, s_gain=0.5, s_hyst=0.5)
    assert compute_sync_regime(r) == FLOW


# ── is_push_muted: mode bit + balance disjunction ──────────────────────────

def test_push_muted_false_in_resonance_with_normal_balance():
    r = РГК()
    r.user.mode = "R"
    # Default chem ~0.5 → balance() ≈ 1.0 (in corridor)
    assert is_push_muted(r) is False


def test_push_muted_true_in_counter_wave():
    r = РГК()
    r.user.mode = "C"
    assert is_push_muted(r) is True


def test_push_muted_true_when_balance_above_hyperresonance():
    """balance > 1.5 mute даже при mode='R'."""
    r = РГК()
    r.user.mode = "R"
    # Force balance > 1.5: high (gain × aperture × plasticity), low (hyst × damping)
    r.user.gain.value = 0.95
    r.user.aperture.value = 0.95
    r.user.plasticity.value = 0.95
    r.user.hyst.value = 0.4
    r.user.damping.value = 0.4
    assert r.user.balance() > HYPERRESONANCE_THRESHOLD
    assert is_push_muted(r) is True


def test_push_muted_false_with_low_balance_in_resonance():
    """balance < 0.5 (апатия) НЕ mute push — этим занимается tone gate, не urgency."""
    r = РГК()
    r.user.mode = "R"
    r.user.gain.value = 0.2
    r.user.aperture.value = 0.2
    r.user.plasticity.value = 0.2
    r.user.hyst.value = 0.95
    r.user.damping.value = 0.95
    assert r.user.balance() < HYPOSTABILITY_THRESHOLD
    assert is_push_muted(r) is False


# ── is_apathic ─────────────────────────────────────────────────────────────

def test_apathic_false_at_neutral_balance():
    r = РГК()
    assert is_apathic(r) is False


def test_apathic_true_below_hypostability_threshold():
    r = РГК()
    r.user.gain.value = 0.2
    r.user.aperture.value = 0.2
    r.user.plasticity.value = 0.2
    r.user.hyst.value = 0.95
    r.user.damping.value = 0.95
    assert r.user.balance() < HYPOSTABILITY_THRESHOLD
    assert is_apathic(r) is True


def test_apathic_false_at_hyperresonance():
    """balance > 1.5 — мания, НЕ апатия."""
    r = РГК()
    r.user.gain.value = 0.95
    r.user.aperture.value = 0.95
    r.user.plasticity.value = 0.95
    r.user.hyst.value = 0.4
    r.user.damping.value = 0.4
    assert is_apathic(r) is False


# ── compute_resonance_quality (Wave 3, single-resonator paradigm) ─────────

def test_resonance_quality_returns_expected_dict_structure():
    from src.substrate.baddle_observation import compute_resonance_quality
    r = РГК()
    result = compute_resonance_quality(r)
    assert set(result.keys()) >= {"label", "key", "emoji", "distance", "quality"}
    assert isinstance(result["label"], str)
    assert isinstance(result["distance"], float)
    assert 0.0 <= result["quality"] <= 1.0


def test_resonance_quality_at_flow_attractor():
    """Setting chem к flow profile → ближайший attractor key='flow'."""
    from src.substrate.baddle_observation import compute_resonance_quality
    r = РГК()
    # Flow profile from user_state_map._STATES:
    # ("flow", 0.70, 0.60, 0.60, 0.70, 0.50, ...)
    r.user.gain.value = 0.70       # DA
    r.user.hyst.value = 0.60        # 5HT
    r.user.aperture.value = 0.60    # NE
    r.user.plasticity.value = 0.70  # ACh
    r.user.damping.value = 0.50     # GABA
    result = compute_resonance_quality(r)
    assert result["key"] == "flow"
    assert result["quality"] > 0.9  # Very close к attractor


def test_resonance_quality_at_overload_attractor():
    """Setting chem к overload profile → key='overload'."""
    from src.substrate.baddle_observation import compute_resonance_quality
    r = РГК()
    # Overload: (0.50, 0.20, 1.00, 0.50, 0.15)
    r.user.gain.value = 0.50
    r.user.hyst.value = 0.20
    r.user.aperture.value = 1.00
    r.user.plasticity.value = 0.50
    r.user.damping.value = 0.15
    result = compute_resonance_quality(r)
    assert result["key"] == "overload"


def test_resonance_quality_far_from_attractors_lower():
    """Centroid (0.5 across axes) — finds nearest but не perfect match.

    Quality monotone: closer к attractor → higher quality. Far state
    has measurable distance > 0.1.
    """
    from src.substrate.baddle_observation import compute_resonance_quality
    r = РГК()
    r.user.gain.value = 0.5
    r.user.hyst.value = 0.5
    r.user.aperture.value = 0.5
    r.user.plasticity.value = 0.5
    r.user.damping.value = 0.5
    result = compute_resonance_quality(r)
    assert 0.0 <= result["quality"] <= 1.0
    assert result["distance"] > 0.1   # Not zero — между attractors
    # Quality strictly less than perfect flow position
    r.user.gain.value = 0.70
    r.user.hyst.value = 0.60
    r.user.aperture.value = 0.60
    r.user.plasticity.value = 0.70
    r.user.damping.value = 0.50
    perfect = compute_resonance_quality(r)
    assert result["quality"] < perfect["quality"]


# ── classify_stuck_pattern (Wave 4 Layer 3) ───────────────────────────────


def test_classify_stuck_pattern_healthy_baseline():
    """Fresh RGK с default posteriors → healthy classification."""
    from src.substrate.baddle_observation import classify_stuck_pattern
    r = РГК()
    result = classify_stuck_pattern(r)
    assert result["classification"] == "healthy"
    assert result["stuck"] is False
    assert result["should_disrupt"] is False


def test_classify_stuck_pattern_overconfident_detected():
    """Variance shrunk + high evidence → overconfident axis detected."""
    from src.substrate.baddle_observation import classify_stuck_pattern
    r = РГК()
    r.personal["gain"].variance = 0.001
    r.personal["gain"].evidence_count = 100
    result = classify_stuck_pattern(r)
    assert result["stuck"] is True
    assert "gain" in result["overconfident_axes"]


def test_classify_stuck_pattern_floor_pinned_detected():
    """Posterior at Layer 1 floor → floor_pinned detected."""
    from src.substrate.baddle_observation import classify_stuck_pattern
    r = РГК()
    r.personal["gain"].mean = 0.15        # at floor
    r.personal["gain"].evidence_count = 30
    result = classify_stuck_pattern(r)
    assert result["stuck"] is True
    assert "gain" in result["floor_pinned_axes"]


def test_classify_stuck_pattern_depression_disrupts():
    """Stuck + low valence + low arousal → depression, disrupt."""
    from src.substrate.baddle_observation import classify_stuck_pattern
    r = РГК()
    r.personal["gain"].mean = 0.15            # floor pinned
    r.personal["valence"].mean = -0.5         # negative
    r.personal["aperture"].mean = 0.30        # low arousal
    result = classify_stuck_pattern(r)
    assert result["classification"] == "depression"
    assert result["should_disrupt"] is True


def test_classify_stuck_pattern_rumination_disrupts():
    """Stuck + low valence + moderate arousal → rumination, disrupt."""
    from src.substrate.baddle_observation import classify_stuck_pattern
    r = РГК()
    r.personal["gain"].variance = 0.001
    r.personal["gain"].evidence_count = 100
    r.personal["valence"].mean = -0.4         # negative
    r.personal["aperture"].mean = 0.55        # moderate arousal
    result = classify_stuck_pattern(r)
    assert result["classification"] == "rumination"
    assert result["should_disrupt"] is True


def test_classify_stuck_pattern_focus_no_disrupt():
    """Stuck + positive valence + healthy arousal → focus, DON'T disrupt."""
    from src.substrate.baddle_observation import classify_stuck_pattern
    r = РГК()
    r.personal["gain"].variance = 0.001
    r.personal["gain"].evidence_count = 100
    r.personal["valence"].mean = 0.3          # positive
    r.personal["aperture"].mean = 0.6         # healthy arousal
    result = classify_stuck_pattern(r)
    assert result["classification"] == "focus"
    assert result["should_disrupt"] is False


# ── compute_self_eval_score (Wave 4 Layer 4) ──────────────────────────────


def test_self_eval_score_empty_categories():
    """No personal_categories tracked → optimistic 1.0 cold start."""
    from src.substrate.baddle_observation import compute_self_eval_score
    r = РГК()
    assert compute_self_eval_score(r) == 1.0


def test_self_eval_score_neutral_categories():
    """All category posteriors at mean=0.5 → 1.0 (perfectly calibrated)."""
    from src.substrate.baddle_observation import compute_self_eval_score
    from src.substrate.personal_state import BaddleAxisPosterior
    r = РГК()
    r.personal_categories["work"] = BaddleAxisPosterior(
        mean=0.5, variance=0.04, axis_name="work")
    r.personal_categories["learning"] = BaddleAxisPosterior(
        mean=0.5, variance=0.04, axis_name="learning")
    assert compute_self_eval_score(r) == pytest.approx(1.0)


def test_self_eval_score_heavily_biased_low():
    """All categories heavily biased → score 0.0 (poor coupling)."""
    from src.substrate.baddle_observation import compute_self_eval_score
    from src.substrate.personal_state import BaddleAxisPosterior
    r = РГК()
    r.personal_categories["work"] = BaddleAxisPosterior(
        mean=0.0, variance=0.04, axis_name="work")
    r.personal_categories["learning"] = BaddleAxisPosterior(
        mean=1.0, variance=0.04, axis_name="learning")
    assert compute_self_eval_score(r) == pytest.approx(0.0)


def test_self_eval_score_moderate_bias():
    """Posterior at 0.3 → deviation 0.4 → score 0.6."""
    from src.substrate.baddle_observation import compute_self_eval_score
    from src.substrate.personal_state import BaddleAxisPosterior
    r = РГК()
    r.personal_categories["work"] = BaddleAxisPosterior(
        mean=0.3, variance=0.04, axis_name="work")
    # |0.3 - 0.5| * 2 = 0.4 deviation → score = 1 - 0.4 = 0.6
    assert compute_self_eval_score(r) == pytest.approx(0.6)
