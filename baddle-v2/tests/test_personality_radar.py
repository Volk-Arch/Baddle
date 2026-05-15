"""Personality-radar direct projections — engagement_scale + focus_scale.

Per memory/project_personality_radar_axes_20260515. Wave 2 adds axes C
(engagement) and E (focus) as pure projections, not anchor-proximity scales.
Both return the same shape as precision_scales items so the UI renders them
uniformly via the unified `radar_scales` dict.
"""
from __future__ import annotations

from dataclasses import dataclass

from core.projections import (
    dmn_tpn_scale, engagement_scale, focus_scale, tempo_scale,
)


@dataclass
class _StubPosterior:
    """Minimal posterior shim — only `safe_ci_width` is read by
    posterior_confidence. Tight CI → high confidence; wide CI → low."""
    ci_width: float

    def safe_ci_width(self) -> float:
        return float(self.ci_width)


# ── engagement_scale ──────────────────────────────────────────────────────


def test_engagement_scale_all_tight_is_left():
    # Tight CIs everywhere → high precision → engaged → left pole (negative)
    posteriors = {
        k: _StubPosterior(ci_width=0.05)
        for k in ("gain", "hyst", "aperture", "plasticity", "damping")
    }
    s = engagement_scale(posteriors)
    assert s["key"] == "engagement"
    assert s["position"] < -0.5
    assert s["dominant_side"] == "left"


def test_engagement_scale_all_wide_is_right():
    # Wide CIs everywhere → low precision → flat → right pole (positive)
    posteriors = {
        k: _StubPosterior(ci_width=1.0)
        for k in ("gain", "hyst", "aperture", "plasticity", "damping")
    }
    s = engagement_scale(posteriors)
    assert s["position"] > 0.5
    assert s["dominant_side"] == "right"


def test_engagement_scale_balanced_when_mid():
    # ci_width 0.5 → confidence 0.5 → position 0
    posteriors = {
        k: _StubPosterior(ci_width=0.5)
        for k in ("gain", "hyst", "aperture", "plasticity", "damping")
    }
    s = engagement_scale(posteriors)
    assert abs(s["position"]) < 0.01
    assert s["balanced"] is True
    assert s["dominant_side"] == "balanced"


def test_engagement_scale_empty_posteriors_balanced():
    # No posteriors → all confidences default 0 → mean 0 → position +1
    # (legitimately «flat» — substrate has no info yet)
    s = engagement_scale({})
    assert s["position"] == 1.0
    assert s["dominant_side"] == "right"


def test_engagement_scale_shape():
    s = engagement_scale({})
    for key in ("key", "label", "left", "right", "position",
                "balanced", "dominant_side", "advice"):
        assert key in s
    assert "Активность" in s["left"]["label"]
    assert "Покой" in s["right"]["label"]


# ── focus_scale ───────────────────────────────────────────────────────────


def test_focus_scale_high_q_is_left():
    # Q=1 → sharp focus → left pole (Фокус)
    s = focus_scale(1.0)
    assert s["key"] == "focus"
    assert s["position"] == -1.0
    assert s["dominant_side"] == "left"


def test_focus_scale_low_q_is_right():
    # Q=0 → blurry / wide spectrum → right pole (Многомерность)
    s = focus_scale(0.0)
    assert s["position"] == 1.0
    assert s["dominant_side"] == "right"


def test_focus_scale_balanced_when_mid():
    s = focus_scale(0.5)
    assert s["position"] == 0.0
    assert s["balanced"] is True


def test_focus_scale_clamps_oob():
    # Out-of-range Q is clamped к [0, 1]
    assert focus_scale(2.0)["position"] == -1.0
    assert focus_scale(-1.0)["position"] == 1.0


def test_focus_scale_shape():
    s = focus_scale(0.5)
    for key in ("key", "label", "left", "right", "position",
                "balanced", "dominant_side", "advice"):
        assert key in s
    assert "Фокус" in s["left"]["label"]
    assert "Многомерность" in s["right"]["label"]


# ── tempo_scale ───────────────────────────────────────────────────────────


def test_tempo_scale_no_hrv_returns_none():
    # No HRV → frequency_proximities returns {} → tempo unavailable, UI
    # keeps the F placeholder.
    assert tempo_scale({}) is None
    assert tempo_scale(None) is None


def test_tempo_scale_long_wave_is_left():
    # Pure long_wave (relaxed tonic carrier) → left pole (Стабильный темп)
    s = tempo_scale({"long_wave": 0.9, "short_wave": 0.05})
    assert s["key"] == "tempo"
    assert s["position"] < -0.5
    assert s["dominant_side"] == "left"


def test_tempo_scale_short_wave_is_right():
    # Pure short_wave (aroused phasic) → right pole (Спайки)
    s = tempo_scale({"long_wave": 0.05, "short_wave": 0.9})
    assert s["position"] > 0.5
    assert s["dominant_side"] == "right"


def test_tempo_scale_balanced_when_equal():
    s = tempo_scale({"long_wave": 0.4, "short_wave": 0.4})
    assert s["position"] == 0.0
    assert s["balanced"] is True


def test_tempo_scale_shape():
    s = tempo_scale({"long_wave": 0.3, "short_wave": 0.6})
    for key in ("key", "label", "left", "right", "position",
                "balanced", "dominant_side", "advice"):
        assert key in s
    assert "Стабильный темп" in s["left"]["label"]
    assert "Спайки" in s["right"]["label"]


# ── dmn_tpn_scale ─────────────────────────────────────────────────────────


def test_dmn_tpn_scale_empty_returns_none():
    assert dmn_tpn_scale([]) is None
    assert dmn_tpn_scale(None) is None


def test_dmn_tpn_scale_below_min_samples_returns_none():
    # Only 10 task ticks → below default min_samples=60
    window = ["user_input"] * 10
    assert dmn_tpn_scale(window) is None


def test_dmn_tpn_scale_ignores_non_dichotomy_origins():
    # decay/hrv/sensor/init не считаются ни DMN ни TPN — they pad the
    # window but don't contribute к the ratio. Min samples is on
    # autonomous+user_input total, not the whole window.
    window = ["decay"] * 200 + ["user_input"] * 30  # only 30 valid → None
    assert dmn_tpn_scale(window) is None


def test_dmn_tpn_scale_all_task_is_left():
    # Pure user_input → ratio_dmn = 0 → position = -1 (Поглощённость)
    window = ["user_input"] * 100
    s = dmn_tpn_scale(window)
    assert s["key"] == "tpn_dmn"
    assert s["position"] == -1.0
    assert s["dominant_side"] == "left"


def test_dmn_tpn_scale_all_autonomous_is_right():
    window = ["autonomous"] * 100
    s = dmn_tpn_scale(window)
    assert s["position"] == 1.0
    assert s["dominant_side"] == "right"


def test_dmn_tpn_scale_balanced_when_even():
    window = ["autonomous"] * 50 + ["user_input"] * 50
    s = dmn_tpn_scale(window)
    assert s["position"] == 0.0
    assert s["balanced"] is True


def test_dmn_tpn_scale_mixed_with_noise():
    # 80 autonomous, 20 user_input + lots of decay → ratio_dmn = 0.8
    window = (
        ["autonomous"] * 80 + ["user_input"] * 20 + ["decay"] * 50 +
        ["hrv"] * 30
    )
    s = dmn_tpn_scale(window)
    # position = 2*0.8 - 1 = 0.6
    assert abs(s["position"] - 0.6) < 0.01
    assert s["dominant_side"] == "right"


def test_dmn_tpn_scale_shape():
    s = dmn_tpn_scale(["autonomous"] * 60)
    for key in ("key", "label", "left", "right", "position",
                "balanced", "dominant_side", "advice"):
        assert key in s
    assert "Поглощённость" in s["left"]["label"]
    assert "Свободный поиск" in s["right"]["label"]
