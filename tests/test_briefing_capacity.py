"""Capacity briefing causal explanation (Capacity полишинг — todo-21).

Покрывает `_capacity_causal_explanation` — group raw `capacity_reason`
codes by contour (phys / affect / cogload) и render human-readable text.
"""
from src.process.briefings import (
    _capacity_causal_explanation,
    _CAPACITY_REASON_TO_CONTOUR,
)


def test_empty_reasons_returns_all_ok():
    assert _capacity_causal_explanation([]) == "все три контура ok"


def test_single_phys_reason_renders_with_contour_label():
    out = _capacity_causal_explanation(["hrv_coherence_low"])
    assert out.startswith("тело:")
    assert "HRV" in out


def test_burnout_high_grouped_under_phys():
    out = _capacity_causal_explanation(["burnout_high"])
    assert "тело:" in out
    assert "burnout" in out


def test_serotonin_dopamine_grouped_under_affect():
    out = _capacity_causal_explanation(["serotonin_low", "dopamine_low"])
    assert "эмоции:" in out
    assert "серотонин" in out
    assert "дофамин" in out


def test_cogload_high_grouped_under_cogload():
    out = _capacity_causal_explanation(["cogload_high"])
    assert "когнитивная нагрузка:" in out
    assert "перегруз" in out


def test_multi_contour_separated_by_dot():
    """Reasons из двух контуров → две группы через ' · '."""
    out = _capacity_causal_explanation(["hrv_coherence_low", "cogload_high"])
    assert "тело:" in out
    assert "когнитивная нагрузка:" in out
    assert " · " in out


def test_reasons_in_same_contour_joined_by_comma():
    """Несколько reasons в одном контуре — comma-separated, без duplicate label."""
    out = _capacity_causal_explanation(["hrv_coherence_low", "burnout_high"])
    assert out.count("тело:") == 1
    assert "HRV" in out and "burnout" in out
    assert ", " in out


def test_unknown_reason_falls_through_as_other():
    """Unknown reason код проходит как-есть в bucket 'other'."""
    out = _capacity_causal_explanation(["serotonin_low", "future_unknown_code"])
    assert "эмоции:" in out
    assert "future_unknown_code" in out


def test_contour_render_order_phys_affect_cogload():
    """Render order — phys → affect → cogload (canonical ВНС → лимбика → кора)."""
    out = _capacity_causal_explanation(
        ["cogload_high", "hrv_coherence_low", "serotonin_low"]
    )
    phys_pos = out.find("тело:")
    affect_pos = out.find("эмоции:")
    cogload_pos = out.find("когнитивная нагрузка:")
    assert 0 <= phys_pos < affect_pos < cogload_pos


def test_reason_to_contour_map_covers_known_codes():
    """Все 5 raw кодов из rgk.project('capacity').reasons покрыты."""
    expected = {
        "hrv_coherence_low",
        "burnout_high",
        "serotonin_low",
        "dopamine_low",
        "cogload_high",
    }
    assert expected == set(_CAPACITY_REASON_TO_CONTOUR)
