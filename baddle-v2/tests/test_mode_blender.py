"""Mode blender tests."""

import numpy as np

from core.state_vector import StateVector
from process.mode_blender import (
    DEFAULT_FRAGMENTS,
    BlendComponent,
    blend,
    render_blend,
)


def test_blend_empty_for_neutral_state():
    """All axes at 0.5 → no components above min_deviation."""
    state = StateVector(
        chem=np.full(5, 0.5),
        aux=np.array([0.5, 0.5, 0.5]),  # burnout at 0.5 — also neutral
    )
    assert blend(state, min_deviation=0.15) == []


def test_blend_picks_highest_deviations():
    state = StateVector(
        chem=np.array([0.95, 0.5, 0.5, 0.5, 0.05]),  # gain high, damping low
        aux=np.array([0.5, 0.5, 0.5]),
    )
    components = blend(state, top_n=3, min_deviation=0.15)
    axes = {c.axis for c in components}
    assert "gain" in axes
    assert "damping" in axes


def test_blend_directions_high_and_low():
    state = StateVector(
        chem=np.array([0.9, 0.5, 0.5, 0.5, 0.1]),
        aux=np.array([0.5, 0.5, 0.5]),
    )
    components = blend(state, top_n=5, min_deviation=0.15)
    by_axis = {c.axis: c for c in components}
    assert by_axis["gain"].direction == "high"
    assert by_axis["damping"].direction == "low"


def test_blend_weights_sum_to_one():
    state = StateVector(
        chem=np.array([0.9, 0.1, 0.95, 0.5, 0.5]),
        aux=np.array([0.5, 0.5, 0.5]),
    )
    components = blend(state, top_n=3, min_deviation=0.15)
    total = sum(c.weight for c in components)
    assert abs(total - 1.0) < 1e-6


def test_blend_respects_top_n():
    state = StateVector(
        chem=np.array([0.9, 0.1, 0.95, 0.05, 0.9]),
        aux=np.array([0.5, 0.5, 0.5]),
    )
    components = blend(state, top_n=2, min_deviation=0.15)
    assert len(components) == 2


def test_blend_skips_below_min_deviation():
    state = StateVector(
        chem=np.array([0.55, 0.95, 0.5, 0.5, 0.5]),  # gain dev 0.05, hyst dev 0.45
        aux=np.array([0.5, 0.5, 0.5]),
    )
    components = blend(state, top_n=5, min_deviation=0.15)
    axes = [c.axis for c in components]
    assert "gain" not in axes
    assert "hyst" in axes


def test_blend_skips_burnout_low():
    """burnout has no 'low' fragment (healthy baseline)."""
    state = StateVector(
        chem=np.full(5, 0.5),
        aux=np.array([0.5, 0.5, 0.0]),  # burnout low
    )
    components = blend(state, top_n=5, min_deviation=0.15)
    assert all(c.axis != "burnout" for c in components)


def test_blend_includes_burnout_high():
    state = StateVector(
        chem=np.full(5, 0.5),
        aux=np.array([0.5, 0.5, 0.9]),
    )
    components = blend(state, top_n=5, min_deviation=0.15)
    by_axis = {c.axis: c for c in components}
    assert by_axis["burnout"].direction == "high"


def test_blend_custom_fragments():
    state = StateVector(
        chem=np.array([0.9, 0.5, 0.5, 0.5, 0.5]),
        aux=np.array([0.5, 0.5, 0.5]),
    )
    components = blend(
        state, top_n=1, min_deviation=0.15,
        fragments={"gain": {"high": "CUSTOM"}},
    )
    assert components[0].fragment == "CUSTOM"


def test_render_blend_empty():
    assert render_blend([]) == ""


def test_render_blend_format():
    components = [
        BlendComponent(axis="gain", direction="high", weight=0.6, fragment="engaged"),
        BlendComponent(axis="damping", direction="low", weight=0.4, fragment="energized"),
    ]
    rendered = render_blend(components)
    assert "60% engaged" in rendered
    assert "40% energized" in rendered
    assert " · " in rendered


def test_default_fragments_cover_chem_axes_high_and_low():
    """All 5 chem axes have both directions."""
    for axis in ("gain", "hyst", "aperture", "plasticity", "damping"):
        assert axis in DEFAULT_FRAGMENTS
        assert "high" in DEFAULT_FRAGMENTS[axis]
        assert "low" in DEFAULT_FRAGMENTS[axis]
