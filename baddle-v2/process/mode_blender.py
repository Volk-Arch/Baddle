"""Mode Blender — continuous amplitude-weighted prompt blending.

Replaces v1 14 discrete modes (R1_Flow / R2_Stress / B1_Homeostasis /
B3_Recovery / B4_Calibration etc.) с continuous blend по axes deviations
от midpoint. Top-N axes contribute weighted directional fragments.

См. ../../docs/target-architecture.md § Layer 3c.
"""

from __future__ import annotations

from dataclasses import dataclass

from core.state_vector import AUX_AXES, CHEM_AXES, StateVector


# Per-axis directional fragments. "low" optional для axes где low = healthy
# baseline (e.g. burnout).
DEFAULT_FRAGMENTS: dict[str, dict[str, str]] = {
    "gain": {
        "high": "engaged drive, responsive к positive direction",
        "low": "cautious, skeptical, holding back",
    },
    "hyst": {
        "high": "stable, settled, grounded",
        "low": "volatile, uncertain, shifting",
    },
    "aperture": {
        "high": "alert, wide attention, aroused",
        "low": "narrow focus, calm, unaroused",
    },
    "plasticity": {
        "high": "curious, learning, strategy-flexible",
        "low": "settled patterns, rigid",
    },
    "damping": {
        "high": "restful, quiet, inhibitory",
        "low": "energized, disinhibited, restless",
    },
    "valence": {
        "high": "positive affect, openness",
        "low": "negative affect, withdrawal",
    },
    "agency": {
        "high": "decisive, in-control",
        "low": "drifting, passive",
    },
    "burnout": {
        "high": "exhausted, depleted",
        # "low" omitted — default healthy state, не informative
    },
}


@dataclass
class BlendComponent:
    axis: str
    direction: str  # "high" | "low"
    weight: float  # normalized [0, 1], sum across components = 1
    fragment: str


def blend(
    state: StateVector,
    top_n: int = 3,
    min_deviation: float = 0.15,
    fragments: dict[str, dict[str, str]] | None = None,
) -> list[BlendComponent]:
    """Pick top-N axes by deviation от 0.5, return weighted fragments.

    Axes ближе чем `min_deviation` к midpoint skipped (too neutral).
    Axes без registered fragment в direction skipped (e.g. burnout-low).
    """
    fragments = fragments or DEFAULT_FRAGMENTS
    names = CHEM_AXES + AUX_AXES
    values = list(state.chem) + list(state.aux)

    candidates: list[tuple[str, float, str]] = []
    for name, value in zip(names, values):
        deviation = abs(float(value) - 0.5)
        if deviation < min_deviation:
            continue
        direction = "high" if value >= 0.5 else "low"
        if name not in fragments or direction not in fragments[name]:
            continue
        candidates.append((name, deviation, direction))

    candidates.sort(key=lambda x: x[1], reverse=True)
    top = candidates[:top_n]

    if not top:
        return []

    total = sum(dev for _, dev, _ in top)
    if total == 0:
        return []

    return [
        BlendComponent(
            axis=name,
            direction=direction,
            weight=dev / total,
            fragment=fragments[name][direction],
        )
        for name, dev, direction in top
    ]


def render_blend(components: list[BlendComponent]) -> str:
    """Render как human-readable string. Example: '60% engaged · 40% energized'.

    NaN-guard skips broken components (substrate blow-up scenarios).
    """
    import math
    if not components:
        return ""
    parts: list[str] = []
    for c in components:
        if not math.isfinite(c.weight):
            continue
        parts.append(f"{int(c.weight * 100)}% {c.fragment}")
    return " · ".join(parts)
