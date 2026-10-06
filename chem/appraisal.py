"""Input appraisal — chemistry's response to surprise and novelty: surprise → NE ↑ ⊕ ACh gate (Yu & Dayan 2005);
novelty → DA ↑ weighted by reducible uncertainty, a Wundt curve peaking at the substrate's own typical novelty
(Bromberg-Martin & Hikosaka 2009; Lisman & Grace 2005). Pure, except `arouse` (nudges chem in place)."""

from __future__ import annotations

# structural couplings, chosen; surprise ∈ [0, 1]: a jolt (≈ 0.6) lifts NE by ≈ 0.075 — typical surprise accumulates
# instead of spiking
AROUSAL_NE: float = 0.125       # NE (aperture) per unit surprise
AROUSAL_ACH: float = 0.06       # ACh (plasticity) learning gate, ~half NE
NOVELTY_DA: float = 0.125       # DA per unit novelty — NE's scale: two prediction errors (recognition vs expectation)


def yerkes_dodson(x: float, optimum: float) -> float:
    """Inverted U: +1 at `optimum`, 0 at 0 and 2·optimum, negative past 2·optimum."""
    s = max(0.0, float(x))
    o = max(1e-6, float(optimum))
    return 1.0 - ((s - o) / o) ** 2


def arousal_offsets(
    surprise: float,
    ne_gain: float = AROUSAL_NE,
    ach_gain: float = AROUSAL_ACH,
) -> tuple[float, float]:
    """→ (NE, ACh) offsets ≥ 0."""
    s = max(0.0, float(surprise))
    return ne_gain * s, ach_gain * s


def arouse(chem, surprise: float, ne_gain: float = AROUSAL_NE, ach_gain: float = AROUSAL_ACH) -> tuple[float, float]:
    """Offsets в химию (`nudge`, коридор живого) — один вход речи, звука, голоса и кадра → (ne, ach)."""
    from chem.state import nudge
    ne, ach = arousal_offsets(surprise, ne_gain, ach_gain)
    nudge(chem, 2, ne)
    nudge(chem, 3, ach)
    return ne, ach


def information_gain(novelty: float, optimum: float = 1.0) -> float:
    """Wundt / Berlyne curve ∈ [0, 1], 0 for the redundant and for noise; `optimum` — own typical novelty: ≈ 1 naive
    (everything rewards), dropping as it learns (noise stops rewarding)."""
    return max(0.0, yerkes_dodson(novelty, max(1e-6, float(optimum))))
