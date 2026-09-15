"""Input appraisal — the substrate's chemical response to surprise and novelty.

- arousal (unsigned): unexpected uncertainty → NE ↑ (Yu & Dayan 2005) plus an ACh learning-gate bump;
- novelty → information gain: DA ↑ weighted by reducible uncertainty, a Wundt curve peaking at the substrate's own
  typical novelty (Bromberg-Martin & Hikosaka 2009; Lisman & Grace 2005).
Pure functions, except `arouse`, which nudges the chem vector in place.
"""

from __future__ import annotations

# Structural couplings; surprise ∈ [0, 1]. A jolt (surprise ≈ 0.6) lifts NE by ≈ 0.075: typical surprise accumulates
# instead of spiking.
AROUSAL_NE: float = 0.125       # NE (aperture) gain per unit surprise
AROUSAL_ACH: float = 0.06       # ACh (plasticity) learning-gate gain (~half NE)
# DA novelty gain on the same scale as NE: novelty and surprise are the two prediction errors (recognition vs
# expectation).
NOVELTY_DA: float = 0.125       # DA (gain) gain per unit recognition-novelty


def yerkes_dodson(x: float, optimum: float) -> float:
    """Inverted-U curve: +1 at `optimum`, 0 at 0 and 2·optimum, increasingly negative past 2·optimum."""
    s = max(0.0, float(x))
    o = max(1e-6, float(optimum))
    return 1.0 - ((s - o) / o) ** 2


def arousal_offsets(
    surprise: float,
    ne_gain: float = AROUSAL_NE,
    ach_gain: float = AROUSAL_ACH,
) -> tuple[float, float]:
    """(NE/aperture, ACh/plasticity) chem offsets for a given surprise.

    Surprise → arousal (NE) + a learning-gate bump (ACh). Unsigned, ≥ 0.
    """
    s = max(0.0, float(surprise))
    return ne_gain * s, ach_gain * s


def arouse(chem, surprise: float, ne_gain: float = AROUSAL_NE, ach_gain: float = AROUSAL_ACH) -> tuple[float, float]:
    """Возбуждение на месте: `arousal_offsets` приложены к химии (`nudge`, коридор живого) — NE ⊕ ACh.
    Один вход для речи, звука, голоса и кадра. → (ne, ach)."""
    from core.state_vector import nudge
    ne, ach = arousal_offsets(surprise, ne_gain, ach_gain)
    nudge(chem, 2, ne)
    nudge(chem, 3, ach)
    return ne, ach


def information_gain(novelty: float, optimum: float = 1.0) -> float:
    """Reducible-uncertainty weight on novelty — the Wundt / Berlyne curiosity curve, ∈ [0, 1].

    Epistemic value peaks at moderate novelty and falls to 0 for the redundant and for noise. `optimum` is the
    substrate's own typical novelty: ≈ 1 when naive (everything rewards), dropping as it learns (noise stops rewarding).
    """
    return max(0.0, yerkes_dodson(novelty, max(1e-6, float(optimum))))
