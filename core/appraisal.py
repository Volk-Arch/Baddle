"""Input appraisal — the substrate's chemical response to surprise and novelty.

- arousal (unsigned): unexpected uncertainty → NE ↑ (Yu & Dayan 2005) plus an ACh learning-gate bump;
- novelty → information gain: DA ↑ weighted by reducible uncertainty, a Wundt curve peaking at the substrate's own
  typical novelty (Bromberg-Martin & Hikosaka 2009; Lisman & Grace 2005);
- valence (signed; the organism's own appraisal of being moved, not of the user): −ΔF (Friston preference) plus a
  Yerkes-Dodson inverted-U that carries valence on a cold substrate.
Pure functions, except `arouse`, which nudges the chem vector in place.
"""

from __future__ import annotations

# Structural couplings; surprise ∈ [0, 1].
# Felt floor: a Russell (valence, arousal) magnitude below this is the neutral centre of the circumplex; the signed and
# unsigned gains anchor to it so that a real push is felt.
FELT_FLOOR: float = 0.15
# NE gain anchored to the felt floor: arousal = (chem[2] − 0.5)·2, so a jolt (surprise ≈ 0.6) reaches FELT_FLOOR at
# NE ≈ 0.125; typical surprise accumulates instead of spiking.
AROUSAL_NE: float = 0.125       # NE (aperture) gain per unit surprise
AROUSAL_ACH: float = 0.06       # ACh (plasticity) learning-gate gain (~half NE)
# DA novelty gain on the same scale as NE: novelty and surprise are the two prediction errors (recognition vs
# expectation).
NOVELTY_DA: float = 0.125       # DA (gain) gain per unit recognition-novelty
VALENCE_DF_WEIGHT: float = 0.5  # weight on -ΔF (Friston preference)
# A push at the Yerkes-Dodson peak yields valence = FELT_FLOOR: peak engagement is felt as pleasure, overwhelm (YD < 0)
# as unease.
VALENCE_YD_WEIGHT: float = FELT_FLOOR
SURPRISE_OPTIMUM: float = 0.3   # Yerkes-Dodson engagement peak (arousal optimum)


def yerkes_dodson(surprise: float, optimum: float = SURPRISE_OPTIMUM) -> float:
    """Inverted-U engagement curve. +1 at `optimum`, 0 at 0 and 2·optimum,
    increasingly negative past 2·optimum (overwhelm/unease at extreme surprise)."""
    s = max(0.0, float(surprise))
    o = max(1e-6, float(optimum))
    return 1.0 - ((s - o) / o) ** 2


def appraise_valence(
    surprise: float,
    delta_f: float,
    df_weight: float = VALENCE_DF_WEIGHT,
    yd_weight: float = VALENCE_YD_WEIGHT,
    optimum: float = SURPRISE_OPTIMUM,
) -> float:
    """Signed valence nudge = own-ΔF (Friston preference) + Yerkes-Dodson shim.

    `delta_f` = F_after − F_before across the arousal shove. F lower = closer to
    the attractor (preferred), so moving toward lower F (Δ<0) is pleasant → −Δ>0.
    On a cold substrate ΔF≈0, so the Yerkes-Dodson term carries valence.
    """
    return -df_weight * float(delta_f) + yd_weight * yerkes_dodson(surprise, optimum)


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
