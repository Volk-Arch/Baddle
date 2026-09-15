"""Input appraisal — the substrate's directional response to surprise.

Surprise is a measured model-violation (input vs a running input-expectation). It
drives the substrate's chemistry through THEORY-GROUNDED couplings (principle #1 —
a parameter with a theoretical basis doesn't negotiate), never magic per-event
pushes (principle #5):

- AROUSAL (unsigned): unexpected uncertainty → **noradrenaline** (NE / aperture) ↑
  (Yu & Dayan 2005), plus a learning-gate bump on **acetylcholine** (ACh /
  plasticity) — encode the novel. Works from tick 0.
- NOVELTY → INFORMATION GAIN (unsigned): recognition mismatch vs stored memory →
  **dopamine** (DA / gain) ↑, weighted by REDUCIBLE uncertainty — the Wundt
  curiosity curve peaks at the substrate's own typical novelty, so pure noise and the
  redundant neither reward nor (chunk 2) satiate. Dopamine is the common currency for
  reward AND novelty / information (Bromberg-Martin & Hikosaka 2009; hippocampal
  novelty → VTA, Lisman & Grace 2005). See `information_gain`.
- VALENCE (signed) — the organism's OWN appraisal of being moved (NOT an
  evaluation of the user; the user is a force, not a goal):
  - **own ΔF** (Friston preference): moved toward the attractor (F↓) = pleasant;
    thrown off it (F↑) = unpleasant. Experience-dependent (needs a learned
    posterior landscape → ~0 on a cold substrate).
  - **Yerkes-Dodson** cold-start: engagement peaks at MODERATE surprise, turns to
    unease at EXTREME surprise (inverted-U). Works from tick 0; the optimum is an
    auto-calibratable structural constant (feedback_auto_calibration_pattern).

Pure functions here (testable, single source); the runtime applies the arousal to
the chem axes and measures ΔF around it.
"""

from __future__ import annotations

# Structural couplings — auto-calibratable, NOT per-event magic (same status as
# σ / γ / converge_K). Surprise ∈ [0, 1].
# The felt floor: a Russell (valence, arousal) magnitude below this is the centre of the
# circumplex — «нейтрально», no committed emotion. The signed and the unsigned gain both
# anchor to it so that a real push is FELT; the number lives here, where it is used.
FELT_FLOOR: float = 0.15
# NE gain anchored to the felt floor: russell arousal = (chem[2]−0.5)·2, so a JOLT
# (surprise ≈ 0.6) reaches FELT_FLOOR when 2·NE·0.6 = 0.15 → NE ≈ 0.125. A clear jolt
# is felt at once (a startle); typical text (surprise ~0.1–0.35) still accumulates rather
# than spiking — arousal is tonic-by-build, phasic on a real jolt.
AROUSAL_NE: float = 0.125       # NE (aperture) gain per unit surprise
AROUSAL_ACH: float = 0.06       # ACh (plasticity) learning-gate gain (~half NE)
# DA (gain) novelty bonus — sibling of AROUSAL_NE: novelty and surprise are the two
# prediction-errors (recognition vs expectation), comparable felt scale, so a clearly
# novel input (novelty ≈ 0.6) lifts DA the way a jolt lifts NE. Mean-reversion decays it.
NOVELTY_DA: float = 0.125       # DA (gain) gain per unit recognition-novelty
VALENCE_DF_WEIGHT: float = 0.5  # weight on -ΔF (Friston preference)
# A push at the Yerkes-Dodson optimum (peak = 1.0) yields valence = this weight, so
# peak engagement REACHES the felt floor (registers as pleasure), and overwhelm (YD < 0)
# crosses into felt unease — the «signed» half of the appraisal is not invisible.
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
    """ВОЗБУЖДЕНИЕ НА МЕСТЕ — `arousal_offsets` приложены к химии (`nudge`, коридор живого): NE ⊕ ACh.
    Один вход для речи, звука, голоса и кадра; прежде каждый прикладывал смещения сам (09-16). → (ne, ach)."""
    from core.state_vector import nudge
    ne, ach = arousal_offsets(surprise, ne_gain, ach_gain)
    nudge(chem, 2, ne)
    nudge(chem, 3, ach)
    return ne, ach


def information_gain(novelty: float, optimum: float = 1.0) -> float:
    """Reducible-uncertainty weight on novelty — the Wundt / Berlyne curiosity curve.

    Raw novelty (1 − familiarity) rewards ANY unfamiliarity, including pure noise
    (irreducible / aleatoric uncertainty — novel yet UNlearnable). Epistemic value is
    the EXPECTED reduction in uncertainty (active inference): it peaks at MODERATE
    novelty — close enough to relate / assimilate, new enough to learn — and falls to
    0 for the redundant (already known) and the overwhelming (noise / radically alien).
    `optimum` = the substrate's OWN typical novelty (substrate-relative, not magic):
    cold / naive → optimum ≈ 1, so it bootstraps on everything (infant dopamine-
    novelty); as it learns the optimum drops and the curve sharpens → noise stops
    rewarding. Reuses the surprise inverted-U. Returns ∈ [0, 1].
    """
    return max(0.0, yerkes_dodson(novelty, max(1e-6, float(optimum))))
