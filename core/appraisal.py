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
# NE gain anchored to the affect floor like valence: russell arousal = (chem[2]−0.5)·2,
# so a JOLT (surprise ≈ 0.6) reaches RUSSELL_FELT_FLOOR (0.15) when 2·NE·0.6 = 0.15 →
# NE ≈ 0.125. A clear jolt is felt at once (a startle); typical text (surprise ~0.1–0.35)
# still accumulates rather than spiking — arousal is tonic-by-build, phasic on a real jolt.
AROUSAL_NE: float = 0.125       # NE (aperture) gain per unit surprise
AROUSAL_ACH: float = 0.06       # ACh (plasticity) learning-gate gain (~half NE)
# DA (gain) novelty bonus — sibling of AROUSAL_NE: novelty and surprise are the two
# prediction-errors (recognition vs expectation), comparable felt scale, so a clearly
# novel input (novelty ≈ 0.6) lifts DA the way a jolt lifts NE. Mean-reversion decays it.
NOVELTY_DA: float = 0.125       # DA (gain) gain per unit recognition-novelty
VALENCE_DF_WEIGHT: float = 0.5  # weight on -ΔF (Friston preference)
# Anchored to the affect observability floor (core.projections.RUSSELL_FELT_FLOOR
# = 0.15): a push at the Yerkes-Dodson optimum (peak = 1.0) yields valence = this
# weight, so peak engagement REACHES the felt floor (registers as pleasure / colours
# the avatar), and overwhelm (YD < 0) crosses into felt unease — the «signed» half of
# the appraisal stops being invisible. A test keeps the two values linked. Was 0.06
# (peak 0.06 < floor → directional valence never surfaced).
VALENCE_YD_WEIGHT: float = 0.15
SURPRISE_OPTIMUM: float = 0.3   # Yerkes-Dodson engagement peak (arousal optimum)
# Structure gate — the «is it LEARNABLE» half of signal-from-noise (the term §7
# needs). Distance/novelty says «new»; char-transition typicality says «new yet
# STRUCTURED, not key-mash». A noise form-typicality is an extreme OUTLIER below
# the substrate's OWN typical input (measured: ~30σ down), so the gate lives in
# the outlier TAIL: form within the normal band (≥ mean − OK·σ) is fully learnable;
# only the tail down to mean − K·σ ramps to 0; key-mash sits past it. Substrate-
# relative — mean/σ are the substrate's own running input distribution, no magic floor.
FORM_OK_SIGMA: float = 1.0      # within-normal band — typicality ≥ mean−σ → fully learnable
FORM_OUTLIER_K: float = 4.0     # outlier cutoff — typicality ≤ mean−K·σ → noise (zero)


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


def novelty_da_offset(
    novelty: float, optimum: float = 1.0, da_gain: float = NOVELTY_DA,
) -> float:
    """DA (gain) offset for input INFORMATION GAIN — `da_gain × information_gain`.

    Dopamine is the common currency for reward AND novelty / information (Bromberg-
    Martin & Hikosaka 2009); hippocampal novelty drives VTA dopamine (Lisman & Grace
    2005). But the reward rides the REDUCIBLE part (information gain, see
    `information_gain`), not raw novelty, so noise and the radically-alien don't pay.
    The sibling of surprise → NE. Unsigned, ≥ 0.
    """
    return da_gain * information_gain(novelty, optimum)


def form_learnability(typicality: float, typ_mean: float, typ_sigma: float) -> float:
    """Structure weight ∈ [0,1] — is this input's FORM learnable, or alien noise?

    The «signal from noise» term §7 needs, ORTHOGONAL to novelty: novelty (distance)
    says «new», this says «new yet STRUCTURED». Substrate-relative — 1 at the
    substrate's typical input form, ramping to 0 at `mean − K·σ` (an outlier-distance
    below typical) and 0 beyond. Key-mash noise, whose char transitions are
    improbable under the learned co-occurrence model (low `char_encoder.typicality`),
    lands there. No learned spread yet (σ≈0) → 1 (cold bootstrap: an infant accepts
    every shape; discrimination grows with the corpus). The DA novelty reward rides
    `information_gain × this`, so high novelty pays only when the form is structured.

    Full reward within the normal band (typicality ≥ mean − OK·σ); ramps to 0 across
    the outlier tail (mean − OK·σ → mean − K·σ); 0 past it — so ordinary-but-unusual
    text isn't penalised, only key-mash (an extreme low outlier) is."""
    s = float(typ_sigma)
    if s <= 1e-6:
        return 1.0  # no learned spread yet — don't gate
    upper = float(typ_mean) - FORM_OK_SIGMA * s   # normal-form floor → 1
    lower = float(typ_mean) - FORM_OUTLIER_K * s  # outlier cutoff → 0
    return max(0.0, min(1.0, (float(typicality) - lower) / (upper - lower)))


def precision_weighted_surprise(
    prox_global: float,
    prox_context: float,
    focus: float,
) -> float:
    """State-conditional surprise — prediction error under the substrate's precision.

    Active inference: the higher level's precision gates the lower-level prediction
    error. Here the input is predicted by a MIXTURE of two predictors and the
    substrate's current precision (`focus` = Q-factor ∈ [0,1]) picks between them:

    - `prox_context` — closeness to the FAST «current thread» expectation (sharp,
      local). Trusted when the substrate is sharply tuned (high Q / focused).
    - `prox_global` — closeness to the SLOW «weather» baseline (broad). Fallen back
      to when the substrate is diffuse / cold / open (low Q).

    So a topic JUMP surprises a focused substrate (it expected the thread) but barely
    rattles an open / cold one (it predicted broadly). Each prox ∈ [-1,1] (mean cos Δ,
    phase_proximity); surprise = (1 − blended_prox)/2 ∈ [0,1].
    """
    f = max(0.0, min(1.0, float(focus)))
    prox = f * float(prox_context) + (1.0 - f) * float(prox_global)
    return max(0.0, min(1.0, (1.0 - prox) / 2.0))


# Surprise-chip verdict bars — own-distribution, substrate-relative (cf.
# FORM_OK_SIGMA above; the former metrics.js 0.25/0.2/0.45 constants were
# unmeasured magic and unreachable in vivo). The verdict reads ONE quantity:
# this message's surprise against the substrate's OWN running surprise
# distribution. Focus needs no separate gate — surprise is already
# precision-weighted (focus IS the predictor-mixture weight inside
# precision_weighted_surprise); a gate of the form «focus ≥ own mean+kσ»
# closes against its own stability (a steadily-focused substrate never
# exceeds its own constant level — probed 2026-06-11). Surprise is
# non-negative and right-skewed (tiny on-thread values + rare big jumps),
# so the two tails take different bar shapes: upper = additive mean+kσ
# (σ behaves in the upper tail), lower = MULTIPLICATIVE (mean−kσ goes
# negative under skew; «notably below typical» = a fraction of one's
# typical, the natural midpoint of scale).
CHIP_SYNC_FRACTION: float = 0.5   # in_sync = surprise ≤ HALF own typical
CHIP_JOLT_SIGMA: float = 2.0      # jolt    = surprise ≥ own mean + 2σ


def surprise_verdict(
    surprise: float,
    s_mean: float,
    s_sigma: float,
) -> "str | None":
    """'in_sync' | 'jolt' | None — the chip's call, from the substrate's OWN
    running surprise distribution. Judge against the moments BEFORE this
    sample habituates them (judge-then-absorb, same order as the form gate).
    No learned spread yet (σ≈0) → quiet: a chip with nothing of its own to
    compare against says nothing."""
    if float(s_sigma) <= 1e-6:
        return None
    if float(surprise) <= float(s_mean) * CHIP_SYNC_FRACTION:
        return "in_sync"
    if float(surprise) >= float(s_mean) + CHIP_JOLT_SIGMA * float(s_sigma):
        return "jolt"
    return None
