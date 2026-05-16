"""Precision-weighted state map — 4F stress responses + neuropsychiatric
signature anchors + the 4 bipolar balance scales.

Friston frame: a hierarchical predictor с misalignment precision weighting
produces distinct patterns:
  - Schizophrenia = internal_precision >> sensory → overrides reality
  - Autism        = sensory_precision >> internal → overload from input
  - ADHD          = precision unstable / noisy → constant switching
  - Depression    = precision collapsed → no clear preference

And the **4F responses** under stress — the same misalignments on action
selection:
  - Fight  = action-precision dominates → push through (despite signals)
  - Flight = sensory-precision dominates → escape current pain
  - Freeze = precision collapse → paralysis, can't commit
  - Fawn   = external / social precision overrides own → comply

This is **not diagnosis**. It is a **direction shift** in parametric space
that everyone has. Anchors say «which way the shift is», not «what you have».

Substrate input — `(chem 5-axis means)` × `(precision per axis)` where
precision = posterior confidence ∈ [0, 1] (narrow CI = high precision).
Anchors are points in a 10D-ish space; nearest by weighted L2.

Ported faithfully from V1 substrate/precision_map.py — the file was already
a paradigm-neutral observation layer (per its own docstring «observation
tool поверх substrate, не отдельная подсистема»), so it ports near-verbatim;
only the chem axes are now V2's (gain, hyst, aperture, plasticity, damping)
= (DA, 5HT, NE, ACh, GABA) and the precision dict comes from V2 posteriors.
Per V3 merger plan Phase 3c — V1 state-UI metrics.
"""

from __future__ import annotations

import math


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


# ── Structural constants (c.5 paradigm clean — kernel-bank-derived) ──────
# Subtractive paradigm: posterior_confidence = max kernel weight ∈ [0, 1]
# via saturating updates (`_SATURATION_ALPHA = 1/30` в SuppressionPosterior).
# «Sharp» / «wide» классификация uses single midpoint 0.5 (structural —
# weight halfway к saturation), not separate thresholds. Eliminates 3
# magic threshold constants (was 0.7 / 0.3 / 0.2 / 0.4 of old additive
# precision-CI semantic).

_PRECISION_MIDPOINT = 0.5            # weight halfway к saturation —
                                     # «sharp» above, «wide» below.
                                     # Structural midpoint of [0, 1].

_NEUTRAL_MISALIGNMENT = 0.5          # _precision_misalignment fallback —
                                     # no info either side. Maximum
                                     # uncertainty = mid of [0, 1].

_PRECISION_WEIGHT_IN_DISTANCE = 0.5  # _full_distance: chem_L2 + this × prec.
                                     # Equal-weight structural choice
                                     # (chem and precision both contribute).

# Proximity «softness» = kernel-bank-aware width (matches c.4 named_state
# fix). Was magic `0.4` softmax temp. Imported от SuppressionPosterior
# default — single source of truth для «how diffuse projections are».
from .suppression_posterior import _DEFAULT_KERNEL_WIDTH as PROXIMITY_SOFTMAX_SCALE

RADAR_BALANCED_THRESHOLD = 0.3       # |position| below = «balanced». UI
                                     # rendering choice (radar's «balanced»
                                     # zone). Paradigm-orthogonal — kept
                                     # as explicit constant. Imported by
                                     # core.projections._scale_dict.


# ── Anchor schema ────────────────────────────────────────────────────────
# Each anchor: target chem profile + precision pattern + label.
#
# chem: (DA, 5HT, NE, ACh, GABA) ∈ [0, 1]^5.
# precision: dict {axis: declarative pattern} — relative precision per axis
#            (high = sharp posterior, low = wide CI). Not every axis has a
#            precision target — only the significant ones are listed.
# Distance: weighted L2 in (chem + precision) space; the precision delta is
# conservatively weighted so it can't dominate the chem distance.

# 4F stress responses.
_4F_ANCHORS = [
    # key,   da,   5ht,  ne,   ach,  gaba, precision_signature, emoji, label, advice
    ("fight",   0.75, 0.45, 0.55, 0.40, 0.30,
        {"gain_high_precision": True, "agency_high_precision": True},
        "💪", "Fight",  "Push through — приоритезировать одну цель, не дробить."),
    ("flight",  0.50, 0.35, 0.85, 0.85, 0.40,
        {"plasticity_high_precision": True, "aperture_low_precision": True},
        "🚪", "Flight", "Переключение валидно — отдых через смену контекста."),
    ("freeze",  0.20, 0.40, 0.30, 0.20, 0.85,
        {"all_precision_collapsed": True},
        "🌱", "Freeze", "Один шаг ≤2 минуты. Action over completion."),
    ("fawn",    0.45, 0.65, 0.50, 0.50, 0.55,
        {"agency_low_precision": True, "valence_external": True},
        "🛡", "Fawn",   "Свои приоритеты вернуть в фокус — boundary check."),
]

# Neuropsychiatric signature anchors (ADHD / autism / schizophrenia /
# depression). These are **direction-shift indicators**, not diagnosis —
# the distance vector shows «your posterior precision is shifted toward
# cluster X» with a coping hint.
_SIGNATURE_ANCHORS = [
    # ADHD-like: hyperarousal × switching × noisy precision
    ("hyperarousal", 0.40, 0.35, 0.85, 0.85, 0.30,
        {"plasticity_high_precision": True, "aperture_unstable": True},
        "⚡", "Hyperarousal-shift",
        "Короткие сессии 25-45мин с явными переключениями. Long blocks → drift."),
    # Autism-like: sensory lock × low GABA × narrow aperture
    ("sensory_lock", 0.50, 0.55, 0.40, 0.85, 0.25,
        {"plasticity_high_precision": True, "gaba_low_precision": True},
        "🎯", "Sensory-lock-shift",
        "Один контекст подолгу, минимум switching. Notification batching."),
    # Schizophrenia-like: aberrant internal precision (rare; conservative)
    ("internal_dominance", 0.65, 0.30, 0.50, 0.45, 0.40,
        {"gain_high_precision": True, "valence_unstable": True},
        "🌀", "Internal-precision-shift",
        "Reality-grounding tools: write predictions vs outcomes daily."),
    # Depression-like: precision collapse + low DA
    ("flat_precision", 0.20, 0.55, 0.35, 0.30, 0.65,
        {"all_precision_low": True},
        "💧", "Flat-precision",
        "Behavioral activation: tiny actions без оценки результата."),
    # ADHD-like (attention fragmentation): DMN pulls into default mode.
    ("attention_fragmentation", 0.45, 0.30, 0.55, 0.90, 0.25,
        {"plasticity_high_precision": True, "aperture_unstable": True,
         "gaba_low_precision": True},
        "🧩", "Attention-fragmentation",
        "Внешние якоря: явные context boundaries, single-task blocks с timer."),
    # PTSD-like (novelty alarm): strong reaction to any unknown.
    ("novelty_alarm", 0.40, 0.25, 0.95, 0.50, 0.20,
        {"valence_unstable": True, "gaba_low_precision": True,
         "all_precision_low": True},
        "🚨", "Novelty-alarm",
        "Predictability buffer: явные ритуалы перед unknown events."),
]

ALL_ANCHORS = _4F_ANCHORS + _SIGNATURE_ANCHORS

# Anchor-key groupings — for the category-filtered views.
FOUR_F_KEYS = tuple(a[0] for a in _4F_ANCHORS)
SIGNATURE_KEYS = tuple(a[0] for a in _SIGNATURE_ANCHORS)


# ── Distance ─────────────────────────────────────────────────────────────


def _chem_distance(target_chem: tuple, anchor_chem: tuple) -> float:
    """L2 in the 5-D chem space — same convention as named_state anchors."""
    return sum((target_chem[i] - anchor_chem[i]) ** 2 for i in range(5)) ** 0.5


def _precision_misalignment(
    target_precision: dict, anchor_signature: dict,
) -> float:
    """Distance in precision space.

    `target_precision`: {axis_name: precision ∈ [0, 1]} (narrow CI = high).
    `anchor_signature`: a declarative pattern — which precisions should be
        high / low / unstable / collapsed для an anchor match.

    Returns Δ ∈ [0, 1] (0 = perfect match). Patterns are expressed as
    «expect sharp axis Y» / «expect wide axis Y», otherwise neutral.
    """
    if not anchor_signature or not target_precision:
        return _NEUTRAL_MISALIGNMENT

    misalign = 0.0
    n = 0

    axis_expectations = {
        "gain_high_precision":       ("gain", "high"),
        "agency_high_precision":     ("agency", "high"),
        "plasticity_high_precision": ("plasticity", "high"),
        "aperture_low_precision":    ("aperture", "low"),
        "agency_low_precision":      ("agency", "low"),
        "gaba_low_precision":        ("damping", "low"),
        "valence_external":          ("valence", "low"),
        "valence_unstable":          ("valence", "low"),
        "aperture_unstable":         ("aperture", "low"),
    }
    for sig_key, (axis, direction) in axis_expectations.items():
        if not anchor_signature.get(sig_key):
            continue
        actual = float(target_precision.get(axis, _NEUTRAL_MISALIGNMENT))
        # Symmetric penalty around _PRECISION_MIDPOINT (= structural
        # half-saturation point of kernel weights). High-expected →
        # misalignment grows below midpoint; low-expected → above.
        if direction == "high":
            misalign += max(0.0, _PRECISION_MIDPOINT - actual)
        else:
            misalign += max(0.0, actual - _PRECISION_MIDPOINT)
        n += 1

    if anchor_signature.get("all_precision_collapsed"):
        # «Fully collapsed» = mean confidence at 0 (empty banks across
        # all axes — substrate has learned nothing). Misalignment grows
        # с mean confidence (any learning is anti-collapsed).
        avg = sum(target_precision.values()) / max(1, len(target_precision))
        misalign += avg
        n += 1
    if anchor_signature.get("all_precision_low"):
        # «Low precision» = mean below midpoint. Misalign penalty kicks
        # in above midpoint (same threshold as binary sharp/wide split).
        avg = sum(target_precision.values()) / max(1, len(target_precision))
        misalign += max(0.0, avg - _PRECISION_MIDPOINT)
        n += 1

    if n == 0:
        return _NEUTRAL_MISALIGNMENT
    return min(1.0, misalign / n)


def _full_distance(
    target_chem: tuple, target_precision: dict, anchor,
) -> float:
    """Combined distance: chem L2 + `_PRECISION_WEIGHT_IN_DISTANCE` × prec
    misalignment.

    Chem dominates — the anchor's precision signature is a refinement. The
    conservative weight prevents overreaction to noisy precision estimates
    (especially at cold start when posteriors are wide).
    """
    _key, d, h, n, a, g, sig, *_rest = anchor
    chem_d = _chem_distance(target_chem, (d, h, n, a, g))
    prec_d = _precision_misalignment(target_precision, sig)
    return chem_d + _PRECISION_WEIGHT_IN_DISTANCE * prec_d


def _format_entry(anchor, distance: float) -> dict:
    key, d, h, n, a, g, _sig, emoji, label, advice = anchor
    return {
        "key": key,
        "label": label,
        "advice": advice,
        "emoji": emoji,
        "distance": round(distance, 3),
        "coord": [d, h, n, a, g],
    }


def _target_tuple(
    da: float, s: float, ne: float, ach: float, gaba: float,
) -> tuple:
    return (_clamp01(da), _clamp01(s), _clamp01(ne),
            _clamp01(ach), _clamp01(gaba))


# ── Public API ──────────────────────────────────────────────────────────


def precision_proximities(
    da: float, s: float, ne: float, ach: float, gaba: float,
    precision: dict | None = None,
    scale: float = PROXIMITY_SOFTMAX_SCALE,
) -> dict:
    """Softmax(−distance / scale) over all anchors (4F + signatures).

    Returns {anchor_key → proximity ∈ [0, 1]}, summing к 1.0. Same
    convention as named_state proximities. `scale` 0.4 is empirical.
    """
    target_chem = _target_tuple(da, s, ne, ach, gaba)
    prec = precision or {}
    weights = []
    for anchor in ALL_ANCHORS:
        d = _full_distance(target_chem, prec, anchor)
        weights.append((anchor[0], math.exp(-d / max(scale, 1e-6))))
    total = sum(w for _, w in weights)
    if total <= 0:
        n = len(weights)
        return {k: 1.0 / n for k, _ in weights}
    return {k: w / total for k, w in weights}


def renormalised_subset(proximities: dict, keys) -> dict:
    """Renormalise a subset of an anchor-proximity dict к sum 1.

    Lets the 4F view + the signature view be derived от a single
    `precision_proximities` call rather than recomputing it three times.
    """
    sub = {k: float(proximities.get(k, 0.0)) for k in keys}
    total = sum(sub.values()) or 1.0
    return {k: round(v / total, 4) for k, v in sub.items()}


def four_f_response(
    da: float, s: float, ne: float, ach: float, gaba: float,
    precision: dict | None = None,
) -> dict:
    """The 4 trauma-response proximities (fight / flight / freeze / fawn),
    renormalised к sum 1 within the 4F set — a clean 4-way distribution."""
    return renormalised_subset(
        precision_proximities(da, s, ne, ach, gaba, precision), FOUR_F_KEYS,
    )


def syndrome_proximities(
    da: float, s: float, ne: float, ach: float, gaba: float,
    precision: dict | None = None,
) -> dict:
    """The 6 neuropsychiatric-signature shift proximities, renormalised к
    sum 1 within the signature set."""
    return renormalised_subset(
        precision_proximities(da, s, ne, ach, gaba, precision),
        SIGNATURE_KEYS,
    )


def nearest_precision_label(
    da: float, s: float, ne: float, ach: float, gaba: float,
    precision: dict | None = None,
) -> dict:
    """Argmin distance — the closest anchor. Returns a full dict
    `{key, label, advice, emoji, distance, coord}`."""
    target_chem = _target_tuple(da, s, ne, ach, gaba)
    prec = precision or {}
    best = min(
        ALL_ANCHORS,
        key=lambda a: _full_distance(target_chem, prec, a),
    )
    return _format_entry(best, _full_distance(target_chem, prec, best))


def list_anchors() -> list[dict]:
    """Full anchor list для a UI map view (4F + signatures, categorised)."""
    out = []
    for category, anchors in (
        ("4f", _4F_ANCHORS), ("signature", _SIGNATURE_ANCHORS),
    ):
        for key, d, h, n, ach, g, sig, emoji, label, advice in anchors:
            out.append({
                "key": key, "category": category,
                "da": d, "serotonin": h, "ne": n, "ach": ach, "gaba": g,
                "precision_signature": dict(sig),
                "emoji": emoji, "label": label, "advice": advice,
            })
    return out


# Action observed under R2_Stress → the 4F label it implies. Used by a
# caller that attributes behaviour к a stress response (Phase 3e+).
STRESS_RESPONSE_MAP = {
    "complete":          "fight",   # finished the task under pressure
    "abandon":           "flight",  # walked away
    "touch_no_progress": "freeze",  # came back but didn't move
    "rapid_accept":      "fawn",    # accepted a suggestion immediately
}


# ── Bipolar balance scales (Friston precision spectra) ──────────────────
# The anchors re-framed as 4 scales between two poles. The user is
# **between** the extremes, not «in» an anchor. Each scale = position
# ∈ [−1, +1]; 0 = balanced, |position| > `RADAR_BALANCED_THRESHOLD` = a
# significant shift.
#
# Anchor-count asymmetry is intentional, NOT a coefficient to «balance»:
# the pole carrying more V1 Friston anchors fires more often by design —
# e.g., `truth_source` right (Сенсорик) lists 3 anchors (sensory_lock /
# flight / novelty_alarm) vs 2 left (internal_dominance / fight) because
# the Friston inventory simply has more sensory-precision-dominated
# patterns. Position is normalised by `total` so this does NOT bias
# magnitude — only response sensitivity на each side.

_SCALE_DEFS = [
    {
        "key": "truth_source",
        "label": "Источник truth",
        "left":  {"key": "internal", "label": "Внутренние убеждения",
                  "emoji": "🌀",
                  "anchors_pos": ["internal_dominance", "fight"],
                  "advice": "Reality-grounding: записывай predictions vs outcomes."},
        "right": {"key": "sensory", "label": "Сенсорные сигналы",
                  "emoji": "🎯",
                  "anchors_pos": ["sensory_lock", "flight", "novelty_alarm"],
                  "advice": "Доверяй своим суждениям consistently. Less external override."},
    },
    {
        "key": "action_under_stress",
        "label": "Реакция в стрессе",
        "left":  {"key": "push", "label": "Push through",
                  "emoji": "💪",
                  "anchors_pos": ["fight", "hyperarousal"],
                  "advice": "Yield тоже валидно — не каждый стресс надо пробивать силой."},
        "right": {"key": "yield", "label": "Уступить / switch",
                  "emoji": "🚪",
                  "anchors_pos": ["freeze", "fawn", "flight", "novelty_alarm"],
                  "advice": "Иногда push даёт результат — удержи импульс на критичной задаче."},
    },
    {
        "key": "commitment",
        "label": "Удержание контекста",
        "left":  {"key": "hold", "label": "Stable hold",
                  "emoji": "🌱",
                  "anchors_pos": ["freeze", "sensory_lock"],
                  "advice": "Switch разрешён — длинные блоки не обязательно лучше."},
        "right": {"key": "switch", "label": "Constant switching",
                  "emoji": "⚡",
                  "anchors_pos": ["hyperarousal", "flight", "attention_fragmentation"],
                  "advice": "Notification batching, sustained focus blocks 25-45мин."},
    },
    {
        "key": "agency",
        "label": "Источник приоритетов",
        "left":  {"key": "self", "label": "Свои приоритеты",
                  "emoji": "🛡",
                  "anchors_pos": ["fight", "internal_dominance"],
                  "advice": "Окружение может предложить полезное — open для input."},
        "right": {"key": "other", "label": "Other-driven",
                  "emoji": "👥",
                  "anchors_pos": ["fawn", "flat_precision"],
                  "advice": "Boundary check: чьи это приоритеты? Возврат к своим."},
    },
]


def _sum_proximities(prox: dict, keys: list) -> float:
    return sum(float(prox.get(k, 0.0)) for k in keys)


def precision_scales(proximities: dict) -> list[dict]:
    """The 4 bipolar scales derived from anchor `proximities`.

    Each scale: `{key, label, left, right, position ∈ [−1, +1], balanced,
    dominant_side, advice}`. position = (right_sum − left_sum) / total;
    balanced = |position| < `RADAR_BALANCED_THRESHOLD`. A shift toward one
    side returns the opposite side's advice (how к bring balance back).
    """
    out = []
    for scale in _SCALE_DEFS:
        left_sum = _sum_proximities(proximities, scale["left"]["anchors_pos"])
        right_sum = _sum_proximities(proximities, scale["right"]["anchors_pos"])
        total = left_sum + right_sum
        position = 0.0 if total < 1e-6 else (right_sum - left_sum) / total
        balanced = abs(position) < RADAR_BALANCED_THRESHOLD
        if balanced:
            dominant_side, advice = "balanced", "В балансе. Continue what works."
        elif position > 0:
            dominant_side, advice = "right", scale["right"]["advice"]
        else:
            dominant_side, advice = "left", scale["left"]["advice"]
        out.append({
            "key": scale["key"],
            "label": scale["label"],
            "left": scale["left"],
            "right": scale["right"],
            "position": round(position, 3),
            "balanced": balanced,
            "dominant_side": dominant_side,
            "advice": advice,
        })
    return out
