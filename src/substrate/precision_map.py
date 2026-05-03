"""Precision-weighted state map — 4F stress responses + neuropsychiatric
signature anchors.

Friston frame: hierarchical predictor с misalignment precision weighting
порождает разные паттерны:
  - Шизофрения = internal_precision >> sensory → overrides reality
  - Аутизм     = sensory_precision >> internal → overload from input
  - СДВГ       = precision unstable / noisy → constant switching
  - Депрессия  = precision collapsed → no clear preference

И **4F responses** в стрессе — те же misalignments на action selection:
  - Fight = action-precision dominates → push through (despite signals)
  - Flight = sensory-precision dominates → escape current pain
  - Freeze = precision collapse → paralysis, can't commit
  - Fawn = external/social precision overrides own → comply

Это **не diagnosis**. Это **direction shift** в parametric space который
у каждого человека есть. Anchors дают «куда сдвиг», не «что у тебя».

Substrate input — `(chem 5-axis means)` × `(precision per axis)` где
precision = 1 / variance из PersonalState posterior (Rule 9, Slice 0).
Анкоры — точки в 10D-ish пространстве; nearest по weighted L2.

См. [docs/three-levels.md] для placement: эта карта — observation tool
поверх substrate, не отдельная подсистема.
"""

# ── Anchor schema ────────────────────────────────────────────────────────
# Каждый anchor: target chem profile + precision pattern + label.
#
# chem: (DA, 5HT, NE, ACh, GABA) ∈ [0, 1]^5  — same shape как _STATES.
# precision: dict {axis: target_precision_value} — относительные precision
#            per axis (high = sharp posterior, low = wide CI).
#            Не все axes имеют precision target — указываем только значимые.
# Distance: weighted L2 в (chem + precision) пространстве. Precision delta
# нормализована logarithmically чтобы не доминировать над chem.

# Categories:
# 4F stress responses
_4F_ANCHORS = [
    # key,   da,   5ht,  ne,   ach,  gaba, precision_signature,                       emoji, label,        advice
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

# Neuropsychiatric signature anchors (СДВГ / аутизм / шизофрения / депрессия)
# Это **direction shift indicators**, не diagnosis. Distance vector
# показывает «у тебя посterior precision сдвинут в сторону X cluster»
# с подсказкой типа «короткие сессии работают лучше длинных».
_SIGNATURE_ANCHORS = [
    # СДВГ-like: hyperarousal × switching × noisy precision
    ("hyperarousal", 0.40, 0.35, 0.85, 0.85, 0.30,
        {"plasticity_high_precision": True, "aperture_unstable": True},
        "⚡", "Hyperarousal-shift",
        "Короткие сессии 25-45мин с явными переключениями. Long blocks → drift."),
    # Autism-like: sensory lock × low GABA × narrow aperture
    ("sensory_lock", 0.50, 0.55, 0.40, 0.85, 0.25,
        {"plasticity_high_precision": True, "gaba_low_precision": True},
        "🎯", "Sensory-lock-shift",
        "Один контекст подолгу, минимум switching. Notification batching."),
    # Schizophrenia-like: aberrant internal precision (rare; conservative anchor)
    ("internal_dominance", 0.65, 0.30, 0.50, 0.45, 0.40,
        {"gain_high_precision": True, "valence_unstable": True},
        "🌀", "Internal-precision-shift",
        "Reality-grounding tools: write predictions vs outcomes daily."),
    # Depression-like: precision collapse + low DA
    ("flat_precision", 0.20, 0.55, 0.35, 0.30, 0.65,
        {"all_precision_low": True},
        "💧", "Flat-precision",
        "Behavioral activation: tiny actions без оценки результата."),
    # СДВГ-like (attention fragmentation): DMN перетягивает в default mode
    # с TPN. Difficulty переключаться **в фокус** не из-за low DA, а из-за
    # high ACh-plasticity без anchor + low aperture stability.
    # Прокси через chem; точное detection требует time_in_dmn_vs_tpn ratio
    # observable (deferred — roadmap).
    ("attention_fragmentation", 0.45, 0.30, 0.55, 0.90, 0.25,
        {"plasticity_high_precision": True, "aperture_unstable": True,
         "gaba_low_precision": True},
        "🧩", "Attention-fragmentation",
        "Внешние якоря: явные context boundaries, single-task blocks с timer, "
        "DMN drift accept'ить (не наказывать за wandering — короче блоки)."),
    # ПТСР-like (novelty alarm): сильная реакция на любую неизвестность.
    # Baseline NE elevated + amplified surprise + slow recovery после triggers.
    # Прокси через chem; точное detection требует surprise_amplitude_at_novel
    # observable + recovery time tracking (deferred — roadmap).
    ("novelty_alarm", 0.40, 0.25, 0.95, 0.50, 0.20,
        {"valence_unstable": True, "gaba_low_precision": True,
         "all_precision_low": True},
        "🚨", "Novelty-alarm",
        "Predictability buffer: явные ритуалы перед unknown events, "
        "explicit pre-warm на новое, recovery windows после exposure."),
]

ALL_ANCHORS = _4F_ANCHORS + _SIGNATURE_ANCHORS


def _clamp(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def _chem_distance(target_chem: tuple, anchor_chem: tuple) -> float:
    """L2 в 5D chem пространстве. Same convention как user_state_map."""
    return sum((target_chem[i] - anchor_chem[i]) ** 2 for i in range(5)) ** 0.5


def _precision_misalignment(target_precision: dict,
                              anchor_signature: dict) -> float:
    """Distance в precision space.

    target_precision: dict {axis_name: precision_value (1/var, normalized)}.
    anchor_signature: declarative pattern — какие precision должны быть
        high/low/unstable/collapsed для матча anchor'а.

    Returns Δ ∈ [0, 1] где 0 = perfect match, 1 = opposite. Простой scoring
    без hardcoded thresholds — patterns expressed как «expect sharp axis Y»
    или «expect wide axis Y», иначе neutral.
    """
    if not anchor_signature or not target_precision:
        return 0.5  # neutral when no info

    misalign = 0.0
    n = 0

    # Per-axis precision expectations
    axis_expectations = {
        "gain_high_precision":         ("gain", "high"),
        "agency_high_precision":       ("agency", "high"),
        "plasticity_high_precision":   ("plasticity", "high"),
        "aperture_low_precision":      ("aperture", "low"),
        "agency_low_precision":        ("agency", "low"),
        "gaba_low_precision":          ("damping", "low"),
        "valence_external":            ("valence", "low"),    # widely-driven
        "valence_unstable":            ("valence", "low"),
        "aperture_unstable":           ("aperture", "low"),
    }
    for sig_key, (axis, direction) in axis_expectations.items():
        if not anchor_signature.get(sig_key):
            continue
        actual = float(target_precision.get(axis, 0.5))
        # high → expect actual ≥ 0.6; low/unstable → expect ≤ 0.4
        if direction == "high":
            misalign += max(0.0, 0.7 - actual)  # penalty if not sharp
        else:
            misalign += max(0.0, actual - 0.3)  # penalty if too sharp
        n += 1

    # Aggregate flags
    if anchor_signature.get("all_precision_collapsed"):
        avg = sum(target_precision.values()) / max(1, len(target_precision))
        misalign += abs(avg - 0.2)  # expect very low avg
        n += 1
    if anchor_signature.get("all_precision_low"):
        avg = sum(target_precision.values()) / max(1, len(target_precision))
        misalign += max(0.0, avg - 0.4)
        n += 1

    if n == 0:
        return 0.5
    return min(1.0, misalign / n)


def _full_distance(target_chem: tuple, target_precision: dict,
                    anchor) -> float:
    """Combined distance: chem L2 + 0.5 × precision misalignment.

    Chem dominates — anchor signature это refinement. Conservative weight
    предотвращает overreaction на noisy precision estimates (особенно cold
    start когда posterior wide).
    """
    _key, d, h, n, a, g, sig, *_rest = anchor
    chem_d = _chem_distance(target_chem, (d, h, n, a, g))
    prec_d = _precision_misalignment(target_precision, sig)
    return chem_d + 0.5 * prec_d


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


def _target_tuple(da: float, s: float, ne: float,
                    ach: float, gaba: float) -> tuple:
    return (_clamp(da), _clamp(s), _clamp(ne), _clamp(ach), _clamp(gaba))


# ── Public API ──────────────────────────────────────────────────────────


def precision_proximities(da: float, s: float, ne: float,
                            ach: float, gaba: float,
                            precision: dict | None = None,
                            scale: float = 0.4) -> dict:
    """Softmax(−distance / scale) over all anchors (4F + syndromes).

    Returns `dict[key → proximity ∈ [0, 1]]`. Sum = 1.0.
    Same convention что и `named_state_proximities`. `scale` shape — 0.4
    эмпирический; chem distances ∈ [0.5, 1.5] плюс precision delta.
    """
    import math as _m
    target_chem = _target_tuple(da, s, ne, ach, gaba)
    prec = precision or {}
    weights = []
    for anchor in ALL_ANCHORS:
        d = _full_distance(target_chem, prec, anchor)
        w = _m.exp(-d / max(scale, 1e-6))
        weights.append((anchor[0], w))
    total = sum(w for _, w in weights)
    if total <= 0:
        n = len(weights)
        return {k: 1.0 / n for k, _ in weights}
    return {k: w / total for k, w in weights}


def nearest_precision_label(da: float, s: float, ne: float,
                              ach: float, gaba: float,
                              precision: dict | None = None) -> dict:
    """Argmin distance — какой anchor ближе всего. Returns full dict с
    `key/label/advice/emoji/distance/coord`."""
    target_chem = _target_tuple(da, s, ne, ach, gaba)
    prec = precision or {}
    best = min(
        ALL_ANCHORS,
        key=lambda a: _full_distance(target_chem, prec, a),
    )
    distance = _full_distance(target_chem, prec, best)
    return _format_entry(best, distance)


def list_anchors() -> list[dict]:
    """Full list для UI map view (4F + syndromes отдельно)."""
    out = []
    for category, anchors in [("4f", _4F_ANCHORS),
                                 ("signature", _SIGNATURE_ANCHORS)]:
        for a in anchors:
            key, d, h, n, ach, g, sig, emoji, label, advice = a
            out.append({
                "key": key, "category": category,
                "da": d, "serotonin": h, "ne": n, "ach": ach, "gaba": g,
                "precision_signature": dict(sig),
                "emoji": emoji, "label": label, "advice": advice,
            })
    return out


# ── Behavior attribution: 4F detection из user actions при R2_Stress ────


# Map: action observed under R2_Stress dominant → 4F label inferred.
# Used by `RGK.emit_stress_response` callers.
STRESS_RESPONSE_MAP = {
    "complete":            "fight",     # finished task под давлением
    "abandon":             "flight",    # ушёл
    "touch_no_progress":   "freeze",    # вернулся к таске но не продвинулся
    "rapid_accept":        "fawn",      # принял suggestion immediately
}


# ── Scales view (Friston precision spectra) ─────────────────────────────
# Re-frame anchors как 4 шкалы между двумя полюсами. User находится
# **между** крайностями, не «в anchor». Каждая шкала = position [-1, +1].
# 0 = balanced; |position| > 0.3 = significant shift.
#
# Это primary representation для UI; anchors остаются как debug detail.
# Friston frame: каждая шкала = precision misalignment между двумя
# уровнями hierarchical predictor.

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
                    "advice": "Иногда push даёт результат — пробуй удержать импульс на критичной задаче."},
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
                    "advice": "Notification batching, sustained focus blocks 25-45мин. Внешние якоря для focus."},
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
    return sum(float(prox.get(k, 0)) for k in keys)


def precision_scales(proximities: dict) -> list[dict]:
    """4 шкалы из proximities. Каждая возвращает:

    `{key, label, left, right, position ∈ [-1, +1], balanced: bool, dominant_side, advice}`

    position = (right_sum − left_sum) / max(right_sum + left_sum, 1e-6).
    balanced = |position| < 0.3.

    Advice rule: shift в одну сторону → advice от противоположной стороны
    рассказывает что делать чтобы balance вернуть. Balanced — neutral hint.
    """
    out = []
    for scale in _SCALE_DEFS:
        left_sum = _sum_proximities(proximities, scale["left"]["anchors_pos"])
        right_sum = _sum_proximities(proximities, scale["right"]["anchors_pos"])
        total = left_sum + right_sum
        if total < 1e-6:
            position = 0.0
        else:
            position = (right_sum - left_sum) / total
        balanced = abs(position) < 0.3
        if balanced:
            dominant_side = "balanced"
            advice = "В балансе. Continue what works."
        elif position > 0:
            dominant_side = "right"
            advice = scale["right"]["advice"]
        else:
            dominant_side = "left"
            advice = scale["left"]["advice"]
        out.append({
            "key": scale["key"],
            "label": scale["label"],
            "left":  scale["left"],
            "right": scale["right"],
            "position": round(position, 3),
            "balanced": balanced,
            "dominant_side": dominant_side,
            "advice": advice,
        })
    return out
