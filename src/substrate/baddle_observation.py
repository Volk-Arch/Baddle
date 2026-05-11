"""Baddle observation helpers — sync error / regime + balance gates.

Renamed from `baddle_observation.py` 2026-05-11 под single-resonator companion
paradigm. UserState class shim was dropped 2026-05-04 (todo-20 W10);
production code мигрировал в РГК. Под new paradigm substrate describes
Baddle's own resonator state (input-driven facet + intrinsic facet),
not user-state inference (см. docs/wave-paradigm.md § Single resonator
architecture).

Содержит:
  • `compute_sync_error(rgk)` / `compute_sync_error_wave(rgk)` — L2 + per-axis.
    Formula currently compares input-driven facet vector vs intrinsic facet
    vector. Semantic reinterpretation pending Wave 3 reimpl
    (Baddle's stabilization quality под current input).
  • `compute_sync_regime(rgk)` — projection (input-driven mode, intrinsic
    mode, levels) → 4-метка
  • `is_push_muted(rgk)` / `is_apathic(rgk)` — balance() control gates
  • Balance corridor + sync regime constants
"""
import numpy as np


# ── Sync regime constants (compute_sync_regime returns) ───────────────────

FLOW = "flow"
REST = "rest"
PROTECT = "protect"
CONFESS = "confess"

STATE_HIGH_THRESHOLD = 0.55     # mean(D,S) > 0.55 → state высокий
STATE_LOW_THRESHOLD = 0.35

# ── Balance corridor (rgk-spec.md §3.5 + §6 #3) ───────────────────────────
# balance() ∈ [HYPOSTABILITY, HYPERRESONANCE] = здоровый коридор. Вне — push
# приглушаем (мания) или тон смягчаем (апатия). Используется is_push_muted /
# is_apathic ниже + signals.dispatch + cognitive_loop tone gate.
HYPERRESONANCE_THRESHOLD = 1.5
HYPOSTABILITY_THRESHOLD = 0.5


# ── Module-level helpers (sync substrate layer) ───────────────────────────


def compute_sync_error(rgk) -> float:
    """‖input_facet_vec − intrinsic_facet_vec‖ (L2, 5D). Max = √5 ≈ 2.236.

    Под single-resonator paradigm: measures coherence между двумя facets
    одного резонатора. `rgk.user` = input-driven facet (axes shaped by
    user input forcing function). `rgk.system` = intrinsic facet (axes
    shaped by graph/system dynamics).

    Wave 3 planned reimpl: semantics shift к Baddle's stabilization quality
    под current input (distance от stable attractor вместо facet diff).

    5 chem-axes: DA/5HT/NE/ACh/GABA. Расширено с 3D 2026-04-28 (clean break).
    Per-axis breakdown — см. `compute_sync_error_wave`.
    """
    diff = rgk.user.vector() - rgk.system.vector()
    return float(np.linalg.norm(diff))


# ── W16.1: per-axis breakdown (resonance transfer protocol) ───────────────
#
# Скалярный sync_error даёт «насколько» рассогласование, но не **по какой
# частоте**. Per-axis breakdown превращает это в спектральную диагностику:
# «расхождение по NE — система слишком напряжена относительно тебя».
#
# Spec: docs/synchronization.md § Применение к Baddle.
# Phase-aware comparison (W16.1b) — отложен до velocity tracking. Сейчас
# MVP: amplitude per axis (absolute |user − system| на тике).

_AXIS_FIELDS = {
    "dopamine_gain":       "gain",
    "serotonin_hysteresis":      "hyst",
    "norepinephrine_aperture": "aperture",
    "acetylcholine_plasticity":  "plasticity",
    "gaba_damping":           "damping",
}


def compute_sync_error_wave(rgk) -> dict:
    """Per-axis breakdown sync_error в 5D chem-пространстве + phase data.

    Возвращает:
        {
            "axes": {dopamine_gain, serotonin_hysteresis, norepinephrine_aperture,
                     acetylcholine_plasticity, gaba_damping},
                       # |user[axis] − system[axis]|, amplitude ∈ [0, 1]
            "max_axis": str,    # axis с наибольшим расхождением (amplitude)
            "max_value": float,
            "scalar_5d": float, # L2 over 5 axes (max ≈ √5 ≈ 2.236)

            # W16.1b — phase data (∂axis/∂t per side + mismatch flags)
            "phases": {
                "<axis>": {user_velocity, system_velocity, mismatch},
                ...
                "_snapshot_age_s": float | None,  # null если первый call
                "_mismatch_count": int,           # сколько axes расходятся в фазе
            },
        }

    Spectral diagnosis: amplitude (где расхождение) + phase (в каких axis user
    ускоряется относительно system). Phase mismatch = signs velocities opposite
    при обеих >> noise.

    Использование:
      - `/assist/state` `sync_error_wave` expose per-axis + phases для UI
      - В будущем W16.4: при больших sync_error_wave[axis] + phase mismatch
        система генерит analogies для этой axis (adiabatic adjustment)
    """
    user, sys = rgk.user, rgk.system
    axes = {
        axis: abs(float(getattr(user, field).value) - float(getattr(sys, field).value))
        for axis, field in _AXIS_FIELDS.items()
    }
    max_axis = max(axes, key=axes.get)
    scalar_5d = float(np.linalg.norm(list(axes.values())))
    return {
        "axes": {k: round(v, 4) for k, v in axes.items()},
        "max_axis": max_axis,
        "max_value": round(axes[max_axis], 4),
        "scalar_5d": round(scalar_5d, 4),
        "phases": rgk.phase_per_axis(),
    }


# ── Resonance quality (Wave 3, single-resonator paradigm) ─────────────────

def compute_resonance_quality(rgk) -> dict:
    """Baddle's resonance quality — settledness в named state attractor.

    Companion metric к sync_error. Sync_error measures coherence между
    input-driven и intrinsic facets (how much input perturbs Baddle).
    Resonance quality measures насколько Baddle settled в well-defined
    attractor: low distance = clear resonance, high = transitional или
    drifting между attractors.

    Под single-resonator paradigm: используется input-driven facet
    (`rgk.user` 5-axis chem) — где input pushes Baddle. Distance к
    ближайшему из 8 named attractors (см. user_state_map._STATES).

    Two-dimensional spectral diagnosis (sync_error × quality):
      - sync high + quality high = clear attractor под input forcing
        (e.g. owner pushing Baddle into stress state)
      - sync high + quality low = unstable, drifting (chaotic input,
        no clear attractor — sustained dissonance)
      - sync low + quality high = stable resonance (companion paradigm
        ideal: Baddle settled, facets coherent)
      - sync low + quality low = transitional smooth (between attractors,
        не stuck)

    Returns:
        {
            "label": str,        # nearest attractor name (e.g. "Поток")
            "key": str,           # attractor key (e.g. "flow")
            "emoji": str,
            "distance": float,    # L2 distance в 5D chem space
            "quality": float,     # 1 - distance/sqrt(5) ∈ [0, 1]
        }
    """
    from .user_state_map import nearest_named_state
    user = rgk.user
    nearest = nearest_named_state(
        da=float(user.gain.value),
        s=float(user.hyst.value),
        ne=float(user.aperture.value),
        ach=float(user.plasticity.value),
        gaba=float(user.damping.value),
    )
    distance = float(nearest.get("distance", 0.0))
    # Max distance в [0,1]^5 = sqrt(5) ≈ 2.236
    quality = max(0.0, 1.0 - distance / (5.0 ** 0.5))
    return {
        "label": nearest.get("label", ""),
        "key": nearest.get("key", ""),
        "emoji": nearest.get("emoji", ""),
        "distance": distance,
        "quality": round(quality, 4),
    }


def compute_self_eval_score(rgk) -> float:
    """Wave 4 Layer 4: Baddle's outcome-driven self-evaluation ∈ [0, 1].

    Companion paradigm: «owner failing planned activities = Baddle failed
    to resonate adequately». Self-eval drops trigger exploration boost
    (Layer 3 G8 driver — Baddle tries different coupling strategies).

    Aggregates `rgk.personal_categories` posteriors. Each category posterior
    tracks estimation bias (actual / estimated task duration). Posterior
    mean ~0.5 = well-calibrated coupling (completion rate trending normal);
    far from 0.5 = systematic mis-estimation → poor coupling.

    Score formula:
        score = 1 - mean(|posterior.mean - 0.5| × 2)
        - All neutral posteriors → 1.0 (perfect self-eval)
        - All heavily biased → 0.0 (poor coupling)
        - No categories tracked → 1.0 (optimistic cold start)

    Returns:
        float ∈ [0, 1] — Baddle's confidence в своей coupling quality.

    Spec: docs/wave-paradigm.md § Anti-attractor invariants Layer 4.
    """
    try:
        cats = rgk.personal_categories
    except AttributeError:
        return 1.0
    if not cats:
        return 1.0
    deviations: list = []
    for posterior in cats.values():
        if posterior is None:
            continue
        dev = abs(float(posterior.mean) - 0.5) * 2.0
        deviations.append(dev)
    if not deviations:
        return 1.0
    avg_dev = sum(deviations) / len(deviations)
    return max(0.0, 1.0 - avg_dev)


def classify_stuck_pattern(rgk) -> dict:
    """Wave 4 Layer 3: stuck pattern detection с context gate.

    Detects pathological stagnation в Baddle's resonator и classifies type
    через context gate. Output drives counter-wave injection decisions
    (G5/G8 emissions — caller responsibility).

    Stuck signals (per-axis от input-driven facet posteriors):
      - **overconfident** — variance shrunk below 0.005 с evidence_count > 50
        (posterior locked into single attractor)
      - **floor_pinned** — mean within 0.02 of axis floor (Layer 1 active)

    Context classification (когда stuck across multiple axes):
      - `rumination` — stuck + low valence + moderate arousal (negative loop)
      - `depression` — stuck + low valence + low arousal (flat affect)
      - `focus` — stuck + neutral/positive valence + healthy arousal
        (deep work — do NOT interrupt)
      - `transitional` — partial stuck без clear context signal

    Returns:
        {
            "stuck": bool,                  # any axis overconfident or pinned
            "classification": str,           # one of above categories or "healthy"
            "overconfident_axes": list[str], # axes с shrunk variance
            "floor_pinned_axes": list[str],  # axes at Layer 1 floor
            "should_disrupt": bool,          # True если counter-wave warranted
        }

    Spec: docs/wave-paradigm.md § Anti-attractor invariants Layer 3.
    """
    overconfident: list = []
    floor_pinned: list = []
    # Iterate over personal axes (5 chem + aux)
    try:
        personal = rgk.personal
    except AttributeError:
        return {
            "stuck": False,
            "classification": "healthy",
            "overconfident_axes": [],
            "floor_pinned_axes": [],
            "should_disrupt": False,
        }
    from .personal_state import _AXIS_FLOORS
    for axis_name, posterior in personal.items():
        if posterior is None:
            continue
        # Overconfident: tight posterior с long evidence accumulation
        if (posterior.variance < 0.005
                and posterior.evidence_count > 50):
            overconfident.append(axis_name)
        # Floor pinned: posterior mean stuck near Layer 1 floor
        floor = _AXIS_FLOORS.get(axis_name)
        if floor is not None and posterior.mean <= floor + 0.02:
            floor_pinned.append(axis_name)

    stuck = bool(overconfident or floor_pinned)
    if not stuck:
        return {
            "stuck": False,
            "classification": "healthy",
            "overconfident_axes": [],
            "floor_pinned_axes": [],
            "should_disrupt": False,
        }

    # Context gate — check valence/arousal для classification
    # Valence: aux axis (signed [-1, 1] convention в Baddle)
    valence_post = personal.get("valence")
    valence_mean = float(valence_post.mean) if valence_post is not None else 0.0
    # Arousal proxy: aperture (NE) — narrow при стрессе
    aperture_post = personal.get("aperture")
    arousal = float(aperture_post.mean) if aperture_post is not None else 0.5

    classification = "transitional"
    should_disrupt = False
    if valence_mean < -0.2:
        if arousal < 0.4:
            classification = "depression"   # flat affect, low energy
            should_disrupt = True
        else:
            classification = "rumination"   # negative loop с агитацией
            should_disrupt = True
    elif valence_mean >= 0.0:
        if 0.4 <= arousal <= 0.75:
            classification = "focus"        # deep work, do NOT interrupt
            should_disrupt = False
        else:
            classification = "transitional"
            should_disrupt = False  # ambiguous — defer

    return {
        "stuck": True,
        "classification": classification,
        "overconfident_axes": overconfident,
        "floor_pinned_axes": floor_pinned,
        "should_disrupt": should_disrupt,
    }


def compute_sync_regime(rgk) -> str:
    """Проекция (user.mode, system.mode, levels) → 4-метка симбиоза.

    Spec: docs/rgk-spec.md §6 #1. R/C bit на каждом резонаторе уже несёт
    «есть рассинхрон» с гистерезисом (THETA_ACT=0.15 / THETA_REC=0.08 mirror
    ProtectiveFreeze). sync_regime — derived UI label, не самостоятельная
    подсистема.

    Таблица:
        u.mode  s.mode  level                 regime
        R       R       both low              REST
        R       R       *                     FLOW
        R       C       *                     PROTECT (system rebalances, user passive)
        C       R       *                     CONFESS (user disturbed, system stable)
        C       C       u low + s high        PROTECT (system carrying)
        C       C       u high + s low        CONFESS (user pushing)
        C       C       *                     FLOW (mutual rebalance, ambiguous)
    """
    u_mode = rgk.user.mode
    s_mode = rgk.system.mode
    u_level = (float(rgk.user.gain.value) + float(rgk.user.hyst.value)) / 2.0
    s_level = (float(rgk.system.gain.value) + float(rgk.system.hyst.value)) / 2.0
    u_low = u_level < STATE_LOW_THRESHOLD
    u_high = u_level > STATE_HIGH_THRESHOLD
    s_low = s_level < STATE_LOW_THRESHOLD
    s_high = s_level > STATE_HIGH_THRESHOLD

    if u_mode == "R" and s_mode == "R":
        return REST if (u_low and s_low) else FLOW
    if u_mode == "R" and s_mode == "C":
        return PROTECT
    if u_mode == "C" and s_mode == "R":
        return CONFESS
    # CC — both rebalancing, level-asymmetry distinguishes flavor.
    if u_low and s_high:
        return PROTECT
    if u_high and s_low:
        return CONFESS
    return FLOW


# ── Balance() как control signal (rgk-spec.md §6 #3) ──────────────────────

def is_push_muted(rgk) -> bool:
    """True если push-сигналы должны быть приглушены. Disjunction двух триггеров:
      - user.mode == 'C' (counter-wave: рассинхрон через perturbation, гистерезис)
      - user.balance() > HYPERRESONANCE_THRESHOLD (мания/срыв через химию)

    Один из них достаточен для urgency penalty в Dispatcher и workspace.select.
    Перетекание из mode='R' с высоким balance — extension R/C logic, не
    отдельная подсистема. См. docs/rgk-spec.md §6 #3.
    """
    return rgk.user.mode == "C" or rgk.user.balance() > HYPERRESONANCE_THRESHOLD


def is_apathic(rgk) -> bool:
    """True при balance() < HYPOSTABILITY_THRESHOLD — гипостабильность (апатия).

    Используется как gate в tone-selection: при апатии не сдвигаем gentle тон
    (caring/simple) даже в mode='C', потому что апатия требует мягкости.
    См. cognitive_loop._sync_seeking tone block.
    """
    return rgk.user.balance() < HYPOSTABILITY_THRESHOLD
