"""РГК — физическое ядро (Правило 6 в [docs/architecture-rules.md](../docs/architecture-rules.md)).

Subsтрат всех state+dynamics Baddle. UserState/Neurochem/ProtectiveFreeze —
thin facades с @property proxies (см. B0/B4 в memory snapshots).

Структура:
  1. `Resonator` — один резонатор: 5-chem (gain/hyst/aperture/plasticity/damping)
     + R/C bit + balance() + vector(). 5 параметров — gain~DA, hyst~5HT,
     aperture~NE, plasticity~ACh, damping~GABA.
  2. `РГК` — single resonator с двумя facets:
     - `user` accessor — input-driven facet (axes shaped by user input
       as forcing function)
     - `system` accessor — intrinsic facet (axes shaped by graph/system
       dynamics)
     + auxiliary state (valence/agency/burnout, predictive baselines,
     pressure accumulators, HRV/activity passthrough, day_summary,
     focus_residue, timestamps) + projectors через `project(domain)`.
     Previously framed bilaterally («user mirror + system mirror»), теперь
     single resonator под companion paradigm (см. docs/wave-paradigm.md
     § Single resonator architecture). Math invariant.
  3. `get_global_rgk()` — singleton для production bootstrap.

Запуск как скрипт:
    python -m src.rgk
печатает diff vs EXPECTED из tests/test_metric_identity.py — semantic
identity check для регрессий формул. OK = совпало с TOL=1e-5, DIFF/MISS =
диагностика «что изменилось». Используется как CLI-debug, не как тест.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from functools import wraps
from typing import Optional

import numpy as np


# TD #21 closed: substrate thread safety. Module-level RLock — singleton РГК
# мутируется из daemon cognitive_loop + sensor threads + Flask handlers.
# RLock allows recursive entry — orchestrator (u_X) безопасно вызывает
# wrapped submethods (update_personal) без deadlock на same thread.
_RGK_WRITE_LOCK = threading.RLock()


def _locked(method):
    """Decorator: acquire _RGK_WRITE_LOCK during method execution."""
    @wraps(method)
    def wrapper(*args, **kwargs):
        with _RGK_WRITE_LOCK:
            return method(*args, **kwargs)
    return wrapper

from .ema import EMA, VectorEMA, Decays, TimeConsts
from ..utils import clamp01


# ── Proxy extractor windows (Rule 9 Slice 0c) ─────────────────────────────
# Rolling buffer sizes для derived sensor signals. Values — bounded statistics
# (CV, fraction in range, std-dev) — natural [0, 1] без personal scale assumption;
# BaddleAxisPosterior учится своему baseline.
_PROXY_INPUT_WINDOW = 30      # last N input intervals для latency var
_PROXY_VALENCE_WINDOW = 20    # last N valence values для volatility
_PROXY_MODE_WINDOW = 20       # last N mode switches для frequency
_PROXY_MIN_SAMPLES = 5        # minimum samples перед emitting proxy
_RAPID_INPUT_THRESHOLD_S = 60.0  # input <60s = "rapid" (heuristic, normaliz.)

# 4F stress response detection — minimum observations перед trusting
# behavior-derived posterior (CLT-light). Cross-imported в policy_router
# для variant gate (single source — TD #37 closed).
STRESS_VARIANT_MIN_SAMPLES = 5


_TOD = ("morning", "day", "evening", "night")


# ── R/C mode hysteresis thresholds (rgk-spec.md §3) ───────────────────────
# Mirror ProtectiveFreeze. Used by Resonator + _UserSubstrateProjection
# через _update_mode_machine — single source (TD #31 closed).
THETA_ACT = 0.15
THETA_REC = 0.08


def _balance_formula(gain: float, aperture: float, plasticity: float,
                     hyst: float, damping: float) -> float:
    """`balance = (G × A × P) / (H × D)` — rgk-spec.md §3.5.

    ≈ 1.0 → resonance. > 1.5 → hyperresonance. < 0.5 → hypostability.
    Pure formula — used by Resonator + _UserSubstrateProjection (TD #31 single source).
    """
    num = float(gain) * float(aperture) * float(plasticity)
    den = float(hyst) * float(damping)
    return num / max(den, 1e-6)


def _update_mode_machine(current_mode: str, perturbation: float) -> str:
    """R/C mode hysteresis state machine — mirror ProtectiveFreeze.

    R + |perturb| > THETA_ACT → C (counter-wave activation).
    C + |perturb| < THETA_REC → R (recovery).
    Pure FSM — used by Resonator + _UserSubstrateProjection (TD #31 single source).
    """
    if current_mode == "R" and perturbation > THETA_ACT:
        return "C"
    if current_mode == "C" and perturbation < THETA_REC:
        return "R"
    return current_mode

# RPE (reward prediction error) — параметры s_outcome.
# Раньше дублировались в Neurochem.RPE_GAIN/RPE_WINDOW. Single source — здесь.
RPE_GAIN = 0.15      # как сильно dopamine сдвигается на единицу RPE
RPE_WINDOW = 20      # скользящее окно для baseline Δconfidence

# Freeze thresholds — параметры p_conflict (хроническое накопление conflict
# → активация защитного freeze flag). Раньше определены в ProtectiveFreeze
# class (TAU_STABLE/THETA_ACTIVE/THETA_RECOVERY), но never read — p_conflict
# хардкодил те же числа. Single source — здесь.
# Семантически отдельно от THETA_ACT/REC (R/C mode bit, line 57-58).
FREEZE_TAU_STABLE = 0.6        # порог за которым d считается конфликтом
FREEZE_THETA_ACTIVE = 0.15     # вход во freeze (на conflict EMA steady-state)
FREEZE_THETA_RECOVERY = 0.08   # выход из freeze (гистерезис)

# PE normalization scale (Правило 5): ‖PE_vec‖ / √3 — behaviour surprise по
# 3 dominant axes. Preserves Phase A identity через все рефакторы.
_PE_NORM_SCALE = float(np.sqrt(3.0))


def _sig(x: float, gain: float = 6.0) -> float:
    """Sigmoid с steepness gain. Used для smooth gates: pressure aggregators
    (capacity zone) + frequency/named-state proximities. Default gain=6
    (steep — переход 0.4↔0.6 на ~0.05 input change)."""
    import math as _m
    return 1.0 / (1.0 + _m.exp(-x * gain))


# ────────────────────────────────────────────────────────────────────────────
# 1. Resonator — один зеркальный контур
# ────────────────────────────────────────────────────────────────────────────

class Resonator:
    """5 chem-параметров + R/C bit + balance().

    Маппинг к legacy:
        gain        ~ DA  (амплитуда захвата, intersect intensity)
        hyst        ~ 5HT (ширина гистерезиса, гашение шума)
        aperture    ~ NE  (Q-фактор, ширина полосы)
        plasticity  ~ ACh (текучесть ткани, скорость перестройки)  ← новое
        damping     ~ GABA (демпфирование, стенки стоячей волны)   ← новое

    `vector()` возвращает (gain, hyst, aperture) — 3D-проекция в legacy
    (DA, 5HT, NE) для совместимости с sync_error и UI.

    `balance()` = (Gain × Aperture × Plasticity) / (Hysteresis × Damping).
    ≈ 1.0 → резонанс. > 1.5 → гиперрезонанс. < 0.5 → гипостабильность.

    `mode` — R (passive resonance) / C (counter-wave generation), переключается
    `update_mode(perturbation)` с гистерезисом (mirror ProtectiveFreeze).
    Для identity-теста не активируется; оставлено для иллюстрации концепта.
    """

    def __init__(self, decays: dict):
        self.gain       = EMA(0.5, decay=decays["gain"])
        self.hyst       = EMA(0.5, decay=decays["hyst"])
        self.aperture   = EMA(0.5, decay=decays["aperture"])
        self.plasticity = EMA(0.5, decay=decays.get("plasticity", 0.9))
        self.damping    = EMA(0.5, decay=decays.get("damping", 0.95))
        self.mode = "R"

    def vector(self) -> np.ndarray:
        """5D projection (DA, 5HT, NE, ACh, GABA) для sync_error.

        Ось: gain (DA), hyst (5HT), aperture (NE), plasticity (ACh), damping (GABA).
        Legacy 3D version (только первые три) удалена 2026-04-28 при clean break
        на полный chem-space. См. compute_sync_error / sync_error_wave.
        """
        return np.array([self.gain.value, self.hyst.value, self.aperture.value,
                         self.plasticity.value, self.damping.value],
                        dtype=np.float32)

    def balance(self) -> float:
        return _balance_formula(self.gain.value, self.aperture.value,
                                self.plasticity.value, self.hyst.value,
                                self.damping.value)

    def update_mode(self, perturbation: float) -> str:
        self.mode = _update_mode_machine(self.mode, perturbation)
        return self.mode


_SYS_DECAYS = {
    "gain":       Decays.NEURO_DOPAMINE,              # 0.9
    "hyst":       Decays.NEURO_SEROTONIN,             # 0.95
    "aperture":   Decays.NEURO_NOREPINEPHRINE,        # 0.9
    "plasticity": Decays.NEURO_PLASTICITY,            # 0.9
    "damping":    Decays.NEURO_DAMPING,               # 0.95
}


# Slice 0g+ replacement (Rule 9): user side substrate axes больше не
# stored EMA constants — proжекции от BaddleAxisPosterior posteriors. Каждый axis
# имеет mapping primary sensor для feed translation. Decays.USER_* удалены
# из Decays registry — они представляли подгоняемую инерцию для всех users
# одинаково (Rule 9 violation).
_USER_AXIS_PRIMARY_SENSOR = {
    "gain":       "engagement_signal",
    "hyst":       "hrv_coherence",
    "aperture":   "hrv_stress",
    "plasticity": "ach_novelty",
    "damping":    "gaba_focus_residue",
}


# TD #19 closed — Slice 0g++ extension: aux axes (valence/agency/burnout)
# тоже projected от posteriors (single source). Aux axis primary sensor —
# наиболее reliable feed для observation-style updates (`.feed(value)`).
# Direct event mutations используют setter (`.value = X`) — bypasses Bayesian.
_AUX_AXIS_PRIMARY_SENSOR = {
    # `valence.feed(v)` event-style push (feedback accept/reject) — separate
    # sensor от `valence_trend` (chat sentiment, weight'ит also gain) чтобы
    # не двойной count gain через единичный valence event.
    "valence": "feedback_valence_event",  # weight 0.6, valence only
    "agency":  "plan_completion_rate",    # weight 1.0
    "burnout": "usage_intensity",         # weight 0.8
}

# Aux axes raw range — valence stored как [-1, 1] для UI/sentiment,
# agency/burnout как [0, 1]. Posterior всегда normalized [0, 1]; projection
# getter denormalizes, setter normalizes.
_AUX_AXIS_RANGE = {
    "valence": (-1.0, 1.0),
    "agency":  (0.0, 1.0),
    "burnout": (0.0, 1.0),
}


class _AuxAxisProjection:
    """Aux axis (valence/agency/burnout) projection from posterior.

    Same pattern as `_UserAxisProjection` но supports raw range mapping —
    valence stored как [-1, 1] для backward-compat UI / sentiment semantics.
    Posterior всегда [0, 1] (Rule 9 § Physical boundaries); getter
    denormalizes, setter normalizes.

    `feed(value)` → single observation через primary sensor.
    `value` setter → direct posterior mean override (events / load_user).
    """
    __slots__ = ("_rgk", "_axis", "_sensor", "_raw_min", "_raw_max")

    def __init__(self, rgk, axis: str):
        self._rgk = rgk
        self._axis = axis
        self._sensor = _AUX_AXIS_PRIMARY_SENSOR[axis]
        self._raw_min, self._raw_max = _AUX_AXIS_RANGE[axis]

    @property
    def value(self) -> float:
        norm = self._rgk.personal[self._axis].mean
        return self._raw_min + norm * (self._raw_max - self._raw_min)

    @value.setter
    def value(self, v) -> None:
        # Event-style direct posterior write (bypasses Bayesian).
        v_clamped = max(self._raw_min, min(self._raw_max, float(v)))
        norm = (v_clamped - self._raw_min) / (self._raw_max - self._raw_min)
        self._rgk.personal[self._axis].mean = clamp01(norm)

    def feed(self, value, decay_override=None) -> None:
        """Single observation → posterior update via primary sensor.

        decay_override accepted for backward-compat call sites; ignored —
        Bayesian update determines step from sensor reliability + variance.
        """
        v_clamped = max(self._raw_min, min(self._raw_max, float(value)))
        norm = (v_clamped - self._raw_min) / (self._raw_max - self._raw_min)
        self._rgk.update_personal({self._sensor: norm})


class _UserAxisProjection:
    """Read-only посterior projection + write-back через update_personal.

    `value` getter → posterior mean из РГК.personal[axis].
    `value` setter → direct overwrite posterior mean (для load_user / analogies).
    `feed(v)` → single-observation update_personal call (Bayesian update
    сам определяет step пропорционально sensor reliability).
    """
    __slots__ = ("_rgk", "_axis", "_sensor")

    def __init__(self, rgk, axis: str):
        self._rgk = rgk
        self._axis = axis
        self._sensor = _USER_AXIS_PRIMARY_SENSOR[axis]

    @property
    def value(self) -> float:
        return self._rgk.personal[self._axis].mean

    @value.setter
    def value(self, v) -> None:
        # Direct posterior write (used by load_user, transient injection).
        # Bypasses Bayesian update; variance unchanged.
        self._rgk.personal[self._axis].mean = clamp01(float(v))

    def feed(self, value) -> None:
        """Single observation → posterior update via Bayesian aggregator."""
        self._rgk.update_personal({self._sensor: float(value)})


class _UserSubstrateProjection:
    """User side substrate — все axes проектируются от BaddleAxisPosterior.

    Personal posteriors (8 axes) держат `(mean, var, evidence)`; этот
    class — interface adapter (`gain`/`hyst`/etc. с `.value` и `.feed`)
    поверх posteriors, чтобы consumers читали substrate как обычный
    Resonator. `vector()` / `balance()` / `update_mode(perturbation)` —
    те же что в Resonator, но read posterior means (single source через
    `_balance_formula` + `_update_mode_machine`, TD #31 closed).
    """

    def __init__(self, rgk):
        self._rgk = rgk
        self.gain       = _UserAxisProjection(rgk, "gain")
        self.hyst       = _UserAxisProjection(rgk, "hyst")
        self.aperture   = _UserAxisProjection(rgk, "aperture")
        self.plasticity = _UserAxisProjection(rgk, "plasticity")
        self.damping    = _UserAxisProjection(rgk, "damping")
        self.mode = "R"

    def vector(self) -> np.ndarray:
        p = self._rgk.personal
        return np.array([p["gain"].mean, p["hyst"].mean, p["aperture"].mean,
                         p["plasticity"].mean, p["damping"].mean],
                        dtype=np.float32)

    def balance(self) -> float:
        p = self._rgk.personal
        return _balance_formula(p["gain"].mean, p["aperture"].mean,
                                p["plasticity"].mean, p["hyst"].mean,
                                p["damping"].mean)

    def update_mode(self, perturbation: float) -> str:
        self.mode = _update_mode_machine(self.mode, perturbation)
        return self.mode


# ────────────────────────────────────────────────────────────────────────────
# 2. РГК — пара связанных резонаторов + auxiliaries
# ────────────────────────────────────────────────────────────────────────────

class РГК:
    """Two coupled resonators (user mirror + system mirror) + auxiliaries.

    Каскад зеркал (docs/world-model.md): user-резонатор настроен на сигналы
    юзера (HRV, engagement, feedback), system — на динамику графа (distinct,
    weights). Coupling: sync_error = ‖user.vector() − system.vector()‖.

    AUXILIARY state (НЕ chem, НЕ в balance()):
        valence/agency/burnout — отдельные observable axes
        u_exp / u_exp_tod / u_exp_vec — predictive layer (Friston baselines)
        s_exp_vec — system self-prediction
        conflict / silence / imbalance / sync_fast / sync_slow — pressure
        accumulators (mirror ProtectiveFreeze)
        _rpe_hist, _fb — bespoke counters

    Это «не закрывается ядром РГК» — диагностика того что физическая
    модель РГК-spec покрывает резонанс+balance+R/C, но НЕ описывает
    откуда берутся valence (sentiment LLM), agency (план vs выполнение),
    burnout (usage счётчик), expectation (медленный baseline для PE),
    silence_pressure (linear timer), feedback streak.
    """

    def __init__(self):
        # Slice 0g+ Rule 9: user side substrate axes — projection от BaddleAxisPosterior
        # (см. `_UserSubstrateProjection` выше). System side остаётся EMA-based —
        # описывает graph dynamics, не biological state юзера.
        # IMPORTANT: personal posteriors must initialize BEFORE self.user
        # projection (projection reads personal[axis].mean).
        from .personal_state import BaddleAxisPosterior, SensorCorrelationTracker
        self.personal: dict = {
            axis: BaddleAxisPosterior.from_prior(axis)
            for axis in (
                "gain", "hyst", "aperture", "plasticity", "damping",
                "valence", "agency", "burnout",
            )
        }
        # Open Q #6: online Pearson correlation между sensor pairs.
        # Update'ится на каждом multi-sensor update_personal call;
        # observed correlation overrides literature prior weights через
        # `effective_sensor_weight` после CLT minimum (30 paired samples).
        self._sensor_correlations = SensorCorrelationTracker()

        # Slice 5b: per-main-loop calibration (Welford running stats над
        # `activation × Δsync_err`). После CLT minimum (30 obs) loops которые
        # систематически снижали sync_error получают boost через
        # weight_multiplier; identity (1.0) до CLT. См. capacity/loop_engine.py.
        from ..capacity.loop_engine import make_loop_calibrations
        self._loop_calibrations = make_loop_calibrations()
        # Observe hook state — populated by `activate_loops` after first tick.
        self._prev_sync_err_slow: Optional[float] = None
        self._prev_loop_activations: Optional[dict] = None
        self.user   = _UserSubstrateProjection(self)
        self.system = Resonator(_SYS_DECAYS)

        # Aux axes (Slice 0g++ TD #19 — projection from BaddleAxisPosterior posterior).
        # valence stored как [-1, 1] для UI/sentiment compat; agency/burnout [0, 1].
        # Posterior всегда normalized [0, 1] — projection denormalizes per axis.
        self.valence = _AuxAxisProjection(self, "valence")
        self.agency  = _AuxAxisProjection(self, "agency")
        self.burnout = _AuxAxisProjection(self, "burnout")

        # Predictive baselines (Friston) — user side
        self.u_exp        = EMA(0.5, decay=Decays.EXPECTATION)
        self.u_exp_tod    = {t: EMA(0.5, decay=Decays.EXPECTATION) for t in _TOD}
        self.u_exp_vec    = VectorEMA([0.5, 0.5, 0.5, 0.5, 0.5], decay=Decays.EXPECTATION_VEC)
        self.hrv_base_tod = {t: EMA(0.0, decay=Decays.HRV_BASELINE,
                                     seed_on_first=True) for t in _TOD}
        # TD #5 closed: per-user adaptive RMSSD baseline (ms scale).
        # Fed continuously through u_hrv; seeded на first observation.
        # Replaces hardcoded 80ms константу для stress/obs normalization —
        # athlete's 60ms baseline ≠ elderly user's 30ms baseline. Personal
        # rolling baseline corrects that bias. Decay HRV_BASELINE (0.99 → ~7d).
        # bounds=(None, None) — RMSSD не в [0,1], default clamp убрал бы значения.
        self.rmssd_baseline = EMA(80.0, decay=Decays.HRV_BASELINE,
                                    bounds=(None, None),
                                    seed_on_first=True)

        # System self-prediction baseline
        self.s_exp_vec = VectorEMA([0.5, 0.5, 0.5, 0.5, 0.5], decay=Decays.SELF_EXPECTATION)

        # Pressure accumulators (mirror ProtectiveFreeze)
        self.conflict        = EMA(0.0, decay=Decays.NEURO_CONFLICT_ACCUMULATOR)
        self.silence_press   = 0.0
        self.imbalance_press = EMA(0.0, time_const=TimeConsts.IMBALANCE)
        self.sync_fast       = EMA(0.0, time_const=TimeConsts.SYNC_EMA_FAST)
        self.sync_slow       = EMA(0.0, time_const=TimeConsts.SYNC_EMA_SLOW)
        self.freeze_active   = False

        # Bespoke counters
        self._rpe_hist: list = []
        self.recent_rpe: float = 0.0
        self._fb = {"accepted": 0, "rejected": 0, "ignored": 0}

        # W16.1b: phase-aware sync_error_wave snapshot.
        # {ts, user: [5 floats], system: [5 floats]} | None.
        # Используется compute_sync_error_wave для velocity per axis (∂axis/∂t)
        # и detection phase mismatch (расходимся в фазе по этой оси).
        # Lazy update — refresh когда age >= PHASE_SNAPSHOT_MIN_AGE.
        self._phase_snapshot: dict | None = None

        # B4 Wave 2: user-side bespoke state (sensor passthrough + aggregates).
        # Здесь чтобы projectors имели полный access к источникам —
        # frequency_regime/hrv_surprise/activity_zone требуют эти поля.
        self.hrv_coherence = None        # type: float | None
        self.hrv_stress = None           # type: float | None
        self.hrv_rmssd = None            # type: float | None
        self._activity_magnitude: float = 0.0
        self.cognitive_load_today: float = 0.0
        self.day_summary: dict = {}
        self.focus_residue: float = 0.0
        self._last_focus_input_ts = None   # type: float | None
        self._last_focus_mode_id = None    # type: str | None
        self._last_input_ts = None         # type: float | None
        self._surprise_boost_remaining: int = 0
        self._last_user_surprise_ts = None # type: float | None

        # Slice 0c: rolling buffers для proxy signal extraction. Без HRV
        # (Polar отключен) эти proxies feed'ят hyst/aperture/plasticity
        # posteriors через update_personal — graceful degradation.
        self._input_intervals: deque = deque(maxlen=_PROXY_INPUT_WINDOW)
        self._valence_recent: deque = deque(maxlen=_PROXY_VALENCE_WINDOW)
        self._mode_switch_ts: deque = deque(maxlen=_PROXY_MODE_WINDOW)

        # Slice 0e: per-category personal posteriors (estimation accuracy
        # tracker). Lazily created on first observation per category.
        # Replaces W16.3 bias_per_category in data/calibration.json.
        self.personal_categories: dict = {}

        # Slice 0f: activity_log integration — last stop timestamp для
        # rest_gap computation. Не сериализуется (transient).
        self._last_activity_stop_ts: float | None = None

        # Slice 5d: per-category recovery tracking. Inter-completion gaps
        # → running median estimate τ_recovery per category. Identity
        # behavior до накопления данных (factor=1.0); после — recovery_factor
        # ∈ [0, 1] gates task selection в `select_tasks_for_briefing`.
        # Структура: {category: {"last_completion_ts": float, "gaps": deque[float]}}.
        self._category_recovery_state: dict[str, dict] = {}

        # Slice 5f: per-category contour distribution posterior. Each
        # complete_task с explicit contours field → Welford update.
        # `_default_contours_for_category(rgk=...)` reads posterior;
        # identity (hardcoded prior) до min_samples accumulated.
        from .personal_state import DistributionPosterior  # noqa: F401
        self._personal_contours: dict[str, "DistributionPosterior"] = {}

        # Power inputs auto-inference: per-category complete/abandon counts.
        # `category_interest_estimate(cat)` returns complete-fraction после
        # `_CATEGORY_OUTCOME_MIN_SAMPLES` total tasks (prior 0.5 до accumulation).
        # Used для auto-fill `interest` при add_task если user не задал —
        # explicit user input всегда wins. Same Welford-light pattern что и
        # `_category_recovery_state`.
        self._category_outcomes: dict[str, dict] = {}

        # Task × state overrun tracking (todo-20). Per-(category, bucket)
        # counts — кол-во completed + кол-во overrun. `category_overrun_risk`
        # читает posterior после CLT-light gate. Used для briefing warnings
        # «обычно ты overrun'ишь cogload в red zone — отложи?».
        # Структура: {category: {bucket: {"completed": N, "overrun": M}}}
        # bucket ∈ {"green", "yellow", "red"} см. process.task_state_match.
        self._category_overrun_state: dict[str, dict[str, dict]] = {}

        # Stress response profile (todo-20, Friston-frame 4F detection).
        # Counts behavior labels observed под R2_Stress dominant. Aggregate
        # → personal 4F profile sharpens. Used POLICY_TABLE['R2_Stress']
        # callable для tone/suggest variation per pattern.
        # Labels {fight, flight, freeze, fawn} ∈ STRESS_RESPONSE_MAP.
        self._stress_response_state: dict[str, int] = {}

        # Slice 5g: per-category estimation ratio Welford stats (log space).
        # `actual / estimated` ratios от complete_task → derive personal
        # BIAS_MIN/MAX bounds (geometric ±2σ_log). Identity (hardcoded
        # 0.5/2.0) до min_samples accumulated.
        from .personal_state import RatioStats  # noqa: F401
        self._estimation_ratio_stats: dict[str, "RatioStats"] = {}

    # ── Personal posteriors (Rule 9) ──────────────────────────────────────

    @_locked
    def update_personal(self, observations: dict) -> int:
        """Multi-axis Bayesian posterior update от any subset available
        sensors. Каждый BaddleAxisPosterior видит обсервации только от своих
        weighted sensors (через aggregate_multi_source).

        Также update'ит `_sensor_correlations` (Open Q #6): после 30 paired
        samples observed correlation overrides literature prior weights —
        proxy strength derived from data, не free hardcoded.

        Returns: количество axes которые применили update (≥1 sensor с
        positive weight для axis).

        Args:
            observations: `{sensor_name: value}` available channels.
                          Missing sensors просто отсутствуют в dict.
        """
        if not observations:
            return 0
        # Update correlation tracker до aggregator — следующий update_personal
        # уже увидит refined weights, current update использует pre-update state.
        self._sensor_correlations.update(observations)
        applied = 0
        for state in self.personal.values():
            if state.update(observations, tracker=self._sensor_correlations):
                applied += 1
        return applied

    # ── Slice 5c: explicit action outcome attribution ────────────────────

    @_locked
    def attribute_action_outcome(self, loop_name: str, outcome: float,
                                   attribution_strength: float = 1.0) -> bool:
        """Slice 5c: explicit feedback event → bump LoopCalibration.

        Args:
            loop_name: name петли которая dominated в момент action emit.
                       Caller (assist_feedback / task close) responsible
                       за выбор loop через `_latest_dominant_loop`.
            outcome: ∈ [-1, +1]. accepted=+1, rejected=-1, ignored=0
                     (returns False without effect).
            attribution_strength: ∈ [0, 1]. Full credit = 1.0; lower —
                                  indirect attribution.

        Returns: True если bump applied; False если loop unknown или
                 outcome neutral.
        """
        if outcome == 0.0:
            return False
        cal = self._loop_calibrations.get(loop_name)
        if cal is None:
            return False
        cal.attribute_outcome(outcome, attribution_strength)
        return True

    # ── Slice 5g: per-category estimation ratio stats ─────────────────────

    def emit_estimation_ratio(self, category: str, ratio: float) -> bool:
        """Slice 5g hook: update per-category log-ratio Welford stats.

        Called from complete_task when actual/estimated duration available.
        Identity behavior до min_samples — `derived_bounds` returns fallback
        (BIAS_MIN/MAX hardcoded). Returns True если applied.
        """
        if not category:
            return False
        from .personal_state import RatioStats
        stats = self._estimation_ratio_stats.get(category)
        if stats is None:
            stats = RatioStats()
            self._estimation_ratio_stats[category] = stats
        stats.update(ratio)
        return stats.n > 0

    def category_bias_bounds(self, category: str,
                              fallback_min: float = 0.5,
                              fallback_max: float = 2.0) -> tuple:
        """Personal-derived BIAS_MIN/MAX для category. Identity fallback
        до min_samples observations."""
        stats = self._estimation_ratio_stats.get(category)
        if stats is None:
            return (fallback_min, fallback_max)
        return stats.derived_bounds(fallback_min=fallback_min,
                                      fallback_max=fallback_max)

    # ── Slice 5f: per-category contour distribution posterior ────────────

    def emit_task_completion_contours(self, category: str,
                                       contours: dict) -> bool:
        """Slice 5f hook: update per-category contour distribution posterior.

        contours = {phys, affect, cogload} — typically from completed task's
        explicit contours field. Auto-normalized в DistributionPosterior.

        Identity behavior до min_samples accumulated (used estimate falls
        back на hardcoded prior). Returns True если applied.
        """
        if not category or not contours:
            return False
        from .personal_state import DistributionPosterior
        state = self._personal_contours.get(category)
        if state is None:
            state = DistributionPosterior()
            self._personal_contours[category] = state
        state.update(contours)
        return True

    def category_contour_estimate(self, category: str,
                                    prior: dict) -> dict:
        """Posterior estimate per-category contour distribution.

        Identity (returns prior) до min_samples — caller (`_default_contours_
        for_category`) provides hardcoded prior как fallback.
        """
        state = self._personal_contours.get(category)
        if state is None:
            return dict(prior)
        return state.estimate(prior)

    # ── Slice 5d: per-category task recovery tracking ────────────────────

    _CATEGORY_GAP_BUFFER_SIZE = 20      # rolling buffer для running median
    _CATEGORY_GAP_MIN_SAMPLES = 3       # CLT-light minimum для tau estimate

    def emit_task_completion(self, category: str, ts: Optional[float] = None) -> None:
        """Slice 5d hook: track per-category recovery state.

        Inter-completion gap = informal recovery time. Каждое complete_task
        этой категории update'ит rolling gap buffer; tau_estimate = median.
        Identity behavior до `_CATEGORY_GAP_MIN_SAMPLES` (тогда
        `category_recovery_factor` returns 1.0 = «нет данных, assume rested»).
        """
        if not category:
            return
        wall_ts = ts if ts is not None else time.time()
        state = self._category_recovery_state.setdefault(
            category, {"last_completion_ts": None, "gaps": deque(
                maxlen=self._CATEGORY_GAP_BUFFER_SIZE)})
        prev_ts = state.get("last_completion_ts")
        if prev_ts is not None:
            gap = wall_ts - float(prev_ts)
            if gap > 0:
                state["gaps"].append(gap)
        state["last_completion_ts"] = wall_ts

    def category_recovery_factor(self, category: str,
                                   now: Optional[float] = None) -> float:
        """∈ [0, 1] — readiness для task этой категории.

        1.0 = fully recovered (или нет data — assume rested).
        <1.0 = recently completed; рост ∝ elapsed/tau до 1.0.

        Slice 5d gradient (не binary block): consumer (select_tasks_for_briefing)
        scaling priority пропорционально (1 - factor) — recently-touched
        категории получают lower priority до recovery.
        """
        state = self._category_recovery_state.get(category)
        if state is None or state.get("last_completion_ts") is None:
            return 1.0
        gaps = state.get("gaps") or []
        if len(gaps) < self._CATEGORY_GAP_MIN_SAMPLES:
            return 1.0  # Not enough data — assume rested (identity)
        sorted_gaps = sorted(gaps)
        tau = sorted_gaps[len(sorted_gaps) // 2]  # median
        if tau <= 0:
            return 1.0
        wall_now = now if now is not None else time.time()
        elapsed = max(0.0, wall_now - float(state["last_completion_ts"]))
        return min(1.0, elapsed / tau)

    # ── Per-category outcome counts (interest auto-inference) ────────────

    _CATEGORY_OUTCOME_MIN_SAMPLES = 3   # CLT-light prior gate

    def emit_task_outcome(self, category: str, outcome: str) -> None:
        """Track per-category complete/abandon counts.

        outcome ∈ {"complete", "abandon"}. Used by `category_interest_estimate`
        для auto-fill `interest` при add_task. Same identity pattern что и
        Slice 5d/5f — first N samples = prior, posterior читается после.
        """
        if not category or outcome not in ("complete", "abandon"):
            return
        state = self._category_outcomes.setdefault(
            category, {"complete": 0, "abandon": 0})
        state[outcome] += 1

    def category_interest_estimate(self, category: str,
                                     prior: float = 0.5) -> float:
        """Posterior estimate interest [0, 1] для category из outcome ratio.

        Identity (returns prior) до `_CATEGORY_OUTCOME_MIN_SAMPLES` total tasks
        (complete + abandon) для category. После — `complete / total` ∈ [0, 1].

        Semantic: high abandon-rate → low interest signal (procrastination /
        resistance); high completion-rate → category sustained drive.
        """
        state = self._category_outcomes.get(category)
        if state is None:
            return prior
        total = state["complete"] + state["abandon"]
        if total < self._CATEGORY_OUTCOME_MIN_SAMPLES:
            return prior
        return state["complete"] / total

    # ── Per-(category, state-bucket) overrun tracking ────────────────────

    _CATEGORY_OVERRUN_MIN_SAMPLES = 3

    def emit_task_overrun(self, category: str, bucket: str,
                            was_overrun: bool) -> None:
        """Record completion + flag overrun per (category, state-bucket).

        Called from `tasks.complete_task` после resolve actual duration.
        Bucket — coarse substrate state quantization (green/yellow/red),
        вычисляется в `process.task_state_match.state_bucket(rgk)`.
        """
        if not category or not bucket:
            return
        slot = self._category_overrun_state.setdefault(category, {})
        s = slot.setdefault(bucket, {"completed": 0, "overrun": 0})
        s["completed"] += 1
        if was_overrun:
            s["overrun"] += 1

    def category_overrun_risk(self, category: str, bucket: str,
                                prior: float = 0.3) -> float:
        """Posterior overrun probability для (category, bucket).

        Identity (returns prior) до `_CATEGORY_OVERRUN_MIN_SAMPLES` completed
        в том bucket. После — overrun / completed ∈ [0, 1].

        Used briefing warning: high risk в bucket «red» → preемптивно
        предложить отложить task.
        """
        slot = self._category_overrun_state.get(category) or {}
        s = slot.get(bucket)
        if not s or s["completed"] < self._CATEGORY_OVERRUN_MIN_SAMPLES:
            return prior
        return s["overrun"] / s["completed"]

    # ── Stress response profile (4F detection) ───────────────────────────

    @_locked
    def emit_stress_response(self, label: str) -> None:
        """Record one observed stress response. Caller responsible для
        проверки что R2_Stress был dominant в момент action.

        label ∈ {fight, flight, freeze, fawn}. См.
        `process.task_state_match.STRESS_RESPONSE_MAP` для action→label.
        """
        if label not in ("fight", "flight", "freeze", "fawn"):
            return
        self._stress_response_state[label] = (
            self._stress_response_state.get(label, 0) + 1
        )

    def stress_response_profile(self, prior: dict | None = None) -> dict:
        """Posterior fraction per 4F label. Identity (returns prior) до
        `STRESS_VARIANT_MIN_SAMPLES` total observations.

        Returns dict {label: float in [0, 1]} — sum = 1.0 (probability dist).
        Default prior = uniform (each 0.25).
        """
        default_prior = {"fight": 0.25, "flight": 0.25,
                          "freeze": 0.25, "fawn": 0.25}
        prior = prior or default_prior
        total = sum(self._stress_response_state.values())
        if total < STRESS_VARIANT_MIN_SAMPLES:
            return dict(prior)
        out = {}
        for label, default in default_prior.items():
            out[label] = self._stress_response_state.get(label, 0) / total
        return out

    def emit_session_completed(self, duration_min: float) -> None:
        """Slice 0f: activity_log → session_duration observation.

        tanh-normalized duration: 30min→0.46, 60min→0.76, 120min→0.96.
        Long sustained focus → high session_duration → hyst + damping ↑.
        """
        if duration_min <= 0:
            return
        import math as _m
        sig = _m.tanh(float(duration_min) / 60.0)
        self.update_personal({"session_duration": clamp01(sig)})

    def emit_rest_gap(self, gap_min: float) -> None:
        """Slice 0f: gap между sessions → rest_gap observation для damping."""
        if gap_min <= 0:
            return
        import math as _m
        sig = _m.tanh(float(gap_min) / 30.0)  # 30min → ~0.76
        self.update_personal({"rest_gap": clamp01(sig)})

    @_locked
    def update_personal_category(self, category: str, observations: dict) -> bool:
        """Per-category posterior update (Slice 0e).

        Tracks estimation accuracy / completion patterns per category.
        Replaces W16.3 `bias_per_category` (data/calibration.json).
        Lazily creates BaddleAxisPosterior на первое observation для category.

        Args:
            category: task category name (work / health / etc. или custom).
            observations: `{sensor_name: value}` — same convention as
                          update_personal. Sensors lookups через global
                          median_baddle.json sensor_reliability.

        Returns: True если evidence applied, False иначе.
        """
        if not category or not observations:
            return False
        from .personal_state import BaddleAxisPosterior
        if category not in self.personal_categories:
            # All category posteriors share axis_name="category_default" —
            # sensor weights resolved через единый axis в sensor_reliability.
            # Posteriors сами independent (один dict entry per category),
            # но share interpretation framework.
            self.personal_categories[category] = BaddleAxisPosterior.from_prior(
                "category_default"
            )
        return self.personal_categories[category].update(observations)

    def _compute_proxy_observations(self) -> dict:
        """Build proxy sensor values из rolling buffers. ∅ если samples < min.

        Bounded statistics (CV, fraction-in-range, std-dev) — natural [0, 1]
        без personal scale assumption; BaddleAxisPosterior учит свой baseline.
        Slice 0c (Rule 9): graceful degradation без HRV.
        """
        obs: dict = {}

        # Latency-based proxies из _input_intervals
        n_intervals = len(self._input_intervals)
        if n_intervals >= _PROXY_MIN_SAMPLES:
            mean_iv = sum(self._input_intervals) / n_intervals
            if mean_iv > 0:
                # Coefficient of variation (sigma/mean) — bounded ~[0, 1] для
                # most distributions; >1 = high jitter.
                squared_diffs = [(x - mean_iv) ** 2 for x in self._input_intervals]
                stdev = (sum(squared_diffs) / n_intervals) ** 0.5
                cv = min(1.0, stdev / mean_iv)
                obs["response_latency_var"] = cv
                obs["inter_interaction_regularity"] = 1.0 - cv
            # Rapid input fraction — natural [0, 1]
            rapid = sum(1 for iv in self._input_intervals
                         if iv < _RAPID_INPUT_THRESHOLD_S)
            obs["rapid_input_burst"] = rapid / n_intervals

        # Sentiment volatility из _valence_recent (signed [-1, 1]).
        n_val = len(self._valence_recent)
        if n_val >= _PROXY_MIN_SAMPLES:
            mean_v = sum(self._valence_recent) / n_val
            squared = [(v - mean_v) ** 2 for v in self._valence_recent]
            stdev_v = (sum(squared) / n_val) ** 0.5
            # stdev для valence ∈ [-1, 1] bounded ~[0, 1].
            obs["sentiment_volatility"] = min(1.0, stdev_v)
            # Calm streak: fraction recent valence > 0 (positive sentiment).
            calm = sum(1 for v in self._valence_recent if v > 0)
            obs["calm_sentiment_streak"] = calm / n_val

        # Mode switch frequency: switches per minute в окне.
        n_sw = len(self._mode_switch_ts)
        if n_sw >= _PROXY_MIN_SAMPLES:
            span = self._mode_switch_ts[-1] - self._mode_switch_ts[0]
            if span > 0:
                rate_per_min = (n_sw - 1) / (span / 60.0)
                # Normalize: ~1 switch/min = high (1.0), 0 = none.
                obs["mode_switch_frequency"] = min(1.0, rate_per_min / 2.0)

        return obs

    # ── User feeds ────────────────────────────────────────────────────────

    @_locked
    def u_hrv(self, coherence=None, stress=None, rmssd=None, activity=None):
        """Slice 0g+ Rule 9: HRV observations → update_personal directly.

        User-side substrate axes (hyst/aperture) projected from posteriors;
        old `self.user.X.feed(...)` path удалён (был duplicate с posterior
        update). `hrv_base_tod` остаётся EMA — это per-time-of-day baseline,
        не substrate axis.

        Production callers идут через `refresh_hrv_from_stream()`. Прямые
        вызовы — для tests и manual injection (CLI debug, fixture seed).
        """
        if rmssd is not None:
            self.hrv_rmssd = float(rmssd)
            # TD #5: feed personal RMSSD baseline EMA. Slowly accumulates
            # user's typical RMSSD (HRV_BASELINE decay ~7d) — corrects
            # hardcoded 80ms bias для athlete vs elderly populations.
            self.rmssd_baseline.feed(float(rmssd))
            # Event-based compression: emit baseline_update event если drift
            # > threshold. Lazy import — circular avoidance.
            try:
                from ..sensors.event_compressor import get_detector
                get_detector().feed_baseline(float(self.rmssd_baseline.value))
            except Exception:
                pass
            # Adaptive baseline для stress derivation (fallback 80ms если
            # baseline ещё не seeded — first observation flow).
            baseline = (float(self.rmssd_baseline.value)
                        if self.rmssd_baseline._seeded else 80.0)
            if stress is None:
                stress = clamp01(1.0 - float(rmssd) / max(baseline, 1.0))
        if coherence is not None:
            self.hrv_coherence = clamp01(float(coherence))
            self.hrv_base_tod[self._current_tod()].feed(self.hrv_coherence)
        if stress is not None:
            self.hrv_stress = clamp01(float(stress))
        if activity is not None:
            self.activity_magnitude = float(activity)  # clamp в setter
        # Rule 9 personal posterior update — единственный path для substrate axes
        obs: dict = {}
        if coherence is not None:
            obs["hrv_coherence"] = self.hrv_coherence
        if stress is not None:
            obs["hrv_stress"] = self.hrv_stress
        if rmssd is not None:
            # Adaptive: normalize RMSSD к personal baseline (TD #5).
            base = (float(self.rmssd_baseline.value)
                    if self.rmssd_baseline._seeded else 80.0)
            obs["hrv_rmssd"] = clamp01(float(rmssd) / max(base, 1.0))
        if obs:
            self.update_personal(obs)
        self.tick_u_pred()

    @_locked
    def refresh_hrv_from_stream(self) -> bool:
        """TD #7: pull HRV aggregate + activity из SensorStream → u_hrv pipeline.

        Заменяет direct `mgr.get_baddle_state()` reads в production write
        paths (bookkeeping `_check_hrv_push`). Все sources (Polar/simulator/
        Apple/manual) feed единый stream — substrate видит unified surface.

        HRV-snapshot kind only. Subjective check-ins имеют разные шкалы
        ([0, 100] не [0, 1]) и идут отдельным path.

        Returns True если applied какие-то observations.
        """
        from ..sensors.stream import get_stream, KIND_HRV_SNAPSHOT
        stream = get_stream()
        agg = stream.latest_hrv_aggregate(window_s=180, kinds=[KIND_HRV_SNAPSHOT]) or {}
        activity = stream.recent_activity(window_s=60)
        coherence = agg.get("coherence")
        rmssd = agg.get("rmssd")
        stress = agg.get("stress")
        if coherence is None and rmssd is None and stress is None and activity is None:
            return False
        self.u_hrv(coherence=coherence, rmssd=rmssd, stress=stress, activity=activity)
        return True

    @_locked
    def u_engage(self, signal: float = 0.65):
        """Slice 0g+ Rule 9: engagement → update_personal (gain primary)."""
        sig = clamp01(float(signal))
        self.update_personal({"engagement_signal": sig})

    _FB_KINDS = ("accepted", "rejected", "ignored")

    @_locked
    def u_feedback(self, kind: str):
        """Slice 0g++ TD #19: aux axes via posterior projection (single source).

        Event-style perturbations (accept/reject пуш + reject burnout/streak
        penalty) — direct setter writes на posterior mean (bypasses Bayesian,
        OK как escape hatch для transient effects). Statistical accumulation —
        `feedback_accept_rate` running ratio через update_personal.
        """
        if kind not in self._FB_KINDS:
            return
        self._fb[kind] = self._fb.get(kind, 0) + 1
        if kind == "accepted":
            # Event push: positive valence
            self.valence.feed(0.7)
        elif kind == "rejected":
            # Event push: negative valence + burnout bump
            self.valence.feed(-0.7)
            self.burnout.value = clamp01(self.burnout.value + 0.05)
            diff = self._fb["rejected"] - self._fb["accepted"]
            if diff >= 3:
                self.valence.value = max(-1.0, min(1.0,
                    self.valence.value - 0.05 * min(5, diff - 2)))
        # Rule 9: feedback accept rate = running ratio для gain/agency posteriors
        total = self._fb["accepted"] + self._fb["rejected"] + self._fb["ignored"]
        if total > 0:
            ratio = self._fb["accepted"] / total
            self.update_personal({"feedback_accept_rate": ratio})
        self.tick_u_pred()

    @_locked
    def u_chat(self, sentiment: float):
        s = max(-1.0, min(1.0, float(sentiment)))
        # Slice 0c: track raw valence для volatility / calm-streak proxies
        self._valence_recent.append(s)
        # Rule 9: BaddleAxisPosterior convention — все axes в [0, 1] (см. Rule 9
        # § Physical boundaries). raw sentiment [-1,1] → (raw+1)/2.
        # Slice 0g++ TD #19: valence posterior single source — direct EMA
        # feed dropped, posterior absorbs via valence_trend sensor.
        v_norm = (s + 1.0) / 2.0
        obs = {"valence_trend": v_norm}
        proxy_obs = self._compute_proxy_observations()
        obs.update(proxy_obs)
        self.update_personal(obs)

    @_locked
    def u_plan(self, completed: int, planned: int):
        if planned > 0:
            ratio = clamp01(completed / float(planned))
            # Slice 0g++ TD #19: agency posterior single source — direct EMA
            # feed dropped, posterior absorbs via plan_completion_rate sensor.
            self.update_personal({"plan_completion_rate": ratio})

    @_locked
    def u_energy(self, decisions: int, max_budget: float = 100.0):
        intensity = clamp01(float(decisions) * 6.0 / float(max_budget))
        # Slice 0g++ TD #19: burnout posterior single source via usage_intensity.
        self.update_personal({"usage_intensity": intensity})
        self.tick_u_pred()

    # ── User bespoke (focus residue, checkin, ACh/GABA feeders, boost) ─────

    @_locked
    def u_register_input(self, now=None):
        """User-event timestamp save. Используется для idle-timer / sync-seeking
        + Slice 0c proxy extraction (latency variance / rapid burst)."""
        import time as _t
        ts = now if now is not None else _t.time()
        if self._last_input_ts is not None:
            interval = ts - self._last_input_ts
            if interval > 0:
                self._input_intervals.append(interval)
        self._last_input_ts = ts
        # Rule 9: feed proxy posterior с computed observations
        proxy_obs = self._compute_proxy_observations()
        if proxy_obs:
            self.update_personal(proxy_obs)

    @_locked
    def u_focus_bump(self, mode_id, now=None):
        """+0.05 если rapid input (<30 сек) + 0.15 если mode switch.
        Tracking timer в _last_focus_input_ts, _last_focus_mode_id.

        Slice 0c: mode switches tracked in _mode_switch_ts → mode_switch_frequency
        proxy для aperture/plasticity posteriors.
        """
        import time as _t
        if now is None:
            now = _t.time()
        if (self._last_focus_input_ts is not None
                and (now - self._last_focus_input_ts) < 30):
            self.focus_residue = min(1.0, self.focus_residue + 0.05)
        switched = (mode_id and self._last_focus_mode_id
                    and mode_id != self._last_focus_mode_id)
        if switched:
            self.focus_residue = min(1.0, self.focus_residue + 0.15)
            self._mode_switch_ts.append(now)
            # Rule 9: feed proxy posterior с computed observations
            proxy_obs = self._compute_proxy_observations()
            if proxy_obs:
                self.update_personal(proxy_obs)
        self._last_focus_mode_id = mode_id or self._last_focus_mode_id
        self._last_focus_input_ts = now

    @_locked
    def u_focus_decay(self, dt_seconds: float):
        """−0.05/мин естественное затухание. dt<=0 → no-op."""
        if dt_seconds <= 0:
            return
        self.focus_residue = max(0.0,
            self.focus_residue - 0.05 * (dt_seconds / 60.0))

    @_locked
    def u_apply_surprise(self, signed_surprise: float, blend: float = 0.4):
        """Nudge expectation baseline из субъективного surprise observation.
        Алгебра: new_expectation = reality - signed_surprise (decay = 1-blend).

        Slice 0d: |signed_surprise| → surprise_event observation для
        plasticity / aperture posteriors (high surprise = ACh/NE response).
        """
        sl = (float(self.user.gain.value) + float(self.user.hyst.value)) / 2.0
        target = clamp01(sl - float(signed_surprise))
        override = max(0.001, min(0.999, 1.0 - float(blend)))
        self.u_exp.feed(target, decay_override=override)
        self.u_exp_tod[self._current_tod()].feed(target, decay_override=override)
        # |surprise| ∈ [0, 1+] → clamped, used как event magnitude
        self.update_personal({
            "surprise_event": min(1.0, abs(float(signed_surprise))),
        })

    @_locked
    def u_apply_checkin(self, stress=None, focus=None, reality=None):
        """Slice 0g+ Rule 9: manual checkin — explicit user reports
        (primary 1.0 weight) → personal posteriors directly.
        valence остаётся EMA aux (signed [-1, 1]).
        """
        obs: dict = {}
        if stress is not None:
            stress_norm = clamp01(float(stress) / 100.0)
            obs["checkin_stress"] = stress_norm
        if focus is not None:
            focus_norm = clamp01(float(focus) / 100.0)
            obs["checkin_focus"] = focus_norm
        if reality is not None:
            r = max(-2.0, min(2.0, float(reality)))
            # Slice 0g++ TD #19: valence posterior single source —
            # checkin_valence sensor (weight 1.0) is the authoritative feed.
            # BaddleAxisPosterior convention [0, 1]: raw [-2, 2] → (raw + 2) / 4
            obs["checkin_valence"] = (r + 2.0) / 4.0
        if obs:
            self.update_personal(obs)

    @_locked
    def u_apply_boost(self, n_ticks: int = 3):
        """Trigger fast-decay режим на N tick'ов (модель мира юзера изменилась).
        Идемпотентно: продлевает счётчик если новое значение больше."""
        import time as _t
        n = max(0, int(n_ticks))
        if n > self._surprise_boost_remaining:
            self._surprise_boost_remaining = n
        self._last_user_surprise_ts = _t.time()

    @_locked
    def u_ach_feed(self, novelty: float, boost: bool = False):
        """Slice 0g+ Rule 9: ach_novelty (primary) → plasticity posterior."""
        sig = clamp01(float(novelty))
        sig_eff = max(sig, 0.85) if boost else sig
        self.update_personal({"ach_novelty": sig_eff,
                               "novelty_event": sig_eff})

    @_locked
    def u_gaba_feed(self):
        """Slice 0g+ Rule 9: gaba_focus_residue (primary) → damping posterior.
        sig = 1 - focus_residue (low residue = recovered)."""
        sig = clamp01(1.0 - float(self.focus_residue))
        self.update_personal({"gaba_focus_residue": sig})

    @_locked
    def tick_u_pred(self):
        # Surprise boost: если _surprise_boost_remaining > 0, fast-decay
        # override на N tick'ов (модель мира юзера изменилась). Раньше
        # логика жила только в UserState.tick_expectation; field — в РГК.
        if self._surprise_boost_remaining > 0:
            scalar_override = Decays.EXPECTATION_FAST
            vec_override = Decays.EXPECTATION_VEC_FAST
            self._surprise_boost_remaining -= 1
        else:
            scalar_override = None
            vec_override = None

        sl = (float(self.user.gain.value) + float(self.user.hyst.value)) / 2.0
        tod = self._current_tod()
        v = self.user.vector()

        if scalar_override is None:
            self.u_exp.feed(sl)
            self.u_exp_tod[tod].feed(sl)
            self.u_exp_vec.feed(v)
        else:
            self.u_exp.feed(sl, decay_override=scalar_override)
            self.u_exp_tod[tod].feed(sl, decay_override=scalar_override)
            self.u_exp_vec.feed(v, decay_override=vec_override)

    # ── System feeds ──────────────────────────────────────────────────────

    @_locked
    def s_graph(self, d=None, w_change=None, weights=None):
        if d is not None:
            self.system.gain.feed(clamp01(float(d)))
        if w_change is not None:
            arr = np.asarray(list(w_change), dtype=np.float32)
            if arr.size:
                self.system.hyst.feed(max(0.0, 1.0 - float(np.std(arr))))
        if weights is not None:
            arr = np.asarray(list(weights), dtype=np.float32)
            if arr.size:
                arr = np.clip(arr, 1e-9, 1.0)
                tot = float(np.sum(arr))
                if tot > 0:
                    pn = arr / tot
                    ent = -float(np.sum(pn * np.log(pn + 1e-9)))
                    me = float(np.log(max(2, arr.size)))
                    if me > 0:
                        self.system.aperture.feed(min(1.0, ent / me))

    def tick_s_pred(self):
        self.s_exp_vec.feed(self.system.vector())

    @_locked
    def s_outcome(self, prior: float, posterior: float) -> float:
        """Slice 0d: RPE magnitude feeds plasticity / gain posteriors.
        High |rpe| = unexpected outcome → ACh response + DA shift signal."""
        actual = abs(float(posterior) - float(prior))
        predicted = (sum(self._rpe_hist) / len(self._rpe_hist)
                     if self._rpe_hist else actual)
        rpe = actual - predicted
        # Bespoke additive (не EMA — discrete bump)
        self.system.gain.value = clamp01(
            self.system.gain.value + RPE_GAIN * rpe)
        self.recent_rpe = rpe
        self._rpe_hist.append(actual)
        if len(self._rpe_hist) > RPE_WINDOW:
            self._rpe_hist = self._rpe_hist[-RPE_WINDOW:]
        # |rpe| ∈ [0, 1]: surprise event magnitude.
        # surprise_frequency: fraction recent RPE > moderate threshold.
        rpe_obs = {"rpe_magnitude": min(1.0, abs(rpe))}
        if len(self._rpe_hist) >= 5:
            high_rpe = sum(1 for x in self._rpe_hist if x > 0.3)
            rpe_obs["surprise_frequency"] = high_rpe / len(self._rpe_hist)
        self.update_personal(rpe_obs)
        return rpe

    def s_ach_feed(self, node_creation_rate: float = 0.0,
                    bridge_quality: float = None):
        """Plasticity feeder для system. node_creation_rate ∈ [0,1] cap=10/h.
        bridge_quality ∈ [0,1] — если найден (override 0.9)."""
        rate_norm = clamp01(float(node_creation_rate))
        self.system.plasticity.feed(rate_norm)
        if bridge_quality is not None:
            bq = clamp01(float(bridge_quality))
            self.system.plasticity.feed(bq, decay_override=0.9)

    def s_gaba_feed(self, freeze_active: bool, embedding_scattering: float = None):
        """Damping feeder для system. freeze_active=True → 1.0 sig.
        embedding_scattering inverted (1 - scattering, override 0.95)."""
        sig = 1.0 if freeze_active else 0.0
        self.system.damping.feed(sig)
        if embedding_scattering is not None:
            inv = clamp01(1.0 - float(embedding_scattering))
            self.system.damping.feed(inv, decay_override=0.95)

    def s_ne_decay(self, rate: float, baseline: float):
        """NE homeostasis: decay system.aperture toward baseline by rate per tick.

        Заменяет direct write `state.rgk.system.aperture.value = ...` в
        cognitive_loop tick. Замыкает RGK API encapsulation — substrate
        mutations через named methods, не raw .value writes.

        Formula: aperture := aperture * (1 - rate) + baseline * rate.
        rate ∈ [0, 1] — fraction toward baseline per tick.
        """
        rate = clamp01(float(rate))
        cur = self.system.aperture.value
        self.system.aperture.value = cur * (1 - rate) + float(baseline) * rate

    @_locked
    def bayes_step(self, prior: float, d: float) -> float:
        """Signed NAND-Bayes: logit(post) = logit(prior) + γ · (1 − 2d)."""
        import math as _math
        prior = max(0.01, min(0.99, prior))
        log_prior = _math.log(prior / (1.0 - prior))
        log_post = log_prior + self.gamma() * (1.0 - 2.0 * d)
        posterior = 1.0 / (1.0 + _math.exp(-log_post))
        return round(max(0.01, min(0.99, posterior)), 3)

    # ── Pressure ──────────────────────────────────────────────────────────

    @_locked
    def p_conflict(self, d: float, serotonin=None):
        """Slice 0d: conflict events feed burnout posterior."""
        if d is None:
            return
        s = float(self.system.hyst.value) if serotonin is None else float(serotonin)
        sig = max(0.0, float(d) - FREEZE_TAU_STABLE) * max(0.0, 1.0 - s)
        self.conflict.feed(sig)
        if self.freeze_active and self.conflict.value < FREEZE_THETA_RECOVERY:
            self.freeze_active = False
        elif (not self.freeze_active) and self.conflict.value > FREEZE_THETA_ACTIVE:
            self.freeze_active = True
        # sig ∈ [0, 1] (magnitude × suppression factor) — direct evidence
        self.update_personal({"conflict_event": sig})

    def p_tick(self, dt: float, sync_err: float = 0.0, imbalance: float = 0.0):
        """Slice 0d: silence_press emits silence_pressure observation для
        burnout posterior; sync_error → posterior через B4-style (Slice 0h)."""
        if dt <= 0:
            return
        self.silence_press = clamp01(
            self.silence_press + dt / float(TimeConsts.SILENCE_RAMP))
        self.imbalance_press.feed(abs(float(imbalance)), dt=dt)
        snorm = clamp01(float(sync_err) / 1.732)
        self.sync_fast.feed(snorm, dt=dt)
        self.sync_slow.feed(snorm, dt=dt)
        # Burnout proxy via silence pressure (slow accumulator).
        self.update_personal({"silence_pressure": self.silence_press})

    def add_silence(self, delta: float):
        """User-event input: snижение (−) при активности, рост (+) — редко."""
        self.silence_press = clamp01(
            self.silence_press + float(delta))

    def combined_burnout(self, user_burnout: float = 0.0) -> float:
        """max(display_burnout, user_burnout) для _idle_multiplier:
        эмпатия к юзеру встроена. Если юзер устал, Baddle тоже тише."""
        ub = clamp01(float(user_burnout or 0.0))
        display = max(self.conflict.value, self.silence_press,
                       self.imbalance_press.value)
        return max(display, ub)

    def combined_imbalance(self) -> float:
        """Spec Правило 5 — max of 4 PE-каналов, агрегат для p_tick.

        Aggregated prediction error → imbalance_pressure EMA → idle slowdown
        + counter-wave gating (system mode update).

        4 channels normalized to [0, 1]:
          • user_pe   = ‖user.vector() − u_exp_vec‖ / √3   (behaviour surprise по 3 осям)
          • self_pe   = ‖system.vector() − s_exp_vec‖ / √3 (Baddle PE на самой себе)
          • agency_gap = 1 − agency                          (goal-prediction miss)
          • hrv_pe     = z-score |HRV − baseline| → tanh    (physical PE)
        """
        up = self.project("user_state")
        sp = self.project("system")
        return max(
            float(up["imbalance"]) / _PE_NORM_SCALE,
            float(sp["self_imbalance"]) / _PE_NORM_SCALE,
            float(up["agency_gap"]),
            float(up["hrv_surprise"]),
        )

    def serialize_freeze(self) -> dict:
        """Freeze (pressure layer) snapshot для state.json."""
        display = max(self.conflict.value, self.silence_press,
                       self.imbalance_press.value)
        return {
            "conflict_accumulator": round(self.conflict.value, 3),
            "silence_pressure":     round(self.silence_press, 3),
            "imbalance_pressure":   round(self.imbalance_press.value, 3),
            "sync_error_ema_fast":  round(self.sync_fast.value, 4),
            "sync_error_ema_slow":  round(self.sync_slow.value, 4),
            "display_burnout":      round(display, 3),
            "active":               bool(self.freeze_active),
        }

    @_locked
    def load_freeze(self, d: dict) -> None:
        """Restore freeze layer из state.json dump. Strict — все fields
        требуются в dump (raise KeyError на partial). Caller должен либо
        передавать полный serialize_freeze() output, либо вообще не
        вызывать load_freeze (свежий state останется initial)."""
        self.conflict.value      = float(d["conflict_accumulator"])
        self.silence_press       = clamp01(float(d["silence_pressure"]))
        self.imbalance_press.value = float(d["imbalance_pressure"])
        self.sync_fast.value     = float(d["sync_error_ema_fast"])
        self.sync_slow.value     = float(d["sync_error_ema_slow"])
        self.freeze_active       = bool(d["active"])

    def serialize_system(self) -> dict:
        """System (Neurochem) snapshot для state.json."""
        return {
            "dopamine_gain":       round(float(self.system.gain.value), 3),
            "serotonin_hysteresis":      round(float(self.system.hyst.value), 3),
            "norepinephrine_aperture": round(float(self.system.aperture.value), 3),
            "acetylcholine_plasticity":  round(float(self.system.plasticity.value), 3),
            "gaba_damping":           round(float(self.system.damping.value), 3),
            "balance":        round(self.system.balance(), 3),
            "mode":           self.system.mode,
            "gamma":          round(self.gamma(), 3),
            "recent_rpe":     round(float(self.recent_rpe), 3),
            "expectation_vec": [round(float(x), 3) for x in self.s_exp_vec.value.tolist()],
            "self_imbalance": round(self.project("system")["self_imbalance"], 3),
            "_delta_history": [round(x, 3) for x in self._rpe_hist],
        }

    @_locked
    def load_system(self, d: dict) -> None:
        """Restore system layer из state.json dump. Strict — все 5 chem
        axes + recent_rpe + expectation_vec требуются. Raise KeyError на
        partial dump (Rule 10: caller передаёт полный serialize_system()
        output либо вообще не вызывает load_system)."""
        self.system.gain.value     = clamp01(float(d["dopamine_gain"]))
        self.system.hyst.value     = clamp01(float(d["serotonin_hysteresis"]))
        self.system.aperture.value = clamp01(float(d["norepinephrine_aperture"]))
        self.system.plasticity.value = clamp01(float(d["acetylcholine_plasticity"]))
        self.system.damping.value  = clamp01(float(d["gaba_damping"]))
        self.recent_rpe = float(d["recent_rpe"])
        self._rpe_hist = list(d["_delta_history"])
        arr = np.array([float(x) for x in d["expectation_vec"]], dtype=np.float32)
        self.s_exp_vec.value = np.clip(arr, 0.0, 1.0).astype(np.float32)

    def serialize_user(self) -> dict:
        """User layer snapshot для state.json (incl. derived projections
        для UI / analytics — `attribution`, `named_state`, `activity_zone`,
        `frequency_regime`, `capacity_zone`)."""
        proj = self.project("user_state")
        named = self.project("named_state")
        az = self.activity_zone()
        return {
            "dopamine_gain":       round(float(self.user.gain.value), 3),
            "serotonin_hysteresis":      round(float(self.user.hyst.value), 3),
            "norepinephrine_aperture": round(float(self.user.aperture.value), 3),
            "acetylcholine_plasticity":  round(float(self.user.plasticity.value), 3),
            "gaba_damping":           round(float(self.user.damping.value), 3),
            "balance":        round(self.user.balance(), 3),
            "mode":           self.user.mode,
            "burnout":        round(float(self.burnout.value), 3),
            "agency":         round(float(self.agency.value), 3),
            "valence":        round(float(self.valence.value), 3),
            "expectation":    round(float(self.u_exp.value), 3),
            "expectation_by_tod": {t: round(float(self.u_exp_tod[t].value), 3) for t in _TOD},
            "expectation_vec": [round(float(x), 3) for x in self.u_exp_vec.value.tolist()],
            "hrv_baseline_by_tod": {t: (round(float(self.hrv_base_tod[t].value), 3)
                                          if self.hrv_base_tod[t]._seeded else None)
                                      for t in _TOD},
            # TD #5: per-user RMSSD baseline (ms scale). None если ещё не seeded.
            "rmssd_baseline_ms": (round(float(self.rmssd_baseline.value), 1)
                                    if self.rmssd_baseline._seeded else None),
            "reality":   round((proj["dopamine_gain"] + proj["serotonin_hysteresis"]) / 2.0, 3),
            "surprise":  round(float(proj["surprise"]), 3),
            "imbalance": round(float(proj["imbalance"]), 3),
            "attribution":            proj["attribution"],
            "attribution_magnitude":  round(float(proj["attribution_magnitude"]), 3),
            "attribution_signed":     round(float(proj["attribution_signed"]), 3),
            "agency_gap":             round(float(proj["agency_gap"]), 3),
            "hrv_surprise":           round(float(proj["hrv_surprise"]), 3),
            "activity_magnitude":     round(float(self.activity_magnitude), 3),
            "activity_zone":          az,
            "named_state":            {"key": named["key"], "label": named["label"],
                                          "advice": named["advice"], "emoji": named.get("emoji", "")},
            "frequency_regime":       self.frequency_regime(),
            "focus_residue":          round(float(self.focus_residue), 3),
            "cognitive_load_today":   round(float(self.cognitive_load_today), 3),
            "capacity_zone":          self.project("capacity")["zone"],
            "capacity_reason":        self.project("capacity")["reasons"],
            "capacity_phys_ok":       self.project("capacity")["phys_ok"],
            "capacity_affect_ok":     self.project("capacity")["affect_ok"],
            "capacity_cogload_ok":    self.project("capacity")["cogload_ok"],
            "day_summary":            self.day_summary,
            "hrv":                    {"coherence": self.hrv_coherence,
                                         "stress":    self.hrv_stress,
                                         "rmssd":     self.hrv_rmssd}
                                     if self.hrv_coherence is not None else None,
            "_fb":                    dict(self._fb),
            # Rule 9: personal posteriors per axis (Slice 0a/b).
            "personal":               {axis: state.to_dict()
                                          for axis, state in self.personal.items()},
            # Slice 0e: per-category posteriors (replaces W16.3 calibration.json).
            "personal_categories":    {cat: state.to_dict()
                                          for cat, state in self.personal_categories.items()},
            # Open Q #6: online sensor correlation tracker (proxy weight derivation).
            "sensor_correlations":    self._sensor_correlations.to_dict(),
            # Slice 5b: per-loop calibration stats (B4 adaptive weight calibration).
            "loop_calibrations":      {name: cal.to_dict()
                                          for name, cal in self._loop_calibrations.items()},
            # Slice 5d: per-category recovery state (last completion + gap buffer).
            "category_recovery":      {cat: {"last_completion_ts": s.get("last_completion_ts"),
                                                "gaps": list(s.get("gaps") or [])}
                                          for cat, s in self._category_recovery_state.items()},
            # Slice 5f: per-category contour distribution posteriors.
            "personal_contours":      {cat: posterior.to_dict()
                                          for cat, posterior in self._personal_contours.items()},
            # Slice 5g: per-category estimation ratio stats (Welford log space).
            "estimation_ratio_stats": {cat: stats.to_dict()
                                          for cat, stats in self._estimation_ratio_stats.items()},
            # Power inputs auto-inference: per-category complete/abandon counts.
            "category_outcomes":      {cat: dict(s) for cat, s in
                                          self._category_outcomes.items()},
            # Task × state overrun tracking (per category × bucket).
            "category_overrun":       {cat: {b: dict(s) for b, s in slot.items()}
                                          for cat, slot in
                                          self._category_overrun_state.items()},
            # Stress response 4F counts.
            "stress_response":        dict(self._stress_response_state),
        }

    @_locked
    def load_user(self, d: dict) -> None:
        """Restore user layer из state.json dump. Strict — все required
        scalar/vector fields присутствуют в полном `serialize_user()`
        output, raise KeyError на partial. Caller передаёт complete dump
        либо вообще не вызывает load_user (initial state останется).

        Personal posteriors (`personal`, `personal_categories`) — opt-in
        через Rule 9 § Cold start prior: dump без них = свежий prior
        (новый user, no evidence yet)."""
        self.user.gain.value     = clamp01(float(d["dopamine_gain"]))
        self.user.hyst.value     = clamp01(float(d["serotonin_hysteresis"]))
        self.user.aperture.value = clamp01(float(d["norepinephrine_aperture"]))
        self.user.plasticity.value = clamp01(float(d["acetylcholine_plasticity"]))
        self.user.damping.value  = clamp01(float(d["gaba_damping"]))
        self.burnout.value       = clamp01(float(d["burnout"]))
        self.agency.value        = clamp01(float(d["agency"]))
        self.valence.value       = max(-1.0, min(1.0, float(d["valence"])))
        self.u_exp.value         = clamp01(float(d["expectation"]))
        self.activity_magnitude  = float(d["activity_magnitude"])  # clamp в setter
        self.focus_residue       = clamp01(float(d["focus_residue"]))
        self.cognitive_load_today = clamp01(float(d["cognitive_load_today"]))
        self.day_summary = {str(k): dict(v) for k, v in d["day_summary"].items()
                              if isinstance(v, dict)}
        # TOD-scoped baselines — required dicts (могут быть пустые если HRV
        # никогда не запускался; ключи _TOD должны присутствовать).
        for t in _TOD:
            self.u_exp_tod[t].value = clamp01(float(d["expectation_by_tod"][t]))
        arr = np.array([float(x) for x in d["expectation_vec"]], dtype=np.float32)
        self.u_exp_vec.value = np.clip(arr, 0.0, 1.0).astype(np.float32)
        for t in _TOD:
            v = d["hrv_baseline_by_tod"][t]
            ema = self.hrv_base_tod[t]
            if v is None:
                ema.value = 0.0
                ema._seeded = False
            else:
                ema.value = clamp01(float(v))
                ema._seeded = True
        # TD #5: restore adaptive RMSSD baseline. Strict — Rule 10 no
        # backward compat; old saves без поля fail loud, fresh re-init OK.
        rb = d["rmssd_baseline_ms"]  # KeyError signals stale state.json
        if rb is None:
            self.rmssd_baseline.value = 80.0
            self.rmssd_baseline._seeded = False
        else:
            self.rmssd_baseline.value = float(rb)
            self.rmssd_baseline._seeded = True
        # `hrv` — None когда HRV не запущен (легитимная runtime variability,
        # не legacy compat).
        hrv = d.get("hrv") or {}
        self.hrv_coherence = hrv.get("coherence")
        self.hrv_stress    = hrv.get("stress")
        self.hrv_rmssd     = hrv.get("rmssd")
        for k in self._FB_KINDS:
            self._fb[k] = int(d["_fb"][k])
        # Rule 9 § Cold start prior: личные posteriors могут отсутствовать
        # (новый user без evidence) — оставляем prior'ы. Если есть — restore.
        from .personal_state import BaddleAxisPosterior
        personal_dump = d.get("personal") or {}
        if isinstance(personal_dump, dict):
            for axis in self.personal:
                axis_dump = personal_dump.get(axis)
                if isinstance(axis_dump, dict):
                    self.personal[axis] = BaddleAxisPosterior.from_dict(axis_dump)
        cat_dump = d.get("personal_categories") or {}
        if isinstance(cat_dump, dict):
            self.personal_categories = {
                cat: BaddleAxisPosterior.from_dict(state_d)
                for cat, state_d in cat_dump.items()
                if isinstance(state_d, dict)
            }
        # Open Q #6: restore correlation tracker (optional — fresh tracker
        # if dump missing means никаких observed correlations накоплено).
        from .personal_state import SensorCorrelationTracker
        self._sensor_correlations = SensorCorrelationTracker.from_dict(
            d.get("sensor_correlations"))
        # Slice 5b: restore per-loop calibrations (optional — fresh calibrations
        # if missing → identity behavior at start).
        from ..capacity.loop_engine import LoopCalibration, make_loop_calibrations
        cal_dump = d.get("loop_calibrations") or {}
        self._loop_calibrations = make_loop_calibrations()
        if isinstance(cal_dump, dict):
            for name, cal_d in cal_dump.items():
                if name in self._loop_calibrations and isinstance(cal_d, dict):
                    self._loop_calibrations[name] = LoopCalibration.from_dict(cal_d)
        # Slice 5d: restore per-category recovery state (optional — fresh dict
        # if missing → identity behavior at start, factor=1.0).
        recovery_dump = d.get("category_recovery") or {}
        self._category_recovery_state = {}
        if isinstance(recovery_dump, dict):
            for cat, cat_d in recovery_dump.items():
                if not isinstance(cat_d, dict):
                    continue
                gaps = cat_d.get("gaps") or []
                self._category_recovery_state[cat] = {
                    "last_completion_ts": cat_d.get("last_completion_ts"),
                    "gaps": deque(gaps, maxlen=self._CATEGORY_GAP_BUFFER_SIZE),
                }
        # Slice 5f: restore per-category contour posteriors.
        from .personal_state import DistributionPosterior
        contours_dump = d.get("personal_contours") or {}
        self._personal_contours = {}
        if isinstance(contours_dump, dict):
            for cat, posterior_d in contours_dump.items():
                if isinstance(posterior_d, dict):
                    self._personal_contours[cat] = DistributionPosterior.from_dict(
                        posterior_d)
        # Slice 5g: restore per-category estimation ratio stats.
        from .personal_state import RatioStats
        ratio_dump = d.get("estimation_ratio_stats") or {}
        self._estimation_ratio_stats = {}
        if isinstance(ratio_dump, dict):
            for cat, stats_d in ratio_dump.items():
                if isinstance(stats_d, dict):
                    self._estimation_ratio_stats[cat] = RatioStats.from_dict(stats_d)
        # Power inputs auto-inference: restore per-category outcome counts.
        outcomes_dump = d.get("category_outcomes") or {}
        self._category_outcomes = {}
        if isinstance(outcomes_dump, dict):
            for cat, cat_d in outcomes_dump.items():
                if isinstance(cat_d, dict):
                    self._category_outcomes[cat] = {
                        "complete": int(cat_d.get("complete") or 0),
                        "abandon": int(cat_d.get("abandon") or 0),
                    }
        # Task × state overrun tracking restore.
        overrun_dump = d.get("category_overrun") or {}
        self._category_overrun_state = {}
        if isinstance(overrun_dump, dict):
            for cat, slot_d in overrun_dump.items():
                if not isinstance(slot_d, dict):
                    continue
                slot: dict[str, dict] = {}
                for bucket, s_d in slot_d.items():
                    if isinstance(s_d, dict):
                        slot[bucket] = {
                            "completed": int(s_d.get("completed") or 0),
                            "overrun":   int(s_d.get("overrun") or 0),
                        }
                self._category_overrun_state[cat] = slot
        # Stress response 4F counts restore.
        stress_dump = d.get("stress_response") or {}
        self._stress_response_state = {}
        if isinstance(stress_dump, dict):
            for label in ("fight", "flight", "freeze", "fawn"):
                v = stress_dump.get(label)
                if v:
                    self._stress_response_state[label] = int(v)

    # ── Coupling + projections ────────────────────────────────────────────

    def sync_error(self) -> float:
        return float(np.linalg.norm(self.user.vector() - self.system.vector()))

    def sync_error_wave(self) -> dict:
        """Per-axis breakdown sync_error (5D, MVP W16.1).

        Spec: docs/synchronization.md. Возвращает dict с axes/max_axis/scalar_5d
        + phase data (W16.1b) если есть snapshot.
        Spectral diagnosis — «по какой частоте расхождение», не только «насколько».
        """
        from .baddle_observation import compute_sync_error_wave
        return compute_sync_error_wave(self)

    # W16.1b: phase tracking parameters
    PHASE_SNAPSHOT_MIN_AGE_S = 30.0   # ниже — не обновляем snapshot (velocity на 30s окне)
    PHASE_VELOCITY_NOISE = 0.005      # |velocity| ниже — считаем стационарным

    def phase_per_axis(self) -> dict:
        """Per-axis velocity (∂axis/∂t) для user и system + phase mismatch flags.

        Возвращает:
            {
              "<axis>": {
                  "user_velocity":   float (signed),
                  "system_velocity": float (signed),
                  "mismatch":        bool — расходимся в фазе по этой оси
                                       (signs opposite AND обе >> noise),
              },
              ...
              "_snapshot_age_s": float | None,   # null если первый call
              "_mismatch_count": int,            # сколько axes в фазовом конфликте
            }

        Lazy snapshot: при age >= PHASE_SNAPSHOT_MIN_AGE_S обновляется.
        Первый call возвращает все velocities = 0 (нет baseline).
        """
        from .baddle_observation import _AXIS_FIELDS
        now = time.time()
        cur_user = [float(getattr(self.user, f).value) for f in _AXIS_FIELDS.values()]
        cur_sys  = [float(getattr(self.system, f).value) for f in _AXIS_FIELDS.values()]

        snap = self._phase_snapshot
        result: dict = {}
        if snap is None:
            # First call — нет baseline. Создаём snapshot, возвращаем zeros.
            self._phase_snapshot = {"ts": now, "user": cur_user, "system": cur_sys}
            for axis in _AXIS_FIELDS.keys():
                result[axis] = {"user_velocity": 0.0, "system_velocity": 0.0,
                                "mismatch": False}
            result["_snapshot_age_s"] = None
            result["_mismatch_count"] = 0
            return result

        age = max(1e-3, now - float(snap["ts"]))
        mismatch_count = 0
        for i, axis in enumerate(_AXIS_FIELDS.keys()):
            uv = (cur_user[i] - snap["user"][i]) / age
            sv = (cur_sys[i]  - snap["system"][i]) / age
            mismatch = (uv * sv < 0
                        and abs(uv) > self.PHASE_VELOCITY_NOISE
                        and abs(sv) > self.PHASE_VELOCITY_NOISE)
            if mismatch:
                mismatch_count += 1
            result[axis] = {
                "user_velocity":   round(uv, 5),
                "system_velocity": round(sv, 5),
                "mismatch":        mismatch,
            }
        result["_snapshot_age_s"] = round(age, 1)
        result["_mismatch_count"] = mismatch_count

        # Refresh snapshot если состарилось — следующий call даст velocity на новом окне
        if age >= self.PHASE_SNAPSHOT_MIN_AGE_S:
            self._phase_snapshot = {"ts": now, "user": cur_user, "system": cur_sys}
        return result

    def gamma(self) -> float:
        ne = float(self.system.aperture.value)
        s  = float(self.system.hyst.value)
        return 2.0 + 3.0 * ne * (1.0 - s)

    _AXIS_NAMES = ("dopamine_gain", "serotonin_hysteresis", "norepinephrine_aperture", "acetylcholine_plasticity", "gaba_damping")

    # ── B4 Wave 2: non-chem state with clamped setters ─────────────────────

    @property
    def activity_magnitude(self) -> float:
        return self._activity_magnitude

    @activity_magnitude.setter
    def activity_magnitude(self, v):
        # Clamp [0, 5] в setter — раньше через UserState._clamp() извне.
        self._activity_magnitude = max(0.0, min(5.0, float(v)))

    # ── B4 Wave 2: non-chem derivations (HRV / activity bespoke в проекторах)

    def _current_tod(self) -> str:
        """Time-of-day для TOD-scoped baselines. 4 окна:
        morning [5,12), day [12,18), evening [18,23), night otherwise.
        Single source — раньше дублировался в UserState._current_tod
        с РАСХОЖДЕНИЕМ нарезки (5-11/11-17/17-23) — fix для h=11,17."""
        import datetime as _dt
        h = _dt.datetime.now().hour
        if 5 <= h < 12:
            return "morning"
        if 12 <= h < 18:
            return "day"
        if 18 <= h < 23:
            return "evening"
        return "night"

    def hrv_surprise(self) -> float:
        """|hrv_coherence − baseline[current_tod]|. Физический PE от тела.
        0 если HRV не запущен или baseline не seeded."""
        if self.hrv_coherence is None:
            return 0.0
        tod = self._current_tod()
        ema = self.hrv_base_tod[tod]
        if not ema._seeded:
            return 0.0
        return abs(float(self.hrv_coherence) - float(ema.value))

    def frequency_regime(self) -> str:
        """Несущая частота: long_wave / short_wave / mixed / flat.

        Single-source (Slice 2 collapse 2026-05-02): derived из
        `frequency_proximities()`. Equivalence — proximities используют
        min/max над sigmoid'ами per-channel, threshold 0.5 на итоге даёт
        идентичную семантику старому 4-way branching:
          - long_wave > 0.5 ⇔ min(sigmoids) > 0.5 ⇔ all individual > 0.5
            ⇔ hrv > 0.6 AND rmssd > 30 AND ne < 0.5
          - short_wave > 0.5 ⇔ max(sigmoids) > 0.5 ⇔ any individual > 0.5
            ⇔ hrv < 0.4 OR ne > 0.75

        Discrete label для UI/log; decisions используют `frequency_proximities()`
        напрямую. См. docs/hrv-design.md § Frequency regime.
        """
        if self.hrv_coherence is None:
            return "flat"
        p = self.frequency_proximities()
        if p["long_wave"] > 0.5:
            return "long_wave"
        if p["short_wave"] > 0.5:
            return "short_wave"
        return "mixed"

    def frequency_proximities(self) -> dict:
        """Slice 2 (Rule 8): continuous proximity к long_wave / short_wave anchors.

        Без HRV → both 0.0 (flat). Иначе sigmoid distance от physiological
        thresholds; values ∈ [0, 1] могут сосуществовать (smooth blending).
        Decision layer (LLM hint, response cap) использует эти scalars
        вместо `if regime == "X"` branching.

        Math:
          long_wave: peaks при hrv>0.6, rmssd>30ms, ne<0.5 (relaxed reflective).
          short_wave: peaks при hrv<0.4 OR ne>0.75 (high arousal, low coherence).
        """
        if self.hrv_coherence is None:
            return {"short_wave": 0.0, "long_wave": 0.0}
        hrv = float(self.hrv_coherence)
        rmssd_norm = float(self.hrv_rmssd or 0.0) / 80.0  # 80ms = excellent
        ne = float(self.user.aperture.value)
        # Long wave: high coherence + high rmssd + low arousal — все три
        # должны быть above threshold; берём min (бутылочное горлышко).
        long_wave = min(_sig(hrv - 0.6),
                         _sig(rmssd_norm - 0.375),  # ~30ms
                         _sig(0.5 - ne))
        # Short wave: либо low coherence либо high arousal — берём max.
        short_wave = max(_sig(0.4 - hrv), _sig(ne - 0.75))
        return {"short_wave": short_wave, "long_wave": long_wave}

    def activity_zone(self) -> dict:
        """4-зонная classification (HRV coherence × activity_magnitude).
        recovery / stress_rest / healthy_load / overload (или None если HRV пуст)."""
        if self.hrv_coherence is None:
            return {"key": None, "label": None, "advice": None}
        # Single source of truth in projector.
        ACTIVITY_THRESHOLD = 0.5
        COHERENCE_HEALTHY = 0.5
        active = self.activity_magnitude >= ACTIVITY_THRESHOLD
        hrv_ok = self.hrv_coherence >= COHERENCE_HEALTHY
        if not active and hrv_ok:
            return {"key": "recovery", "label": "Восстановление",
                    "advice": "Хорошее время для отдыха / медитации.",
                    "emoji": "🟢"}
        if not active and not hrv_ok:
            return {"key": "stress_rest", "label": "Стресс в покое",
                    "advice": "Подыши минуту. Тело в напряжении без физической нагрузки.",
                    "emoji": "🟡"}
        if active and hrv_ok:
            return {"key": "healthy_load", "label": "Здоровая нагрузка",
                    "advice": "Ритм хороший. Используй для дела.",
                    "emoji": "🔵"}
        return {"key": "overload", "label": "Перегрузка",
                "advice": "Сильная активность + низкое HRV = риск overtraining. Снизь темп.",
                "emoji": "🔴"}

    def project(self, domain: str) -> dict:
        """Spec §7: «все 13 detectors + capacity + regime + UI → projections».

        B4 Wave 1 (2026-04-25): extended user_state с chem-only derivations,
        которые уже live в РГК (Phase D + B0): acetylcholine/gaba/balance/mode +
        attribution/attribution_magnitude/attribution_signed + agency_gap.
        """
        if domain == "user_state":
            ev = self.u_exp_vec.value
            cur_tod = self.u_exp_tod[self._current_tod()].value
            ref = cur_tod if abs(cur_tod - 0.5) > 1e-9 else self.u_exp.value
            sl = (self.user.gain.value + self.user.hyst.value) / 2.0
            vec = self.user.vector()
            surprise_vec = vec - ev
            mag = float(np.linalg.norm(surprise_vec))
            if mag < 0.05:
                attribution = "none"
                attribution_signed = 0.0
            else:
                idx = int(np.argmax(np.abs(surprise_vec)))
                attribution = self._AXIS_NAMES[idx]
                attribution_signed = float(surprise_vec[idx])
            return {
                "dopamine_gain":       float(self.user.gain.value),
                "serotonin_hysteresis":      float(self.user.hyst.value),
                "norepinephrine_aperture": float(self.user.aperture.value),
                "acetylcholine_plasticity":  float(self.user.plasticity.value),
                "gaba_damping":           float(self.user.damping.value),
                "balance":        self.user.balance(),
                "mode":           self.user.mode,
                "valence":        float(self.valence.value),
                "burnout":        float(self.burnout.value),
                "agency":         float(self.agency.value),
                "agency_gap":     max(0.0, 1.0 - float(self.agency.value)),
                "expectation":    float(self.u_exp.value),
                "expectation_by_tod": {t: float(self.u_exp_tod[t].value) for t in _TOD},
                "expectation_vec":    [float(x) for x in ev.tolist()],
                "hrv_baseline_by_tod": {t: (float(self.hrv_base_tod[t].value)
                                            if self.hrv_base_tod[t]._seeded else None)
                                        for t in _TOD},
                "rmssd_baseline_ms": (float(self.rmssd_baseline.value)
                                        if self.rmssd_baseline._seeded else None),
                "vector":    [float(x) for x in vec.tolist()],
                "surprise":  float(sl - ref),
                "surprise_vec": [float(x) for x in surprise_vec.tolist()],
                "imbalance": mag,
                "attribution":            attribution,
                "attribution_magnitude":  float(np.max(np.abs(surprise_vec))) if mag >= 0.05 else 0.0,
                "attribution_signed":     attribution_signed,
                # B4 Wave 2: non-chem derivations
                "hrv_surprise":           self.hrv_surprise(),
                "frequency_regime":       self.frequency_regime(),
                "activity_zone":          self.activity_zone(),
                "activity_magnitude":     float(self.activity_magnitude),
                "focus_residue":          float(self.focus_residue),
                "cognitive_load_today":   float(self.cognitive_load_today),
            }
        if domain == "system":
            sv = self.system.vector()
            return {
                "dopamine_gain":       float(self.system.gain.value),
                "serotonin_hysteresis":      float(self.system.hyst.value),
                "norepinephrine_aperture": float(self.system.aperture.value),
                "acetylcholine_plasticity":  float(self.system.plasticity.value),
                "gaba_damping":           float(self.system.damping.value),
                "balance":        self.system.balance(),
                "mode":           self.system.mode,
                "expectation_vec": [float(x) for x in self.s_exp_vec.value.tolist()],
                "gamma":           self.gamma(),
                "recent_rpe":      float(self.recent_rpe),
                "self_imbalance":  float(np.linalg.norm(sv - self.s_exp_vec.value)),
                "vector":          [float(x) for x in sv.tolist()],
            }
        if domain == "freeze":
            return {
                "conflict_accumulator": float(self.conflict.value),
                "silence_pressure":     float(self.silence_press),
                "imbalance_pressure":   float(self.imbalance_press.value),
                "sync_error_ema_fast":  float(self.sync_fast.value),
                "sync_error_ema_slow":  float(self.sync_slow.value),
                "display_burnout":      float(max(self.conflict.value,
                                                   self.silence_press,
                                                   self.imbalance_press.value)),
                "active":               bool(self.freeze_active),
            }
        if domain == "balance":
            return {
                "user":   self.user.balance(),
                "system": self.system.balance(),
                "user_mode":   self.user.mode,
                "system_mode": self.system.mode,
            }
        if domain == "named_state":
            # 8-region РГК-карта по 5D chem профилю. См. user_state_map.py.
            # Slice 3 (Rule 8): добавлено `proximities` continuous vector
            # для decision layer — softmax(−d / scale) over 8 anchors.
            from .user_state_map import nearest_named_state, named_state_proximities
            da = float(self.user.gain.value)
            s = float(self.user.hyst.value)
            ne = float(self.user.aperture.value)
            ach = float(self.user.plasticity.value)
            gaba = float(self.user.damping.value)
            result = nearest_named_state(da=da, s=s, ne=ne, ach=ach, gaba=gaba)
            result["proximities"] = named_state_proximities(
                da=da, s=s, ne=ne, ach=ach, gaba=gaba,
            )
            return result
        if domain == "precision_profile":
            # Friston frame: hierarchical predictor с misalignment precision
            # weighting → 4F responses + neuropsychiatric signature shifts.
            # Precision per axis = 1 / (variance + epsilon) из BaddleAxisPosterior
            # posterior, normalized к [0, 1]. См. precision_map.py.
            from .precision_map import (
                nearest_precision_label, precision_proximities,
            )
            da   = float(self.user.gain.value)
            s    = float(self.user.hyst.value)
            ne   = float(self.user.aperture.value)
            ach  = float(self.user.plasticity.value)
            gaba = float(self.user.damping.value)

            # Precision per axis from BaddleAxisPosterior posterior variance.
            # Normalize 1/var к [0, 1] через tanh squash для stable input.
            import math as _m
            precision: dict[str, float] = {}
            for axis_name, posterior in self.personal.items():
                var = float(getattr(posterior, "variance", 0.04))
                # tanh(1/(var + 0.01)) saturates: small var → ~1.0, large → ~0
                val = _m.tanh(1.0 / (var + 0.01) / 25.0)
                precision[axis_name] = clamp01(val)

            nearest = nearest_precision_label(da, s, ne, ach, gaba,
                                                 precision=precision)
            proximities = precision_proximities(da, s, ne, ach, gaba,
                                                  precision=precision)
            # 4F-only proximities renormalized — для R2_Stress policy variation
            from .precision_map import _4F_ANCHORS
            f4_keys = {a[0] for a in _4F_ANCHORS}
            f4_total = sum(v for k, v in proximities.items() if k in f4_keys)
            if f4_total > 0:
                f4 = {k: v / f4_total for k, v in proximities.items()
                       if k in f4_keys}
            else:
                f4 = {k: 0.25 for k in f4_keys}

            # Behavior-derived posterior 4F (overrides anchor projection
            # после CLT-light min_samples).
            f4_behavior = self.stress_response_profile()

            # Dominant 4F: behavior-derived если accumulated, иначе anchor proximity
            f4_total_obs = sum(self._stress_response_state.values())
            if f4_total_obs >= STRESS_VARIANT_MIN_SAMPLES:
                f4_dominant = max(f4_behavior, key=f4_behavior.get)
            else:
                f4_dominant = max(f4, key=f4.get)
            from .precision_map import precision_scales
            scales = precision_scales(proximities)
            return {
                "nearest": nearest,
                "proximities": proximities,
                "precision": precision,
                "4f_anchor_proximities": f4,
                "4f_behavior": f4_behavior,
                "4f_dominant": f4_dominant,
                "behavior_samples": f4_total_obs,
                "scales": scales,
            }
        if domain == "capacity":
            # Phase C 3-zone модель: phys/affect/cogload индикаторы + reasons.
            # Single-source compute (Slice 1 collapse 2026-05-02): per-contour
            # sigmoid pressure ∈ [0, 1] первичен, UI labels (`*_ok` / `zone` /
            # `reasons`) derived от sub-pressures > 0.5 — устраняет dual
            # independent compute (n_ok из booleans + pressure из sigmoids).
            from ..capacity.cognitive_load import (
                CAPACITY_PHYS_COHERENCE_MIN, CAPACITY_PHYS_BURNOUT_MAX,
                CAPACITY_AFFECT_SEROTONIN_MIN, CAPACITY_AFFECT_DOPAMINE_MIN,
                CAPACITY_COGLOAD_MAX,
            )
            from .personal_state import personal_threshold
            serotonin = float(self.user.hyst.value)
            burnout   = float(self.burnout.value)
            dopamine  = float(self.user.gain.value)
            cogload   = float(self.cognitive_load_today)
            coh       = self.hrv_coherence

            # Slice 5h: personal-aware thresholds. Identity (hardcoded
            # CAPACITY_*) до evidence_count >= CLT minimum (30); после —
            # personal_baseline ± spread_k × safe_ci_width.
            #   - "below": low values bad (coherence, serotonin, dopamine)
            #             threshold = mean - 0.5σ
            #   - "above": high values bad (burnout, cogload accumulators)
            #             threshold = mean + 0.5σ
            # Cogload не имеет direct posterior axis (это accumulator не
            # chem level) — используем CAPACITY_COGLOAD_MAX hardcoded.
            t_coh = personal_threshold(self.personal["hyst"],
                                         CAPACITY_PHYS_COHERENCE_MIN,
                                         direction="below")
            t_burnout = personal_threshold(self.personal["burnout"],
                                            CAPACITY_PHYS_BURNOUT_MAX,
                                            direction="above")
            t_sero = personal_threshold(self.personal["hyst"],
                                          CAPACITY_AFFECT_SEROTONIN_MIN,
                                          direction="below")
            t_da = personal_threshold(self.personal["gain"],
                                        CAPACITY_AFFECT_DOPAMINE_MIN,
                                        direction="below")
            t_cogload = CAPACITY_COGLOAD_MAX  # accumulator, no posterior axis

            # Per-channel sigmoid distance from threshold (continuous primary).
            burnout_pressure = _sig(burnout - t_burnout)
            coh_pressure = (_sig(t_coh - float(coh))
                            if coh is not None else 0.0)
            phys_pressure = max(coh_pressure, burnout_pressure)
            sero_pressure = _sig(t_sero - serotonin)
            da_pressure   = _sig(t_da - dopamine)
            affect_pressure = max(sero_pressure, da_pressure)
            cogload_pressure = _sig(cogload - t_cogload)

            # Reasons derived from individual sub-pressures > 0.5 (single source).
            # Equivalence: sub_pressure > 0.5 ⇔ raw value past hard threshold
            # (since _sig(0)=0.5, sub_pressure>0.5 iff x>0).
            reasons: list[str] = []
            if coh is not None and coh_pressure > 0.5:
                reasons.append("hrv_coherence_low")
            if burnout_pressure > 0.5: reasons.append("burnout_high")
            if sero_pressure    > 0.5: reasons.append("serotonin_low")
            if da_pressure      > 0.5: reasons.append("dopamine_low")
            if cogload_pressure > 0.5: reasons.append("cogload_high")

            # UI labels derived from per-contour pressure (single source).
            # max(a, b) < 0.5 ⇔ a<0.5 AND b<0.5 — preserves AND semantics
            # старого `coh_ok and burnout_ok` / `sero_ok and da_ok`.
            phys_ok    = phys_pressure    < 0.5
            affect_ok  = affect_pressure  < 0.5
            cogload_ok = cogload_pressure < 0.5
            n_ok = sum([phys_ok, affect_ok, cogload_ok])
            zone = "green" if n_ok == 3 else "yellow" if n_ok == 2 else "red"

            return {
                "phys_ok": phys_ok,
                "affect_ok": affect_ok,
                "cogload_ok": cogload_ok,
                "reasons": reasons,
                "zone": zone,
                "phys_pressure":    phys_pressure,
                "affect_pressure":  affect_pressure,
                "cogload_pressure": cogload_pressure,
                "pressure":         max(phys_pressure, affect_pressure, cogload_pressure),
            }
        return {}


# ────────────────────────────────────────────────────────────────────────────
# 3. Singleton — каскад зеркал = ОДНА пара резонаторов.
# Production bootstrap (CognitiveState.__init__ + sensor feeders) использует
# `get_global_rgk()` — все consumers делят один объект. Tests создают
# independent РГК() для изоляции (см. conftest.reset_global_rgk fixture).
# ────────────────────────────────────────────────────────────────────────────

_GLOBAL_RGK: "РГК | None" = None


def get_global_rgk() -> "РГК":
    """Singleton РГК. Lazy init на первом вызове. Production bootstrap
    делит этот объект между всеми consumers (sensor feeders, cognitive_loop,
    Flask handlers)."""
    global _GLOBAL_RGK
    if _GLOBAL_RGK is None:
        _GLOBAL_RGK = РГК()
    return _GLOBAL_RGK


def reset_global_rgk() -> "РГК":
    """Reset singleton к fresh РГК. Для production restart / test fixture."""
    global _GLOBAL_RGK
    _GLOBAL_RGK = РГК()
    return _GLOBAL_RGK


# ────────────────────────────────────────────────────────────────────────────
# 4. Identity diagnostic — прогон фиксированного event sequence
# ────────────────────────────────────────────────────────────────────────────

# Note (2026-05-01 Slice 0g+): legacy `_run_identity_sequence` + EXPECTED_*
# constants + `_diff` + `__main__` debug script removed.
# Они валидировали EMA-based user side (Decays.USER_*); user side теперь
# BaddleAxisPosterior projection (Rule 9) — те snapshot values нерелевантны.
# Если нужен debug entry — `python -c "from src.substrate.rgk import РГК;
# rgk = РГК(); rgk.u_hrv(0.6, 0.3, 40.0); print(rgk.project('user_state'))"`.
