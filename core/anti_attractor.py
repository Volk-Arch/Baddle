"""Layer 3 active disruption — detects stuck patterns + emits intervention.

Companion paradigm requires structural defenses что prevent capture by
pathological attractor — depression / rumination / anxiety spiral. Layers 1+2
(structural floors + median decay) are passive. Layer 3 is **active escape
velocity**: when state vector freezes, wave events go silent, or posteriors
collapse around a deviant attractor, detector fires intervention signal
(counter_wave bias offset OR phase K perturbation).

См. ../../docs/wave-paradigm.md § «Layer 3 — Active disruption».

Detection criteria (any one fires, must sustain N ticks):
1. **Frozen state** — state vector trajectory norm shrinks below threshold
   (substrate stops moving)
2. **Silent waves** — wave_observer event rate drops below threshold
   (substrate stops switching loops — mono-attractor lock)
3. **Overconfident posteriors** — avg posterior variance very small AND mean
   significantly deviated from prior (substrate confidently converged
   на pathological attractor)

Context gates (skip fire когда healthy):
- **Flow**: high coherence + balance в healthy corridor → DO NOT interrupt
  (deep focus is structurally indistinguishable from stuck via raw signals).

Action selection:
- Silent waves → **novelty** (perturb K — shake coupling, восстановить rhythm)
- Otherwise → **counter_wave** (bias offset на max-deviated axis)

Intervention reason classification (для UI / telemetry):
- `depression_like`: stuck + low valence + low arousal
- `apathy_like`: stuck + flat valence + low arousal (not low valence)
- `stuck_attractor`: generic stuck (e.g. high gain + high engagement → manic)

Detector is transient runtime state (like Generator._pe_history); not persisted.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .state_vector import StateVector


@dataclass
class StuckIntervention:
    """Output of StuckPatternDetector.observe — fire signal или None.

    Detector lives в core/ which cannot import process.dispatcher.Signal
    (would create circular dep — process imports core). Runtime translates
    StuckIntervention → Signal for downstream dispatcher routing.
    """
    kind: str  # "counter_wave" | "novelty"
    ts: float
    urgency: float
    reason: str  # "depression_like" | "apathy_like" | "stuck_attractor"
    context: dict = field(default_factory=dict)


@dataclass
class _StuckObservation:
    """Per-tick snapshot — internal."""
    state_traj_norm: float           # 0 = frozen, large = moving
    event_rate: float                # events per tick in window
    posterior_var_avg: float         # mean posterior variance
    posterior_dev_avg: float         # mean |posterior - prior| across axes
    coherence: float                 # kuramoto R (body+timewaves)
    valence: float                   # posterior valence mean
    aperture: float                  # posterior aperture mean (NE arousal)
    balance: float                   # (DA·NE·ACh)/(5HT·GABA)


class StuckPatternDetector:
    """Layer 3 active disruption.

    Per-tick observation accumulates state + posterior + event history.
    Detection logic fires при sustained pattern + non-flow context gate +
    cooldown. Returns StuckIntervention | None.

    Cooldown gates spam — Layer 3 is escape velocity, not constant nudge.

    Defaults sized для 5Hz substrate с typical session minutes; tests may
    override smaller для fast assertion.
    """

    def __init__(
        self,
        history_window: int = 200,            # ~40s @5Hz
        sustained_min_ticks: int = 100,       # ~20s sustained
        cooldown_seconds: float = 300.0,       # 5min between fires
        # Detection thresholds
        frozen_traj_norm: float = 0.05,        # state moves less than 0.05 L2/tick
        silent_event_rate: float = 0.02,       # < 1 event per 50 ticks
        overconfidence_var: float = 0.01,      # avg posterior var below
        overconfidence_dev: float = 0.15,      # avg |mean-prior| above
        # Flow gating — healthy corridor [0.5, 1.5] per projections.balance docstring
        flow_coherence: float = 0.6,
        flow_balance_band: tuple[float, float] = (0.5, 1.5),
        # Reason classification
        depression_valence_max: float = 0.35,
        apathy_aperture_max: float = 0.35,
    ):
        self.history_window = history_window
        self.sustained_min_ticks = sustained_min_ticks
        self.cooldown_seconds = cooldown_seconds
        self.frozen_traj_norm = frozen_traj_norm
        self.silent_event_rate = silent_event_rate
        self.overconfidence_var = overconfidence_var
        self.overconfidence_dev = overconfidence_dev
        self.flow_coherence = flow_coherence
        self.flow_balance_band = flow_balance_band
        self.depression_valence_max = depression_valence_max
        self.apathy_aperture_max = apathy_aperture_max

        self._state_history: deque = deque(maxlen=history_window)
        self._event_count: deque = deque(maxlen=history_window)
        self._consecutive_stuck: int = 0
        self._last_fire_ts: float = -float("inf")
        # Last snapshot — exposed для UI / debugging
        self._last_obs: Optional[_StuckObservation] = None

    def observe(
        self,
        state: StateVector,
        posteriors: dict,
        n_events_this_tick: int,
        ts: float,
        coherence: float = 0.0,
    ) -> Optional[StuckIntervention]:
        """One-tick observation. Returns intervention if criteria + context met.

        Caller responsible for passing latest coherence (read from
        wave_observer._coh_history[-1] или recomputed from phases).
        """
        # 1. Update history buffers (always — gives warm-up data)
        self._state_history.append(state.units.copy())
        self._event_count.append(int(n_events_this_tick))

        # 2. Warm-up gate — need enough history для meaningful stats
        if len(self._state_history) < self.sustained_min_ticks:
            return None

        # 3. Compute current observation
        obs = self._snapshot(state, posteriors, coherence)
        self._last_obs = obs

        # 4. Stuck signal — any one of three criteria
        frozen = obs.state_traj_norm < self.frozen_traj_norm
        silent = obs.event_rate < self.silent_event_rate
        overconfident = (
            obs.posterior_var_avg < self.overconfidence_var
            and obs.posterior_dev_avg > self.overconfidence_dev
        )
        stuck = frozen or silent or overconfident

        if not stuck:
            self._consecutive_stuck = 0
            return None

        self._consecutive_stuck += 1
        # Sustain check — гате on consecutive stuck observations.
        # Prevents instantaneous fire от single-tick anomaly.
        if self._consecutive_stuck < self.sustained_min_ticks:
            return None

        # 5. Context gate — flow is structurally similar к stuck;
        # high coherence + balanced chem = deep focus, DO NOT disrupt.
        if self._is_flow(obs):
            return None

        # 6. Cooldown gate — Layer 3 = escape velocity, не constant nudge
        if ts - self._last_fire_ts < self.cooldown_seconds:
            return None

        # 7. Fire intervention
        self._last_fire_ts = ts
        self._consecutive_stuck = 0

        reason = self._classify_reason(obs)
        # Silent waves → novelty (shake K, restore rhythm). Otherwise → counter_wave
        kind = "novelty" if silent else "counter_wave"
        urgency = 0.8 if reason == "depression_like" else 0.65

        return StuckIntervention(
            kind=kind,
            ts=ts,
            urgency=urgency,
            reason=reason,
            context={
                "frozen": frozen,
                "silent": silent,
                "overconfident": overconfident,
                "state_traj_norm": obs.state_traj_norm,
                "event_rate": obs.event_rate,
                "posterior_var_avg": obs.posterior_var_avg,
                "posterior_dev_avg": obs.posterior_dev_avg,
                "valence": obs.valence,
                "aperture": obs.aperture,
                "balance": obs.balance,
                "coherence": obs.coherence,
            },
        )

    def _snapshot(
        self,
        state: StateVector,
        posteriors: dict,
        coherence: float,
    ) -> _StuckObservation:
        """Compute observation metrics от current history."""
        states = np.asarray(self._state_history)  # (T, D)
        if states.shape[0] > 1:
            # Mean L2 step between consecutive ticks — how much state moves
            diffs = np.diff(states, axis=0)
            step_norms = np.linalg.norm(diffs, axis=1)
            state_traj_norm = float(step_norms.mean())
        else:
            state_traj_norm = 1.0  # not enough data → assume moving

        events_total = sum(self._event_count)
        window_size = len(self._event_count)
        event_rate = events_total / window_size if window_size else 0.0

        var_values = []
        dev_values = []
        for p in posteriors.values():
            if p is None:
                continue
            var_values.append(float(p.variance))
            dev_values.append(abs(float(p.mean) - float(p._prior_mean)))
        posterior_var_avg = float(np.mean(var_values)) if var_values else 1.0
        posterior_dev_avg = float(np.mean(dev_values)) if dev_values else 0.0

        valence = float(posteriors["valence"].mean) if "valence" in posteriors else 0.5
        aperture = float(posteriors["aperture"].mean) if "aperture" in posteriors else 0.5

        balance = self._compute_balance(posteriors)

        return _StuckObservation(
            state_traj_norm=state_traj_norm,
            event_rate=event_rate,
            posterior_var_avg=posterior_var_avg,
            posterior_dev_avg=posterior_dev_avg,
            coherence=float(coherence),
            valence=valence,
            aperture=aperture,
            balance=balance,
        )

    @staticmethod
    def _compute_balance(posteriors: dict) -> float:
        """`(DA·NE·ACh)/(5HT·GABA)` — chem balance formula from rgk-spec.
        Returns 1.0 если posteriors отсутствуют (neutral assumption).
        """
        try:
            da = posteriors["gain"].mean
            hyst = posteriors["hyst"].mean
            ne = posteriors["aperture"].mean
            ach = posteriors["plasticity"].mean
            gaba = posteriors["damping"].mean
            denom = max(hyst * gaba, 1e-6)
            return float((da * ne * ach) / denom)
        except (KeyError, AttributeError):
            return 1.0

    def _is_flow(self, obs: _StuckObservation) -> bool:
        """Deep focus = high coherence + balance в healthy band. Do NOT disrupt."""
        return (
            obs.coherence > self.flow_coherence
            and self.flow_balance_band[0] <= obs.balance <= self.flow_balance_band[1]
        )

    def _classify_reason(self, obs: _StuckObservation) -> str:
        """depression_like / apathy_like / stuck_attractor."""
        low_arousal = obs.aperture < self.apathy_aperture_max
        low_valence = obs.valence < self.depression_valence_max
        if low_arousal and low_valence:
            return "depression_like"
        if low_arousal:
            return "apathy_like"
        return "stuck_attractor"

    def force_fire(
        self,
        state: StateVector,
        posteriors: dict,
        ts: float,
        coherence: float = 0.0,
        reason: str = "outcome_miss",
    ) -> StuckIntervention:
        """Bypass warmup / sustain / cooldown / flow gates — fire immediately.

        Used by Layer 4 outcome-driven Hebbian (Power loop): when user fails
        a goal, substrate's «valence» dips + exploration_drive boost fires
        Layer 3 disruption regardless of stuck-pattern accumulation. Per
        wave-paradigm.md § Layer 4 — «exploration_drive += boost (triggers
        Layer 3 disruption)».

        Cooldown updated to current ts (subsequent natural fires throttled
        normally). Returns intervention с kind="novelty" + reason from caller
        (default "outcome_miss") — caller responsible for routing к
        perturb_K / counter_wave / SSE.
        """
        # Capture latest state in history так что pattern_health_score
        # reflects post-miss view (без the новой point миsses snapshot stats).
        self._state_history.append(state.units.copy())
        # Take snapshot from current data — may be in warm-up phase
        if len(self._state_history) >= 2:
            obs = self._snapshot(state, posteriors, coherence)
        else:
            # Pre-warmup: synthesize minimal obs from current values only
            valence = float(posteriors["valence"].mean) if "valence" in posteriors else 0.5
            aperture = float(posteriors["aperture"].mean) if "aperture" in posteriors else 0.5
            obs = _StuckObservation(
                state_traj_norm=1.0,
                event_rate=0.0,
                posterior_var_avg=1.0,
                posterior_dev_avg=0.0,
                coherence=float(coherence),
                valence=valence,
                aperture=aperture,
                balance=self._compute_balance(posteriors),
            )
        self._last_obs = obs
        self._last_fire_ts = ts
        self._consecutive_stuck = 0

        return StuckIntervention(
            kind="novelty",  # exploration boost — perturb K, shake coupling
            ts=ts,
            urgency=0.85,    # high — explicit outcome failure, не accumulated drift
            reason=reason,
            context={
                "forced": True,
                "valence": obs.valence,
                "aperture": obs.aperture,
                "balance": obs.balance,
                "coherence": obs.coherence,
            },
        )

    def last_observation(self) -> Optional[dict]:
        """Recent _StuckObservation as dict for UI/telemetry. None pre-warm-up."""
        if self._last_obs is None:
            return None
        return {
            "state_traj_norm": self._last_obs.state_traj_norm,
            "event_rate": self._last_obs.event_rate,
            "posterior_var_avg": self._last_obs.posterior_var_avg,
            "posterior_dev_avg": self._last_obs.posterior_dev_avg,
            "coherence": self._last_obs.coherence,
            "valence": self._last_obs.valence,
            "aperture": self._last_obs.aperture,
            "balance": self._last_obs.balance,
            "consecutive_stuck": self._consecutive_stuck,
        }

    def pattern_health_score(self, posteriors: dict) -> float:
        """Asymmetric coupling helper (per spec § meta-mechanism). [0,1].

        High = healthy substrate (balance в corridor, state moving, posteriors
        not saturated). Low = pathological (frozen / extreme / overconfident).

        Used (по plan) для gating Hebbian rate в Layer 4 / asymmetric coupling
        work: lr_effective = baseline_lr × pattern_health_score(...). Healthy
        patterns → strong Hebbian. Unhealthy → weak coupling (substrate holds
        own dynamics, не absorbs pathological).
        """
        if self._last_obs is None:
            return 1.0  # no data → neutral

        obs = self._last_obs
        # Balance proximity to 1.0 (healthy corridor center)
        balance_score = max(0.0, 1.0 - abs(obs.balance - 1.0) / 1.5)
        # State movement (frozen → low score)
        move_score = min(1.0, obs.state_traj_norm / max(self.frozen_traj_norm * 5, 1e-6))
        # Posterior moderation (overconfident on deviant attractor → low score)
        # High dev × low var = pathological certainty. Low dev OR high var = healthy.
        var_score = min(1.0, obs.posterior_var_avg / max(self.overconfidence_var * 5, 1e-6))
        dev_score = max(0.0, 1.0 - obs.posterior_dev_avg / max(self.overconfidence_dev * 2, 1e-6))
        moderation = max(var_score, dev_score)

        return float(balance_score * move_score * moderation)


def maybe_layer3_disrupt(rt: "Any", n_events_this_tick: int) -> None:  # noqa: F821
    """Per-tick Layer 3 stuck-pattern hook (extracted 2026-05-15 per logic
    audit finding A).

    State-vector / event-rate / posterior-overconfidence detector.
    Independent от Generator's PE-based G1/G8 (which fire от prediction
    error). Layer 3 sees different stuck signature (frozen state, silent
    waves, locked-in posteriors), classifies depression/apathy/generic,
    skips flow.

    Fires stuck_sig через counter_wave + dispatcher + records to recent
    interventions buffer + emits SSE intervention event + System 1 +
    episodic log.
    """
    from process.dispatcher import Signal
    _coh_hist = rt.substrate.wave_observer._coh_history
    _last_coh = float(_coh_hist[-1]) if _coh_hist else 0.0
    stuck = rt.stuck_detector.observe(
        state=rt.loop.state,
        posteriors=rt.substrate.posteriors,
        n_events_this_tick=n_events_this_tick,
        ts=rt.loop.ts,
        coherence=_last_coh,
    )
    if stuck is None:
        return
    stuck_sig = Signal(
        kind=stuck.kind,
        ts=stuck.ts,
        urgency=stuck.urgency,
        context={
            "reason": stuck.reason,
            "layer": 3,
            **stuck.context,
        },
        source="stuck_detector",
    )
    rt.counter_wave.apply_signal(stuck_sig, rt.substrate)
    if stuck.kind == "novelty":
        # Layer 3 spec: perturb_K magnitude=0.2 (stronger than G8's 0.1)
        # — Layer 3 fires когда passive defenses insufficient, need more
        # decisive kick.
        rt.substrate.phase_dynamics.perturb_K(magnitude=0.2)
    rt.dispatcher.receive(stuck_sig)
    rt._recent_interventions.append({
        "ts": stuck.ts,
        "kind": stuck.kind,
        "urgency": stuck.urgency,
        "reason": stuck.reason,
        "source": "stuck_detector",
    })
    rt._emit_event("intervention", {
        "intervention_kind": stuck.kind,
        "urgency": float(stuck.urgency),
        "loop_ts": float(stuck.ts),
        "source": "stuck_detector",
        "reason": stuck.reason,
    })
    # System 1 — Layer 3 disruption (automatic)
    rt._record_s1(f"stuck:{stuck.kind}:{stuck.reason}")
    # Episodic log — substrate took a Layer 3 disruption action
    rt._record_action(f"stuck:{stuck.kind}")
