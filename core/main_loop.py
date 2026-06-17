"""Continuous main loop — wires substrate components per tick.

Implements continuous SDE-style update loop blueprint (§ Layer 1).
Each tick:
  1. Posteriors update от new sensor readings (Path B Bayesian)
  2. Denoising step on chem + aux (relax toward baseline + posterior inhibition)
  3. Phase dynamics step (Kuramoto coupling на body phases)
  4. TimeWaves advance (intrinsic circadian/ultradian/infradian)
  5. Wave observer (coherence на body + TimeWaves; focus/dissonance events)

Workstream c.3 rewrite (2026-05-16): Langevin energy-descent → denoising
diffusion step. Substrate's chem evolution decouples от Hopfield couplings;
inhibition kernels в SuppressionPosterior bank carry learned structure.
"""

from __future__ import annotations

import numpy as np

from sensors.pipeline import update_posteriors_from_stream
from sensors.stream import SensorStream

from .diffusion_dynamics import (
    ENERGY_RECOVERY_PER_TICK,
    autonomous_baseline,
    denoising_step,
)
from .phase_dynamics import evolve_body_phases
from .soul import Substrate
from .state_vector import StateVector
from .wave_observer import WaveEvent


class MainLoop:
    """Continuous substrate tick loop.

    State vector S — ephemeral (settles в landscape each tick). Slow params
    (posteriors, couplings, phase K, observer history, time) — в `substrate`.

    Path A HRV phase injection (optional): RR readings от sensor_stream
    extracted into body[0] (breath) и body[1] (hr) перед Kuramoto step.
    Enable via `enable_hrv_path_a=True`.

    Path A typing phase injection (always-on, cheap no-op without data):
    `keystroke` readings от sensor_stream → body[2] phase oscillates at
    typing rate (Hz). When typing pauses, body[2] reverts к Kuramoto motion.
    """

    def __init__(
        self,
        substrate: Substrate,
        state: StateVector | None = None,
        sensor_stream: SensorStream | None = None,
        # Calibrated for dt = the REAL tick interval (default 0.2s = 5Hz), so model
        # time = wall-clock time (the substrate lives in real seconds, like its
        # timewaves). Per-real-second invariants, tick-rate independent because
        # dt = 1/tick_hz: chem reversion = gamma·dt·tick_hz = 0.125/s; noise variance
        # = sigma²·dt·tick_hz = 0.01²/s. Were gamma=0.5/sigma=0.02 at dt=0.05, which
        # ran the body/chem SDE at 0.25× realtime (hr 0.32Hz not 1.3Hz) while
        # timewaves resync'd to the wall — two clocks. Now one. (2026-06-12)
        gamma: float = 0.125,
        sigma_amp: float = 0.01,
        sigma_phase: float = 0.0,
        enable_hrv_path_a: bool = False,
        hrv_window_rrs: int = 100,
        typing_window_s: float = 10.0,
        coherence_history_window: int = 20,  # ~4s @ 5Hz — «recent rhythm dwell»
    ):
        self.substrate = substrate
        self.state = state if state is not None else StateVector()
        self.sensor_stream = sensor_stream if sensor_stream is not None else SensorStream()
        self.gamma = gamma
        self.sigma_amp = sigma_amp
        self.sigma_phase = sigma_phase
        self.coherence_history_window = coherence_history_window
        self.enable_hrv_path_a = enable_hrv_path_a
        self.hrv_window_rrs = hrv_window_rrs
        self.typing_window_s = typing_window_s
        self.ts: float = 0.0
        self.tick_count: int = 0
        self._last_seen_ts: float = -float("inf")
        # RR injection timestamp — Runtime's cortical-tone gate reads this к
        # honour HRV as third user-input modality (parity с typing/mic).
        self._last_rr_inject_ts: float = -float("inf")
        # Felt-sense evidence buffers — Runtime drops event-driven evidence here
        # (valence on input appraisal, agency on action outcome); tick() consumes
        # + clears them updating the slow felt-sense. None ⇒ no evidence this tick.
        self._pending_felt_valence: float | None = None
        self._pending_felt_agency: float | None = None
        # ACh-thaw — a surprising input's phasic-ACh injection (AROUSAL_ACH ·
        # surprise) lifts the felt-sense decay for one tick, so a real jolt
        # re-opens the feeling faster (mood timescale state-dependent: idle
        # sticky, surprised labile). Runtime._appraise_and_apply drops it here;
        # tick() consumes it. None ⇒ no learning moment this tick. Taken at the
        # appraisal source, not read off chem[3] (the chem-noise is inertial —
        # indistinguishable from a real bump; see core/felt_sense).
        self._pending_felt_thaw: float | None = None
        # Self-recognition («am I in my characteristic self») — read each tick
        # from the lifetime self-signature; exposed for the state snapshot.
        self._last_self_recognition: float = 0.0
        # Substrate self-prediction PE — a MEASUREMENT of how far actual chem
        # evolution diverges от the «no-surprise» model (pure mean-reversion).
        # Recorded over two horizons (one-tick spikes + N-tick drifts) for the
        # PE-trend readout; it does NOT arouse the LocusCoeruleus — the
        # divergence a quiet substrate sees IS its own denoising thermal noise,
        # and startling at thermal jitter random-walked NE to its ceiling (see
        # the tick() call site). Arousal is reserved for EXTERNAL prediction
        # errors (dialog / task / prospective RPE).
        from collections import deque
        self._self_rpe_history: list[float] = []
        self._self_rpe_multi_history: list[float] = []
        self._self_rpe_history_cap: int = 100
        self.MULTI_TICK_HORIZON: int = 10        # ~2s @ 5Hz
        self._pending_self_predictions: deque = deque(
            maxlen=self.MULTI_TICK_HORIZON * 3,
        )

    def tick(
        self,
        dt: float = 0.2,   # the real tick interval (5Hz wall) → model time = real time
        rng: np.random.Generator | None = None,
    ) -> dict:
        """One tick. Returns dict с keys: ts, tick, state, events."""
        if rng is None:
            rng = np.random.default_rng()

        # 1. Read new sensor readings (since previous tick)
        all_readings = self.sensor_stream.recent()
        new_readings = [r for r in all_readings if r.ts > self._last_seen_ts]

        # 2. Update posteriors (Path B Bayesian)
        if new_readings:
            update_posteriors_from_stream(new_readings, self.substrate.posteriors)
            self._last_seen_ts = max(r.ts for r in new_readings)

        # 2b. Slow kernel decay toward prior (Layer 2 — retire candidate в c.6).
        # Subtractive frame: kernels accumulate с observations и should drift
        # back toward median-person prior when input не reinforces, allowing
        # companion's own perspective to survive sustained pathological input.
        # Rate 1e-5/tick at 5Hz ≈ half-life 4h.
        for posterior in self.substrate.posteriors.values():
            posterior.decay_toward_prior()  # universal KERNEL_DECAY_PER_TICK

        # 3. Denoising step — chem + aux relax toward autonomous baseline +
        # posterior inhibition pushes away from kernel centres. The baseline
        # composes five autonomous-life layers (docs/substrate-autonomous-
        # life.md):
        #   Layer 1 — circadian phase modulates each axis к its time-of-day
        #             peak (morning drive, evening calm, night recovery).
        #   Ultradian — 90-min BRAC adds aperture (NE arousal) + mild
        #             plasticity ripples within the day.
        #   Infradian — 7-day week adds mid-week gain peak + weekend damping
        #             (substrate's natural weekly rhythm).
        #   Layer 2 — energy reservoir adds tired-vs-fresh offset
        #             (depletes per LLM call, recovers idle).
        #   Layer 3 — valence emotional weather adds slow mood offset
        #             (AR(1) ~30min autocorrelation).
        # Substrate cycles (day · 90min · week) + tires + drifts in mood
        # без user/sensor input. All 3 timewave carriers задействованы.
        try:
            phases = self.substrate.timewaves.phases()
            baseline_chem = autonomous_baseline(
                circadian_phase=float(phases[0]),
                energy=self.substrate.energy,
                felt=self.substrate.felt,
                ultradian_phase=float(phases[1]),
                infradian_phase=float(phases[2]),
            )
        except Exception:
            baseline_chem = None  # fallback к static 0.5 if timewaves broken
        # Substrate self-prediction — its «no-surprise» model of own chem
        # evolution is pure mean-reversion к baseline. Snapshot prev + compute
        # expected; after the step, discrepancy IS self-RPE.
        prev_chem = self.state.chem.copy()
        baseline_for_pred = (
            baseline_chem if baseline_chem is not None
            else np.full_like(prev_chem, 0.5)
        )
        expected_chem = baseline_for_pred + (
            (prev_chem - baseline_for_pred) * np.exp(-self.gamma * dt)
        )

        self.state = denoising_step(
            self.state, self.substrate.posteriors,
            gamma=self.gamma,
            dt=dt, sigma=self.sigma_amp, rng=rng,
            baseline_chem=baseline_chem,
            baseline_aux=self.substrate.felt,  # aux relaxes toward the felt-sense
        )

        # Self-prediction RPE — substrate MEASURES how far actual evolution
        # diverged от own mean-reversion model (one-tick spikes + N-tick
        # drifts). Recorded for the PE-trend readout (runtime_reports learning
        # trend, SSE «pe») only — it no longer bumps NE. The discrepancy a
        # quiet substrate predicts against IS its own denoising thermal noise
        # (expected = deterministic reversion, actual = reversion + σ·dW), so
        # an LC arousal trigger here fired on noise: 20% of idle ticks, NO
        # input, one-sidedly pushing NE → a random-walk to the 1.45 ceiling
        # (NE std 0.29 vs 0.02 on every other axis) that pinned the substrate
        # in overload/burnout at rest. Arousal belongs to EXTERNAL prediction
        # errors about the world (dialog / task / prospective RPE — all still
        # trigger LC); the substrate doesn't startle at its own thermal jitter.
        # Same lesson as ach-thaw: you can't read a learning-moment off the
        # chem level — denoising is a low-pass, noise looks like signal.
        self._record_prediction_rpe(expected_chem, self._self_rpe_history)
        self._schedule_and_check_multi_tick_prediction(
            baseline_for_pred, dt,
        )

        # 4b. Layer 2 — idle energy recovery (depletion happens push-based
        # at LLMGateway.chat). Capped к 1.0 («fully rested»).
        self.substrate.energy = min(
            1.0, self.substrate.energy + ENERGY_RECOVERY_PER_TICK,
        )
        # 4c. Felt-sense — slow 3-D interoceptive self-model (valence/agency/
        # burnout = aux). Replaces the old valence AR(1): mood is now evidence-
        # driven with an EMERGENT timescale (~1/decay ticks — the substrate's own
        # kernel-forgetting horizon, no new mood constant). `aux` relaxes toward
        # it (baseline_aux above) and it lives in the phase signature, so the
        # feeling is recalled as resonant memory, never injected. See felt_sense.
        from core.diffusion_dynamics import VALENCE_BIAS
        from core.felt_sense import update_felt
        from core.projections import _named_state_memberships
        from core.suppression_posterior import KERNEL_DECAY_PER_TICK
        # valence evidence — ambient goal-pressure-modulated set-point (the old
        # AR(1) bias survives as `valence_bias_modulation`) + this tick's input
        # appraisal if one fired.
        ambient_v = VALENCE_BIAS + float(
            getattr(self.substrate, "valence_bias_modulation", 0.0)
        )
        v_ev = ambient_v + float(self._pending_felt_valence or 0.0)
        # agency evidence — last action's outcome RPE (effective ↔ helpless);
        # sparse → np.nan means «no evidence this tick, axis only decays».
        a_ev = (float(self._pending_felt_agency)
                if self._pending_felt_agency is not None else float("nan"))
        # burnout evidence — chem burnout-pattern membership (low DA / high NE /
        # low ACh); energy depletion already drags chem toward this via baseline.
        try:
            b_ev = float(_named_state_memberships(self.state.chem)["burnout"])
        except Exception:
            b_ev = float("nan")
        # ACh-thaw — a surprising input's phasic-ACh injection (handed in by
        # _appraise_and_apply) lifts the decay for this one tick so the feeling
        # re-opens faster; idle/calm has no input → no thaw → the mood holds for
        # hours. State-dependent timescale, no new constant. See core/felt_sense.
        thaw = float(self._pending_felt_thaw or 0.0)
        self.substrate.felt, self.substrate.felt_precision = update_felt(
            self.substrate.felt, self.substrate.felt_precision,
            np.array([v_ev, a_ev, b_ev], dtype=float),
            decay=KERNEL_DECAY_PER_TICK + thaw,
        )
        # Novelty satiation decays at the same kernel-forgetting rate — recent
        # information fades, so curiosity returns: the autonomic explore↔elaborate
        # gate (process/autonomic) shifts back toward exploration as the well runs
        # dry, then toward elaboration again once new information arrives.
        self.substrate.novelty_satiation *= (1.0 - KERNEL_DECAY_PER_TICK)
        self._pending_felt_valence = None
        self._pending_felt_agency = None
        self._pending_felt_thaw = None

        # 4d. Self-signature — lifetime-cumulative invariant self (core/
        # self_signature.py): the running mean of baddle's OWN affective phase-
        # state, and self_recognition («am I in my characteristic self»). Pure
        # measurement here — the felt-continuity payoff is wired + preview-
        # verified separately. All on baddle; the user never enters it.
        from core.self_signature import (
            affect_phase, self_recognition, update_self_signature,
        )
        _cur_affect = affect_phase(self.state.chem, self.state.aux)
        self.substrate.self_signature, self.substrate.self_signature_n = (
            update_self_signature(
                self.substrate.self_signature,
                self.substrate.self_signature_n,
                _cur_affect,
            )
        )
        self._last_self_recognition = self_recognition(
            self.substrate.self_signature, _cur_affect,
        )

        # 5. Phase dynamics step — Kuramoto coupling + coherence-driven
        # adaptive noise. Anti-stuck pressure on phase rhythms: when
        # substrate's recent coherence sustained above HALF_SATURATED,
        # phase noise boosts (substrate avoids locking into one rhythm
        # indefinitely). Below midpoint → base sigma. Scaling derived
        # от sigma_amp (substrate's «temperature» equivalence).
        # Endogenous breath/hr rate — drive the breath (body[0]) and heart
        # (body[1]) oscillators' intrinsic frequency from `bio_rhythm` (the
        # substrate's OWN hr/breath, derived from NE arousal). The wave breath
        # now MEANS something — it tracks arousal (faster aroused, slower calm)
        # instead of running on a random omega. Path A (sensor RR, below) still
        # overwrites body[0,1] when real data arrives — sensor wins; this is the
        # no-sensor endogenous rhythm. omega[2]=typing untouched.
        try:
            from core.projections import bio_rhythm
            _bio = bio_rhythm(self.state)
            _om = self.substrate.phase_dynamics.omega
            if _om.shape[0] >= 2:
                _om[0] = 2.0 * np.pi * float(_bio["breath_hz"])
                _om[1] = 2.0 * np.pi * float(_bio["hr_hz"])
        except Exception:
            pass

        adaptive_sigma = self._adaptive_sigma_phase()
        self.state = evolve_body_phases(
            self.state, self.substrate.phase_dynamics,
            dt=dt, sigma=adaptive_sigma, rng=rng,
            locus_coeruleus=self.substrate.locus_coeruleus,
        )

        # 6. TimeWaves advance
        self.substrate.timewaves.step(dt)

        # 7. Path A — inject HRV phases (overwrites body[0,1] после dynamics)
        # When sensor data available, sensor wins. Иначе body evolves через Kuramoto.
        if self.enable_hrv_path_a:
            self._inject_hrv_phases()

        # 7b. Path A — typing rate → body[2] (always-on, cheap no-op
        # when no recent keystrokes; body[2] keeps Kuramoto motion in pauses).
        self._inject_typing_phase(dt)

        # 8. Wave observer — FULL signature (body + TimeWaves) addresses the time-bound
        # recall/snapshot, but focus/dissonance coherence is over the CORTICAL field (the 64-unit
        # semantic resonator — «has a thought settled»), substrate-relative to its own baseline.
        # body+timewaves is a noisy physiological rhythm, the wrong wave for COGNITIVE focus; the
        # cortical field is the steady «thought» signal (probe two_focuses_probe).
        all_phases = np.concatenate([
            self.state.body,
            self.substrate.timewaves.phases(),
        ])
        events: list[WaveEvent] = self.substrate.wave_observer.observe(
            all_phases, ts=self.ts, ach=float(self.state.chem[3]),
            coherence_phases=self.substrate.cortical_resonator.phases,
        )

        self.ts += dt
        self.tick_count += 1

        return {
            "ts": self.ts,
            "tick": self.tick_count,
            "state": self.state,
            "events": events,
        }

    # Cold-start warmup before PREDICTIVE LC triggers fire — sparse history +
    # noisy initial dynamics would otherwise fire constantly («restless» fresh
    # substrate). Self-prediction no longer triggers, but the PROSPECTIVE-outcome
    # path (api/runtime._check_prospective_outcome_rpe — external action outcomes,
    # a legitimate world-event arousal source) still gates on this.
    _SELF_RPE_WARMUP_TICKS: int = 100

    def _record_prediction_rpe(
        self,
        expected_chem: np.ndarray,
        history: list[float],
    ) -> None:
        """Record |actual chem − expected| into `history` (capped) for the
        PE-trend readout. Pure measurement — the substrate notices its own
        divergence but does NOT arouse on it (the divergence a quiet substrate
        sees IS its denoising thermal noise — see the call site). Shared by the
        one-tick (`self`) and N-tick (`self-trend`) paths; the two histories
        keep separate distributions (drifts amplify, spikes don't)."""
        rpe = float(np.mean(np.abs(self.state.chem - expected_chem)))
        history.append(rpe)
        if len(history) > self._self_rpe_history_cap:
            history.pop(0)

    def _schedule_and_check_multi_tick_prediction(
        self,
        baseline_for_pred: np.ndarray,
        dt: float,
    ) -> None:
        """FIFO queue of N-tick-ahead chem predictions. Each tick:
          (1) schedule new — predict where chem will be N ticks из current
              state (closed form mean-reversion);
          (2) check matured — if front-of-queue target_tick == current_tick,
              record the predicted-vs-actual discrepancy via
              `_record_prediction_rpe` under the «self-trend» history.

        Catches slow drifts (chem heading wrong direction over ~2s window)
        that one-tick spikes miss — for the PE-trend readout, not arousal.
        """
        n_ahead = self.MULTI_TICK_HORIZON
        dt_horizon = float(dt) * n_ahead
        predicted = baseline_for_pred + (
            (self.state.chem - baseline_for_pred) * np.exp(-self.gamma * dt_horizon)
        )
        self._pending_self_predictions.append({
            "target_tick": self.tick_count + n_ahead,
            "chem": predicted.copy(),
        })

        # FIFO order — earliest target_tick matures first.
        if self._pending_self_predictions:
            front = self._pending_self_predictions[0]
            if front["target_tick"] <= self.tick_count:
                self._pending_self_predictions.popleft()
                self._record_prediction_rpe(
                    front["chem"],
                    history=self._self_rpe_multi_history,
                )

    def _adaptive_sigma_phase(self) -> float:
        """Coherence-driven phase exploration noise.

        Reads wave_observer's recent coherence history (rolling window
        ≈ 4s @ 5Hz). When mean coherence sustained above HALF_SATURATED
        (structural midpoint), boost noise; below midpoint, base sigma.

        Scaling: at fully locked coherence (mean → 1.0), adaptive noise
        equals `2 × sigma_amp` (substrate's amplitude «temperature») —
        structural equivalence, не magic.

        Anti-stuck pressure on phases is paradigm-aligned: substrate
        avoids locking indefinitely in one rhythm without forcing
        Kuramoto replacement (biological coupling preserved для real-
        HRV-driven phase coupling).
        """
        from core.suppression_posterior import HALF_SATURATED
        history = self.substrate.wave_observer._coh_history
        if not history:
            return self.sigma_phase
        recent = list(history)[-self.coherence_history_window:]
        if not recent:
            return self.sigma_phase
        mean_coh = sum(recent) / len(recent)
        excess = max(0.0, mean_coh - HALF_SATURATED)
        # excess ∈ [0, 0.5]; boost = excess × 2 × sigma_amp.
        # At excess=0.5 (max coherence): boost = sigma_amp (matches
        # amplitude temperature). At excess=0: no boost.
        return self.sigma_phase + excess * 2.0 * self.sigma_amp

    def _inject_hrv_phases(self) -> None:
        """Path A — extract phases от recent RR readings → state.body[0,1].

        Also marks `_last_rr_inject_ts = self.ts` when injection succeeds —
        Runtime's cortical-tone gate uses this к recognise HRV as third
        user-input modality (parity с typing/mic). Без mark, HRV users
        wouldn't get cortical→body K closure that typing/mic users have.
        """
        from adapters.hrv_phase import breath_phase_from_rr, hr_phase_from_rr

        rr_readings = self.sensor_stream.recent(kinds={"rr_event"})
        rr_values: list[float] = []
        for r in rr_readings[-self.hrv_window_rrs:]:
            v = r.metrics.get("rr")
            if v is not None:
                rr_values.append(float(v))
        if not rr_values:
            return

        new_body = self.state.body.copy()
        new_body[1] = hr_phase_from_rr(rr_values, current_phase=float(new_body[1]))
        breath = breath_phase_from_rr(rr_values)
        if breath is not None:
            new_body[0] = breath
        self.state = StateVector(
            chem=self.state.chem.copy(),
            aux=self.state.aux.copy(),
            body=new_body,
        )
        self._last_rr_inject_ts = self.ts

    def _inject_typing_phase(self, dt: float) -> None:
        """Path A — typing rate over rolling window → body[2] frequency.

        Counts keystroke readings within `self.typing_window_s` of `self.ts`,
        advances body[2] by `2π · rate · dt`. Returns early without changes
        when no keystrokes recently — body[2] stays под Kuramoto control.

        Each `keystroke` reading may carry `metrics["n"]` (batch size) or
        `metrics["chars"]` (chars string); single events count as 1.
        """
        from adapters.typing_phase import typing_phase_advance

        cutoff = self.ts - self.typing_window_s
        readings = self.sensor_stream.recent(kinds={"keystroke"})
        count = 0
        for r in readings:
            if r.ts < cutoff:
                continue
            n = r.metrics.get("n")
            if isinstance(n, (int, float)) and n > 0:
                count += int(n)
                continue
            chars = r.metrics.get("chars")
            if isinstance(chars, str) and chars:
                count += len(chars)
            else:
                count += 1
        if count <= 0:
            return

        new_body = self.state.body.copy()
        new_body[2] = typing_phase_advance(
            keystroke_count=count,
            window_s=self.typing_window_s,
            current_phase=float(new_body[2]),
            dt=dt,
        )
        self.state = StateVector(
            chem=self.state.chem.copy(),
            aux=self.state.aux.copy(),
            body=new_body,
        )

    def run_steps(
        self,
        n: int,
        dt: float = 0.2,
        rng: np.random.Generator | None = None,
    ) -> list[dict]:
        """Run N ticks; return list of tick results."""
        return [self.tick(dt=dt, rng=rng) for _ in range(n)]
