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


from .diffusion_dynamics import (
    ENERGY_RECOVERY_PER_TICK,
    autonomous_baseline,
    denoising_step,
)
from .phase_dynamics import evolve_body_phases
from .soul import Substrate
from .state_vector import StateVector
from .wave_observer import WaveEvent
from utils.swallow import swallowed


class MainLoop:
    """Continuous substrate tick loop.

    State vector S — ephemeral (settles в landscape each tick). Slow params
    (posteriors, couplings, phase K, observer history, time) — в `substrate`.

    """

    def __init__(
        self,
        substrate: Substrate,
        state: StateVector | None = None,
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
        coherence_history_window: int = 20,  # ~4s @ 5Hz — «recent rhythm dwell»
    ):
        self.substrate = substrate
        self.state = state if state is not None else StateVector()
        self.gamma = gamma
        self.sigma_amp = sigma_amp
        self.sigma_phase = sigma_phase
        self.coherence_history_window = coherence_history_window
        self.ts: float = 0.0
        self.tick_count: int = 0
        self._last_seen_ts: float = -float("inf")
        # Felt-sense evidence buffers — Runtime drops event-driven evidence here
        # (valence on input appraisal, agency on action outcome); tick() consumes
        # + clears them updating the slow felt-sense. None ⇒ no evidence this tick.
        self._pending_felt_valence: float | None = None
        self._pending_felt_agency: float | None = None
        # Discomfort — a TONIC negative-valence load. Grains (vestibular G, peripersonal pressure,
        # nearness; jolt/looming to follow) write per-source contributions via `_feel`; tick() takes
        # the MAX as the current load and biases aux[0] down by it (a felt force holds the tone DOWN
        # while it acts; drift relaxes it back when it lifts — «держится пока сила, потом норма»).
        # Each source fades here so a grain that goes quiet lifts off. `_discomfort` = the read scalar.
        self._disc_sources: dict = {}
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

    def tick(
        self,
        dt: float = 0.2,   # the real tick interval (5Hz wall) → model time = real time
        rng: np.random.Generator | None = None,
    ) -> dict:
        """One tick. Returns dict с keys: ts, tick, state, events."""
        if rng is None:
            rng = np.random.default_rng()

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

        # Discomfort → a TONIC bias on aux[0] (valence): a felt load holds the tone down WHILE it
        # acts; drift_aux relaxes back to the felt baseline the moment it lifts. Oживляет the dormant
        # bias_force channel — no new machinery, a missing driver. Written live each drive frame; here
        # it decays so it fades when no force feeds it (a stopped drive doesn't leave the tone pinned).
        srcs = getattr(self, "_disc_sources", None)
        disc = max(srcs.values()) if srcs else 0.0             # loudest grain = how the body feels now
        # ⊗ Здесь публиковался `self._discomfort`, и комментарий выше звал его «the read scalar» —
        # а не читал его НИКТО. Всю работу делает локальная `disc` строками ниже (подъём → NE,
        # bias_force → тон). Публикация была ИМЕНЕМ без потребителя.
        # STARTLE — a sharp RISE in the load (any grain suddenly loud) fires phasic NE: orient to the
        # sudden BEFORE any outcome (pressure/nearness lost this when they went tonic in chunk 2;
        # looming keeps its own innate reflex). A clean locus burst, sized by the rise — NOT via
        # _appraise, which would let the plasticity-gate stamp a harmless spike (breaking «a load that
        # led to nothing doesn't scar»). A jump, not a drift: only a fast rise orients.
        _prev_disc = getattr(self, "_prev_disc_level", 0.0)
        _rise = disc - _prev_disc
        self._prev_disc_level = disc
        if _rise > 0.2:
            try:
                self.substrate.locus_coeruleus.trigger(
                    self.state.chem, _rise, source="discomfort")
            except Exception:
                swallowed()
        bias_force = None
        if disc > 1e-4:
            from core.diffusion_dynamics import _N_CHEM
            bias_force = np.zeros(self.state.n_units())
            bias_force[_N_CHEM] = -disc                        # aux[0] = valence — load lowers the felt tone
        self.state = denoising_step(
            self.state, self.substrate.posteriors,
            gamma=self.gamma,
            dt=dt, sigma=self.sigma_amp, rng=rng,
            bias_force=bias_force,
            baseline_chem=baseline_chem,
            baseline_aux=self.substrate.felt,  # aux relaxes toward the felt-sense
        )
        if srcs:                                               # each grain fades unless a fresh frame refreshes it
            for _k in list(srcs):
                srcs[_k] *= 0.6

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
        from core.projections import bio_rhythm
        _bio = bio_rhythm(self.state)
        _om = self.substrate.phase_dynamics.omega
        if _om.shape[0] >= 2:
            _om[0] = 2.0 * np.pi * float(_bio["breath_hz"])
            _om[1] = 2.0 * np.pi * float(_bio["hr_hz"])

        adaptive_sigma = self._adaptive_sigma_phase()
        self.state = evolve_body_phases(
            self.state, self.substrate.phase_dynamics,
            dt=dt, sigma=adaptive_sigma, rng=rng,
            locus_coeruleus=self.substrate.locus_coeruleus,
        )

        # 6. TimeWaves advance
        self.substrate.timewaves.step(dt)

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

    # Cold-start warmup before the PROSPECTIVE-outcome LC trigger fires — sparse
    # history + noisy initial dynamics would otherwise fire constantly («restless»
    # fresh substrate). api/runtime._check_prospective_outcome_rpe (external action
    # outcomes — a legitimate world-event arousal source) gates on this.
    _PROSPECTIVE_WARMUP_TICKS: int = 100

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
