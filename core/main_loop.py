"""Main loop — one moment of the substrate: 1 kernel decay · 2 denoising of chem ⊕ aux · 3 energy ⊕ felt-sense ·
4 body phases · 5 TimeWaves · 6 wave observer (numbered as in `MainLoop.tick`)."""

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
from utils.swallow import swallowed

#: На секунду времени мира, не на вызов (`dt` — миг поля, `Runtime.MOMENT_S`): возврат химии gamma, 1/с; шум — sigma²/с.
GAMMA = 0.125
SIGMA_AMP = 0.01
SIGMA_PHASE = 0.0


class MainLoop:
    """Substrate tick loop: the fast `state` settles each tick; slow parameters (posteriors, phase K, memory, time)
    live in `substrate`."""

    def __init__(
        self,
        substrate: Substrate,
        state: StateVector | None = None,
    ):
        self.substrate = substrate
        self.state = state if state is not None else StateVector()
        self.gamma = GAMMA
        self.sigma_amp = SIGMA_AMP
        self.sigma_phase = SIGMA_PHASE
        self.ts: float = 0.0
        self.tick_count: int = 0
        # felt-sense evidence from Runtime (valence on appraisal, agency on outcome); tick() consumes it. None = none.
        self._pending_felt_valence: float | None = None
        self._pending_felt_agency: float | None = None
        # discomfort load per source, written by the grains (`_feel`); tick() takes the max as a tonic
        # negative bias on aux[0] and fades each source, so a grain that goes quiet lifts off
        self._disc_sources: dict = {}
        # ACh-thaw from Runtime._appraise_and_apply: added to the felt-sense decay for one tick (core/felt_sense)
        self._pending_felt_thaw: float | None = None
        self._prev_disc_level: float = 0.0                 # нагрузка тела на прошлом такте — резкий подъём есть вздрагивание

    def tick(
        self,
        dt: float = 0.2,
        rng: np.random.Generator | None = None,
    ) -> dict:
        """One moment of the field; `dt` — seconds of world time (`Runtime.MOMENT_S`). → {ts, tick, state}."""
        if rng is None:
            rng = np.random.default_rng()

        # 1. Kernel decay — learned inhibition fades toward max-entropy unless input reinforces it.
        for posterior in self.substrate.posteriors.values():
            posterior.decay_toward_prior()  # universal KERNEL_DECAY_PER_TICK

        # 2. Denoising — chem ⊕ aux relax toward the autonomous baseline (day ⊕ 90 min ⊕ week ⊕ energy ⊕ felt-sense,
        #    docs/substrate-autonomous-life.md); posterior inhibition pushes away from kernel centres.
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

        # Discomfort — a tonic bias on aux[0] (valence) while the load acts; drift relaxes it back once it lifts.
        srcs = self._disc_sources
        disc = max(srcs.values()) if srcs else 0.0             # loudest grain = how the body feels now
        # Startle — a sharp rise in the load fires a locus burst sized by the rise, before any outcome. Not via
        # the appraisal: its plasticity gate would stamp a harmless spike as a scar.
        _prev_disc = self._prev_disc_level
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

        # 3a. Energy recovers while idle (spent per LLM call, LLMGateway.chat), capped at 1.
        self.substrate.energy = min(
            1.0, self.substrate.energy + ENERGY_RECOVERY_PER_TICK,
        )
        # 3b. Felt-sense — the slow valence / agency / burnout that aux relaxes toward (core/felt_sense).
        from core.diffusion_dynamics import VALENCE_BIAS
        from core.felt_sense import update_felt
        from core.projections import _named_state_memberships
        from core.suppression_posterior import KERNEL_DECAY_PER_TICK
        # valence evidence — the ambient set-point VALENCE_BIAS ⊕ this tick's appraisal, if any
        ambient_v = VALENCE_BIAS
        v_ev = ambient_v + float(self._pending_felt_valence or 0.0)
        # agency evidence — the last action's outcome; nan = none this tick (the axis only decays)
        a_ev = (float(self._pending_felt_agency)
                if self._pending_felt_agency is not None else float("nan"))
        # burnout evidence — how much chem looks like the burnout pattern (low DA, high NE, low ACh)
        try:
            b_ev = float(_named_state_memberships(self.state.chem)["burnout"])
        except Exception:
            b_ev = float("nan")
        # ACh-thaw — a surprising input lifts the decay for this one tick; calm has none
        thaw = float(self._pending_felt_thaw or 0.0)
        self.substrate.felt, self.substrate.felt_precision = update_felt(
            self.substrate.felt, self.substrate.felt_precision,
            np.array([v_ev, a_ev, b_ev], dtype=float),
            decay=KERNEL_DECAY_PER_TICK + thaw,
        )
        self._pending_felt_valence = None
        self._pending_felt_agency = None
        self._pending_felt_thaw = None

        # 4. Body phases — Kuramoto coupling ⊕ locus-coeruleus forcing ⊕ the ACh gate on K. Breath (body[0]) and
        #    heart (body[1]) run at the substrate's own rates from NE arousal (`bio_rhythm`); omega[2] stays.
        from core.projections import bio_rhythm
        _bio = bio_rhythm(self.state)
        _om = self.substrate.phase_dynamics.omega
        if _om.shape[0] >= 2:
            _om[0] = 2.0 * np.pi * float(_bio["breath_hz"])
            _om[1] = 2.0 * np.pi * float(_bio["hr_hz"])

        self.state = evolve_body_phases(
            self.state, self.substrate.phase_dynamics,
            dt=dt, sigma=self.sigma_phase, rng=rng,
            locus_coeruleus=self.substrate.locus_coeruleus,
        )

        # 5. TimeWaves advance
        self.substrate.timewaves.step(dt)

        # 6. Wave observer — the full signature (body ⊕ TimeWaves) addresses recall ⊕ recording.
        all_phases = np.concatenate([
            self.state.body,
            self.substrate.timewaves.phases(),
        ])
        self.substrate.wave_observer.observe(all_phases, ts=self.ts, ach=float(self.state.chem[3]))

        self.ts += dt
        self.tick_count += 1

        return {
            "ts": self.ts,
            "tick": self.tick_count,
            "state": self.state,
        }
