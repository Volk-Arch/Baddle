"""Main loop — one moment of the substrate: kernel decay · the body's load and its startle · denoising of chem ⊕
valence · the body's clock (numbered as in `MainLoop.tick`)."""

from __future__ import annotations

import numpy as np

from .diffusion_dynamics import circadian_baseline, denoising_step
from .soul import Substrate
from .state_vector import StateVector, nudge

#: На секунду времени мира, не на вызов (`dt` — миг поля, `Runtime.MOMENT_S`): возврат химии gamma, 1/с; шум — sigma²/с.
GAMMA = 0.125
SIGMA_AMP = 0.01
STARTLE_NE = 0.3          # вздрагивание: залп NE на единицу резкого подъёма нагрузки тела
RISE_WINDOW_S = 180.0     # прожитые подъёмы нагрузки — то же окно, что у нагрузки самого тела (`process/cerebellum`)


class MainLoop:
    """Substrate moment loop: the fast `state` settles each moment; slow parameters (posteriors, memory, the body's
    clock) live in `substrate`."""

    def __init__(
        self,
        substrate: Substrate,
        state: StateVector | None = None,
    ):
        self.substrate = substrate
        self.state = state if state is not None else StateVector()
        self.gamma = GAMMA
        self.sigma_amp = SIGMA_AMP
        self.ts: float = 0.0
        # шум поля — один генератор на организм, из случайного состояния процесса: живьём — своя энтропия, у судьи —
        #   пришпиленная (`utils.determinism.pin`); ⊗ свежий несеянный генератор на каждый такт (до 09-27): два прогона судьи
        #   записи на одном коде расходились с 17-го кадра мыслью (держимое место 0.8545 против 0.8530), затем взглядом
        self._rng = np.random.default_rng(np.random.randint(0, 2 ** 31 - 1))
        # нагрузка тела по граням, пишут грани (`_feel`): миг берёт громкую как тонический спуск чувства и гасит каждую —
        #   замолчавшая грань отпускает
        self._disc_sources: dict = {}
        self._prev_disc_level: float = 0.0                 # нагрузка тела на прошлом такте — резкий подъём есть вздрагивание
        from core.primitives import Lived
        self._rises = Lived(RISE_WINDOW_S)                 # прожитые подъёмы нагрузки за такт: вздрагивает «из ряда вон»

    def tick(
        self,
        dt: float = 0.2,
        rng: np.random.Generator | None = None,
    ) -> None:
        """One moment of the field; `dt` — seconds of world time (`Runtime.MOMENT_S`)."""
        if rng is None:
            rng = self._rng

        # 1. Kernel decay — learned inhibition fades toward max-entropy unless input reinforces it.
        for posterior in self.substrate.posteriors.values():
            posterior.decay_toward_prior()  # universal KERNEL_DECAY_PER_TICK

        # 2. The body's load: the loudest grain lowers the valence while it acts; a rise out of the ordinary of the
        #    body's own lived rises startles — an NE burst sized by the rise, before any outcome. Not via the
        #    appraisal: its plasticity gate would stamp a harmless spike as a scar.
        srcs = self._disc_sources
        disc = max(srcs.values()) if srcs else 0.0
        rise = disc - self._prev_disc_level
        self._prev_disc_level = disc
        if rise > 0.0 and self._rises.out_of_ordinary(rise):
            nudge(self.state.chem, 2, STARTLE_NE * rise)
        self._rises.add(rise, self.ts)

        # 3. Denoising — chem relaxes toward the day's baseline (the body's clock), the valence toward its set-point;
        #    posterior inhibition pushes chem away from kernel centres.
        self.state = denoising_step(
            self.state, self.substrate.posteriors,
            gamma=self.gamma, dt=dt, sigma=self.sigma_amp, rng=rng,
            baseline_chem=circadian_baseline(float(self.substrate.timewaves.phases()[0])),
            valence_bias=-disc,
        )
        for _k in list(srcs):                                  # each grain fades unless a fresh frame refreshes it
            srcs[_k] *= 0.6

        # 4. The body's clock runs on world time.
        self.substrate.timewaves.step(dt)
        self.ts += dt
