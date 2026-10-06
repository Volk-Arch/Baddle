"""Main loop — one moment of the substrate: kernel decay · load and startle · denoising · the body's clock. The fast
`state` settles each moment; slow parameters live in `substrate`."""

from __future__ import annotations

import numpy as np

from chem.settling import circadian_baseline, denoising_step
from house.substrate import Substrate
from chem.state import StateVector, nudge

#: на секунду мира, не на вызов: возврат химии gamma, 1/с; шум — sigma²/с
GAMMA = 0.125
SIGMA_AMP = 0.01
STARTLE_NE = 0.3          # вздрагивание: залп NE на единицу резкого подъёма нагрузки
RISE_WINDOW_S = 180.0     # окно прожитых подъёмов, с мира — то же, что у нагрузки тела (`BODY_WINDOW_S`)


class MainLoop:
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
        # шум поля — один генератор на организм, из состояния `np.random`: живьём своя энтропия, у судьи — `pin`
        self._rng = np.random.default_rng(np.random.randint(0, 2 ** 31 - 1))
        # нагрузка тела по граням (пишут грани): миг берёт громкую, замолчавшая грань отпускает
        self._disc_sources: dict = {}
        self._prev_disc_level: float = 0.0
        from house.laws import Lived
        self._rises = Lived(RISE_WINDOW_S)

    def tick(
        self,
        dt: float = 0.2,
        rng: np.random.Generator | None = None,
    ) -> None:
        """One moment; `dt` — с мира (`Runtime.MOMENT_S`)."""
        if rng is None:
            rng = self._rng

        # 1. Kernel decay toward max-entropy.
        for posterior in self.substrate.posteriors.values():
            posterior.decay_toward_prior()

        # 2. Loudest grain lowers valence; a rise out of the ordinary of the body's own lived rises startles — an NE
        #    burst sized by the rise, before any outcome. Not via appraisal: its ACh gate would stamp a harmless spike
        #    as a scar.
        srcs = self._disc_sources
        disc = max(srcs.values()) if srcs else 0.0
        rise = disc - self._prev_disc_level
        self._prev_disc_level = disc
        if rise > 0.0 and self._rises.out_of_ordinary(rise):
            nudge(self.state.chem, 2, STARTLE_NE * rise)
        self._rises.add(rise, self.ts)

        # 3. Denoising — chem toward the day's baseline, valence toward its set-point; posterior inhibition pushes chem
        #    away from kernel centres.
        self.state = denoising_step(
            self.state, self.substrate.posteriors,
            gamma=self.gamma, dt=dt, sigma=self.sigma_amp, rng=rng,
            baseline_chem=circadian_baseline(float(self.substrate.timewaves.phases()[0])),
            valence_bias=-disc,
        )
        for _k in list(srcs):                                  # грань гаснет, если кадр её не обновил
            srcs[_k] *= 0.6

        # 4. The body's clock.
        self.substrate.timewaves.step(dt)
        self.ts += dt
