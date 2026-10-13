"""Main loop — one moment of chemistry: kernel decay · load and startle · denoising · the body's clock (`moment`), and its
input: appraisal of what came in (`appraise`) and the body's load by grain (`strain`). The fast `state` settles each
moment; the slow parameters live in the substrate, which the moment receives as its input."""

from __future__ import annotations

import numpy as np

from chem.settling import circadian_baseline, denoising_step
from chem.state import StateVector, nudge

#: на секунду мира, не на вызов: возврат химии gamma, 1/с; шум — sigma²/с
GAMMA = 0.125
SIGMA_AMP = 0.01
STARTLE_NE = 0.3          # вздрагивание: залп NE на единицу резкого подъёма нагрузки
RISE_WINDOW_S = 180.0     # окно прожитых подъёмов, с мира — то же, что у нагрузки тела (`BODY_WINDOW_S`)


class MainLoop:
    def __init__(self, state: StateVector | None = None):
        from house.laws import Lived
        self.state = state if state is not None else StateVector()
        self.gamma = GAMMA
        self.sigma_amp = SIGMA_AMP
        self.ts: float = 0.0
        # шум поля — один генератор на организм, из состояния `np.random`: живьём своя энтропия, у судьи — `pin`
        self._rng = np.random.default_rng(np.random.randint(0, 2 ** 31 - 1))
        # нагрузка тела по граням (`strain`): миг берёт громкую, замолчавшая грань отпускает
        self._disc_sources: dict = {}
        self._prev_disc_level: float = 0.0
        self._rises = Lived(RISE_WINDOW_S)
        # вход «из ряда вон» над своей историей учит постериоры и даёт залп NE (`appraise`)
        self._surprise_lived = Lived(200.0, 30, 2.0, robust=True)   # единица — входы
        self._n_inputs: int = 0

    def to_dict(self) -> dict:
        """The organism's lived clock, s of world (chemistry's state settles anew)."""
        return {"ts": float(self.ts)}

    def wake(self, d: dict) -> None:
        self.ts = float(d["ts"])

    def strain(self, load: dict) -> None:
        """Load of the body by grain, 0…1 (`Vestibular.moment`): the moment takes the loudest; a grain gone quiet lets go."""
        self._disc_sources.update(load)

    @property
    def strained(self) -> dict:
        """The body's load by grain, 0…1, as the tone holds it."""
        return dict(self._disc_sources)

    def appraise(self, posteriors, surprise: float, novelty: float = 0.0, optimum: float = 1.0) -> None:
        """Appraisal of an input (`chem/appraisal`), `surprise` in [0, 1]: surprise → NE ⊕ ACh; novelty → DA by the gain of
        knowledge, not raw novelty. Out of the ordinary of the lived inputs (one axis for speech and frames): an NE burst and
        absorption by the posteriors (`posteriors` — the substrate's kernels), their only teacher; tonic arousal below it on
        every input."""
        from chem.appraisal import AROUSAL_NE, NOVELTY_DA, arouse, information_gain
        from chem.state import CHEM_AXES
        st = self.state
        s = max(0.0, min(1.0, float(surprise)))
        if self._surprise_lived.out_of_ordinary(s):
            nudge(st.chem, 2, AROUSAL_NE * s)
            for i, axis in enumerate(CHEM_AXES):
                posteriors[axis].absorb(float(st.chem[i]))
        self._n_inputs += 1
        self._surprise_lived.add(s, self._n_inputs)
        arouse(st.chem, s)
        nudge(st.chem, 0, NOVELTY_DA * information_gain(novelty, optimum))

    def evoke(self, intensity: float) -> None:
        """Evoked affect — what a heard sentence resonates with in memory (`speech.conversation.evoked_affect`), 0…1: tonic
        arousal of that size (`chem.appraisal.arouse`); nothing evoked — nothing."""
        from chem.appraisal import arouse
        if intensity > 0.0:
            arouse(self.state.chem, intensity)

    def moment(
        self,
        substrate,
        dt: float = 0.2,
        rng: np.random.Generator | None = None,
    ) -> None:
        """One moment of the substrate `substrate`; `dt` — с мира (`Runtime.MOMENT_S`)."""
        if rng is None:
            rng = self._rng

        # 1. Kernel decay toward max-entropy.
        for posterior in substrate.posteriors.values():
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
            self.state, substrate.posteriors,
            gamma=self.gamma, dt=dt, sigma=self.sigma_amp, rng=rng,
            baseline_chem=circadian_baseline(float(substrate.timewaves.phases()[0])),
            valence_bias=-disc,
        )
        for _k in list(srcs):                                  # грань гаснет, если кадр её не обновил
            srcs[_k] *= 0.6

        # 4. The body's clock.
        substrate.timewaves.step(dt)
        self.ts += dt
