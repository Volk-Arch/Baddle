"""Continuous main loop — wires substrate components per tick.

Implements continuous SDE-style update loop blueprint (§ Layer 1).
Each tick:
  1. Posteriors update от new sensor readings (Path B Bayesian)
  2. Bias recomputed from posteriors → reshapes landscape U
  3. Langevin step (amplitudes + body cos/sin под flat layout)
  4. Phase dynamics step (Kuramoto coupling на body phases)
  5. TimeWaves advance (intrinsic circadian/ultradian/infradian)
  6. Wave observer (coherence на body + TimeWaves; focus/dissonance events)
"""

from __future__ import annotations

import numpy as np

from sensors.pipeline import update_posteriors_from_stream
from sensors.stream import SensorStream

from .langevin import langevin_step
from .phase_dynamics import evolve_body_phases
from .posteriors import bias_from_posteriors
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
    """

    def __init__(
        self,
        substrate: Substrate,
        state: StateVector | None = None,
        sensor_stream: SensorStream | None = None,
        anchor: float = 1.0,
        sigma_amp: float = 0.05,
        sigma_phase: float = 0.0,
        enable_hrv_path_a: bool = False,
        hrv_window_rrs: int = 100,
        counter_wave_layer=None,  # process.CounterWaveLayer | None — bias offset injector
    ):
        self.substrate = substrate
        self.state = state if state is not None else StateVector()
        self.sensor_stream = sensor_stream if sensor_stream is not None else SensorStream()
        self.anchor = anchor
        self.sigma_amp = sigma_amp
        self.sigma_phase = sigma_phase
        self.enable_hrv_path_a = enable_hrv_path_a
        self.hrv_window_rrs = hrv_window_rrs
        self.counter_wave_layer = counter_wave_layer
        self.ts: float = 0.0
        self.tick_count: int = 0
        self._last_seen_ts: float = -float("inf")

    def tick(
        self,
        dt: float = 0.05,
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

        # 2b. Layer 2 anti-attractor anchor — slow drift toward median prior.
        # Counter-balances Bayesian pull toward observations; without it,
        # sustained pathological input drags posterior к pathological state
        # permanently. With decay, posterior reverts к baseline slowly when
        # input не reinforces, allowing companion's own perspective survive.
        # Rate 1e-5/tick at 5Hz ≈ half-life 4h — slow enough not to fight
        # legitimate life-shifts (which integrate over days).
        for posterior in self.substrate.posteriors.values():
            posterior.decay_toward_prior(rate=1e-5)

        # 3. Bias from posteriors (re-computed per tick, cheap)
        bias = bias_from_posteriors(self.substrate.posteriors)
        if self.counter_wave_layer is not None:
            bias = bias + self.counter_wave_layer.bias_offset()
            self.counter_wave_layer.tick()

        # 4. Langevin step (amplitudes via flat layout)
        self.state = langevin_step(
            self.state, self.substrate.couplings, bias=bias,
            anchor=self.anchor, dt=dt, sigma=self.sigma_amp, rng=rng,
        )

        # 5. Phase dynamics step (Kuramoto на body phases)
        self.state = evolve_body_phases(
            self.state, self.substrate.phase_dynamics,
            dt=dt, sigma=self.sigma_phase, rng=rng,
        )

        # 6. TimeWaves advance
        self.substrate.timewaves.step(dt)

        # 7. Path A — inject HRV phases (overwrites body[0,1] после dynamics)
        # When sensor data available, sensor wins. Иначе body evolves через Kuramoto.
        if self.enable_hrv_path_a:
            self._inject_hrv_phases()

        # 8. Wave observer (body phases + TimeWaves combined)
        all_phases = np.concatenate([
            self.state.body,
            self.substrate.timewaves.phases(),
        ])
        events: list[WaveEvent] = self.substrate.wave_observer.observe(
            all_phases, ts=self.ts,
        )

        self.ts += dt
        self.tick_count += 1

        return {
            "ts": self.ts,
            "tick": self.tick_count,
            "state": self.state,
            "events": events,
        }

    def _inject_hrv_phases(self) -> None:
        """Path A — extract phases от recent RR readings → state.body[0,1]."""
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

    def run_steps(
        self,
        n: int,
        dt: float = 0.05,
        rng: np.random.Generator | None = None,
    ) -> list[dict]:
        """Run N ticks; return list of tick results."""
        return [self.tick(dt=dt, rng=rng) for _ in range(n)]
