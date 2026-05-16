"""CounterWaveLayer — applies counter_wave Signal к substrate как temporary bias offset.

Generator emits counter_wave при sustained high PE. Consumer picks most-deviated
axis от prior baseline, injects bias offset opposite direction. Offset decays
linearly over N ticks (anti-attractor нudge — substrate pulled away from stuck state).

См. ../../docs/target-architecture.md § Layer 3d.
"""

from __future__ import annotations

import numpy as np

from core.soul import Substrate
from core.state_vector import AUX_AXES, CHEM_AXES, StateVector

from .dispatcher import Signal


_AXIS_ORDER = CHEM_AXES + AUX_AXES


class CounterWaveLayer:
    """Active bias modulation. Subscribes к counter_wave signals; adds temporary
    bias offset (decays linearly).

    Mechanics:
    1. Signal received → find axis с max |mean - prior_mean| (most deviated)
    2. Counter direction: bias offset opposite signed deviation
    3. Offset magnitude: shift_strength × |deviation|
    4. Decay: linear over decay_ticks; ticks() called per substrate tick
    """

    def __init__(
        self,
        shift_strength: float = 0.3,
        decay_ticks: int = 20,
    ):
        self.shift_strength = shift_strength
        self.decay_ticks = decay_ticks
        # axis_idx → (initial_delta, ticks_remaining)
        self._active: dict[int, tuple[float, int]] = {}

    def apply_signal(
        self,
        signal: Signal,
        substrate: Substrate,
    ) -> int | None:
        """Counter_wave signal → bias offset на max-deviated axis.

        Returns axis_idx applied (or None if не applicable).
        """
        if signal.kind != "counter_wave":
            return None
        max_signed_dev = 0.0
        max_idx: int | None = None
        for i, name in enumerate(_AXIS_ORDER):
            p = substrate.posteriors.get(name)
            if p is None:
                continue
            dev = p.mean - p._prior_mean
            if abs(dev) > abs(max_signed_dev):
                max_signed_dev = dev
                max_idx = i
        if max_idx is None or max_signed_dev == 0.0:
            return None
        # Counter direction (anti-attractor — push away от current deviation)
        delta = -max_signed_dev * self.shift_strength
        self._active[max_idx] = (delta, self.decay_ticks)
        return max_idx

    def bias_offset(self) -> np.ndarray:
        """Current cumulative offset vector (linear decay)."""
        offset = np.zeros(StateVector.n_units())
        for axis_idx, (delta, ticks_left) in self._active.items():
            current = delta * (ticks_left / self.decay_ticks)
            offset[axis_idx] += current
        return offset

    def tick(self) -> None:
        """Decrement remaining ticks; remove expired interventions."""
        to_remove: list[int] = []
        for axis_idx, (delta, ticks_left) in self._active.items():
            ticks_left -= 1
            if ticks_left <= 0:
                to_remove.append(axis_idx)
            else:
                self._active[axis_idx] = (delta, ticks_left)
        for axis_idx in to_remove:
            del self._active[axis_idx]

    @property
    def active_count(self) -> int:
        return len(self._active)
