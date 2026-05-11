"""Generator — active inference layer.

Predicts next state (zero-noise Langevin), compares к actual, tracks PE.
Sustained high PE → emit intervention Signal (consumed by Dispatcher).

См. ../../docs/target-architecture.md § Layer 3d.

Intervention kinds:
- counter_wave — bias shift opposite problematic axis (consumer applies)
- probe — questioning signal к LLM (consumer can route к chat)
- novelty — phase K perturbation (consumer can shake couplings)

MVP emits counter_wave only; probe/novelty extensions defer.
"""

from __future__ import annotations

import numpy as np

from core.couplings import CouplingMatrix
from core.langevin import langevin_step
from core.state_vector import StateVector

from .dispatcher import Signal


class Generator:
    """Active inference: tracks PE → emits intervention signals.

    Detects sustained high PE (Baddle stuck в local attractor / anxiety spiral).
    Cooldown gate prevents intervention spam.
    """

    def __init__(
        self,
        history_window: int = 30,
        sustained_pe_threshold: float = 0.5,
        sustained_pe_min_ticks: int = 10,
        cooldown_seconds: float = 60.0,
    ):
        self.history_window = history_window
        self.sustained_pe_threshold = sustained_pe_threshold
        self.sustained_pe_min_ticks = sustained_pe_min_ticks
        self.cooldown_seconds = cooldown_seconds
        self._pe_history: list[float] = []
        self._last_intervention_ts: float = -float("inf")

    def predict_next(
        self,
        state: StateVector,
        couplings: CouplingMatrix,
        bias: np.ndarray | None = None,
        anchor: float = 1.0,
        dt: float = 0.05,
    ) -> StateVector:
        """Zero-noise Langevin step — где state would settle without noise.

        Mirrors `langevin_step` (с σ=0) — body phases frozen, only chem/aux
        evolve via gradient descent. Ensures predicted vs actual PE = noise-only
        contribution (no spurious body-decay artifact).
        """
        return langevin_step(
            state, couplings, bias=bias, anchor=anchor, dt=dt, sigma=0.0,
        )

    def compute_pe(
        self,
        predicted: StateVector,
        actual: StateVector,
    ) -> tuple[np.ndarray, float]:
        """PE per unit + L2 magnitude. Returns (pe_vector, pe_norm)."""
        pe_vec = np.abs(actual.units - predicted.units)
        pe_mag = float(np.linalg.norm(pe_vec))
        return pe_vec, pe_mag

    def update(self, pe_magnitude: float, ts: float) -> list[Signal]:
        """Track PE history + emit intervention signals if conditions met."""
        self._pe_history.append(pe_magnitude)
        if len(self._pe_history) > self.history_window:
            self._pe_history.pop(0)

        if ts - self._last_intervention_ts < self.cooldown_seconds:
            return []

        if len(self._pe_history) < self.sustained_pe_min_ticks:
            return []

        recent = self._pe_history[-self.sustained_pe_min_ticks:]
        if all(p > self.sustained_pe_threshold for p in recent):
            self._last_intervention_ts = ts
            return [Signal(
                kind="counter_wave",
                ts=ts,
                urgency=min(1.0, pe_magnitude / 2.0),
                context={
                    "reason": "sustained_high_pe",
                    "pe_magnitude": pe_magnitude,
                    "consecutive_ticks": len(recent),
                },
                source="generator",
            )]
        return []

    def pe_history(self) -> list[float]:
        """Copy of PE history (последние ticks)."""
        return list(self._pe_history)
