"""Generator — active inference layer.

Predicts next state (zero-noise Langevin), compares к actual, tracks PE.
Sustained high PE → counter_wave Signal. Stuck PE plateau → novelty
Signal. Multi-step rollouts (G6 imagination) для planning.

См. ../../docs/target-architecture.md § Layer 3d.

Intervention kinds:
- counter_wave (G1) — bias shift opposite problematic axis
- novelty (G8) — phase K random perturbation when stuck
- probe (G4) — wave-event-triggered LLM probe — routed at Runtime level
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
        stuck_variance_threshold: float = 0.001,
        stuck_min_ticks: int = 20,
        novelty_cooldown_seconds: float = 120.0,
    ):
        self.history_window = history_window
        self.sustained_pe_threshold = sustained_pe_threshold
        self.sustained_pe_min_ticks = sustained_pe_min_ticks
        self.cooldown_seconds = cooldown_seconds
        self.stuck_variance_threshold = stuck_variance_threshold
        self.stuck_min_ticks = stuck_min_ticks
        self.novelty_cooldown_seconds = novelty_cooldown_seconds
        self._pe_history: list[float] = []
        self._last_intervention_ts: float = -float("inf")
        self._last_novelty_ts: float = -float("inf")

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

        signals: list[Signal] = []

        # G1 counter_wave — sustained high PE
        if (
            ts - self._last_intervention_ts >= self.cooldown_seconds
            and len(self._pe_history) >= self.sustained_pe_min_ticks
        ):
            recent = self._pe_history[-self.sustained_pe_min_ticks:]
            if all(p > self.sustained_pe_threshold for p in recent):
                self._last_intervention_ts = ts
                signals.append(Signal(
                    kind="counter_wave",
                    ts=ts,
                    urgency=min(1.0, pe_magnitude / 2.0),
                    context={
                        "reason": "sustained_high_pe",
                        "pe_magnitude": pe_magnitude,
                        "consecutive_ticks": len(recent),
                    },
                    source="generator",
                ))

        # G8 novelty — stuck (PE flat over window). Independent cooldown.
        if (
            ts - self._last_novelty_ts >= self.novelty_cooldown_seconds
            and self.detect_stuck()
        ):
            self._last_novelty_ts = ts
            signals.append(Signal(
                kind="novelty",
                ts=ts,
                urgency=0.5,
                context={
                    "reason": "stuck_attractor",
                    "pe_variance": float(_pe_variance(self._pe_history)),
                    "window": self.stuck_min_ticks,
                },
                source="generator",
            ))

        return signals

    def detect_stuck(self) -> bool:
        """G8: PE history variance below threshold для sustained period.

        Indicates substrate stuck в local attractor — no surprise, but maybe
        false confidence. Novelty injection (random K perturbation) shakes
        loose to explore alternative attractors.
        """
        if len(self._pe_history) < self.stuck_min_ticks:
            return False
        recent = self._pe_history[-self.stuck_min_ticks:]
        return float(_pe_variance(recent)) < self.stuck_variance_threshold

    def imagine(
        self,
        state: StateVector,
        couplings: CouplingMatrix,
        bias: np.ndarray | None = None,
        anchor: float = 1.0,
        dt: float = 0.05,
        n_steps: int = 10,
        n_samples: int = 5,
        sigma: float = 0.1,
        rng: np.random.Generator | None = None,
    ) -> dict:
        """G6 imagination: sample N trajectories n_steps each, return best
        (lowest final free energy F).

        Active inference: planning via mental simulation. Each sample = noisy
        Langevin rollout. Lowest F at endpoint = most plausible attractor.

        Returns dict с keys:
        - best_F: float — final F of selected trajectory
        - best_trajectory: list[StateVector] — sequence of states
        - all_final_F: list[float] — final F for each sample (diagnostic)
        - n_samples / n_steps: int — params used
        """
        from core.energy import energy as _energy

        if rng is None:
            rng = np.random.default_rng()
        if n_samples < 1 or n_steps < 1:
            return {
                "best_F": float("inf"), "best_trajectory": [],
                "all_final_F": [], "n_samples": 0, "n_steps": 0,
            }

        best_F = float("inf")
        best_traj: list[StateVector] = []
        all_final_F: list[float] = []
        for _ in range(n_samples):
            traj_state = state
            trajectory: list[StateVector] = []
            for _ in range(n_steps):
                traj_state = langevin_step(
                    traj_state, couplings, bias=bias, anchor=anchor,
                    dt=dt, sigma=sigma, rng=rng,
                )
                trajectory.append(traj_state)
            final_F = float(_energy(
                traj_state, couplings, bias=bias, anchor=anchor,
            ))
            all_final_F.append(final_F)
            if final_F < best_F:
                best_F = final_F
                best_traj = trajectory

        return {
            "best_F": best_F,
            "best_trajectory": best_traj,
            "all_final_F": all_final_F,
            "n_samples": n_samples,
            "n_steps": n_steps,
        }

    def pe_history(self) -> list[float]:
        """Copy of PE history (последние ticks)."""
        return list(self._pe_history)


def _pe_variance(history: list[float]) -> float:
    """Compute variance of pe_history. Empty → 0."""
    if not history:
        return 0.0
    return float(np.var(np.asarray(history, dtype=float)))
