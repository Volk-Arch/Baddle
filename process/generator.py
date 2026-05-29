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

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from core.diffusion_dynamics import denoising_step, total_inhibition
from core.state_vector import StateVector
from core.suppression_posterior import HALF_SATURATED


@dataclass
class Signal:
    """Intervention candidate emitted by the Generator.

    kind = "counter_wave" (sustained high PE) | "novelty" (stuck attractor).
    Consumed by CounterWaveLayer + recorded in Runtime._recent_interventions.
    """

    kind: str
    ts: float
    urgency: float = 0.5  # [0, 1]
    expires_at: float | None = None
    context: dict[str, Any] = field(default_factory=dict)
    source: str = ""


class Generator:
    """Active inference: tracks PE → emits intervention signals.

    Detects sustained high PE (Baddle stuck в local attractor / anxiety spiral).
    Cooldown gate prevents intervention spam.
    """

    def __init__(
        self,
        history_window: int = 30,
        sustained_pe_threshold: float = HALF_SATURATED,  # midpoint of PE range
        sustained_pe_min_ticks: int = 10,
        cooldown_seconds: float = 60.0,
        stuck_variance_threshold: float = 0.001,  # operational small floor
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
        posteriors: dict,
        gamma: float = 0.5,
        bias_force: np.ndarray | None = None,
        dt: float = 0.05,
    ) -> StateVector:
        """Zero-noise denoising step — где state would settle without exploration.

        Mirrors `denoising_step` с σ=0 — body phases frozen, only chem/aux
        evolve under (baseline-u)·γ - ∇i_θ(u) + bias_force. PE = noise-only
        difference between this prediction и realised tick state.
        """
        return denoising_step(
            state, posteriors,
            gamma=gamma, bias_force=bias_force, dt=dt, sigma=0.0,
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
        posteriors: dict,
        gamma: float = 0.5,
        bias_force: np.ndarray | None = None,
        dt: float = 0.05,
        n_steps: int = 10,
        n_samples: int = 5,
        sigma: float = 0.1,
        rng: np.random.Generator | None = None,
    ) -> dict:
        """G6 imagination: sample N denoising trajectories, return best
        (lowest final `F_sub`).

        Active inference: planning via mental simulation. Each sample =
        noisy denoising rollout. Lowest `F_sub = total_inhibition(state)`
        at endpoint = «least-suppressed» landing configuration (most
        plausible attractor в subtractive frame).

        Returns dict с keys:
        - best_F: float — final F of selected trajectory
        - best_trajectory: list[StateVector] — sequence of states
        - all_final_F: list[float] — final F for each sample (diagnostic)
        - n_samples / n_steps: int — params used
        """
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
                traj_state = denoising_step(
                    traj_state, posteriors,
                    gamma=gamma, bias_force=bias_force,
                    dt=dt, sigma=sigma, rng=rng,
                )
                trajectory.append(traj_state)
            final_F = total_inhibition(traj_state, posteriors)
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
