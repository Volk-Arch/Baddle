"""Phase dynamics — Kuramoto coupling на phase oscillators.

dθ_i/dt = ω_i + Σ_j K_ij · sin(θ_j - θ_i) + σ · dW

Phase oscillators living в state_vector.body[]. Updated separately от Langevin
step on amplitudes (chem, aux) — phases не Hopfield-style (unit circle, не
amplitude in [0,1]).

См. ../../docs/target-architecture.md § Layer 1 — body rhythm phases.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .state_vector import BODY_PHASES, StateVector


# V1 convention: ω_i ~ N(0, 1) / √(2π) — dimensionless «inverse coupling diameter»
# from classical Kuramoto. Faster intrinsic drift than V2's prior 0.1 default.
DEFAULT_INTRINSIC_SCALE = 1.0 / math.sqrt(2.0 * math.pi)

# Divergence-stuck detection — symmetric counterpart to the over-sync escape
# (_adaptive_sigma_phase boosts noise when coherence stays HIGH). When coherence
# stays LOW the cone won't collapse: chaos, too many variants, no decision.
_DIVERGENCE_WINDOW = 20        # coherence-history window (≈4s @ 5Hz tick)
_DIVERGENCE_COH_FLOOR = 0.25   # sustained coherence below this = can't converge
                               # (~half the HALF_SATURATED midpoint)


class PhaseDynamics:
    """Kuramoto-style coupling на body phases.

    K_ij — symmetric coupling matrix. ω_i — heterogeneous intrinsic velocities.
    """

    def __init__(
        self,
        n_phases: int | None = None,
        seed: int = 42,
        intrinsic_scale: float = DEFAULT_INTRINSIC_SCALE,
        coupling_scale: float = 0.1,
    ):
        n = n_phases if n_phases is not None else len(BODY_PHASES)
        rng = np.random.default_rng(seed)
        self.omega = rng.standard_normal(n) * intrinsic_scale
        K = rng.standard_normal((n, n)) * coupling_scale
        K = (K + K.T) / 2
        np.fill_diagonal(K, 0.0)
        self.K = K

    def step(
        self,
        phases: np.ndarray,
        dt: float = 0.01,
        sigma: float = 0.0,
        rng: np.random.Generator | None = None,
        forcing: "np.ndarray | None" = None,
        k_factor: float = 1.0,
    ) -> np.ndarray:
        """One Kuramoto step. Returns new phases ∈ [0, 2π).

        `forcing` — optional per-phase additive drive (e.g. LocusCoeruleus
        hub forcing). When provided, added to drive alongside ω + Kuramoto
        coupling. None → no external pacemaker term.

        `k_factor` — scalar multiplier on the coupling matrix K. Allows
        ACh-driven modulation of recurrent body coupling (Hasselmo
        encoding↔retrieval gate): high ACh → reduced K → body decouples →
        bottom-up sensory dominates. Default 1.0 — no modulation.
        """
        if rng is None:
            rng = np.random.default_rng()
        diff = phases[None, :] - phases[:, None]
        sin_diff = np.sin(diff)
        coupling_term = (k_factor * self.K * sin_diff).sum(axis=1)
        drive = self.omega + coupling_term
        if forcing is not None:
            drive = drive + np.asarray(forcing, dtype=float)
        new_phases = phases + drive * dt
        if sigma > 0:
            new_phases = new_phases + sigma * np.sqrt(dt) * rng.standard_normal(phases.shape)
        return new_phases % (2 * np.pi)

    def perturb_K(
        self,
        magnitude: float = 0.1,
        rng: np.random.Generator | None = None,
    ) -> None:
        """G8 novelty injection: random symmetric perturbation на K.

        Adds Gaussian noise к K, symmetrized + zero diagonal preserved. Used
        when Generator detects stuck-in-attractor (PE variance plateau): shake
        coupling matrix to explore alternative attractor structure.

        Magnitude small (default 0.1) — perturbation должна be enough к break
        symmetry of stuck pattern, не enough к destroy learned structure.
        """
        if rng is None:
            rng = np.random.default_rng()
        noise = rng.standard_normal(self.K.shape) * magnitude
        noise = (noise + noise.T) / 2.0
        np.fill_diagonal(noise, 0.0)
        self.K += noise
        np.clip(self.K, -1.0, 1.0, out=self.K)
        np.fill_diagonal(self.K, 0.0)

    def converge_K(self, magnitude: float = 0.1) -> None:
        """Force convergence: raise net coupling so phases pull together.

        Symmetric counterpart to `perturb_K` — used when the substrate is stuck
        in DIVERGENCE (coherence stays low, the cone won't collapse to a
        decision). Adds a uniform positive offset to the off-diagonal coupling,
        strengthening Kuramoto attraction → faster synchronization → the cone
        narrows. Clamped + zero diagonal preserved; deterministic (no noise).
        """
        off = ~np.eye(self.K.shape[0], dtype=bool)
        self.K[off] += magnitude
        np.clip(self.K, -1.0, 1.0, out=self.K)
        np.fill_diagonal(self.K, 0.0)

    def hebbian_update(
        self,
        phases: np.ndarray,
        lr: float = 0.01,
    ) -> None:
        """Hebbian plasticity на phase coupling matrix K.

        target_ij = cos(phase_j - phase_i) — symmetric phase coherence
        (cos is even). Δ_ij = lr · (target_ij - K_ij). K drifts toward
        observed pattern: aligned pairs → positive coupling reinforced,
        anti-aligned pairs → negative coupling.

        Note: V1 RelationalResonator имел STDP cross-time (asymmetric, Dale's
        law-induced sign columns). V2's symmetric K — current-time Hebbian
        variant. Temporal directionality dropped (cannot represent с symmetric
        coupling без asymmetric W). При expansion phase substrate beyond N=3
        with asymmetric K, revisit STDP cross-time form.

        Caller responsible for homeostatic clipping (e.g. np.clip К [-1, 1])
        paralleling Hebbian on `couplings.w` в Runtime.tick.
        """
        if lr <= 0:
            return
        target = np.cos(phases[None, :] - phases[:, None])
        self.K += lr * (target - self.K)
        np.fill_diagonal(self.K, 0.0)

    def to_dict(self) -> dict:
        return {
            "omega": self.omega.tolist(),
            "K": self.K.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PhaseDynamics":
        instance = cls.__new__(cls)
        instance.omega = np.asarray(d["omega"], dtype=float)
        instance.K = np.asarray(d["K"], dtype=float)
        return instance


def kuramoto_order_parameter(phases: np.ndarray) -> float:
    """R = |⟨e^iφ⟩| ∈ [0, 1]. 1 = perfect sync, 0 = uniform scatter."""
    return float(np.abs(np.exp(1j * phases).mean()))


def is_divergence_stuck(
    coh_history,
    window: int = _DIVERGENCE_WINDOW,
    floor: float = _DIVERGENCE_COH_FLOOR,
    min_samples: int = _DIVERGENCE_WINDOW,
) -> bool:
    """True iff coherence has stayed LOW over the recent window — the substrate
    can't collapse the cone (too divergent / chaotic). Symmetric to the over-
    sync case `_adaptive_sigma_phase` handles. Needs `min_samples` of history."""
    if not coh_history:
        return False
    recent = list(coh_history)[-window:]
    if len(recent) < min_samples:
        return False
    return (sum(recent) / len(recent)) < floor


# Anticipatory divergence — fire the convergence escape BEFORE the full window
# confirms stuck («не давать скатиться»). Shorter fit window + a forward
# projection: only a steep enough decline reaches the floor within the horizon.
_DIVERGENCE_APPROACH_WINDOW = 10   # recent samples for the trend fit (~2s @ 5Hz)
_DIVERGENCE_APPROACH_HORIZON = 8   # samples projected ahead (~1.6s @ 5Hz)


def is_divergence_approaching(
    coh_history,
    window: int = _DIVERGENCE_APPROACH_WINDOW,
    horizon: int = _DIVERGENCE_APPROACH_HORIZON,
    floor: float = _DIVERGENCE_COH_FLOOR,
    min_samples: int = _DIVERGENCE_APPROACH_WINDOW,
) -> bool:
    """True iff coherence is TRENDING toward the floor — a least-squares slope
    over the recent window projects it below `floor` within `horizon`, while it's
    still ABOVE the floor (not already stuck — `is_divergence_stuck` covers that).

    Anticipatory sibling of `is_divergence_stuck`: the reactive detector waits for
    the whole window to average below the floor; this catches a steep slide earlier
    so the existing `converge_K` fires before the cone collapses to chaos. The
    forward projection keeps it robust to noise — sensitivity scales with proximity
    to the floor: a shallow dip from high coherence won't reach the floor in
    `horizon`, only a genuinely steep decline (or one already near the floor) does.
    """
    if not coh_history:
        return False
    recent = list(coh_history)[-window:]
    if len(recent) < min_samples:
        return False
    cur = recent[-1]
    if cur < floor:
        return False                       # already below → reactive path owns it
    slope = float(
        np.polyfit(np.arange(len(recent)), np.asarray(recent, dtype=float), 1)[0]
    )
    if slope >= 0.0:
        return False                       # not declining
    return (cur + slope * horizon) < floor


def converge_reason(
    coh_history,
    ts: float,
    last_converge_ts: float,
    cooldown: float,
    fragile: bool = False,
) -> str | None:
    """Decide whether — and why — to fire `converge_K` this tick.

    Returns "stuck" (reactive — coherence already low all window), "approaching"
    (anticipatory — coherence trending toward the floor), or "fragility"
    (anticipatory — critical-slowing-down EWS says the substrate is brittle, so its
    OWN self-recovery fires earlier, before a transition; NOT a quieter voice — see
    feedback_self_recovery_anticipatory), else None. Precedence stuck > approaching
    > fragility (the coherence signals are direct; fragility is the broader EWS).
    ONE cooldown covers all, so an early anticipatory fire doesn't immediately
    re-fire (converge_K is cumulative; _adaptive_sigma_phase loosens any over-lock)."""
    if ts - last_converge_ts < cooldown:
        return None
    if is_divergence_stuck(coh_history):
        return "stuck"
    if is_divergence_approaching(coh_history):
        return "approaching"
    if fragile:
        return "fragility"
    return None


def distinctness(phases: np.ndarray) -> float:
    """Mean off-diagonal sin²(phase_j - phase_i) — V1 RelationalResonator metric.

    0 = phases identical (collapsed).
    ~0.5 = uniform random scatter.
    High = rich pattern of relations.

    Complementary к coherence (R): high R + high distinctness = rich
    locked pattern. Low R + low distinctness = collapsed identity. См. V1
    `wave_engine/resonator.py:254`.
    """
    if len(phases) < 2:
        return 0.0
    n = len(phases)
    diff = phases[None, :] - phases[:, None]
    sin_diff = np.sin(diff)
    mask = ~np.eye(n, dtype=bool)
    return float((sin_diff[mask] ** 2).mean())


def evolve_body_phases(
    state: StateVector,
    phase_dyn: PhaseDynamics,
    dt: float = 0.01,
    sigma: float = 0.0,
    rng: np.random.Generator | None = None,
    locus_coeruleus: "Any | None" = None,
) -> StateVector:
    """Evolve body phases of state via PhaseDynamics. Chem/aux untouched.

    `locus_coeruleus` — optional LocusCoeruleus pacemaker. When provided:
    advances its hub phases by dt + injects forcing into the Kuramoto step
    proportional к NE excess (state.chem[2] − baseline). Silent when NE at
    baseline — no overhead.

    **ACh modulates recurrent body coupling** (Hasselmo encoding↔retrieval
    gate): `k_factor = clamp(0.5, 1.5)(1.5 − chem[3])`. High ACh → reduced
    K → body decouples → bottom-up sensory dominates (encoding mode). Low
    ACh → tightened K → coherent pattern locks (retrieval / pattern
    completion). Baseline ACh=0.5 → k_factor=1.0 (no modulation).
    """
    forcing = None
    if locus_coeruleus is not None:
        locus_coeruleus.step_phases(dt)
        forcing = locus_coeruleus.forcing(state.body, state.chem)
    ach = float(state.chem[3])
    k_factor = max(0.5, min(1.5, 1.5 - ach))
    new_body = phase_dyn.step(
        state.body, dt=dt, sigma=sigma, rng=rng, forcing=forcing,
        k_factor=k_factor,
    )
    return StateVector(chem=state.chem.copy(), aux=state.aux.copy(), body=new_body)
