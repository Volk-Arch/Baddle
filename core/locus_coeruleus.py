"""LocusCoeruleus — NE-driven slow pacemaker (Bouret-Sara «network reset», Yu-Dayan).

Surprise raises NE; slow hub oscillators then force the body's Kuramoto phases with amplitude = Hill(NE excess over
baseline), and the interference breaks the fast cluster that made the wrong prediction. The amplitude has no state of
its own: it decays with the chem mean-reversion. Fired by an out-of-ordinary input surprise (`SensorsMixin._appraise`)
and by a sharp rise of the body's discomfort load (`MainLoop.tick`).
"""

from __future__ import annotations

import numpy as np


NE_AXIS: int = 2

# NE baseline (the chem default): the hub is silent at or below it, the excess drives forcing.
NE_BASELINE: float = 0.5

# «Hub active» cutoff on the Hill amplitude; not a behavioural gate (the onset is the Hill toe).
FORCING_NE_THRESHOLD: float = 0.05

# NE→forcing dose-response (Hill): K = NE excess at half-max forcing, n = cooperativity — the LC burst is
# switch-like, not a linear ramp.
NE_FORCING_K: float = 0.25      # half-max forcing at chem[2] ≈ 0.75
NE_FORCING_N: float = 2.5       # Hill coefficient (>1 = cooperative / sigmoidal)


def hill(x: float, k: float, n: float) -> float:
    """Hill equation xⁿ / (Kⁿ + xⁿ) ∈ [0, 1]; x is a dose, clamped to ≥ 0. n=1 → Michaelis-Menten, n→∞ → step at K."""
    x = max(0.0, float(x))
    if x <= 0.0:
        return 0.0
    xn = x ** float(n)
    return float(xn / (float(k) ** float(n) + xn))

# Hub frequencies, rad/s — ~10× slower than the body's ω (~0.4 rad/s); the wide gap keeps the body from
# entraining to the hubs instead of being disrupted by them.
HUB_FREQ_LO: float = 0.02
HUB_FREQ_HI: float = 0.06

# Inter-hub coupling (empirical): after a trigger the hubs resync among themselves — independent hubs with uniform
# phases would cancel to ~0 forcing. The reset runs ignition (chaotic) → interference (sync, forcing rises) →
# dissolution (NE decays).
INTER_HUB_COUPLING: float = 0.5

# Enough hubs for their own sync dynamics (the body has 3 phases).
DEFAULT_N_HUBS: int = 8


class LocusCoeruleus:
    """NE-modulated slow pacemaker: silent at NE baseline, forces the body phases while NE is in excess."""

    def __init__(
        self,
        n_hubs: int = DEFAULT_N_HUBS,
        seed: int = 42,
    ) -> None:
        self._rng = np.random.default_rng(seed)
        self.n_hubs = int(n_hubs)
        self.hub_phases = self._rng.uniform(0.0, 2.0 * np.pi, self.n_hubs)
        self.hub_freqs = self._rng.uniform(
            HUB_FREQ_LO, HUB_FREQ_HI, self.n_hubs,
        )
        # Last trigger {source, ts, magnitude, ne_after}; transient, not persisted.
        self.last_trigger: dict | None = None

    def step_phases(self, dt: float) -> None:
        """Advance the hubs by dt (s): own frequency plus inter-hub coupling, which resyncs them after a trigger."""
        diff = self.hub_phases[None, :] - self.hub_phases[:, None]
        mean_field = np.sin(diff).sum(axis=1) / self.n_hubs
        drive = self.hub_freqs + INTER_HUB_COUPLING * mean_field
        self.hub_phases = (
            self.hub_phases + drive * float(dt)
        ) % (2.0 * np.pi)

    def amplitude(self, chem: np.ndarray) -> float:
        """Hub amplitude ∈ [0, 1] = Hill(NE excess over baseline): 0 at or below baseline, half at chem[2] ≈ 0.75."""
        excess = float(chem[NE_AXIS]) - NE_BASELINE
        return hill(excess, NE_FORCING_K, NE_FORCING_N)

    def forcing(
        self, body_phases: np.ndarray, chem: np.ndarray,
    ) -> "np.ndarray | None":
        """Forcing to add to each body phase's Kuramoto drive: amplitude · mean_k(sin(hub_k − body_i)).

        The hubs pull the body phases toward their own; None when there is no NE excess (the caller skips the add).
        """
        amp = self.amplitude(chem)
        if amp <= 0.0:                      # no NE excess → hub silent (Hill toe → 0)
            return None
        body = np.asarray(body_phases, dtype=float)
        diff = self.hub_phases[None, :] - body[:, None]  # (n_body, n_hubs)
        return amp * np.sin(diff).mean(axis=1)

    def trigger(
        self,
        chem: np.ndarray,
        error_magnitude: float,
        gain: float = 0.3,
        source: str = "unknown",
        ts: float | None = None,
    ) -> None:
        """Surprise: nudge NE up by gain · error_magnitude and randomise the hub phases.

        Each LC burst starts fresh, not from the previous burst's phase. Body phases are untouched — the forcing
        arrives with the next `phase_dynamics.evolve_body_phases`. `error_magnitude` ≥ 0: only the size of the
        mismatch matters. `source` labels the channel in `last_trigger`.
        """
        from core.state_vector import nudge
        magnitude = float(max(0.0, error_magnitude))
        nudge(chem, NE_AXIS, float(gain) * magnitude)
        self.hub_phases = self._rng.uniform(0.0, 2.0 * np.pi, self.n_hubs)
        self.last_trigger = {
            "source": str(source),
            "ts": float(ts) if ts is not None else None,
            "magnitude": round(magnitude, 4),
            "ne_after": round(float(chem[NE_AXIS]), 3),
        }

    def to_dict(self) -> dict:
        return {
            "n_hubs": self.n_hubs,
            "hub_phases": self.hub_phases.tolist(),
            "hub_freqs": self.hub_freqs.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "LocusCoeruleus":
        instance = cls.__new__(cls)
        instance.n_hubs = int(d["n_hubs"])
        instance.hub_phases = np.asarray(d["hub_phases"], dtype=float)
        instance.hub_freqs = np.asarray(d["hub_freqs"], dtype=float)
        # RNG state is not persisted: each burst's phases are fresh by design.
        instance._rng = np.random.default_rng()
        instance.last_trigger = None
        return instance
