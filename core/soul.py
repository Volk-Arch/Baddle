"""Substrate soul file — the one dict that persists across sessions (slow-learned params):
posterior banks, phase dynamics K, observer thresholds, phase memory, belief core,
locus coeruleus, the autonomous-life scalars, time. The state vector S is not persisted —
it re-settles в landscape each tick. The runtime bundle carries this dict under «soul».
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .belief_core import BeliefCore
from .locus_coeruleus import LocusCoeruleus
from .phase_dynamics import PhaseDynamics
from .phase_memory import PhaseMemory
from .posteriors import make_default_posteriors
from .suppression_posterior import CLT_MIN_EVIDENCE, SuppressionPosterior
from .timewaves import TimeWaves
from .wave_observer import WaveObserver


SOUL_VERSION = "0.11"  # bump when the soul's organs change: another version is refused (`from_dict`)


@dataclass
class Substrate:
    """Все substrate structural params — single source of truth для soul file."""

    posteriors: dict[str, SuppressionPosterior]
    phase_dynamics: PhaseDynamics
    wave_observer: WaveObserver
    timewaves: TimeWaves
    phase_memory: PhaseMemory
    belief_core: BeliefCore          # wave neocortex — relational/causal attractor memory
    locus_coeruleus: LocusCoeruleus
    # Autonomous-life scalars (docs/substrate-autonomous-life.md), slow and persisted with the soul.
    # `energy` is spent by LLM calls (LLMGateway.chat) and recovers idle (MainLoop.tick); energy and
    # `felt` both modulate baseline_chem (diffusion_dynamics.autonomous_baseline).
    energy: float = 1.0
    # Felt-sense — the slow 3-D interoceptive baseline `aux` relaxes toward: felt[0] valence, felt[1] agency,
    # felt[2] burnout; `felt_precision` is the accumulated evidence (inertia) per axis. See core/felt_sense.py.
    felt: np.ndarray = field(default_factory=lambda: np.zeros(3))
    # Init precision = CLT_MIN_EVIDENCE: prior-level confidence in a neutral feeling, so no single early
    # sample spikes it; inertia grows with experience.
    felt_precision: np.ndarray = field(
        default_factory=lambda: np.full(3, float(CLT_MIN_EVIDENCE))
    )
    # `name` — what it answers to: a settings field (the UI edits it through the config route; the user may
    # rename it) and the one line of identity the language prompt anchors on. No other self-description is
    # stored: behaviour comes from the optics and the field.
    name: str = "baddle"

    @property
    def valence(self) -> float:
        """Hedonic tone = felt-sense valence axis (felt[0]) — read by the state snapshot."""
        return float(self.felt[0])

    @classmethod
    def fresh(
        cls,
        seed: int = 42,
        sync_time_to_now: bool = False,
    ) -> "Substrate":
        """Холодный старт: пустые банки ядер, память пустая."""
        memory = PhaseMemory()
        return cls(
            posteriors=make_default_posteriors(),
            phase_dynamics=PhaseDynamics(seed=seed),
            wave_observer=WaveObserver(memory=memory),
            timewaves=TimeWaves(sync_to_now=sync_time_to_now),
            phase_memory=memory,
            belief_core=BeliefCore(seed=seed, merge_by="identity"),   # общее ядро держит слова: «то же» — тождество набора, не созвучие
            locus_coeruleus=LocusCoeruleus(seed=seed),
        )

    def to_dict(self) -> dict:
        return {
            "version": SOUL_VERSION,
            "posteriors": {name: p.to_dict() for name, p in self.posteriors.items()},
            "phase_dynamics": self.phase_dynamics.to_dict(),
            "wave_observer": self.wave_observer.to_dict(),
            "timewaves": self.timewaves.to_dict(),
            "phase_memory": self.phase_memory.to_dict(),
            "belief_core": self.belief_core.to_dict(),
            "locus_coeruleus": self.locus_coeruleus.to_dict(),
            "energy": self.energy,
            "felt": self.felt.tolist(),
            "felt_precision": self.felt_precision.tolist(),
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Substrate":
        """A soul of another version is refused aloud — never loaded with organs missing or extra."""
        version = d.get("version")
        if version != SOUL_VERSION:
            raise ValueError(
                f"Soul version mismatch: file={version!r}, current={SOUL_VERSION!r}"
            )
        posteriors = {name: SuppressionPosterior.from_dict(p_data) for name, p_data in d["posteriors"].items()}
        phase_memory = PhaseMemory.from_dict(d["phase_memory"])
        # WaveObserver gets memory wired post-init
        wave_observer = WaveObserver.from_dict(
            d["wave_observer"], memory=phase_memory,
        )
        return cls(
            posteriors=posteriors,
            phase_dynamics=PhaseDynamics.from_dict(d["phase_dynamics"]),
            wave_observer=wave_observer,
            timewaves=TimeWaves.from_dict(d["timewaves"]),
            phase_memory=phase_memory,
            belief_core=BeliefCore.from_dict(d["belief_core"]),
            locus_coeruleus=LocusCoeruleus.from_dict(d["locus_coeruleus"]),
            energy=float(d["energy"]),
            felt=np.asarray(d["felt"], dtype=float),
            felt_precision=np.asarray(d["felt_precision"], dtype=float),
            name=str(d["name"]),
        )
