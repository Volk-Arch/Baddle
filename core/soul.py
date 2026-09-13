"""Substrate soul file — the one dict that persists across sessions (slow-learned params):
posterior banks, phase dynamics K, observer thresholds, phase memory, cortex, belief core,
locus coeruleus, the autonomous-life scalars, time. The state vector S is not persisted —
it re-settles в landscape each tick. The runtime bundle carries this dict under «soul».
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .cortical_resonator import CorticalResonator, cortical_input_width
from .belief_core import BeliefCore
from .locus_coeruleus import LocusCoeruleus
from .phase_dynamics import PhaseDynamics
from .phase_memory import PhaseMemory
from .posteriors import make_default_posteriors
from .suppression_posterior import CLT_MIN_EVIDENCE, SuppressionPosterior
from .timewaves import TimeWaves
from .wave_observer import WaveObserver


SOUL_VERSION = "0.11"  # bumped — the coupling matrix and the aux posterior banks left the soul (09-13)


@dataclass
class Substrate:
    """Все substrate structural params — single source of truth для soul file."""

    posteriors: dict[str, SuppressionPosterior]
    phase_dynamics: PhaseDynamics
    wave_observer: WaveObserver
    timewaves: TimeWaves
    phase_memory: PhaseMemory
    cortical_resonator: CorticalResonator
    belief_core: BeliefCore          # wave neocortex — relational/causal attractor memory (todo-32)
    locus_coeruleus: LocusCoeruleus
    # Autonomous-life scalars (Layers 2 + 3 от docs/substrate-autonomous-life.md).
    # Slow-evolving substrate state — persisted с the soul. `energy` depletes
    # за LLM calls (push at LLMGateway.chat), recovers idle (per-tick в
    # MainLoop.tick). The felt-sense (`felt`, 3-D) is the slow interoceptive
    # baseline `aux` relaxes toward — evidence-driven, emergent timescale
    # (subsumes the old valence AR(1) walk; felt[0] IS valence). energy + felt
    # both modulate baseline_chem via diffusion_dynamics.autonomous_baseline().
    energy: float = 1.0
    # Felt-sense — slow 3-D interoceptive self-model: felt[0] valence, felt[1]
    # agency, felt[2] burnout. `felt_precision` = accumulated evidence (inertia)
    # per axis → the emergent stickiness. See core/felt_sense.py.
    felt: np.ndarray = field(default_factory=lambda: np.zeros(3))
    # Init precision = CLT_MIN_EVIDENCE (existing constant, not a new knob): the
    # substrate starts with prior-level confidence in a neutral feeling, so no
    # single early sample can spike it — inertia then GROWS with experience.
    felt_precision: np.ndarray = field(
        default_factory=lambda: np.full(3, float(CLT_MIN_EVIDENCE))
    )
    # Self-signature — lifetime-cumulative invariant self (core/self_signature.py):
    # the 4-d affective phase-state baddle characteristically occupies. NO decay —
    # the cumulative mean IS the invariant identity («я существую»), distinct from
    # the ~4h-decaying felt-sense (mood). All computed on baddle; the user never
    # enters it. `self_signature_n` = observation count (the running-mean gain).
    self_signature: np.ndarray = field(default_factory=lambda: np.zeros(4))
    self_signature_n: float = 0.0
    # ── Identity settings — `name` (what it answers to) and `self_concept` (a one-line
    # nature). Both are SETTINGS fields: the UI reads and edits them through the config
    # route, and they persist with the soul. Neither enters the language prompt —
    # behaviour comes from the optics and the field, never from a line of text here.
    # The user may rename them (the companion is theirs). Igor 2026-06-10.
    name: str = "baddle"
    self_concept: str = (
        "не ассистент, а непрерывно живущий процесс со своим настроением, ритмами, "
        "любопытством и памятью; язык — твой орган речи, не твоя суть"
    )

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
        """Холодный старт: пустые банки ядер, кора вычитательная, память пустая."""
        memory = PhaseMemory()
        return cls(
            posteriors=make_default_posteriors(),
            phase_dynamics=PhaseDynamics(seed=seed),
            wave_observer=WaveObserver(memory=memory),
            timewaves=TimeWaves(sync_to_now=sync_time_to_now),
            phase_memory=memory,
            cortical_resonator=CorticalResonator(
                seed=seed,
                n_input_channels=cortical_input_width(),   # phonemic ⊕ body ⊕ belief ⊕ motor ⊕ vestibular
            ),
            belief_core=BeliefCore(seed=seed, merge_by="identity"),   # общее ядро держит СЛОВА: то же — тождество набора, не созвучие (09-13)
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
            "cortical_resonator": self.cortical_resonator.to_dict(),
            "belief_core": self.belief_core.to_dict(),
            "locus_coeruleus": self.locus_coeruleus.to_dict(),
            "energy": self.energy,
            "felt": self.felt.tolist(),
            "felt_precision": self.felt_precision.tolist(),
            "self_signature": self.self_signature.tolist(),
            "self_signature_n": float(self.self_signature_n),
            "name": self.name,
            "self_concept": self.self_concept,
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
            cortical_resonator=CorticalResonator.from_dict(d["cortical_resonator"]),
            belief_core=BeliefCore.from_dict(d["belief_core"]),
            locus_coeruleus=LocusCoeruleus.from_dict(d["locus_coeruleus"]),
            energy=float(d["energy"]),
            felt=np.asarray(d["felt"], dtype=float),
            felt_precision=np.asarray(d["felt_precision"], dtype=float),
            self_signature=np.asarray(d["self_signature"], dtype=float),
            self_signature_n=float(d["self_signature_n"]),
            name=str(d["name"]),
            self_concept=str(d["self_concept"]),
        )
