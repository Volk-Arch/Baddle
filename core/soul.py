"""Substrate soul file — the one dict that persists across sessions (slow-learned params): posterior banks, the body's
clock, phase memory, belief core and the name. The state vector is not persisted — it re-settles each moment. The
runtime bundle carries this dict under «soul».
"""

from __future__ import annotations

from dataclasses import dataclass

from .belief_core import BeliefCore
from .phase_memory import PhaseMemory
from .posteriors import make_default_posteriors
from .suppression_posterior import SuppressionPosterior
from .timewaves import TimeWaves


SOUL_VERSION = "0.12"  # bump when the soul's organs change: another version is refused (`from_dict`)


@dataclass
class Substrate:
    """Все substrate structural params — single source of truth для soul file."""

    posteriors: dict[str, SuppressionPosterior]
    timewaves: TimeWaves
    phase_memory: PhaseMemory
    belief_core: BeliefCore          # wave neocortex — relational/causal attractor memory
    # `name` — what it answers to: a settings field (the UI edits it through the config route; the user may rename it)
    name: str = "baddle"

    @classmethod
    def fresh(
        cls,
        seed: int = 42,
        sync_time_to_now: bool = False,
    ) -> "Substrate":
        """Холодный старт: пустые банки ядер, память пустая."""
        return cls(
            posteriors=make_default_posteriors(),
            timewaves=TimeWaves(sync_to_now=sync_time_to_now),
            phase_memory=PhaseMemory(),
            belief_core=BeliefCore(seed=seed, merge_by="identity"),   # общее ядро держит слова: «то же» — тождество набора, не созвучие
        )

    def to_dict(self) -> dict:
        return {
            "version": SOUL_VERSION,
            "posteriors": {name: p.to_dict() for name, p in self.posteriors.items()},
            "timewaves": self.timewaves.to_dict(),
            "phase_memory": self.phase_memory.to_dict(),
            "belief_core": self.belief_core.to_dict(),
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
        return cls(
            posteriors={name: SuppressionPosterior.from_dict(p) for name, p in d["posteriors"].items()},
            timewaves=TimeWaves.from_dict(d["timewaves"]),
            phase_memory=PhaseMemory.from_dict(d["phase_memory"]),
            belief_core=BeliefCore.from_dict(d["belief_core"]),
            name=str(d["name"]),
        )
