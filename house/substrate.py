"""Substrate soul file — the one dict that persists across sessions (slow-learned params): posterior banks, the body's
clock, the hippocampus, belief core and the name. The state vector is not persisted — it re-settles each moment. The
runtime bundle carries this dict under «soul».
"""

from __future__ import annotations

from dataclasses import dataclass

from memory.field import BeliefCore
from memory.hippocampus import Hippocampus
from chem.posterior import cold_bank
from chem.posterior import SuppressionPosterior
from chem.day import TimeWaves


@dataclass
class Substrate:
    """Все substrate structural params — single source of truth для soul file."""

    posteriors: dict[str, SuppressionPosterior]
    timewaves: TimeWaves
    hippocampus: Hippocampus         # индекс прожитого — эпизоды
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
            posteriors=cold_bank(),
            timewaves=TimeWaves(sync_to_now=sync_time_to_now),
            hippocampus=Hippocampus(),
            belief_core=BeliefCore(seed=seed),   # поле мысли: узлы волнами, «тот же чанк» — тождество набора, не созвучие
        )

    def to_dict(self) -> dict:
        return {
            "posteriors": {name: p.to_dict() for name, p in self.posteriors.items()},
            "timewaves": self.timewaves.to_dict(),
            "hippocampus": self.hippocampus.to_dict(),
            "belief_core": self.belief_core.to_dict(),
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Substrate":
        """Душа из связки; связку другой версии отказывают ворота связки (`house.bundle_io.BUNDLE_VERSION`)."""
        return cls(
            posteriors={name: SuppressionPosterior.from_dict(p) for name, p in d["posteriors"].items()},
            timewaves=TimeWaves.from_dict(d["timewaves"]),
            hippocampus=Hippocampus.from_dict(d["hippocampus"]),
            belief_core=BeliefCore.from_dict(d["belief_core"]),
            name=str(d["name"]),
        )
