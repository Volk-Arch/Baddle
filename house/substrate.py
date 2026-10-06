"""Substrate soul — slow state persisted across sessions (bundle key «soul»); the state vector is not persisted, it
re-settles each moment."""

from __future__ import annotations

from dataclasses import dataclass

from memory.field import BeliefCore
from memory.hippocampus import Hippocampus
from chem.posterior import cold_bank
from chem.posterior import SuppressionPosterior
from chem.day import TimeWaves


@dataclass
class Substrate:
    posteriors: dict[str, SuppressionPosterior]
    timewaves: TimeWaves
    hippocampus: Hippocampus
    belief_core: BeliefCore
    name: str = "baddle"

    @classmethod
    def fresh(
        cls,
        seed: int = 42,
        sync_time_to_now: bool = False,
    ) -> "Substrate":
        return cls(
            posteriors=cold_bank(),
            timewaves=TimeWaves(sync_to_now=sync_time_to_now),
            hippocampus=Hippocampus(),
            belief_core=BeliefCore(seed=seed),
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
        return cls(
            posteriors={name: SuppressionPosterior.from_dict(p) for name, p in d["posteriors"].items()},
            timewaves=TimeWaves.from_dict(d["timewaves"]),
            hippocampus=Hippocampus.from_dict(d["hippocampus"]),
            belief_core=BeliefCore.from_dict(d["belief_core"]),
            name=str(d["name"]),
        )
