"""Медленное состояние дома, что переживает сон (ключ связки «soul»): среда мысли, гиппокамп, имя."""

from __future__ import annotations

from dataclasses import dataclass

from memory.field import BeliefCore
from memory.hippocampus import Hippocampus


@dataclass
class Substrate:
    hippocampus: Hippocampus
    belief_core: BeliefCore
    name: str = "baddle"

    @classmethod
    def fresh(cls, seed: int = 42) -> "Substrate":
        return cls(hippocampus=Hippocampus(), belief_core=BeliefCore(seed=seed))

    def to_dict(self) -> dict:
        return {"hippocampus": self.hippocampus.to_dict(), "belief_core": self.belief_core.to_dict(), "name": self.name}

    @classmethod
    def from_dict(cls, d: dict) -> "Substrate":
        return cls(hippocampus=Hippocampus.from_dict(d["hippocampus"]), belief_core=BeliefCore.from_dict(d["belief_core"]),
                   name=str(d["name"]))
