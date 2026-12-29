"""Медленное состояние дома, что переживает сон: единый 10D кристалл `ZeroCore`."""
from __future__ import annotations

from dataclasses import dataclass

from memory.zero import ZeroCore


@dataclass
class Substrate:
    core: ZeroCore
    name: str = "Baddle"

    @classmethod
    def fresh(cls, seed: int = 42, n: int | None = None, k: int | None = None) -> "Substrate":
        kwargs = {"seed": int(seed)}
        if n is not None:
            kwargs["n"] = int(n)
        if k is not None:
            kwargs["k"] = int(k)
        return cls(core=ZeroCore(**kwargs))

    def to_dict(self) -> dict:
        return {"name": self.name, "zero_core": self.core.to_dict()}

    @classmethod
    def from_dict(cls, d: dict) -> "Substrate":
        return cls(core=ZeroCore.from_dict(d["zero_core"]), name=str(d["name"]) if "name" in d else "Baddle")
