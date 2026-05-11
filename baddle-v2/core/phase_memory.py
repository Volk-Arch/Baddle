"""PhaseMemory — Hopfield-style content-addressable phase snapshots.

Each snapshot: (phases, ts, context). Retrieval via cosine на (cos, sin) pair
representation (continuous similarity respecting phase periodicity).

Used by wave observer для 'recall' events когда current pattern matches past.
См. ../../docs/target-architecture.md § Layer 1 View B.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class PhaseSnapshot:
    """One stored phase pattern + temporal + contextual metadata."""
    phases: np.ndarray
    ts: float
    context: dict[str, Any] = field(default_factory=dict)


class PhaseMemory:
    """Bounded snapshot store с similarity retrieval.

    Similarity = cosine на (cos(φ), sin(φ)) pair representation — handles
    phase periodicity (φ и φ+2π yield identical similarity).
    """

    def __init__(self, max_size: int = 1000):
        self.max_size = max_size
        self._snapshots: deque[PhaseSnapshot] = deque(maxlen=max_size)

    def add(
        self,
        phases: np.ndarray,
        ts: float,
        context: dict[str, Any] | None = None,
    ) -> None:
        """Append snapshot. Bounded by max_size (oldest evicted)."""
        self._snapshots.append(PhaseSnapshot(
            phases=np.asarray(phases, dtype=float).copy(),
            ts=float(ts),
            context=dict(context or {}),
        ))

    def retrieve(
        self,
        query_phases: np.ndarray,
        top_k: int = 5,
        min_similarity: float = 0.7,
        min_age_seconds: float | None = None,
        now: float | None = None,
    ) -> list[tuple[int, float, PhaseSnapshot]]:
        """Phase coherence retrieval. Returns sorted (idx, sim, snap) desc.

        Args:
            query_phases: current phase vector
            top_k: max results
            min_similarity: cutoff
            min_age_seconds: skip snapshots newer than this (avoid recalling
                «just now»)
            now: timestamp для age filter
        """
        if not self._snapshots:
            return []
        q = np.asarray(query_phases, dtype=float)
        q_repr = np.concatenate([np.cos(q), np.sin(q)])
        q_norm = float(np.linalg.norm(q_repr))
        if q_norm == 0:
            return []

        results: list[tuple[int, float, PhaseSnapshot]] = []
        for idx, snap in enumerate(self._snapshots):
            if min_age_seconds is not None and now is not None:
                if now - snap.ts < min_age_seconds:
                    continue
            s = snap.phases
            if s.shape != q.shape:
                continue
            s_repr = np.concatenate([np.cos(s), np.sin(s)])
            s_norm = float(np.linalg.norm(s_repr))
            if s_norm == 0:
                continue
            sim = float(np.dot(q_repr, s_repr) / (q_norm * s_norm))
            if sim >= min_similarity:
                results.append((idx, sim, snap))
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def clear(self) -> None:
        self._snapshots.clear()

    def __len__(self) -> int:
        return len(self._snapshots)

    def to_dict(self) -> dict:
        return {
            "max_size": self.max_size,
            "snapshots": [
                {
                    "phases": s.phases.tolist(),
                    "ts": s.ts,
                    "context": dict(s.context),
                }
                for s in self._snapshots
            ],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "PhaseMemory":
        max_size = int(d.get("max_size", 1000))
        instance = cls(max_size=max_size)
        for s_d in d.get("snapshots", []):
            instance._snapshots.append(PhaseSnapshot(
                phases=np.asarray(s_d.get("phases", []), dtype=float),
                ts=float(s_d.get("ts", 0.0)),
                context=dict(s_d.get("context", {})),
            ))
        return instance
