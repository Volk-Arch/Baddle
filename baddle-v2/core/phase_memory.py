"""PhaseMemory — Hopfield-style content-addressable phase snapshots.

Each snapshot: (phases, ts, context). Retrieval via V1 circular similarity =
|⟨e^i·(a-b)⟩| — Kuramoto order parameter of phase differences. Equivalent
к coherence of mismatch field: 1.0 = phases perfectly aligned mod 2π, 0.0 =
uniformly distributed differences.

Used by wave observer для 'recall' events когда current pattern matches past.
См. ../../docs/target-architecture.md § Layer 1 View B,
v1/src/wave_engine/memory.py:circular_similarity (lines 105-111).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class PhaseSnapshot:
    """One stored phase pattern + temporal + contextual metadata."""
    phases: np.ndarray
    ts: float
    context: dict[str, Any] = field(default_factory=dict)


def circular_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """V1 circular similarity = |⟨e^i·(a-b)⟩| ∈ [0, 1].

    1.0 = perfectly aligned phase pattern (all differences ≡ 0 mod 2π).
    0.0 = phase differences uniformly distributed (no coherence).

    Equivalent к Kuramoto order parameter computed on `a - b`. Respects
    phase periodicity (φ и φ+2π yield identical similarity).

    См. v1/src/wave_engine/memory.py:circular_similarity.
    """
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    if a_arr.shape != b_arr.shape or a_arr.size == 0:
        return 0.0
    diff = a_arr - b_arr
    return float(np.abs(np.exp(1j * diff).mean()))


class PhaseMemory:
    """Bounded snapshot store с circular-similarity retrieval (V1 math).

    Similarity = |⟨e^i·(a-b)⟩| (Kuramoto order parameter of phase diffs).
    Handles phase periodicity natively (φ и φ+2π identical), не требует
    cos+sin lifting.
    """

    def __init__(self, max_size: int = 10000):
        self.max_size = max_size
        # Backed by list (was deque) — нужно priority eviction. Auto-observer
        # snapshots (no context.text) flood; text-bound entries rare и
        # valuable. При full memory evict oldest non-text-bound first;
        # text-bound only evicted когда ВСЕ entries text-bound. Без этого
        # 10К deque заполнялся observer noise, text terms вытеснены FIFO.
        self._snapshots: list[PhaseSnapshot] = []

    def add(
        self,
        phases: np.ndarray,
        ts: float,
        context: dict[str, Any] | None = None,
    ) -> None:
        """Append snapshot. Bounded by max_size с priority eviction —
        text-bound entries (context.text non-empty) protected. Eviction
        order: oldest non-text-bound first, only oldest text-bound after."""
        snap = PhaseSnapshot(
            phases=np.asarray(phases, dtype=float).copy(),
            ts=float(ts),
            context=dict(context or {}),
        )
        if len(self._snapshots) < self.max_size:
            self._snapshots.append(snap)
            return
        # At capacity — find oldest non-text-bound к evict
        for i in range(len(self._snapshots)):
            s_ctx = self._snapshots[i].context or {}
            if not s_ctx.get("text"):
                del self._snapshots[i]
                self._snapshots.append(snap)
                return
        # All entries text-bound — evict oldest one (FIFO fallback)
        del self._snapshots[0]
        self._snapshots.append(snap)

    def retrieve(
        self,
        query_phases: np.ndarray,
        top_k: int = 5,
        min_similarity: float = 0.7,
        min_age_seconds: float | None = None,
        now: float | None = None,
    ) -> list[tuple[int, float, PhaseSnapshot]]:
        """V1 circular-similarity retrieval. Returns sorted (idx, sim, snap) desc.

        Args:
            query_phases: current phase vector
            top_k: max results
            min_similarity: cutoff (V1 circular_similarity range [0, 1])
            min_age_seconds: skip snapshots newer than this (avoid recalling
                «just now»)
            now: timestamp для age filter
        """
        if not self._snapshots:
            return []
        q = np.asarray(query_phases, dtype=float)
        if q.size == 0:
            return []

        results: list[tuple[int, float, PhaseSnapshot]] = []
        for idx, snap in enumerate(self._snapshots):
            if min_age_seconds is not None and now is not None:
                if now - snap.ts < min_age_seconds:
                    continue
            s = snap.phases
            if s.shape != q.shape:
                continue
            sim = circular_similarity(q, s)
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
        # Migrate older bundles forward — never shrink below current default.
        # Older saves stored max_size=1000; raising default к 10000 should
        # apply ко всем loaded substrates тоже, иначе hydrated runtime stuck
        # на старом cap.
        saved = int(d.get("max_size", 10000))
        max_size = max(saved, 10000)
        instance = cls(max_size=max_size)
        for s_d in d.get("snapshots", []):
            instance._snapshots.append(PhaseSnapshot(
                phases=np.asarray(s_d.get("phases", []), dtype=float),
                ts=float(s_d.get("ts", 0.0)),
                context=dict(s_d.get("context", {})),
            ))
        return instance
