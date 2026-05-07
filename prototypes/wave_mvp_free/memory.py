"""memory.py — phase-state memory + circular similarity recall.

В parametric `wave_mvp` память хранится как (state_before, action, state_after,
time_phase) tuples с cosine similarity recall.

Здесь храним snapshot phases каждого word event. Recall через circular
similarity: 1 - |⟨exp(i·(probe_phases - stored_phases))⟩|. Это natural
distance metric на multi-dim phase space.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass
class MemoryEntry:
    word: str
    phases_snapshot: np.ndarray
    coherence: float
    distinctness: float
    tick: int


class PhaseMemory:
    """Append-only phase snapshots с circular-similarity recall."""

    def __init__(self):
        self.entries: list[MemoryEntry] = []

    def add(self, word: str, phases: np.ndarray, coherence: float,
            distinctness: float, tick: int) -> None:
        self.entries.append(MemoryEntry(
            word=word,
            phases_snapshot=phases.copy(),
            coherence=coherence,
            distinctness=distinctness,
            tick=tick,
        ))

    def __len__(self) -> int:
        return len(self.entries)

    def reset(self) -> None:
        self.entries.clear()

    @staticmethod
    def circular_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """1 - |⟨e^i·(a-b)⟩| ∈ [0, 1]. 1 = perfectly aligned phase pattern."""
        if a.shape != b.shape or len(a) == 0:
            return 0.0
        diff = a - b
        return float(np.abs(np.exp(1j * diff).mean()))

    def recall(self, probe_phases: np.ndarray, top_k: int = 3) -> list[tuple[float, MemoryEntry]]:
        """Top-k entries ranked by circular similarity к probe."""
        if not self.entries:
            return []
        scored = [
            (self.circular_similarity(probe_phases, e.phases_snapshot), e)
            for e in self.entries
        ]
        scored.sort(key=lambda x: -x[0])
        return scored[:top_k]

    def replay(self) -> list[str]:
        """Chronological list of stored words."""
        return [e.word for e in self.entries]

    def reverse_recall(self, final_phases: np.ndarray, n_steps: int = 10) -> list[tuple[str, float, int]]:
        """Walk backwards: greedily pick most similar к final, then к its neighborhood.

        Без stored (before, after) pairs — approximation: top-N similar,
        sorted chronologically. Не perfect chain reconstruction.
        """
        if not self.entries:
            return []
        scored = [
            (self.circular_similarity(final_phases, e.phases_snapshot), e)
            for e in self.entries
        ]
        scored.sort(key=lambda x: -x[0])
        top = scored[:n_steps]
        # Sort chronologically
        top.sort(key=lambda x: x[1].tick)
        return [(e.word, sim, e.tick) for sim, e in top]
