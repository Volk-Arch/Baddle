"""memory.py — phase-state memory + circular similarity recall.

Stores phase snapshots of resonator state at significant moments. Recall
через circular similarity: 1 - |⟨exp(i·(probe_phases - stored_phases))⟩|.

MemoryEntry поддерживает arbitrary kinds (word / event / pattern / insight /
state) с metadata dict. Это позволяет PhaseMemory replace state_graph.py
для most use cases (Phase 2 migration).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class MemoryEntry:
    """Single memory snapshot.

    `kind`: discriminates entry types. Built-in conventions:
        'word'     — text word event (default, default StreamingPhaseAdapter)
        'event'    — system event (emission, decision moment)
        'pattern'  — recognized recurring pattern
        'insight'  — synthesized observation
        'state'    — periodic state snapshot
        Custom kinds — application-defined.

    `metadata`: arbitrary application-specific tags / values. Examples:
        {'modality': 'text', 'lang': 'ru'}
        {'emission_kind': 'focus', 'note': '...'}
        {'rpe': 0.5, 'user_feedback': 'accepted'}
    """
    word: str
    phases_snapshot: np.ndarray
    coherence: float
    distinctness: float
    tick: int
    kind: str = 'word'
    metadata: dict = field(default_factory=dict)


class PhaseMemory:
    """Append-only phase snapshots с circular-similarity recall.

    Optional FIFO eviction через `max_entries` — каждая entry stored
    с ~600-800 bytes (phases array + word + metadata). Default 50000
    держит ~30-40MB cap (~3-6 months of typical use). High-value kinds
    (`consolidation`, `feedback`, `event`) preserved дольше через
    kind-aware eviction policy: drops oldest 'word' entries first.
    """

    DEFAULT_MAX_ENTRIES = 50_000  # ~30-40MB cap, ~3-6mo typical use
    KIND_PRIORITY = {  # higher = preserved longer (last to be evicted)
        'consolidation':   3,
        'feedback':        2,
        'thinking_action': 2,
        'event':           1,
        'word':            0,
    }

    def __init__(self, max_entries: Optional[int] = None):
        self.entries: list[MemoryEntry] = []
        self.max_entries = (max_entries if max_entries is not None
                              else self.DEFAULT_MAX_ENTRIES)

    def add(self, word: str, phases: np.ndarray, coherence: float,
            distinctness: float, tick: int,
            kind: str = 'word',
            metadata: Optional[dict] = None) -> None:
        self.entries.append(MemoryEntry(
            word=word,
            phases_snapshot=phases.copy(),
            coherence=coherence,
            distinctness=distinctness,
            tick=tick,
            kind=kind,
            metadata=dict(metadata) if metadata else {},
        ))
        # FIFO eviction если capped — kind-aware (drop low-priority first)
        if self.max_entries and len(self.entries) > self.max_entries:
            self._evict_oldest_low_priority()

    def _evict_oldest_low_priority(self) -> None:
        """Drop oldest entry с lowest kind priority. Preserves high-value
        kinds (consolidation, feedback) дольше при cap pressure.
        """
        if not self.entries:
            return
        # Find lowest-priority candidates (oldest first)
        min_priority = min(self.KIND_PRIORITY.get(e.kind, 0) for e in self.entries)
        for i, e in enumerate(self.entries):
            if self.KIND_PRIORITY.get(e.kind, 0) == min_priority:
                del self.entries[i]
                return
        # Fallback (no priority match somehow) — drop oldest unconditional
        del self.entries[0]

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

    def recall(self, probe_phases: np.ndarray, top_k: int = 3,
               kind: Optional[str] = None) -> list[tuple[float, MemoryEntry]]:
        """Top-k entries ranked by circular similarity к probe.

        kind: optional filter — recall только entries с matching kind.
        """
        if not self.entries:
            return []
        candidates = (e for e in self.entries
                      if kind is None or e.kind == kind)
        scored = [
            (self.circular_similarity(probe_phases, e.phases_snapshot), e)
            for e in candidates
        ]
        scored.sort(key=lambda x: -x[0])
        return scored[:top_k]

    def recall_by_metadata(self, key: str, value, top_k: int = 10) -> list[MemoryEntry]:
        """Filter entries by metadata key/value match. Returns chronological."""
        return [e for e in self.entries if e.metadata.get(key) == value][:top_k]

    def filter_by_kind(self, kind: str) -> list[MemoryEntry]:
        """All entries matching kind, chronological."""
        return [e for e in self.entries if e.kind == kind]

    def replay(self, kind: Optional[str] = None) -> list[str]:
        """Chronological list of stored words (optionally filtered by kind)."""
        candidates = (self.entries if kind is None
                      else (e for e in self.entries if e.kind == kind))
        return [e.word for e in candidates]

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

    # ── Persistence ──────────────────────────────────────────────────────

    def save_state(self) -> dict:
        """Snapshot для persistence: phases array + meta list."""
        if not self.entries:
            return {
                'phases_snapshots': np.zeros((0, 0), dtype=np.float64),
                'meta': [],
            }
        n_entries = len(self.entries)
        n_units = self.entries[0].phases_snapshot.shape[0]
        phases_arr = np.zeros((n_entries, n_units), dtype=np.float64)
        meta = []
        for i, e in enumerate(self.entries):
            phases_arr[i] = e.phases_snapshot
            meta.append({
                'word': e.word,
                'coherence': float(e.coherence),
                'distinctness': float(e.distinctness),
                'tick': int(e.tick),
                'kind': e.kind,
                'metadata': dict(e.metadata),
            })
        return {'phases_snapshots': phases_arr, 'meta': meta}

    def load_state(self, state: dict) -> None:
        """Restore entries от save_state output."""
        self.entries.clear()
        meta = state.get('meta', [])
        if not meta:
            return
        phases_arr = np.asarray(state['phases_snapshots'])
        for i, m in enumerate(meta):
            self.entries.append(MemoryEntry(
                word=str(m['word']),
                phases_snapshot=phases_arr[i].copy(),
                coherence=float(m['coherence']),
                distinctness=float(m['distinctness']),
                tick=int(m['tick']),
                kind=str(m.get('kind', 'word')),  # backward compat — old saves без kind
                metadata=dict(m.get('metadata', {})),
            ))
