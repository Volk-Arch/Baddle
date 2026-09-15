"""Wave observer — the body's own time in the hippocampus: a past body state resembling this one surfaces (recall), and
the current one is recorded once it has decorrelated from the last recorded (novelty-gated encoding).

⊗ 09-15: focus / dissonance (the belief field's coherence kσ over its own window of N ticks, `focus_persist_count` ticks
in a row) and the event list went — their last reader was the listening turn; the bout of thought settles by itself
(`Runtime._bout_tick`), and a recall acts by strengthening what surfaced, not by an event nobody reads.
"""

from __future__ import annotations

import numpy as np

from .phase_memory import PhaseMemory, circular_similarity


# Encoding density follows novelty (the DA / event-boundary mechanism — context
# shifts → denser encoding → richer, «longer» retrospective memory): the observer
# records a snapshot only once the wave state has decorrelated from the last one it
# stored. This bar is a cheap perf PRE-FILTER — it skips obvious near-dups before the
# merge scan; the REAL encoding granularity is phase_memory's merge bar, which is
# ACh-modulated (см. phase_memory._ENCODE_ACH_GAIN — the Hasselmo encoding gate). Kept
# above the merge so it only cuts work, never the distinct-mark outcome.
ENCODE_SIM_BAR: float = 0.93


class WaveObserver:
    """Recall ⊕ recording on the full body signature (body ⊕ timewaves) — the slow clocks ARE the address."""

    def __init__(self, memory: PhaseMemory | None = None, recall_min_age_seconds: float = 60.0,
                 record_to_memory: bool = True):
        self.memory = memory
        self.recall_min_age_seconds = recall_min_age_seconds
        self.record_to_memory = record_to_memory
        # Last snapshot actually written к memory — novelty-gated recording
        # compares against it (см. ENCODE_SIM_BAR). Transient (rebuilds on run).
        self._last_recorded_phases: np.ndarray | None = None

    def observe(self, phases: np.ndarray, ts: float, ach: float | None = None) -> None:
        """`phases` — the FULL signature (body ⊕ timewaves). Recall FIRST (read before write — no self-match): the
        resembling past state surfaces, and `retrieve` strengthens it (`replay_boost` — live recall consolidates like REM
        replay, Hebbian use-it-or-lose-it); then the current state is recorded if it has decorrelated from the last."""
        if self.memory is not None and len(self.memory) > 0:
            self.memory.retrieve(phases, top_k=1, min_age_seconds=self.recall_min_age_seconds, now=ts)
        if self.memory is not None and self.record_to_memory:
            if (self._last_recorded_phases is None
                    or circular_similarity(phases, self._last_recorded_phases) < ENCODE_SIM_BAR):
                self.memory.add(phases, ts, None, ach=ach)
                self._last_recorded_phases = np.asarray(phases, dtype=float).copy()

    def to_dict(self) -> dict:
        return {"recall_min_age_seconds": self.recall_min_age_seconds, "record_to_memory": self.record_to_memory}

    @classmethod
    def from_dict(cls, d: dict, memory: PhaseMemory | None = None) -> "WaveObserver":
        """Restore the config; the operating state re-inits (the substrate re-settles after load)."""
        return cls(memory=memory, recall_min_age_seconds=float(d["recall_min_age_seconds"]),
                   record_to_memory=bool(d["record_to_memory"]))
