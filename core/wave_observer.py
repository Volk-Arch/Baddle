"""Wave observer — the body's own time in the hippocampus: a past body state resembling this one surfaces (recall), and
the current one is recorded once it has decorrelated from the last recorded (novelty-gated encoding)."""

from __future__ import annotations

import numpy as np

from .phase_memory import PhaseMemory, circular_similarity


# Novelty gate: a snapshot is recorded only once the state has decorrelated from the last recorded one. A cheap
# pre-filter before the merge scan: the real encoding granularity is phase_memory's ACh-modulated merge bar, and this
# bar sits above it, so it only saves work and never changes which marks stay distinct.
ENCODE_SIM_BAR: float = 0.93


class WaveObserver:
    """Recall ⊕ recording on the full body signature (body ⊕ timewaves): the slow clocks are the address."""

    def __init__(self, memory: PhaseMemory | None = None, recall_min_age_seconds: float = 60.0,
                 record_to_memory: bool = True):
        self.memory = memory
        self.recall_min_age_seconds = recall_min_age_seconds
        self.record_to_memory = record_to_memory
        # last snapshot written to memory — the novelty gate's reference; not saved
        self._last_recorded_phases: np.ndarray | None = None

    def observe(self, phases: np.ndarray, ts: float, ach: float | None = None) -> None:
        """`phases` — the full signature (body ⊕ timewaves). Recall before recording, so the state cannot match itself;
        `retrieve` strengthens what surfaced (`replay_boost`). Then the state is recorded if it passes the novelty gate."""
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
