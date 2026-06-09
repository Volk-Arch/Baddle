"""Wave observer — detects phase events от substrate dynamics.

Reads phase channels, computes coherence, emits 3 event kinds:
- dissonance — sudden coherence drop (channels conflict)
- focus — sustained high coherence (phase lock achieved)
- recall — past pattern surfaced (через PhaseMemory similarity retrieval)

См. ../../docs/target-architecture.md § Layer 1 View B / § Layer 3c.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .phase_dynamics import kuramoto_order_parameter
from .phase_memory import PhaseMemory, circular_similarity


@dataclass
class WaveEvent:
    """Event emitted by wave observer."""
    kind: str  # "dissonance" | "focus" | "recall"
    ts: float
    coherence: float
    context: dict = field(default_factory=dict)


# Encoding density follows novelty (the DA / event-boundary mechanism — context
# shifts → denser encoding → richer, «longer» retrospective memory): the observer
# records a snapshot only once the wave state has decorrelated from the last one it
# stored. This bar is a cheap perf PRE-FILTER — it skips obvious near-dups before the
# O(n) merge scan; the REAL encoding granularity is phase_memory's merge bar, which is
# ACh-modulated (см. phase_memory._ENCODE_ACH_GAIN — the Hasselmo encoding gate). Kept
# above the merge so it only cuts work, never the distinct-mark outcome.
ENCODE_SIM_BAR: float = 0.93


class WaveObserver:
    """Tracks coherence trajectory + phase memory; emits events.

    - dissonance: coherence drop > threshold over window
    - focus: coherence sustained > threshold for N ticks
    - recall: current phase pattern matches past snapshot (min_age gate)
    """

    def __init__(
        self,
        dissonance_drop_threshold: float = 0.3,
        focus_threshold: float = 0.85,
        focus_persist_count: int = 5,
        window_size: int = 10,
        memory: PhaseMemory | None = None,
        recall_min_age_seconds: float = 60.0,
        record_to_memory: bool = True,
    ):
        self.dissonance_drop_threshold = dissonance_drop_threshold
        self.focus_threshold = focus_threshold
        self.focus_persist_count = focus_persist_count
        self.window_size = window_size
        self.memory = memory
        self.recall_min_age_seconds = recall_min_age_seconds
        self.record_to_memory = record_to_memory
        self._coh_history: list[float] = []
        self._consecutive_focus: int = 0
        # Last snapshot actually written к memory — novelty-gated recording
        # compares against it (см. ENCODE_SIM_BAR). Transient (rebuilds on run).
        self._last_recorded_phases: np.ndarray | None = None

    def observe(
        self,
        phases: np.ndarray,
        ts: float,
        ctx: dict | None = None,
        ach: float | None = None,
    ) -> list[WaveEvent]:
        """Compute coherence; emit events on threshold crossings + memory match."""
        coh = kuramoto_order_parameter(phases)
        events: list[WaveEvent] = []

        # Dissonance — coherence drop over window
        if len(self._coh_history) >= self.window_size:
            coh_prev = self._coh_history[-self.window_size]
            if coh - coh_prev < -self.dissonance_drop_threshold:
                events.append(WaveEvent(
                    kind="dissonance",
                    ts=ts,
                    coherence=coh,
                    context={"drop": coh - coh_prev, **(ctx or {})},
                ))

        # Focus — sustained high coherence
        if coh > self.focus_threshold:
            self._consecutive_focus += 1
            if self._consecutive_focus == self.focus_persist_count:
                events.append(WaveEvent(
                    kind="focus",
                    ts=ts,
                    coherence=coh,
                    context=ctx or {},
                ))
        else:
            self._consecutive_focus = 0

        # Recall — query PhaseMemory ДО recording (avoid self-match).
        # Adaptive substrate-relative cutoff inside retrieve.
        if self.memory is not None and len(self.memory) > 0:
            # `retrieve` applies `replay_boost=0.1` к each hit's `snap.weight`
            # by default — Hebbian «use-it-or-lose-it» закрывается здесь без
            # extra mechanism: live recall strengthens just like REM replay.
            # См. PhaseMemory.retrieve docstring (`replay_boost` arg).
            similar = self.memory.retrieve(
                phases,
                top_k=1,
                min_age_seconds=self.recall_min_age_seconds,
                now=ts,
            )
            if similar:
                _idx, sim, snap = similar[0]
                events.append(WaveEvent(
                    kind="recall",
                    ts=ts,
                    coherence=coh,
                    context={
                        "similarity": sim,
                        "recalled_ts": snap.ts,
                        "recalled_context": dict(snap.context),
                        **(ctx or {}),
                    },
                ))

        # Record current snapshot (after recall check) — ENCODE_SIM_BAR is a cheap
        # perf PRE-FILTER (skip obvious near-dups before the O(n) merge scan); the real
        # encoding GRANULARITY is phase_memory's merge bar, ACh-modulated (the Hasselmo
        # encoding gate — passed through as `ach`). Density follows novelty
        # (decorrelation) × encoding mode (ACh): high ACh → merge less → denser.
        if self.memory is not None and self.record_to_memory:
            if (self._last_recorded_phases is None
                    or circular_similarity(phases, self._last_recorded_phases)
                    < ENCODE_SIM_BAR):
                self.memory.add(phases, ts, ctx, ach=ach)
                self._last_recorded_phases = np.asarray(phases, dtype=float).copy()

        # Update coh history
        self._coh_history.append(coh)
        if len(self._coh_history) > self.window_size * 2:
            self._coh_history.pop(0)

        return events

    def to_dict(self) -> dict:
        return {
            "dissonance_drop_threshold": self.dissonance_drop_threshold,
            "focus_threshold": self.focus_threshold,
            "focus_persist_count": self.focus_persist_count,
            "window_size": self.window_size,
            "recall_min_age_seconds": self.recall_min_age_seconds,
            "record_to_memory": self.record_to_memory,
            "_coh_history": list(self._coh_history),
            "_consecutive_focus": self._consecutive_focus,
        }

    @classmethod
    def from_dict(cls, d: dict, memory: PhaseMemory | None = None) -> "WaveObserver":
        """Restore from saved dict — load thresholds / config, **re-init
        operating state**.

        Paradigm rule: «State не persisted — substrate re-settles в
        landscape after load». `_coh_history` (recent coherence trace)
        и `_consecutive_focus` (sustained-focus counter) are operating
        state — they rebuild от ticks. Saved values ignored even though
        to_dict still records them (backward-compat). См. memory
        `project_wave_persistence_violation_20260515`.
        """
        instance = cls(
            dissonance_drop_threshold=float(d.get("dissonance_drop_threshold", 0.3)),
            focus_threshold=float(d.get("focus_threshold", 0.85)),
            focus_persist_count=int(d.get("focus_persist_count", 5)),
            window_size=int(d.get("window_size", 10)),
            memory=memory,
            recall_min_age_seconds=float(d.get("recall_min_age_seconds", 60.0)),
            record_to_memory=bool(d.get("record_to_memory", True)),
        )
        # Operating state — re-init empty, не restore.
        instance._coh_history = []
        instance._consecutive_focus = 0
        return instance
