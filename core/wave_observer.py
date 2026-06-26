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

    - dissonance: coherence COLLAPSES a substrate-relative amount below its own recent mean
    - focus: coherence HOLDS a substrate-relative amount above its own recent mean for N ticks
    - recall: current phase pattern matches past snapshot (min_age gate)

    focus/dissonance run over `coherence_phases` (the cortical field — «has a thought settled»),
    substrate-RELATIVE to that field's own recent baseline (mean ± kσ), never a magic floor — see
    observe().
    """

    def __init__(
        self,
        dissonance_k: float = 1.5,
        focus_k: float = 1.0,
        focus_persist_count: int = 3,
        window_size: int = 10,
        memory: PhaseMemory | None = None,
        recall_min_age_seconds: float = 60.0,
        record_to_memory: bool = True,
    ):
        self.dissonance_k = dissonance_k       # dissonance = coh drops kσ below its own mean
        self.focus_k = focus_k                 # focus = coh holds kσ above its own mean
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
        coherence_phases: np.ndarray | None = None,
    ) -> list[WaveEvent]:
        """Compute coherence; emit events on threshold crossings + memory match.

        `phases` is the FULL signature (body + timewaves) — used for the time-addressed
        recall + snapshot (the slow clocks ARE the address). `coherence_phases`, when given, is
        what focus/dissonance coherence is computed over: the CORTICAL field (the 64-unit semantic
        resonator — «has a thought settled»). Two reasons it's separate: (1) body+timewaves is a
        noisy physiological rhythm (different-period clocks, always scattered) — the wrong wave for
        a COGNITIVE focus, and it buried focus live (0/150); (2) the cortical field is steadier
        (probe two_focuses) and IS the «thought» signal. Falls back to `phases` when not given
        (isolated tests)."""
        coh = kuramoto_order_parameter(
            phases if coherence_phases is None else coherence_phases)
        events: list[WaveEvent] = []

        # Focus / dissonance are SUBSTRATE-RELATIVE — a peak / collapse of coherence vs the
        # substrate's OWN recent baseline (mean ± kσ over the window), not a magic floor. The
        # cortical field sits at its own operating point (mean ≈ 0.55, never near an absolute
        # 0.85); what marks a thought SETTLING (focus) or DISSOLVING (dissonance) is coherence
        # standing out from THAT baseline. Per memory `substrate_relative_threshold`.
        if len(self._coh_history) >= self.window_size:
            arr = np.asarray(self._coh_history[-2 * self.window_size:], dtype=float)
            m = float(arr.mean())
            s = float(arr.std())
            if s > 1e-6:
                # Dissonance — coherence collapses kσ below its own recent mean
                if coh < m - self.dissonance_k * s:
                    events.append(WaveEvent(
                        kind="dissonance", ts=ts, coherence=coh,
                        context={"drop": coh - m, **(ctx or {})}))
                # Focus — coherence HOLDS kσ above its own recent mean for N ticks
                if coh > m + self.focus_k * s:
                    self._consecutive_focus += 1
                    if self._consecutive_focus == self.focus_persist_count:
                        events.append(WaveEvent(
                            kind="focus", ts=ts, coherence=coh, context=ctx or {}))
                else:
                    self._consecutive_focus = 0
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
            "dissonance_k": self.dissonance_k,
            "focus_k": self.focus_k,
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
            dissonance_k=float(d.get("dissonance_k", 1.5)),
            focus_k=float(d.get("focus_k", 1.0)),
            focus_persist_count=int(d.get("focus_persist_count", 3)),
            window_size=int(d.get("window_size", 10)),
            memory=memory,
            recall_min_age_seconds=float(d.get("recall_min_age_seconds", 60.0)),
            record_to_memory=bool(d.get("record_to_memory", True)),
        )
        # Operating state — re-init empty, не restore.
        instance._coh_history = []
        instance._consecutive_focus = 0
        return instance
