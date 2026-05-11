"""Wave observer — detects phase events from substrate dynamics.

Reads phase channels, computes coherence, emits 3 event kinds:
- dissonance — sudden coherence drop (channels conflict)
- focus — sustained high coherence (phase lock achieved)
- recall — past pattern surfaced (TBD via PhaseMemory)

См. ../../docs/target-architecture.md § Layer 1 View B / § Layer 3c.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .phase_dynamics import kuramoto_order_parameter


@dataclass
class WaveEvent:
    """Event emitted by wave observer."""
    kind: str  # "dissonance" | "focus" | "recall"
    ts: float
    coherence: float
    context: dict = field(default_factory=dict)


class WaveObserver:
    """Tracks coherence trajectory; emits events on threshold crossings.

    - dissonance: coherence drop > threshold over window
    - focus: coherence sustained > threshold for N ticks
    """

    def __init__(
        self,
        dissonance_drop_threshold: float = 0.3,
        focus_threshold: float = 0.85,
        focus_persist_count: int = 5,
        window_size: int = 10,
    ):
        self.dissonance_drop_threshold = dissonance_drop_threshold
        self.focus_threshold = focus_threshold
        self.focus_persist_count = focus_persist_count
        self.window_size = window_size
        self._coh_history: list[float] = []
        self._consecutive_focus: int = 0

    def observe(
        self,
        phases: np.ndarray,
        ts: float,
        ctx: dict | None = None,
    ) -> list[WaveEvent]:
        """Compute coherence; emit events on threshold crossings."""
        coh = kuramoto_order_parameter(phases)
        events: list[WaveEvent] = []

        if len(self._coh_history) >= self.window_size:
            coh_prev = self._coh_history[-self.window_size]
            if coh - coh_prev < -self.dissonance_drop_threshold:
                events.append(WaveEvent(
                    kind="dissonance",
                    ts=ts,
                    coherence=coh,
                    context={"drop": coh - coh_prev, **(ctx or {})},
                ))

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
            "_coh_history": list(self._coh_history),
            "_consecutive_focus": self._consecutive_focus,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "WaveObserver":
        instance = cls(
            dissonance_drop_threshold=float(d.get("dissonance_drop_threshold", 0.3)),
            focus_threshold=float(d.get("focus_threshold", 0.85)),
            focus_persist_count=int(d.get("focus_persist_count", 5)),
            window_size=int(d.get("window_size", 10)),
        )
        instance._coh_history = [float(x) for x in d.get("_coh_history", [])]
        instance._consecutive_focus = int(d.get("_consecutive_focus", 0))
        return instance
