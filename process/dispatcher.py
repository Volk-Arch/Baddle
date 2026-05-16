"""Generic Dissonance Dispatcher — routes signals через policy gates.

Replaces v1 21+ hand-tuned detector dispatch logic. Generic signal model:
receive candidate, apply throttle / dedup / expiry / rate-limit, commit к
action graph as node (type='signal').

См. ../../docs/target-architecture.md § Layer 3b.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from core.wave_observer import WaveEvent
from memory.graph import ActionGraph


@dataclass
class Signal:
    """Candidate signal для dispatch."""

    kind: str  # "dissonance" | "focus" | "recall" | custom
    ts: float
    urgency: float = 0.5  # [0, 1]
    expires_at: float | None = None
    context: dict[str, Any] = field(default_factory=dict)
    source: str = ""  # "wave_observer" | "pe_axis" | "manual" | etc


_WAVE_EVENT_URGENCY = {
    "dissonance": 0.8,
    "focus": 0.4,
    "recall": 0.5,
}


def signal_from_wave_event(event: WaveEvent) -> Signal:
    """Convert WaveEvent → Signal с appropriate urgency mapping."""
    return Signal(
        kind=event.kind,
        ts=event.ts,
        urgency=_WAVE_EVENT_URGENCY.get(event.kind, 0.5),
        context={"coherence": event.coherence, **event.context},
        source="wave_observer",
    )


class Dispatcher:
    """Generic signal dispatcher с throttle / dedup / expiry / rate-limit.

    Per-kind throttle prevents same-kind spam. Dedup window suppresses near-
    duplicate emissions. Global rate limit caps total signals per minute.
    Accepted signals committed к ActionGraph if configured (type='signal').
    """

    def __init__(
        self,
        graph: ActionGraph | None = None,
        throttle_per_kind_seconds: float = 30.0,
        dedup_window_seconds: float = 60.0,
        max_signals_per_minute: int = 10,
    ):
        self.graph = graph
        self.throttle_per_kind_seconds = throttle_per_kind_seconds
        self.dedup_window_seconds = dedup_window_seconds
        self.max_signals_per_minute = max_signals_per_minute
        self._last_emitted_per_kind: dict[str, float] = {}
        self._recent_committed: list[Signal] = []

    def receive(self, signal: Signal) -> bool:
        """Apply policy gates. Returns True if committed."""
        # 1. Expiry
        if signal.expires_at is not None and signal.ts > signal.expires_at:
            return False
        # 2. Per-kind throttle
        last_ts = self._last_emitted_per_kind.get(signal.kind, -float("inf"))
        if signal.ts - last_ts < self.throttle_per_kind_seconds:
            return False
        # 3. Dedup window (same kind)
        for s in self._recent_committed:
            if (s.kind == signal.kind
                    and signal.ts - s.ts < self.dedup_window_seconds):
                return False
        # 4. Global rate limit (last 60s)
        recent_in_minute = sum(
            1 for s in self._recent_committed
            if signal.ts - s.ts < 60.0
        )
        if recent_in_minute >= self.max_signals_per_minute:
            return False
        self._commit(signal)
        return True

    def _commit(self, signal: Signal) -> None:
        self._last_emitted_per_kind[signal.kind] = signal.ts
        self._recent_committed.append(signal)
        # Trim к last hour
        cutoff = signal.ts - 3600.0
        self._recent_committed = [
            s for s in self._recent_committed if s.ts > cutoff
        ]
        if self.graph is not None:
            self.graph.add_node(
                text=f"signal:{signal.kind}",
                node_type="signal",
                confidence=signal.urgency,
                topic=signal.kind,
                extras={
                    "kind": signal.kind,
                    "ts": signal.ts,
                    "urgency": signal.urgency,
                    "source": signal.source,
                    "context": signal.context,
                },
            )

    def recent_committed(
        self,
        since_seconds: float | None = None,
        now: float | None = None,
    ) -> list[Signal]:
        """Return list committed signals; optional time filter."""
        if since_seconds is None or now is None:
            return list(self._recent_committed)
        cutoff = now - since_seconds
        return [s for s in self._recent_committed if s.ts >= cutoff]

    def stats(self) -> dict:
        """Per-kind count + last emission ts per kind."""
        kind_counts: Counter[str] = Counter(s.kind for s in self._recent_committed)
        return {
            "committed_total": len(self._recent_committed),
            "by_kind": dict(kind_counts),
            "last_emitted_per_kind": dict(self._last_emitted_per_kind),
        }
