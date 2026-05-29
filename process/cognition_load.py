"""CognitionLoad — System 1 vs System 2 channel tracking.

Per `docs/resonance-model.md` § «Два контура мышления — полоса и пик»:

- **Система 1** — thousands of weak attractors. Background pattern matching.
  В Baddle = wave events (focus / dissonance / recall), tonic spontaneous
  emissions, intervention signals от Generator / StuckDetector. Cheap,
  parallel, fires automatically.

- **Система 2** — 7±2 forced coherent modes. Deliberate reasoning.
  В Baddle = LLM-mediated probes: chat responses, scout, pump, REM
  emotional pump. Expensive, serial, gated by budget / latency.

Per spec: limit «7±2» — не Miller's empirical observation, **следствие
нелинейности среды**: «если мощных стоячих волн становится больше, они
начинают бить друг друга». System 2 capacity = 7 concurrent modes —
beyond that, system saturates.

Use cases:
- LLM budget gating — «System 2 saturated, defer этот probe»
- Cost-aware UX — «substrate using deep mode — wait»
- Telemetry — observability of cheap-vs-expensive cognition channels

Implementation: rolling-window event counters keyed by channel. Returns
load (events / window seconds) + saturation ratio (load / capacity).

Transient state, не persisted (like main_loop._self_rpe_history).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Optional


# Per spec: 7±2 concurrent modes — нелинейность среды predicts capacity wall.
DEFAULT_SYSTEM2_CAPACITY = 7
DEFAULT_WINDOW_SECONDS = 60.0


@dataclass
class _Event:
    ts: float
    kind: str  # source identifier — 'wave_event:focus', 'llm_chat', etc.


class CognitionLoad:
    """Rolling-window event counter за два cognition channels.

    Lock-free single-thread (Runtime tick is single producer).
    Window aging происходит lazily — on read drop events older чем cutoff.
    """

    def __init__(
        self,
        window_seconds: float = DEFAULT_WINDOW_SECONDS,
        system2_capacity: int = DEFAULT_SYSTEM2_CAPACITY,
        max_buffer: int = 1000,
    ):
        self.window_seconds = window_seconds
        self.system2_capacity = system2_capacity
        self._system1: deque[_Event] = deque(maxlen=max_buffer)
        self._system2: deque[_Event] = deque(maxlen=max_buffer)

    def record_system1(self, ts: float, kind: str) -> None:
        """Record System 1 event — automatic wave activity."""
        self._system1.append(_Event(ts=float(ts), kind=str(kind)))

    def record_system2(self, ts: float, kind: str) -> None:
        """Record System 2 event — deliberate LLM-mediated probe."""
        self._system2.append(_Event(ts=float(ts), kind=str(kind)))

    def _prune(self, dq: deque, now: float) -> None:
        cutoff = now - self.window_seconds
        while dq and dq[0].ts < cutoff:
            dq.popleft()

    def system1_load(self, now: float) -> int:
        """Count of System 1 events в current window."""
        self._prune(self._system1, now)
        return len(self._system1)

    def system2_load(self, now: float) -> int:
        """Count of System 2 events в current window."""
        self._prune(self._system2, now)
        return len(self._system2)

    def system2_pressure(self, now: float) -> float:
        """[0, 1] saturation — load / capacity. >= 1.0 → saturated."""
        load = self.system2_load(now)
        if self.system2_capacity <= 0:
            return 1.0 if load > 0 else 0.0
        return min(1.0, load / self.system2_capacity)

    def should_defer_llm(
        self, now: float, threshold: float | None = None,
        energy: float | None = None,
        energy_floor: float = 0.3,
    ) -> bool:
        """LLM budget gating helper — True when substrate should NOT
        fire а new autonomic LLM call.

        Two conditions, either trips it:
          1. System 2 saturated — `system2_pressure ≥ threshold`. Default
             `MOSTLY_SATURATED` (≈ 0.87). Leaves headroom для critical
             chat path even при high background probe rate.
          2. Energy depleted — when caller passes `energy` and value
             drops below `energy_floor` (default 0.3), substrate is
             honestly tired. Non-critical LLM (scout, pump, REM,
             introspection) should defer; user-initiated chat still
             fires (passes its own gates).

        Both criteria are structural — saturation math + Layer 2 energy
        reservoir threshold. No magic.
        """
        from core.suppression_posterior import MOSTLY_SATURATED
        if energy is not None and float(energy) < float(energy_floor):
            return True
        if threshold is None:
            threshold = MOSTLY_SATURATED
        return self.system2_pressure(now) >= threshold

    def snapshot(self, now: float) -> dict:
        """JSON-safe summary для state_snapshot / telemetry."""
        s1 = self.system1_load(now)
        s2 = self.system2_load(now)
        # Per-kind histogram (top contributors)
        kinds_s1: dict[str, int] = {}
        for e in self._system1:
            kinds_s1[e.kind] = kinds_s1.get(e.kind, 0) + 1
        kinds_s2: dict[str, int] = {}
        for e in self._system2:
            kinds_s2[e.kind] = kinds_s2.get(e.kind, 0) + 1
        return {
            "system1_load": s1,
            "system2_load": s2,
            "system2_capacity": self.system2_capacity,
            "system2_pressure": self.system2_pressure(now),
            "window_seconds": self.window_seconds,
            "system1_kinds": kinds_s1,
            "system2_kinds": kinds_s2,
        }

    def reset(self) -> None:
        self._system1.clear()
        self._system2.clear()
