"""CognitionLoad — System 1 vs System 2 channel tracking.

Per `docs/paradigm.md` § «Два контура мышления — полоса и пик»:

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

Two S2 referents, two views (tick-storm lesson, 2026-06-09):

- **Occupancy** — `system2_pressure` = доля окна, проведённая ВНУТРИ LLM-
  вызовов. Spans пишутся wall-duration'ом у единственной воронки
  (`LLMGateway._call_api`) — autonomic occupancy учтена by construction.
  Count-pressure здесь ЛГАЛА: 4-5 вызовов по 12 s занимают канал ~100%
  времени, а count/capacity читал «0.6 — свободно» → autonomic LLM-storm
  (tick 12-81 s). Медленные вызовы не насыщают счётчик — насыщают время.

- **User deliberation** — `user_s2_pressure` = events/capacity (7±2) по
  событиям `record_system2`, которые пишут ТОЛЬКО user-initiated точки
  (chat / manual probes). Кормит capacity_pressure cogload — USER-state
  метрику (Igor 2026-05-18): автономная активность субстрата не должна
  выглядеть как усталость пользователя.

Transient state, не persisted — rebuilt from the live tick stream each run.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


# Per spec: 7±2 concurrent modes — нелинейность среды predicts capacity
# wall. Относится к USER-initiated deliberation (см. user_s2_pressure);
# occupancy канала меряется временем, не количеством.
DEFAULT_SYSTEM2_CAPACITY = 7
DEFAULT_WINDOW_SECONDS = 60.0


@dataclass
class _Event:
    ts: float
    kind: str  # source identifier — 'wave_event:focus', 'llm_chat', etc.
    duration: float = 0.0  # wall-seconds inside the call (LLM spans only)


class CognitionLoad:
    """Rolling-window tracker за два cognition channels.

    Producers: Runtime tick thread + Flask chat thread (deque append is
    GIL-atomic). Window aging происходит lazily — on read drop events
    older чем cutoff.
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
        self._llm_spans: deque[_Event] = deque(maxlen=max_buffer)

    def record_system1(self, ts: float, kind: str) -> None:
        """Record System 1 event — automatic wave activity."""
        self._system1.append(_Event(ts=float(ts), kind=str(kind)))

    def record_system2(self, ts: float, kind: str) -> None:
        """Record System 2 event — USER-initiated deliberate probe (chat /
        manual scout/pump/think). Autonomic drives must NOT call this —
        their occupancy уже учтена в record_llm_span (gateway funnel);
        здесь же кормится capacity_pressure cogload — метрика нагрузки
        ПОЛЬЗОВАТЕЛЯ."""
        self._system2.append(_Event(ts=float(ts), kind=str(kind)))

    def record_llm_span(self, ts: float, seconds: float) -> None:
        """Wall-duration одного LLM-вызова — пишется gateway-воронкой
        (`LLMGateway._call_api`, через Runtime._record_llm_span) для
        КАЖДОГО вызова: chat, autonomic probes, hybrid_think iterations.
        Timeouts тоже считаются — канал был занят ожиданием."""
        self._llm_spans.append(
            _Event(ts=float(ts), kind="llm", duration=max(0.0, float(seconds))))

    def _prune(self, dq: deque, now: float) -> None:
        cutoff = now - self.window_seconds
        while dq and dq[0].ts < cutoff:
            dq.popleft()

    def system1_load(self, now: float) -> int:
        """Count of System 1 events в current window."""
        self._prune(self._system1, now)
        return len(self._system1)

    def system2_load(self, now: float) -> int:
        """Count of user-initiated System 2 events в current window."""
        self._prune(self._system2, now)
        return len(self._system2)

    def llm_calls(self, now: float) -> int:
        """Count of LLM calls (spans) в current window — telemetry."""
        self._prune(self._llm_spans, now)
        return len(self._llm_spans)

    def system2_pressure(self, now: float) -> float:
        """[0, 1] occupancy — доля окна, проведённая внутри LLM-вызовов.

        Время, не количество: один 12-s вызов в 60-s окне уже 0.2, пара
        подряд → канал честно «занят». Это гейт для should_defer_llm —
        медленные вызовы насыщают его так же, как частые (tick-storm fix)."""
        self._prune(self._llm_spans, now)
        if self.window_seconds <= 0:
            return 0.0
        busy = sum(e.duration for e in self._llm_spans)
        return min(1.0, busy / self.window_seconds)

    def user_s2_pressure(self, now: float) -> float:
        """[0, 1] saturation user-initiated deliberation — load / capacity
        (7±2). Кормит capacity_pressure cogload (USER-state метрика) —
        автономные пробы сюда не попадают by construction."""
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
          1. LLM channel busy — `system2_pressure ≥ threshold`: доля окна
             внутри LLM-вызовов. Default `MOSTLY_SATURATED` (≈ 0.87 — «87%
             окна уже в LLM»). После burst'а медленных вызовов гейт держит
             паузу, пока spans не выйдут из окна — substrate получает тихие
             тики на физику/жизнь между пробами.
          2. Energy depleted — when caller passes `energy` and value
             drops below `energy_floor` (default 0.3), substrate is
             honestly tired. Non-critical LLM (scout, pump, REM,
             introspection) should defer; user-initiated chat still
             fires (passes its own gates).

        Both criteria are structural — real busy-time fraction + Layer 2
        energy reservoir threshold. No magic.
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
        for e in list(self._system1):
            kinds_s1[e.kind] = kinds_s1.get(e.kind, 0) + 1
        kinds_s2: dict[str, int] = {}
        for e in list(self._system2):
            kinds_s2[e.kind] = kinds_s2.get(e.kind, 0) + 1
        return {
            "system1_load": s1,
            "system2_load": s2,
            "system2_capacity": self.system2_capacity,
            "system2_pressure": self.system2_pressure(now),
            "user_s2_pressure": self.user_s2_pressure(now),
            "llm_calls": self.llm_calls(now),
            "window_seconds": self.window_seconds,
            "system1_kinds": kinds_s1,
            "system2_kinds": kinds_s2,
        }

    def reset(self) -> None:
        self._system1.clear()
        self._system2.clear()
        self._llm_spans.clear()
