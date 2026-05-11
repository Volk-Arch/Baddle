"""DMN — Default Mode Network. Idle-time autonomous probing.

V1 had background runners (pump/scout/dmn_deep_research) during idle.
V2 — orchestrator: detects idle (no user activity + low PE), triggers
scout/pump probes through Generator extensions.

См. ../../planning/roadmap.md § P2 DMN.
"""

from __future__ import annotations


class DMN:
    """Idle detector + probe scheduler.

    Triggers probe когда:
    - Time since last user activity > idle_threshold_seconds
    - Time since last probe > probe_cooldown_seconds

    Caller (Runtime) decides probe form (scout / pump / G8 novelty).
    """

    def __init__(
        self,
        idle_threshold_seconds: float = 300.0,  # 5 min default
        probe_cooldown_seconds: float = 600.0,  # 10 min between probes
    ):
        self.idle_threshold_seconds = idle_threshold_seconds
        self.probe_cooldown_seconds = probe_cooldown_seconds
        self._last_user_event_ts: float = 0.0
        self._last_probe_ts: float = -float("inf")
        self.probe_count: int = 0

    def mark_user_activity(self, ts: float) -> None:
        """Call from chat / feedback / explicit user action."""
        self._last_user_event_ts = ts

    def should_probe(self, ts: float) -> bool:
        """True если idle threshold met + cooldown passed."""
        if ts - self._last_user_event_ts < self.idle_threshold_seconds:
            return False
        if ts - self._last_probe_ts < self.probe_cooldown_seconds:
            return False
        return True

    def mark_probe_emitted(self, ts: float) -> None:
        self._last_probe_ts = ts
        self.probe_count += 1

    def idle_seconds(self, ts: float) -> float:
        return max(0.0, ts - self._last_user_event_ts)

    def to_dict(self) -> dict:
        return {
            "idle_threshold_seconds": self.idle_threshold_seconds,
            "probe_cooldown_seconds": self.probe_cooldown_seconds,
            "last_user_event_ts": self._last_user_event_ts,
            "last_probe_ts": self._last_probe_ts,
            "probe_count": self.probe_count,
        }
