"""idle_loop.py — continuous activation между user messages.

Companion paradigm requires wave «живёт» постоянно, не just при tick stream
от adapter. Без idle loop wave pulses irregular cadence:
  - 5-min: chem heartbeat (1 tick через bookkeeping)
  - 24h: REM consolidation (~100 ticks, night cycle Phase 10)
  - per-message: process_text (~25-200 ticks per word stream)

WaveIdleLoop adds **continuous activation** between heartbeats. Background
daemon thread что drives `Session.idle_tick()` каждые ~30 sec когда юзер
silent. Cadence balances: fast enough чтобы accumulate Hebbian + emerge
emissions, slow enough чтобы CPU footprint negligible.

## Design

**Silence threshold** — idle ticks start ПОСЛЕ N seconds user inactivity.
While user actively chats, `process_text` уже drives ticks; idle loop
unnecessary. After silence threshold (`SILENT_INPUT_THRESHOLD = 600s` ~10
min), background ticks engage.

**HRV provider** — optional callable returning current RR intervals (from
`sensors.manager`). Encoded через `HRVPhaseAdapter` к 3 phases padded в
input channels. Wave subscribes к body continuously, не через 5-min snapshot.

**Thread safety** — bridge.session не natively thread-safe (resonator
phases mutated). Idle loop uses `WaveBridge._idle_lock` для guard. User
message path acquires same lock.

## Observability

`get_status()` exposes:
  - is_running: bool
  - last_tick_ts: epoch
  - ticks_total: counter
  - last_emission: kind/note (если any fired)
  - last_user_activity_ts: epoch
  - is_silent: bool (whether currently in silence threshold)

UI surfaces через `/wave/idle/status` endpoint.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Optional, Callable, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .bridge import WaveBridge

logger = logging.getLogger(__name__)


class WaveIdleLoop:
    """Background tick driver для continuous wave activation.

    Lifecycle: start() → daemon thread loops with INTERVAL_SEC cadence;
    stop() → graceful shutdown.

    Idle ticks fire only when user has been silent for SILENT_INPUT_THRESHOLD
    seconds. notify_user_activity() resets silence timer (called from
    Bridge.observe_user_message hook).
    """

    INTERVAL_SEC = 30.0          # 2 ticks/min, light CPU
    SILENT_INPUT_THRESHOLD = 600.0  # 10 min silence → engage idle ticks

    def __init__(self, bridge: "WaveBridge",
                  hrv_provider: Optional[Callable[[], Optional[list[float]]]] = None):
        """
        Args:
            bridge: WaveBridge singleton (sessions accessed via bridge.session)
            hrv_provider: optional callable returning current RR intervals
                (list of floats in ms). None — substrate runs silent input.
        """
        self._bridge = bridge
        self._hrv = hrv_provider
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()  # guards session access
        # Stats
        self._last_user_activity_ts: float = time.time()
        self._last_tick_ts: Optional[float] = None
        self._ticks_total: int = 0
        self._last_emission_kind: Optional[str] = None
        self._last_emission_note: Optional[str] = None

    # ── Lifecycle ─────────────────────────────────────────────────────

    def start(self) -> None:
        """Start daemon thread. No-op if already running."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="wave-idle-loop",
        )
        self._thread.start()
        logger.info("WaveIdleLoop started (interval %ds, silence %ds)",
                     int(self.INTERVAL_SEC), int(self.SILENT_INPUT_THRESHOLD))

    def stop(self, timeout: float = 5.0) -> None:
        """Stop daemon thread + join."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None
        logger.info("WaveIdleLoop stopped (total ticks: %d)", self._ticks_total)

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ── Activity tracking ─────────────────────────────────────────────

    def notify_user_activity(self) -> None:
        """Called from Bridge.observe_user_message — resets silence timer."""
        self._last_user_activity_ts = time.time()

    def _is_in_silence(self) -> bool:
        """True если user inactive дольше SILENT_INPUT_THRESHOLD."""
        return (time.time() - self._last_user_activity_ts
                ) >= self.SILENT_INPUT_THRESHOLD

    # ── Tick logic ────────────────────────────────────────────────────

    def _build_sensor_input(self) -> Optional[np.ndarray]:
        """Encode current HRV (если available) → input channel phases.

        Returns (n_input_channels,) array OR None для silent input.
        """
        if self._hrv is None:
            return None
        try:
            rr = self._hrv()
            if not rr or len(rr) < 2:
                return None
            from .adapters import HRVPhaseAdapter
            adapter = HRVPhaseAdapter(n_channels=3)
            hrv_phases = adapter.encode_rr_intervals(rr)
            # Pad to n_input_channels (HRV occupies first 3, rest zero)
            n_inp = self._bridge.session.config.n_input_channels
            full = np.zeros(n_inp)
            full[:min(3, n_inp)] = hrv_phases[:min(3, n_inp)]
            return full
        except Exception as e:
            logger.debug(f"[idle_loop] hrv encode failed: {e}")
            return None

    def _idle_tick_once(self) -> None:
        """One idle tick — invoked from background thread когда in silence."""
        try:
            with self._lock:
                sess = self._bridge._session
                if sess is None:
                    return  # session не initialized yet
                sensor_phases = self._build_sensor_input()
                emitted = sess.idle_tick(sensor_phases)
                self._last_tick_ts = time.time()
                self._ticks_total += 1
                if emitted is not None:
                    self._last_emission_kind = emitted.kind
                    self._last_emission_note = emitted.note
                    # Trigger time-throttled auto-save с emergency flush.
                    # Idle emissions accumulate; bridge decides когда persist.
                    self._bridge._maybe_auto_save(1)
        except Exception as e:
            logger.warning(f"[idle_loop] tick failed: {e}")

    def _run(self) -> None:
        """Main thread loop — wait → tick → wait."""
        while not self._stop.is_set():
            # wait returns True если stop set'нут — exit cleanly
            if self._stop.wait(self.INTERVAL_SEC):
                break
            if not self._is_in_silence():
                continue  # user recently active, skip idle tick
            self._idle_tick_once()

    # ── Status ────────────────────────────────────────────────────────

    def get_status(self) -> dict:
        return {
            "is_running":             self.is_running,
            "interval_sec":           self.INTERVAL_SEC,
            "silence_threshold_sec":  self.SILENT_INPUT_THRESHOLD,
            "last_user_activity_ts":  self._last_user_activity_ts,
            "user_silent_for_sec":    round(time.time() - self._last_user_activity_ts, 1),
            "is_silent":              self._is_in_silence(),
            "ticks_total":            self._ticks_total,
            "last_tick_ts":           self._last_tick_ts,
            "last_emission_kind":     self._last_emission_kind,
            "last_emission_note":     self._last_emission_note,
        }
