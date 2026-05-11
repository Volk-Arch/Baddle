"""HRV Manager — central access point for HRV data.

Two modes:
  - "simulator": synthetic RR intervals (demo, no hardware)
  - "polar": real Polar H10 via BLE (requires `bleak` + `bleakheart`,
             см. `polar_reader.py`)

Usage:
    from .sensors.manager import get_manager
    mgr = get_manager()
    mgr.start(mode="simulator")
    metrics = mgr.get_metrics()
"""

import asyncio
import threading
import time
import logging
import sys
from typing import Dict, Optional, Callable
from collections import deque

from .metrics import calculate_hrv_metrics, hrv_to_baddle_state, HRVSimulator
from .stream import (
    push_rr, push_hrv_snapshot, push_activity, SOURCE_SIMULATOR,
)

log = logging.getLogger(__name__)


class HRVManager:
    """Singleton HRV data manager. Thread-safe rolling buffer of RR intervals
    + activity_magnitude (L2 norm акселерометра в [0, ∞), нормализован ~0..3)."""

    def __init__(self):
        self.mode = "off"  # off, simulator, polar
        self.rr_buffer = deque(maxlen=240)  # ~2 min of beats at 70bpm
        self.is_running = False
        self._lock = threading.Lock()
        self._simulator: Optional[HRVSimulator] = None
        self._sim_thread: Optional[threading.Thread] = None
        # Polar adapter живёт в отдельном asyncio thread. См. polar_reader.py.
        self._polar_reader = None
        self._polar_thread: Optional[threading.Thread] = None
        self._polar_loop: Optional[asyncio.AbstractEventLoop] = None
        self._last_metrics: Dict = {}
        self._baseline: Optional[Dict] = None  # calibration
        self._listeners: list[Callable] = []
        # Activity — независимый от HR канал. Polar передаёт acc x/y/z,
        # считаем magnitude - g (1.0 в покое) чтобы получить чистую динамику.
        # Симулятор — плоский скаляр от слайдера.
        self._activity_magnitude: float = 0.0

    # ── Lifecycle ──────────────────────────────────────────────────────

    def start(self, mode: str = "simulator", **kwargs) -> bool:
        """Start HRV monitoring.

        mode='simulator': synthetic data
        mode='polar': real Polar H10 via BLE (см. `polar_reader.py`).

        Returns False если start failed — is_running откатывается.
        """
        if self.is_running:
            self.stop()

        self.mode = mode
        self.is_running = True

        if mode == "simulator":
            ok = self._start_simulator(**kwargs)
        elif mode == "polar":
            ok = self._start_polar(**kwargs)
        else:
            log.warning(f"Unknown mode: {mode}")
            ok = False

        if not ok:
            self.is_running = False
            self.mode = "off"
        return ok

    def stop(self):
        self.is_running = False
        if self._sim_thread:
            self._sim_thread.join(timeout=2.0)
            self._sim_thread = None
        # Polar cleanup — request_stop через asyncio loop, потом join.
        if self._polar_reader is not None and self._polar_loop is not None:
            try:
                self._polar_loop.call_soon_threadsafe(
                    self._polar_reader.request_stop
                )
            except Exception as e:
                log.debug(f"[hrv] polar stop signal failed: {e}")
        if self._polar_thread is not None:
            self._polar_thread.join(timeout=10.0)
            self._polar_thread = None
        self._polar_reader = None
        self._polar_loop = None
        self.mode = "off"

    def _start_simulator(self, target_hr: float = 70.0, target_coherence: float = 0.7, **_):
        self._simulator = HRVSimulator(base_hr=target_hr, target_coherence=target_coherence)

        def run():
            snapshot_every = 20  # каждые ~20 beats (≈15с при 70bpm) — пушим snapshot
            counter = 0
            while self.is_running:
                rr = self._simulator.tick()
                with self._lock:
                    self.rr_buffer.append(rr)
                # Каждый RR идёт в SensorStream (stream сам downsample'ит на диск).
                # Благодаря этому любой consumer (rgk feeders, UI) читает единый
                # поток, не зная про simulator vs Polar vs etc.
                push_rr(SOURCE_SIMULATOR, rr)
                counter += 1
                if counter >= snapshot_every and len(self.rr_buffer) >= 2:
                    # Агрегат HRV-метрик → snapshot в stream
                    try:
                        metrics = calculate_hrv_metrics(list(self.rr_buffer))
                        push_hrv_snapshot(
                            SOURCE_SIMULATOR,
                            rmssd=metrics.get("rmssd"),
                            coherence=metrics.get("coherence"),
                            heart_rate=metrics.get("heart_rate"),
                            lf_hf_ratio=metrics.get("lf_hf_ratio"),
                            stress=hrv_to_baddle_state(metrics).get("stress_level"),
                            confidence=1.0,
                        )
                    except Exception as e:
                        log.debug(f"[hrv] snapshot push failed: {e}")
                    counter = 0
                # Activity magnitude — постоянный канал (слайдер в UI или accelerometer)
                push_activity(SOURCE_SIMULATOR, self._activity_magnitude)
                # Wait approximately one beat
                time.sleep(rr / 1000.0)

        self._sim_thread = threading.Thread(target=run, daemon=True, name="hrv-simulator")
        self._sim_thread.start()
        log.info(f"[hrv] simulator started: hr={target_hr} coh={target_coherence}")
        return True

    def _start_polar(self, mac_address: Optional[str] = None, **_kwargs) -> bool:
        """Polar H10 BLE adapter — async loop в daemon thread.

        Requires `pip install bleak bleakheart`. Если library missing,
        device not found, или BLE connect fails — returns False (caller
        узнаёт через `manager.start()` return value).

        Per Rule 10 — no silent fallback в simulator. Хочешь simulator —
        вызывай `mode='simulator'` явно.
        """
        try:
            from .polar_reader import PolarH10Adapter
        except ImportError as e:
            log.warning(f"[hrv] polar adapter unavailable: {e}; "
                        f"`pip install bleak bleakheart`")
            return False

        adapter = PolarH10Adapter(self)
        self._polar_reader = adapter
        connect_ok = threading.Event()
        connect_failed = threading.Event()

        def run_loop():
            try:
                # Windows: ProactorEventLoopPolicy для bleak BLE backend
                if sys.platform.startswith("win"):
                    try:
                        asyncio.set_event_loop_policy(
                            asyncio.WindowsProactorEventLoopPolicy()
                        )
                    except AttributeError:
                        pass

                self._polar_loop = asyncio.new_event_loop()
                asyncio.set_event_loop(self._polar_loop)
                try:
                    ok = self._polar_loop.run_until_complete(
                        adapter.connect(address=mac_address)
                    )
                    if not ok:
                        connect_failed.set()
                        return
                    connect_ok.set()
                    self._polar_loop.run_until_complete(adapter.run())
                finally:
                    try:
                        self._polar_loop.close()
                    except Exception as e:
                        log.debug(f"[hrv] polar loop close failed: {e}")
                    self._polar_loop = None
            except Exception as e:
                log.error(f"[hrv] polar thread error: {e}")
                connect_failed.set()

        self._polar_thread = threading.Thread(
            target=run_loop, daemon=True, name="hrv-polar",
        )
        self._polar_thread.start()

        # Ждём connect (scan timeout ~10s + connect ~2s + slack)
        if not connect_ok.wait(timeout=15.0):
            log.warning("[hrv] polar connect timed out")
            return False
        if connect_failed.is_set():
            return False
        log.info("[hrv] polar connected, snapshot loop active")
        return True

    # ── Simulator control ──────────────────────────────────────────────

    def set_simulator_state(self, target_hr: float = None, target_coherence: float = None,
                            activity: float = None):
        """Adjust simulator parameters at runtime (for demo sliders).

        activity ∈ [0, 3] — magnitude движения (0 = лежишь, 1 = ходишь, 2+ = бег).
        Эмулирует acc L2 norm - gravity baseline.
        """
        if self._simulator is not None:
            self._simulator.set_state(target_hr=target_hr, target_coherence=target_coherence)
        if activity is not None:
            self._activity_magnitude = max(0.0, min(5.0, float(activity)))

    # ── Data access ────────────────────────────────────────────────────

    def get_rr_intervals(self) -> list:
        with self._lock:
            return list(self.rr_buffer)

    def get_metrics(self) -> Dict:
        """Compute HRV metrics from current buffer."""
        rr = self.get_rr_intervals()
        if len(rr) < 2:
            return {}
        metrics = calculate_hrv_metrics(rr)
        self._last_metrics = metrics
        return metrics

    def get_baddle_state(self) -> Dict:
        """HRV + activity from SensorStream — read facade (TD #7 follow-up).

        Все adapters (Polar/Apple/sim) пушат в stream через push_*. Manager
        служит read proxy чтобы legacy callers (state.py / briefings /
        cognitive_loop / detectors) не знали про stream API. Filters
        HRV-snapshot kind only — subjective шкалы [0, 100] идут отдельно.
        """
        from .stream import get_stream, KIND_HRV_SNAPSHOT
        stream = get_stream()
        agg = stream.latest_hrv_aggregate(window_s=180,
                                          kinds=[KIND_HRV_SNAPSHOT]) or {}
        activity = stream.recent_activity(window_s=60) or 0.0
        state = hrv_to_baddle_state({
            "rmssd": agg.get("rmssd"),
            "coherence": agg.get("coherence"),
            "heart_rate": agg.get("heart_rate"),
            "lf_hf_ratio": agg.get("lf_hf_ratio"),
        })
        state["activity_magnitude"] = round(float(activity), 3)
        return state

    def get_status(self) -> Dict:
        out: Dict = {
            "mode": self.mode,
            "running": self.is_running,
            "buffer_size": len(self.rr_buffer),
            "has_baseline": self._baseline is not None,
            "last_metrics": self._last_metrics,
        }
        # Polar — expose battery if доступен
        if self._polar_reader is not None and self._polar_reader.battery_level is not None:
            out["battery_level"] = self._polar_reader.battery_level
        return out

    # ── Calibration ────────────────────────────────────────────────────

    def calibrate(self) -> Dict:
        """Save current metrics as baseline."""
        metrics = self.get_metrics()
        if not metrics:
            return {}
        self._baseline = {
            "rmssd": metrics.get("rmssd"),
            "coherence": metrics.get("coherence"),
            "heart_rate": metrics.get("heart_rate"),
            "lf_hf_ratio": metrics.get("lf_hf_ratio"),
            "timestamp": time.time(),
        }
        log.info(f"[hrv] calibrated: {self._baseline}")
        return self._baseline

    def get_baseline(self) -> Optional[Dict]:
        return self._baseline


# ── Global singleton ────────────────────────────────────────────────────

_manager: Optional[HRVManager] = None


def get_manager() -> HRVManager:
    global _manager
    if _manager is None:
        _manager = HRVManager()
    return _manager
