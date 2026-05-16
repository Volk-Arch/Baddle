"""Polar H10 BLE adapter — реальный HRV stream.

Wrapped из v1 polar_reader.py. Lazy imports (bleak / bleakheart) — модуль
importable без BLE deps; runtime errors при connect() если deps missing.

Pipeline:
    Polar H10 (BLE) → bleakheart HR/ACC notifications →
      RR buffer (internal deque) +
      SensorStream pushes (kind='rr_event', 'activity', 'hrv_snapshot')

Substrate read через SensorStream → Path B posteriors update (rmssd → hyst,
coherence → hyst, lf_hf → aperture). Path A phase extraction — separate
helper в hrv_phase.py.

Dependency: pip install bleak bleakheart
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections import deque
from typing import Optional

from sensors.stream import SensorReading, SensorStream

from .hrv_metrics import calculate_hrv_metrics


log = logging.getLogger(__name__)

POLAR_DEVICE_NAME = "Polar H10"
SOURCE = "polar_h10"
SCAN_TIMEOUT_S = 10.0
SNAPSHOT_INTERVAL_S = 15.0
ACC_THROTTLE_S = 1.0
RR_BUFFER_SIZE = 240  # ~2 min at 70 bpm


class PolarH10Adapter:
    """BLE reader для Polar H10. Pushes RR + ACC + HRV snapshots к SensorStream.

    Lifecycle:
        adapter = PolarH10Adapter(stream)
        await adapter.connect()    # scan + BLE connect + start notify
        await adapter.run()         # blocks до request_stop()
        # exit: snapshot loop cancelled + BLE disconnected

    Thread-safety: runs в asyncio loop. request_stop() thread-safe via
    loop.call_soon_threadsafe.
    """

    def __init__(self, stream: SensorStream):
        self._stream = stream
        self._rr_buffer: deque[float] = deque(maxlen=RR_BUFFER_SIZE)
        self._client = None
        self._heart_rate_obj = None
        self._battery_obj = None
        self._pmd_obj = None
        self._device_address: Optional[str] = None
        self.is_connected: bool = False
        self.battery_level: Optional[int] = None
        self._stop_evt: Optional[asyncio.Event] = None
        self._snapshot_task: Optional[asyncio.Task] = None
        self._last_acc_push: float = 0.0

    # ── Connection lifecycle ──────────────────────────────────────────

    async def scan(self, timeout: float = SCAN_TIMEOUT_S) -> Optional[str]:
        """BLE scan. Returns address или None."""
        from bleak import BleakScanner

        log.info(f"[polar] scanning for {POLAR_DEVICE_NAME} (timeout={timeout}s)")
        found = None

        def detect_cb(device, _adv):
            nonlocal found
            if device.name and POLAR_DEVICE_NAME.lower() in device.name.lower():
                found = device

        scanner = BleakScanner(detection_callback=detect_cb)
        try:
            await scanner.start()
            await asyncio.sleep(timeout)
        finally:
            try:
                await scanner.stop()
            except Exception as e:
                log.debug(f"[polar] scanner stop failed: {e}")

        if found:
            log.info(f"[polar] found: {found.name} ({found.address})")
            return found.address
        log.warning(f"[polar] {POLAR_DEVICE_NAME} not found")
        return None

    async def connect(self, address: Optional[str] = None) -> bool:
        """Scan + BLE connect + subscribe HR/ACC. Returns success."""
        from bleak import BleakClient
        from bleakheart import BatteryLevel, HeartRate, PolarMeasurementData

        try:
            if address is None:
                address = await self.scan()
                if address is None:
                    return False
            self._device_address = address
            log.info(f"[polar] connecting to {address}")
            self._client = BleakClient(address)
            await self._client.connect()
            if not self._client.is_connected:
                return False

            self._battery_obj = BatteryLevel(self._client)
            self._heart_rate_obj = HeartRate(
                self._client, callback=self._hr_callback, unpack=True,
            )
            self._pmd_obj = PolarMeasurementData(
                self._client, acc_queue=None, callback=self._pmd_callback,
            )

            try:
                self.battery_level = await self._battery_obj.read()
                log.info(f"[polar] battery: {self.battery_level}%")
            except Exception as e:
                log.debug(f"[polar] battery read failed: {e}")

            await self._heart_rate_obj.start_notify()
            try:
                await self._pmd_obj.start_streaming(
                    "ACC", SAMPLE_RATE=200, RESOLUTION=16, RANGE=2,
                )
            except Exception as e:
                log.debug(f"[polar] ACC streaming start failed: {e}")

            self._stop_evt = asyncio.Event()
            self.is_connected = True
            log.info("[polar] connected, HR notify active")
            return True
        except Exception as e:
            log.error(f"[polar] connect error: {e}")
            return False

    async def disconnect(self) -> None:
        """Stop notifications + BLE disconnect. Idempotent."""
        ble_alive = bool(self._client and self._client.is_connected)
        if ble_alive and self._pmd_obj:
            try:
                await self._pmd_obj.stop_streaming("ACC")
            except Exception as e:
                log.debug(f"[polar] ACC stop failed: {e}")
        if ble_alive and self._heart_rate_obj:
            try:
                await self._heart_rate_obj.stop_notify()
            except Exception as e:
                log.debug(f"[polar] HR stop failed: {e}")
        if ble_alive:
            try:
                await self._client.disconnect()
            except Exception as e:
                log.debug(f"[polar] BLE disconnect failed: {e}")
        self.is_connected = False

    # ── Callbacks (sync, от bleakheart) ────────────────────────────────

    def _hr_callback(self, data) -> None:
        """data = ('HR', tstamp_ns, (hr, rr), energy)."""
        try:
            if len(data) < 3:
                return
            hr_rr = data[2]
            rr = (hr_rr[1] if isinstance(hr_rr, tuple) and len(hr_rr) > 1 else None)
            if rr is None:
                return
            self._on_rr(float(rr))
        except Exception as e:
            log.debug(f"[polar] hr callback error: {e}")

    def _on_rr(self, rr_ms: float) -> None:
        """Internal: append RR + push к stream (kind='rr_event')."""
        self._rr_buffer.append(rr_ms)
        self._stream.push(SensorReading(
            ts=time.time(), source=SOURCE, kind="rr_event",
            metrics={"rr": rr_ms},
            confidence=1.0,
        ))

    def _pmd_callback(self, data) -> None:
        """data = ('ACC', tstamp, [(x_mg, y_mg, z_mg), ...])."""
        try:
            if len(data) < 3 or data[0] != "ACC":
                return
            samples = data[2]
            if not samples:
                return
            x_mg, y_mg, z_mg = samples[-1]
            x, y, z = x_mg / 1000.0, y_mg / 1000.0, z_mg / 1000.0
            mag = max(0.0, math.sqrt(x * x + y * y + z * z) - 1.0)
            now = time.time()
            if now - self._last_acc_push >= ACC_THROTTLE_S:
                self._last_acc_push = now
                self._stream.push(SensorReading(
                    ts=now, source=SOURCE, kind="activity",
                    metrics={"acc_magnitude": mag},
                    confidence=1.0,
                ))
        except Exception as e:
            log.debug(f"[polar] pmd callback error: {e}")

    # ── Snapshot loop ──────────────────────────────────────────────────

    def push_hrv_snapshot(self) -> Optional[dict]:
        """Compute HRV metrics от current rr_buffer + push к stream.

        Returns metrics dict или None если buffer too small.
        Public — can be called manually outside asyncio loop (e.g. tests).
        """
        if len(self._rr_buffer) < 2:
            return None
        metrics = calculate_hrv_metrics(list(self._rr_buffer))
        # Push к stream — feed Path B posteriors (rmssd→hyst, coherence→hyst, ...)
        stream_metrics: dict[str, float] = {}
        for key in ("rmssd", "coherence", "lf_hf_ratio", "heart_rate"):
            v = metrics.get(key)
            if v is not None:
                # Map metric name к sensor name (median_baddle.json keys)
                sensor_name = {
                    "rmssd": "hrv_rmssd",
                    "coherence": "hrv_coherence",
                    "lf_hf_ratio": "hrv_stress",
                }.get(key, key)
                stream_metrics[sensor_name] = float(v)
        if stream_metrics:
            self._stream.push(SensorReading(
                ts=time.time(), source=SOURCE, kind="hrv_snapshot",
                metrics=stream_metrics, confidence=1.0,
            ))
        return metrics

    async def _snapshot_loop(self) -> None:
        """Periodic HRV snapshot push."""
        while self._stop_evt is not None and not self._stop_evt.is_set():
            try:
                await asyncio.wait_for(
                    self._stop_evt.wait(), timeout=SNAPSHOT_INTERVAL_S,
                )
            except asyncio.TimeoutError:
                pass
            if self._stop_evt is None or self._stop_evt.is_set():
                break
            try:
                self.push_hrv_snapshot()
            except Exception as e:
                log.debug(f"[polar] snapshot push failed: {e}")

    async def run(self) -> None:
        """Block до request_stop()."""
        if self._stop_evt is None:
            log.error("[polar] run() called before connect()")
            return
        try:
            self._snapshot_task = asyncio.create_task(self._snapshot_loop())
            await self._stop_evt.wait()
        finally:
            if self._snapshot_task:
                self._snapshot_task.cancel()
                try:
                    await self._snapshot_task
                except (asyncio.CancelledError, Exception):
                    pass
                self._snapshot_task = None
            await self.disconnect()

    def request_stop(self) -> None:
        """Thread-safe stop signal."""
        if self._stop_evt is not None:
            self._stop_evt.set()

    @property
    def rr_buffer(self) -> list[float]:
        """Current RR buffer snapshot (copy)."""
        return list(self._rr_buffer)
