"""Polar H10 BLE adapter — реальный sensor через bleakheart.

Закрывает roadmap Tier 2 § Sensors `PolarH10Adapter`. Adapted из
standalone Polar reader (proven working reference от Игоря).

Pipeline:
    Polar H10 (BLE) → bleakheart HR/ACC notifications → callbacks →
    HRVManager.rr_buffer + _activity_magnitude + SensorStream pushes

Зависимости (lazy imports — модуль импортится без bleak установленного):
    pip install bleak bleakheart

Usage (через manager):
    from .sensors.manager import get_manager
    mgr = get_manager()
    if mgr.start(mode="polar"):  # spawns asyncio loop в daemon thread
        # connected — данные текут в SensorStream + manager.rr_buffer
        ...

При ошибке (bleak не installed / device not found / connect fail) —
`start()` возвращает False, manager откатывает is_running.
"""
from __future__ import annotations

import asyncio
import logging
import math
import time
from typing import Optional

log = logging.getLogger(__name__)

POLAR_DEVICE_NAME = "Polar H10"
SCAN_TIMEOUT_S = 10.0
SNAPSHOT_INTERVAL_S = 15.0     # каждые ~15s push HRV agg snapshot
ACC_THROTTLE_S = 1.0           # accelerometer push в stream max 1Hz


class PolarH10Adapter:
    """BLE reader для Polar H10. Pushes RR + ACC + HRV-aggregate в
    HRVManager (rr_buffer / _activity_magnitude) + SensorStream
    (push_rr / push_activity / push_hrv_snapshot) с source='polar_h10'.

    Lifecycle:
        adapter = PolarH10Adapter(manager)
        await adapter.connect()  # scan + BLE connect + start notify
        await adapter.run()      # blocks до request_stop()
        # Exit: snapshot loop cancelled + BLE disconnected gracefully.

    Thread-safety: adapter работает в asyncio loop внутри dedicated
    daemon thread. `request_stop()` thread-safe вызывается через
    `loop.call_soon_threadsafe()` — manager.stop() так и делает.
    """

    def __init__(self, manager):
        self._manager = manager
        self._client = None
        self._heart_rate_obj = None
        self._battery_obj = None
        self._pmd_obj = None
        self._device_address: Optional[str] = None
        self.is_connected: bool = False
        self.battery_level: Optional[int] = None
        # Asyncio primitives (created в connect() — нужен running loop)
        self._stop_evt: Optional[asyncio.Event] = None
        self._snapshot_task: Optional[asyncio.Task] = None
        # Throttle для ACC push в stream (manager._activity_magnitude
        # обновляется на полной частоте).
        self._last_acc_push: float = 0.0

    # ── Connection lifecycle ──────────────────────────────────────────

    async def scan(self, timeout: float = SCAN_TIMEOUT_S) -> Optional[str]:
        """BLE scan для Polar H10. Returns address или None."""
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
        """Scan (если address=None) + BLE connect + subscribe HR/ACC."""
        from bleak import BleakClient
        from bleakheart import HeartRate, BatteryLevel, PolarMeasurementData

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
                log.warning("[polar] connect returned without is_connected=True")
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
                # 200Hz, 16-bit, ±2g (defaults Polar H10)
                await self._pmd_obj.start_streaming(
                    'ACC', SAMPLE_RATE=200, RESOLUTION=16, RANGE=2,
                )
            except Exception as e:
                log.debug(f"[polar] ACC streaming start failed (continuing without): {e}")

            self._stop_evt = asyncio.Event()
            self.is_connected = True
            log.info("[polar] connected, HR notify active")
            return True
        except Exception as e:
            log.error(f"[polar] connect error: {e}")
            return False

    async def disconnect(self):
        """Stop notifications + BLE disconnect. Idempotent."""
        ble_alive = bool(self._client and self._client.is_connected)
        if ble_alive and self._pmd_obj:
            try:
                await self._pmd_obj.stop_streaming('ACC')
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
        log.info("[polar] disconnected")

    # ── Callbacks (sync, called от bleakheart с raw data) ─────────────

    def _hr_callback(self, data):
        """data = ('HR', tstamp_ns, (hr, rr), energy). unpack=True →
        каждый RR приходит отдельным событием."""
        try:
            if len(data) < 3:
                return
            hr_rr = data[2]
            rr = (hr_rr[1] if isinstance(hr_rr, tuple) and len(hr_rr) > 1
                   else None)
            if rr is None:
                return
            from .stream import push_rr, SOURCE_POLAR
            with self._manager._lock:
                self._manager.rr_buffer.append(float(rr))
            push_rr(SOURCE_POLAR, float(rr))
        except Exception as e:
            log.debug(f"[polar] hr callback error: {e}")

    def _pmd_callback(self, data):
        """data = ('ACC', tstamp, [(x_mg, y_mg, z_mg), ...]).

        Magnitude L2 - 1g (gravity baseline) → manager._activity_magnitude
        обновляется на полной частоте; SensorStream push throttle 1Hz.

        Note: raw axes (x/y/z) **не сохраняются** — Baddle интересует
        scalar activity intensity, не направление движения. Если позже
        потребуется gyro-style heading detection (например для posture
        analytics) — добавить отдельный stream kind `accel_3axis` без
        magnitude reduction.
        """
        try:
            if len(data) < 3 or data[0] != 'ACC':
                return
            samples = data[2]
            if not samples:
                return
            x_mg, y_mg, z_mg = samples[-1]
            x, y, z = x_mg / 1000.0, y_mg / 1000.0, z_mg / 1000.0
            # L2 norm − gravity baseline; clamp ≥0
            mag = max(0.0, math.sqrt(x * x + y * y + z * z) - 1.0)
            self._manager.update_activity(mag)
            now = time.time()
            if now - self._last_acc_push >= ACC_THROTTLE_S:
                self._last_acc_push = now
                from .stream import push_activity, SOURCE_POLAR
                push_activity(SOURCE_POLAR, mag)
        except Exception as e:
            log.debug(f"[polar] pmd callback error: {e}")

    # ── Snapshot loop + main run ──────────────────────────────────────

    async def _snapshot_loop(self):
        """Каждые SNAPSHOT_INTERVAL_S — agg HRV → push_hrv_snapshot."""
        from .stream import push_hrv_snapshot, SOURCE_POLAR
        from .metrics import hrv_to_baddle_state
        while self._stop_evt is not None and not self._stop_evt.is_set():
            try:
                await asyncio.wait_for(
                    self._stop_evt.wait(), timeout=SNAPSHOT_INTERVAL_S,
                )
            except asyncio.TimeoutError:
                pass  # expected — loop iteration
            if self._stop_evt is None or self._stop_evt.is_set():
                break
            try:
                metrics = self._manager.get_metrics()
                if not metrics:
                    continue
                push_hrv_snapshot(
                    SOURCE_POLAR,
                    rmssd=metrics.get("rmssd"),
                    coherence=metrics.get("coherence"),
                    heart_rate=metrics.get("heart_rate"),
                    lf_hf_ratio=metrics.get("lf_hf_ratio"),
                    stress=hrv_to_baddle_state(metrics).get("stress_level"),
                    confidence=1.0,
                )
            except Exception as e:
                log.debug(f"[polar] snapshot push failed: {e}")

    async def run(self):
        """Block до request_stop(). Snapshot loop в parallel; HR/ACC
        callbacks приходят от bleakheart asynchronously."""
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

    def request_stop(self):
        """Thread-safe stop signal. Caller должен вызывать через
        `loop.call_soon_threadsafe(adapter.request_stop)` если он
        снаружи asyncio loop'а."""
        if self._stop_evt is not None:
            self._stop_evt.set()
