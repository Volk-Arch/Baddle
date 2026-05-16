"""HRV simulator — generates synthetic RR + HRV snapshots для testing без Polar.

Mirrors PolarH10Adapter's stream output (rr_event + hrv_snapshot kinds) — Path A
phase extraction и Path B posteriors update работают одинаково с simulator
data.

Default profile: 75 bpm baseline (800ms RR) + 0.25Hz breath modulation
(±50ms RR amplitude) + Gaussian noise σ=5ms.
"""

from __future__ import annotations

import math
import random
from collections import deque
from typing import Optional

from sensors.stream import SensorReading, SensorStream

from .hrv_metrics import calculate_hrv_metrics


SOURCE = "simulator"
RR_BUFFER_SIZE = 240  # ~2 min at 75 bpm
SNAPSHOT_EVERY_N_BEATS = 20  # ~15s snapshot interval


class HRVSimulator:
    """Synthetic RR stream. Push RR events + HRV snapshots к SensorStream.

    Stateful — tracks next-beat time, RR buffer, beats-since-last-snapshot.
    Call tick(ts) per substrate tick; pushes RR when ts crosses next_beat.
    """

    def __init__(
        self,
        stream: SensorStream,
        baseline_rr_ms: float = 800.0,
        breath_hz: float = 0.25,
        breath_amplitude_ms: float = 50.0,
        noise_sigma_ms: float = 5.0,
        seed: int = 42,
    ):
        self.stream = stream
        self.baseline_rr_ms = baseline_rr_ms
        self.breath_hz = breath_hz
        self.breath_amplitude_ms = breath_amplitude_ms
        self.noise_sigma_ms = noise_sigma_ms
        self._rng = random.Random(seed)
        self._rr_buffer: deque[float] = deque(maxlen=RR_BUFFER_SIZE)
        self._next_beat_ts: float = 0.0
        self._beats_since_snapshot: int = 0
        self.enabled = False

    def tick(self, ts: float) -> int:
        """Per-substrate-tick. Pushes RR if ts ≥ next_beat. Returns # of beats pushed."""
        if not self.enabled:
            return 0
        n_pushed = 0
        while ts >= self._next_beat_ts:
            rr = self._gen_rr(self._next_beat_ts)
            self._rr_buffer.append(rr)
            self.stream.push(SensorReading(
                ts=self._next_beat_ts, source=SOURCE, kind="rr_event",
                metrics={"rr": rr}, confidence=1.0,
            ))
            self._next_beat_ts += rr / 1000.0  # ms → s
            self._beats_since_snapshot += 1
            n_pushed += 1
            if self._beats_since_snapshot >= SNAPSHOT_EVERY_N_BEATS:
                self._push_snapshot(ts)
                self._beats_since_snapshot = 0
        return n_pushed

    def _gen_rr(self, ts: float) -> float:
        """RR = baseline + breath_modulation + noise."""
        breath = self.breath_amplitude_ms * math.sin(2 * math.pi * self.breath_hz * ts)
        noise = self._rng.gauss(0, self.noise_sigma_ms)
        return max(300.0, self.baseline_rr_ms + breath + noise)

    def _push_snapshot(self, ts: float) -> Optional[dict]:
        """Compute HRV metrics from buffer + push к stream (Path B feeds)."""
        if len(self._rr_buffer) < 2:
            return None
        metrics = calculate_hrv_metrics(list(self._rr_buffer))
        stream_metrics: dict[str, float] = {}
        for key, sensor in (
            ("rmssd", "hrv_rmssd"),
            ("coherence", "hrv_coherence"),
            ("lf_hf_ratio", "hrv_stress"),
        ):
            v = metrics.get(key)
            if v is not None:
                stream_metrics[sensor] = float(v)
        if stream_metrics:
            self.stream.push(SensorReading(
                ts=ts, source=SOURCE, kind="hrv_snapshot",
                metrics=stream_metrics, confidence=1.0,
            ))
        return metrics

    def start(self, ts: float) -> None:
        self.enabled = True
        if self._next_beat_ts == 0.0 or self._next_beat_ts < ts:
            self._next_beat_ts = ts

    def stop(self) -> None:
        self.enabled = False
