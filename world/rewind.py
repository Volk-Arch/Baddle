"""Bounded index for two stationary cameras and optional room audio."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from io import BytesIO
from threading import Lock

import numpy as np
from PIL import Image

PCM_RATE = 22050


@dataclass(frozen=True)
class Exposure:
    seq: int
    views: tuple[bytes, bytes]
    changes: np.ndarray
    telemetry: dict | None
    markers: dict | None = None
    pcm: bytes = b""  # Signed PCM16 LE, interleaved left/right when stereo.
    audio_channels: int = 1

    @property
    def region(self):
        return self.telemetry.get("region") if self.telemetry else None


class Rewind:
    # Mean RGB per small patch. Compare against last confirmed appearance,
    # not just against the previous frame (which would miss slow changes).
    WIDTH, HEIGHT = 64, 36

    def __init__(self, capacity=600):
        self._frames = deque(maxlen=capacity)
        self._lock = Lock()
        self._reference = self._previous = None
        self._region = None
        self._reader = None

    def push(self, seq, views, telemetry=None, *, pcm=None):
        def grid(jpg):
            with Image.open(BytesIO(jpg)) as im:
                im.draft("RGB", (self.WIDTH, self.HEIGHT))
                return np.asarray(im.convert("RGB").resize((self.WIDTH, self.HEIGHT), Image.Resampling.BOX),
                                  dtype=np.int16)

        audio = b""
        channels = 1
        if pcm is not None:
            # Inverse of Room's conversion. Keep the original gain and the
            # actual number of samples, including long controller intervals.
            samples = np.asarray(pcm, dtype=np.float32)
            if samples.ndim == 2 and samples.shape[1] == 2:
                channels = 2
            elif samples.ndim != 1:
                raise ValueError("REWIND expects mono or left/right audio")
            audio = np.rint(samples * 32768.).clip(-32768, 32767).astype("<i2").tobytes()
        now = np.stack([grid(jpg) for jpg in views])
        region = telemetry.get("region") if telemetry else None
        if self._reference is None or region != self._region:
            self._reference = self._previous = now.copy()
            self._region = region
        # Count only changes supported by two successive samples in the same direction.
        delta = now - self._reference
        prior = self._previous - self._reference
        changed = ((delta * np.sign(prior) >= 24) & (np.abs(prior) >= 24)).any(axis=3)
        self._reference[changed] = now[changed]
        self._previous = now
        markers = None
        if region == "bench":
            if self._reader is None:
                from world.assembly import TagCamera
                self._reader = TagCamera()
            markers = self._reader.locate(views[1])
        with self._lock:
            self._frames.append(Exposure(seq, views, changed, telemetry, markers, audio, channels))

    def has_audio(self):
        with self._lock:
            return any(f.pcm for f in reversed(self._frames))

    def limits(self):
        with self._lock:
            return (self._frames[0].seq, self._frames[-1].seq) if self._frames else (0, 0)

    def snapshot(self):
        with self._lock:
            return tuple(self._frames)

    def exposure(self, seq):
        with self._lock:
            if not self._frames:
                return None
            i = seq - self._frames[0].seq
            if 0 <= i < len(self._frames) and self._frames[i].seq == seq:
                return self._frames[i]
            return None

    def jpeg(self, camera, seq):
        frame = self.exposure(seq)
        return None if frame is None else frame.views[camera]

    def history(self, camera, x, y, seq=None):
        row = min(int(y * self.HEIGHT), self.HEIGHT - 1)
        col = min(int(x * self.WIDTH), self.WIDTH - 1)
        frames = self.snapshot()
        if not frames:
            return []
        index = -1 if seq is None else seq - frames[0].seq
        if seq is not None and not (0 <= index < len(frames) and frames[index].seq == seq):
            return []
        target = frames[index].region
        return [f.seq for f in frames if f.region == target and f.changes[camera, row, col]]
