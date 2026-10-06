"""Radio — a sound source → the ear's `feed_audio(streaming=True)` (the mic path), real-time pace."""
from __future__ import annotations

import threading
import time

import numpy as np
from house.swallow import swallowed

# cochlear rate, Гц — the mic contract; resample on load
COCHLEAR_SR = 22050
STREAM_CHUNK = 512            # samples per feed — a flow of small frames, not clips


class RadioFeed:
    """Thread feeding the source, looping until `stop()` or `duration_s`."""

    def __init__(self, rt, samples, chunk: int = STREAM_CHUNK, loop: bool = True,
                 duration_s: "float | None" = None, label: str = "radio"):
        self.rt = rt
        self.samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        self.chunk = int(chunk)
        self.loop = bool(loop)
        self.duration_s = float(duration_s) if duration_s else None
        self.label = str(label)
        self.stop_event = threading.Event()
        self.thread: "threading.Thread | None" = None

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self) -> "RadioFeed":
        self.thread = threading.Thread(target=self._loop, name="baddle-radio", daemon=True)
        self.thread.start()
        return self

    def stop(self, join_timeout: float = 2.0) -> None:
        self.stop_event.set()
        t = self.thread
        if t is not None and t.is_alive():
            t.join(timeout=join_timeout)

    def _loop(self) -> None:
        n = len(self.samples)
        if n == 0:
            return
        dt = self.chunk / float(COCHLEAR_SR)          # s per chunk
        pos = 0
        t0 = time.perf_counter()
        next_t = t0
        while not self.stop_event.is_set():
            if self.duration_s is not None and (time.perf_counter() - t0) >= self.duration_s:
                break
            end = pos + self.chunk
            c = self.samples[pos:end]
            pos = end
            if pos >= n:
                if self.loop:
                    pos = 0
                else:
                    if c.size:
                        self._feed(c)
                    break
            if c.size:
                self._feed(c)
            next_t += dt                              # a slow tick just shifts phase
            delay = next_t - time.perf_counter()
            if delay > 0:
                self.stop_event.wait(delay)
            else:
                next_t = time.perf_counter()

    def _feed(self, c) -> None:
        try:
            self.rt.ear.feed_audio(c, streaming=True, source="radio")
        except Exception:
            swallowed()


def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Linear resample (the cochlea band-passes anyway)."""
    if sr_in == sr_out or len(x) == 0:
        return x.astype(np.float32)
    n_out = int(round(len(x) * float(sr_out) / float(sr_in)))
    if n_out <= 0:
        return np.zeros(0, dtype=np.float32)
    idx = np.linspace(0.0, len(x), n_out, endpoint=False)
    return np.interp(idx, np.arange(len(x)), x).astype(np.float32)


def load_audio(path: str, target_sr: int = COCHLEAR_SR) -> np.ndarray:
    """Audio file → mono float32 at the cochlear rate (non-WAV needs `soundfile`)."""
    lower = path.lower()
    if lower.endswith(".wav"):
        import wave
        with wave.open(path, "rb") as w:
            sr = w.getframerate()
            n = w.getnframes()
            ch = w.getnchannels()
            sw = w.getsampwidth()
            raw = w.readframes(n)
        dtype = {1: np.int8, 2: np.int16, 4: np.int32}.get(sw)
        if dtype is None:
            raise ValueError(f"unsupported WAV sample width {sw}")
        data = np.frombuffer(raw, dtype=dtype).astype(np.float32)
        if sw == 1:               # 8-bit PCM is unsigned, centred at 128
            data = (data - 128.0)
        data /= float(np.iinfo(dtype).max if sw > 1 else 128)
        if ch > 1:
            data = data.reshape(-1, ch).mean(axis=1)
        return _resample(data, sr, target_sr)
    try:
        import soundfile as sf
    except Exception as e:
        raise RuntimeError(
            f"can't decode {path!r}: WAV works out of the box; for mp3/aac install `soundfile` "
            f"(libsndfile) or convert to WAV. ({e})")
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return _resample(data.mean(axis=1), sr, target_sr)
