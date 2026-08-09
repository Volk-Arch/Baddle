"""Radio — a real continuous sound stream into the substrate's ear.

«Дешёвые связи с реальностью» (roadmap): the cheapest REAL sensory feed, because the EAR already
exists. The substrate hears a continuous stream of the real world — radio / a podcast / ambient —
exactly the way the live microphone does (`/ws/audio` → `feed_audio(streaming=True)`): NOT pre-cut
snapshots, but a FLOW whose spectral evolution the cochlea follows in real time and whose sound
EVENTS the VAD carves out itself. Everything downstream is the existing `sound_memory` organ
(perceive → segment → remember → recognise → felt-binding), the cortex, and self-learning. The only
new thing here is the feeder: pull a source, hand its samples to the same `feed_audio` the mic uses.

A heard sound that repeats (a jingle, a refrain) is recognised (`heard_familiar_sound`); a sound met
in a good moment colours the mood when it returns (Pavlov, already in sound_memory). So a real audio
stream is a real causal world the substrate can learn from — material the drift turns into gaps.

This file is JUST the source→ear feeder; the perception lives in process/sound_memory.
"""
from __future__ import annotations

import threading
import time

import numpy as np
from utils.swallow import swallowed

# Cochlear sample rate (adapters/phase_cochlear.CochlearPhaseAdapter default). The stream must arrive
# at this rate — same as the mic WS contract — so resample on load, not in the hot feed loop.
COCHLEAR_SR = 22050
# Chunk size handed to feed_audio per step — the mic WS sends 256-512 Float32 samples per message;
# match it so the cochlea sees the same real-time granularity (a flow of small frames, not big clips).
STREAM_CHUNK = 512


def stream_into_ear(rt, samples, chunk: int = STREAM_CHUNK, on_event=None) -> int:
    """Play a mono waveform (already at the cochlear sr) into the substrate's ear EXACTLY as the live
    mic WebSocket does — a continuous run of small chunks through `rt.feed_audio(streaming=True)`. The
    cochlea hears the spectral evolution in real time; the VAD segments sound events out of the FLOW.
    Returns how many chunks were fed. `on_event(i)` (optional) is called after each chunk for a probe
    to tick the substrate / read state between frames, mirroring the per-message live loop."""
    samples = np.asarray(samples, dtype=np.float32)
    fed = 0
    for i in range(0, len(samples), chunk):
        c = samples[i:i + chunk]
        if c.size == 0:
            break
        try:
            rt.feed_audio(c, streaming=True)
        except Exception:
            swallowed()
        fed += 1
        if on_event is not None:
            try:
                on_event(fed)
            except Exception:
                swallowed()
    return fed


class RadioFeed:
    """A LIVE radio into the ear — the difference from the mic: it is a clean digital feed the
    substrate can turn on ITSELF, without a human playing sound aloud in the room. A background
    thread plays a source into `feed_audio(streaming=True)` at REAL-TIME pace (the cochlea hears
    natural speed while the tick loop processes), looping the source into a continuous station and
    ending after a bounded session — start/stop like a drive, so a self-goal can «tune in» when
    bored + alone and the resolver closes it when the session ends (mirror of the autonomous ride).

    The perception downstream is entirely the existing organ (radio_probe verified it): the VAD
    carves sound EVENTS from the flow, sound_memory remembers + recognises them, a jingle met in a
    good moment colours the mood when it returns (Pavlov). This class is JUST the paced feeder."""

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
        self.chunks_fed = 0
        self.started_ts: "float | None" = None
        self.error: "str | None" = None

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self) -> "RadioFeed":
        self.started_ts = time.time()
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
        dt = self.chunk / float(COCHLEAR_SR)          # real-time seconds one chunk represents
        pos = 0
        t0 = time.perf_counter()
        next_t = t0
        try:
            while not self.stop_event.is_set():
                if self.duration_s is not None and (time.perf_counter() - t0) >= self.duration_s:
                    break
                end = pos + self.chunk
                c = self.samples[pos:end]
                pos = end
                if pos >= n:                          # ran off the end
                    if self.loop:
                        pos = 0                       # wrap — the station keeps playing
                    else:
                        if c.size:
                            self._feed(c)
                        break
                if c.size:
                    self._feed(c)
                next_t += dt                          # pace to real time; a slow tick just shifts phase
                delay = next_t - time.perf_counter()
                if delay > 0:
                    self.stop_event.wait(delay)
                else:
                    next_t = time.perf_counter()
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"

    def _feed(self, c) -> None:
        try:
            self.rt.feed_audio(c, streaming=True)     # EXACTLY the mic path — perceive + VAD + remember
            self.rt._last_stream_wall = time.time()   # a live stream = NOT rest (the ride/consolidation
            #                                           read this; keeps ride↔radio mutually exclusive)
            self.chunks_fed += 1
        except Exception:
            swallowed()


def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Linear resample to the cochlear sr. Good enough for a perceptual front-end (the cochlea
    band-passes anyway); avoids a scipy dependency in the hot path."""
    if sr_in == sr_out or len(x) == 0:
        return x.astype(np.float32)
    n_out = int(round(len(x) * float(sr_out) / float(sr_in)))
    if n_out <= 0:
        return np.zeros(0, dtype=np.float32)
    idx = np.linspace(0.0, len(x), n_out, endpoint=False)
    return np.interp(idx, np.arange(len(x)), x).astype(np.float32)


def load_audio(path: str, target_sr: int = COCHLEAR_SR) -> np.ndarray:
    """Decode an audio file to MONO float at the cochlear sr. WAV via the stdlib `wave` (no deps);
    other formats (mp3/aac) try `soundfile` if present, else raise with a clear hint. Returns a 1-D
    float32 array. Record a few minutes of radio to a .wav and point this at it for the live feed."""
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
            data = data.reshape(-1, ch).mean(axis=1)   # downmix to mono
        return _resample(data, sr, target_sr)
    try:
        import soundfile as sf
    except Exception as e:
        raise RuntimeError(
            f"can't decode {path!r}: WAV works out of the box; for mp3/aac install `soundfile` "
            f"(libsndfile) or convert to WAV. ({e})")
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return _resample(data.mean(axis=1), sr, target_sr)
