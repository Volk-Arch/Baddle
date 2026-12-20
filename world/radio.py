"""Радио передаёт PCM непрерывно. Границы пакетов не закрывают эпизоды."""
from __future__ import annotations

import shutil
import subprocess
import threading
import time
import wave
from pathlib import Path

import numpy as np

from hearing.cochlea import SR
from house.swallow import swallowed


def load_audio(path_or_url: str, target_sr: int = SR, max_seconds: float = 0.0) -> tuple[int, np.ndarray]:
    """Декодирует аудиофайл (WAV / MP3 / OGG / FLAC / URL) в mono float32 на частоте улитки `target_sr`."""
    src = str(path_or_url).strip()
    if not src:
        return target_sr, np.zeros(0, dtype=np.float32)
    is_url = src.startswith(("http://", "https://"))
    if not is_url and src.lower().endswith(".wav") and Path(src).exists():
        with wave.open(src, "rb") as w:
            sr_in, ch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
            raw = w.readframes(w.getnframes())
        if sw == 2:
            x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 4:
            x = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        if ch > 1:
            x = x.reshape(-1, ch).mean(axis=1)
        if sr_in != target_sr and x.size > 1:
            n_out = max(1, int(round(x.size * (target_sr / float(sr_in)))))
            x = np.interp(np.linspace(0.0, x.size - 1.0, n_out, dtype=np.float32),
                          np.arange(x.size, dtype=np.float32), x).astype(np.float32)
        return target_sr, (x[: int(round(max_seconds * target_sr))] if max_seconds > 0.0 else x)

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("для декодирования не-WAV / интернет-радио нужен ffmpeg в PATH")
    cmd = [ffmpeg, "-nostdin", "-loglevel", "error", "-i", src]
    if max_seconds > 0.0:
        cmd += ["-t", str(float(max_seconds))]
    cmd += ["-ac", "1", "-ar", str(int(target_sr)), "-f", "f32le", "pipe:1"]
    r = subprocess.run(cmd, capture_output=True, timeout=60, check=True)
    return target_sr, np.frombuffer(r.stdout, dtype=np.float32).copy()


class RadioFeed:
    """Одно состояние уха переживает все порции приёмника."""

    def __init__(self, rt, source: str, chunk_s: float = 0.12, realtime: bool = True, loop: bool = False):
        self.rt = rt
        self.source = str(source).strip()
        self.chunk_s = max(0.03, float(chunk_s))
        self._stream = None
        self.realtime = bool(realtime)
        self.loop = bool(loop)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.events_heard: int = 0
        self.chunks_fed: int = 0
        self.error: str | None = None

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.is_alive():
            return
        self._stop.clear()
        self.error = None
        self._thread = threading.Thread(target=self._run, daemon=True, name="baddle-radio")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def _play(self, seg):
        # Стенка просыпается реже, чем приходят пакеты. Держим в очереди
        # текущий и следующий миг дома, без ожидания конца каждого пакета.
        owned = self.rt._clock_owned()
        res = self.rt.hear_stream(self._stream, seg, live_out=not owned)
        self.chunks_fed += 1
        self.events_heard += int(res["events"])
        if owned:
            self.rt.hear_out(res["end"] - 2*self.rt.MOMENT_S)

    def _run(self) -> None:
        try:
            from hearing.stream import SoundStream
            self._stream = SoundStream(self.rt.substrate.belief_core, SR)
            if self.source.startswith(("http://", "https://")):
                self._run_url_stream()
            else:
                self._run_file()
            last = self.rt.hear_stream(self._stream, [], final=True)
            self.events_heard += last["events"]
        except Exception as e:
            self.error = str(e)
            swallowed()
        finally:
            self._stream = None

    def _run_file(self) -> None:
        sr, pcm = load_audio(self.source, target_sr=SR)
        if pcm.size == 0:
            return
        step = int(round(self.chunk_s * sr))
        while not self._stop.is_set():
            for i in range(0, pcm.size, step):
                if self._stop.is_set():
                    return
                t0 = time.perf_counter()
                seg = pcm[i: i + step]
                self._play(seg)
                if self.realtime and not self.rt._clock_owned():
                    rem = (seg.size / float(sr)) - (time.perf_counter() - t0)
                    if rem > 0.0:
                        self._stop.wait(rem)
            if not self.loop:
                break

    def _run_url_stream(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("для интернет-радио нужен ffmpeg в PATH")
        cmd = [ffmpeg, "-nostdin", "-loglevel", "error", "-i", self.source,
               "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        n_bytes = int(round(self.chunk_s * SR)) * 4
        try:
            while not self._stop.is_set():
                buf = proc.stdout.read(n_bytes) if proc.stdout else b""
                if not buf:
                    break
                seg = np.frombuffer(buf, dtype=np.float32).copy()
                if seg.size > 0:
                    self._play(seg)
        finally:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                swallowed()

    def state(self) -> dict:
        return {"running": self.is_alive(), "source": self.source,
                "chunks_fed": int(self.chunks_fed), "events_heard": int(self.events_heard), "error": self.error}
