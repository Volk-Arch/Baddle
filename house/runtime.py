"""Runtime — lean Baddle-Zero house: light, sound & body -> single ZeroCore -> wave audio & motion."""
from __future__ import annotations

from base64 import b64encode
from pathlib import Path
import threading
import time
from typing import Any, Optional

import numpy as np
from scipy.signal import resample_poly

from hearing.cochlea import FRAME_S, SR, pickup
from hearing.cortex import AuditoryCortex
from house.bundle import PersistenceMixin, default_data_path
from house.device import host_threads
from house.substrate import Substrate
from house.swallow import swallowed
from memory.night import SLEEP_S, Night
from vision.imagery import VisualCortex
from vision.look import Vision

EYE_PORTS = ("eye.pan", "eye.tilt")


class Runtime(PersistenceMixin):
    def __init__(self, data_path: str | Path | None = None, auto_load: bool = False,
                 *, seed: int = 42, n: int | None = None, k: int | None = None):
        self._core = threading.RLock()
        self._played = threading.Condition(self._core)
        self._playing = {}
        self.substrate = Substrate.fresh(seed=seed, n=n, k=k)
        self.night = Night()
        self.vision = Vision()
        self.cortex = AuditoryCortex(n=self.substrate.core.n)
        self.imagery = VisualCortex(n=self.substrate.core.n)
        self.drive_run: Optional[Any] = None
        self.radio_feed: Optional[Any] = None
        self.law: dict = {"fov_deg": 90.0, "toe": 0.0}
        self._clock: float = 0.0
        self.turns: list[dict] = []
        self._subscribers: list = []
        self.data_path: Optional[Path] = (
            Path(data_path).expanduser().resolve() if data_path is not None
            else (default_data_path() if auto_load else None)
        )
        self._last_save_ts: Optional[float] = None
        self._last_save_error: Optional[str] = None
        self._save_thread: Optional[Any] = None
        self._save_stop_event: Optional[Any] = None
        self.auto_save_interval_seconds: float = 300.0
        if auto_load and self.data_path is not None and self.data_path.exists():
            self._load_from_file(self.data_path)
        host_threads()

    @property
    def core(self):
        return self.substrate.core

    def _ear(self, pcm):
        common, side = pickup(pcm)
        z = self.core.project(common, tag="ear")
        if side is not None:
            z = z + self.core.project(side, tag="ear.side")
        return z

    def _play(self, run, x, stop):
        # One outstanding clip per producer. The reader releases the core
        # lock while the world advances, including during a chat request.
        key = threading.current_thread()
        if key is run.thread:
            raise RuntimeError("The camera thread cannot wait for its own audio")
        self._playing[key] = (run, x)
        try:
            while len(x) and not (stop and stop.is_set()):
                if self.drive_run is not run or not run.is_alive():
                    raise RuntimeError("Playback interrupted by a stopped camera")
                if not self._played.wait(timeout=5):
                    raise RuntimeError("No camera exposure during audio playback")
                _, x = self._playing[key]
        finally:
            del self._playing[key]

    def _mix(self, pcm, dt):
        if not self._playing:
            return pcm
        n = len(pcm) if pcm is not None else round(dt * SR)
        mixed = np.zeros((n, 2), np.float32) if pcm is None else pcm.copy()
        for key, (run, x) in self._playing.items():
            if self.drive_run is run:
                part = x[:n]
                if part.ndim != mixed.ndim:
                    part = part.mean(axis=1) if mixed.ndim == 1 else part[:, None]
                mixed[:len(part)] += part
                self._playing[key] = (run, x[n:])
        return np.clip(mixed, -1., 1.)

    def hear_audio(self, wav, sr: int = SR, *, source: str = "audio", stop=None) -> dict:
        x = np.asarray(wav, dtype=np.float32)
        if x.size == 0:
            return {"frames": 0, "duration_s": 0.0, "source": source}
        if x.ndim == 2 and x.shape[1] != 2:
            x = x.mean(axis=1)
        duration = len(x) / float(sr)
        if int(sr) != SR:
            x = resample_poly(x, SR, int(sr), axis=0).astype(np.float32)
        frames = int(np.ceil(len(x) / (SR * FRAME_S)))
        with self._core:
            run = self.drive_run
            live = run is not None and run.is_alive()
            if live:
                self._play(run, x, stop)
            else:
                # Only standalone listening owns time. Count real samples,
                # including silence and the final fractional frame.
                start = 0
                for i in range(0, frames, 5):
                    end = min(len(x), round((i + 5) * FRAME_S * SR))
                    if end == start:
                        break
                    dt = (end - start) * duration / len(x)
                    self.core.step(self._ear(x[start:end]), dt)
                    self._clock += dt
                    start = end
                if np.any(x):
                    self.cortex.imprint(self.core.H, x.mean(axis=1) if x.ndim == 2 else x)
        return {"frames": frames, "duration_s": duration, "source": source, "live": live}

    def chat(self, text: str) -> tuple[str, str]:
        """Chat door: text -> Piper TTS WAV -> cochlea -> ZeroCore -> raw wave audio (base64 WAV)."""
        from speech import mouth

        text = (text or "").strip()
        if not text:
            return "", ""
        if not mouth.available():
            raise RuntimeError("Piper TTS недоступен (speech/mouth): чат переводит текст в звук.")
        sr, wav = mouth.synthesize(text)
        self.hear_audio(wav, sr=sr, source="user")
        with self._core:
            zc = self.core
            reply_wave = zc.mismatch if float(zc.mismatch.norm()) > 1e-6 else zc.H
            sr_out, out_wav = self.cortex.decode_audio(reply_wave, n_iter=24)
            audio_b64 = b64encode(mouth.wav_bytes(sr_out, out_wav, 0.88)).decode("ascii")
            dur = len(out_wav) / float(sr_out)
            now_ts = time.time()
            self.turns.append({"role": "user", "text": text, "ts": now_ts, "via": "sound"})
            reply_note = f"〰 волна H ({dur:.2f} с)"
            self.turns.append({"role": "baddle", "text": reply_note, "ts": now_ts + 0.001, "via": "wave"})
            self.turns = self.turns[-200:]
        self.emit("thought", {"text": reply_note, "mode": "wave", "audio": audio_b64})
        return reply_note, audio_b64

    def see(self, frame, frame_right=None, law: dict | None = None, dt: float = 0.1,
            *, body_vec: np.ndarray | None = None, motor_copy=None, explore: bool = False, pcm=None,
            body_ports=(), impact: float = 0.0) -> dict:
        self.law = law or {"fov_deg": 90.0, "toe": 0.0}
        with self._core:
            zc = self.core
            # The effort held since the preceding exposure moves the eye.
            # В живом исследовании (`explore=True`) к выученной волне `EYE_PORTS`
            # добавляется врождённый саккадный рефлекс верхних бугорков;
            # фактическое усилие честно идёт в копию `ocular`, чтобы `W` учился саккадам.
            effort = zc.act(EYE_PORTS)
            if explore:
                reflex = self.vision.reflex_effort()
                effort = np.clip(np.asarray(effort, dtype=float) + reflex, -1.0, 1.0).tolist()
            velocity = self.vision.move(effort, dt)
            orbit = np.concatenate((self.vision.proprioception, velocity))
            ocular = zc.motor_copy_wave(EYE_PORTS, effort)
            if ocular is not None:
                motor_copy = ocular if motor_copy is None else motor_copy + ocular
            vis = self.vision.see(frame, frame_right, self.law)
            z = zc.project(vis["features"], tag="eye")
            if np.any(orbit):
                z = z + zc.project(orbit, tag="orbit")
            if body_vec is not None and np.any(body_vec):
                z = z + zc.project(body_vec, tag="body")
            pcm = self._mix(pcm, dt)
            audible = pcm is not None and np.any(pcm)
            if audible:
                z = z + self._ear(pcm)
            out = zc.step(z, dt, motor_copy=motor_copy, explore=explore,
                          windings=(*body_ports, *EYE_PORTS), impact=impact)
            self._clock += float(dt)
            self.imagery.imprint("eye", zc.H, frame)
            if audible:
                self.cortex.imprint(zc.H, pcm.mean(axis=1) if pcm.ndim == 2 else pcm)
            self._played.notify_all()
            return {**vis, **out, "pcm": pcm}

    def sleep(self, span_s: float = SLEEP_S) -> dict:
        with self._core:
            p0 = self.night.pressure(self.core.mass())
            self.core.sleep(float(span_s))
            self.vision.interrupt()
            self.night.woke(self.core.mass())
            return {"pressure": float(p0), "slept_s": float(span_s)}

    def reset_memory(self) -> None:
        with self._core:
            n, k, seed = self.core.n, self.core.k, self.core.seed
            self.substrate = Substrate.fresh(seed=seed, n=n, k=k)
            self.cortex = AuditoryCortex(n=n)
            self.imagery = VisualCortex(n=n)
            self.vision.interrupt()
            self.turns.clear()
            self.world_state = None
            self._clock = 0.0

    def hear_wave_thought(self, wave=None, n_iter: int = 32) -> tuple[int, np.ndarray]:
        with self._core:
            return self.cortex.decode_audio(self.core.H if wave is None else wave, n_iter=n_iter)

    def imagine_jpeg(self, wave=None, out_size: int = 192) -> bytes:
        with self._core:
            return self.imagery.imagine_jpeg(self.core.H if wave is None else wave, out_size=out_size)

    def crystal_jpeg(self, size: int = 240) -> bytes:
        with self._core:
            return self.imagery.crystal_jpeg(self.core.H, self.core.mismatch, self.core.motor_wave, size=size)

    def subscribe(self, q) -> None:
        self._subscribers.append(q)

    def unsubscribe(self, q) -> None:
        if q in self._subscribers:
            self._subscribers.remove(q)

    def emit(self, kind: str, payload: dict) -> None:
        evt = {**payload, "kind": kind, "ts": time.time()}
        for q in list(self._subscribers):
            try:
                q.put_nowait(evt)
            except Exception:
                swallowed()
