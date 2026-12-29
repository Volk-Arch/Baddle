"""Runtime — lean Baddle-Zero house: light, sound & body -> single ZeroCore -> wave audio & motion."""
from __future__ import annotations

from base64 import b64encode
from pathlib import Path
import threading
import time
from typing import Any, Optional

import numpy as np
from scipy.signal import resample_poly

from hearing.cochlea import FRAME_S, SR, envelope_frames
from hearing.cortex import AuditoryCortex
from house.bundle import PersistenceMixin, default_data_path
from house.device import host_threads
from house.substrate import Substrate
from house.swallow import swallowed
from memory.night import SLEEP_S, Night
from vision.imagery import VisualCortex
from vision.look import Vision


class Runtime(PersistenceMixin):
    def __init__(self, data_path: str | Path | None = None, auto_load: bool = False,
                 *, seed: int = 42, n: int | None = None, k: int | None = None):
        self._core = threading.RLock()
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

    def hear_audio(self, wav, sr: int = SR, *, source: str = "audio") -> dict:
        x = np.asarray(wav, dtype=np.float32)
        if x.ndim > 1:
            x = x.mean(axis=1)
        x = x.reshape(-1)
        if x.size == 0:
            return {"frames": 0, "duration_s": 0.0, "source": source}
        if int(sr) != SR:
            x = resample_poly(x, SR, int(sr)).astype(np.float32)
        env = envelope_frames(x)
        if env.shape[0] == 0:
            return {"frames": 0, "duration_s": 0.0, "source": source}
        chunk = 5
        with self._core:
            zc = self.core
            for i in range(0, env.shape[0], chunk):
                seg = env[i : i + chunk]
                vec = np.log1p(20.0 * seg.mean(axis=0)).astype(np.float32)
                nrm = float(np.linalg.norm(vec))
                if nrm <= 1e-6:
                    continue
                vec = vec / (0.25 + nrm)
                dt = float(len(seg)) * FRAME_S
                zc.step(zc.project(vec, tag="ear"), dt)
                self._clock += dt
            self.cortex.imprint(zc.H, x)
        return {"frames": int(env.shape[0]), "duration_s": float(x.size / SR), "source": source}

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
            *, body_vec: np.ndarray | None = None, motor_copy=None, explore: bool = False) -> dict:
        self.law = law or {"fov_deg": 90.0, "toe": 0.0}
        with self._core:
            vis = self.vision.see(frame, frame_right, self.law)
            zc = self.core
            z = zc.project(vis["features"], tag="eye")
            if body_vec is not None and np.any(body_vec):
                z = z + zc.project(body_vec, tag="body")
            out = zc.step(z, dt, motor_copy=motor_copy, explore=explore)
            self._clock += float(dt)
            self.imagery.imprint("eye", zc.H, frame)
            return {**vis, **out}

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
