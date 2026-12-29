"""Binary .baddle persistence (ZIP: ZeroCore.W, V1 M_vis, M_aud, clock & world_state)."""
from __future__ import annotations

import io
import json
import os
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from house.substrate import Substrate
from house.swallow import swallowed

_REPO_ROOT = Path(__file__).resolve().parent.parent
MEMORY_DIR = _REPO_ROOT / "data" / "zero"
_DEFAULT_DATA_PATH = MEMORY_DIR / "baddle.baddle"
BUNDLE_VERSION = "baddle-zero-2.0"


def default_data_path() -> Path:
    env = os.environ.get("BADDLE_DATA_PATH", "").strip()
    return Path(env).expanduser().resolve() if env else _DEFAULT_DATA_PATH


def _pack_binary(data: dict, target_file) -> None:
    meta = {k: v for k, v in data.items() if k not in ("soul", "cortex", "imagery")}
    arrays: dict[str, np.ndarray] = {}
    soul = dict(data["soul"])
    zc = dict(soul["zero_core"])
    w = zc.pop("crystal_W", None)
    if w is not None and np.any(w):
        w = np.asarray(w, dtype=np.complex64)
        arrays["crystal_W_re"] = w.real.astype(np.float16)
        arrays["crystal_W_im"] = w.imag.astype(np.float16)
    soul["zero_core"] = zc
    meta["soul"] = soul
    for key, arr_name in (("cortex", "M_aud"), ("imagery", "M_vis")):
        if key in data and isinstance(data[key], dict):
            sub = dict(data[key])
            arr = sub.pop(arr_name, None)
            if arr is not None and np.any(arr):
                arr = np.asarray(arr, dtype=np.complex64)
                arrays[f"{key}_{arr_name}_re"] = arr.real.astype(np.float16)
                arrays[f"{key}_{arr_name}_im"] = arr.imag.astype(np.float16)
            meta[key] = sub
    with zipfile.ZipFile(target_file, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("meta.json", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        for name, arr in arrays.items():
            buf = io.BytesIO()
            np.save(buf, arr, allow_pickle=False)
            zf.writestr(f"{name}.npy", buf.getvalue())


def _unpack_binary(source) -> dict:
    with zipfile.ZipFile(source, mode="r") as zf:
        data = json.loads(zf.read("meta.json").decode("utf-8"))
        names = set(zf.namelist())
        load = lambda k: np.load(io.BytesIO(zf.read(f"{k}.npy")), allow_pickle=False)  # noqa: E731
        if "crystal_W_re.npy" in names:
            data["soul"]["zero_core"]["crystal_W"] = load("crystal_W_re").astype(np.float32) + 1j * load("crystal_W_im").astype(np.float32)
        for key, arr_name in (("cortex", "M_aud"), ("imagery", "M_vis")):
            if key in data and isinstance(data[key], dict) and f"{key}_{arr_name}_re.npy" in names:
                data[key][arr_name] = load(f"{key}_{arr_name}_re").astype(np.float32) + 1j * load(f"{key}_{arr_name}_im").astype(np.float32)
    return data


class PersistenceMixin:
    world_state: dict | None = None

    def _snapshot(self) -> dict[str, Any]:
        with self._core:
            return {
                "version": BUNDLE_VERSION,
                "saved_at": time.time(),
                "clock": float(self._clock),
                "soul": self.substrate.to_dict(),
                "night": self.night.to_dict(),
                "cortex": self.cortex.to_dict(),
                "imagery": self.imagery.to_dict(),
                "turns": list(self.turns),
                "world": self.world_state,
            }

    def save(self, path: str | Path | None = None, *, activate: bool = True) -> dict[str, Any]:
        target = Path(path).expanduser().resolve() if path is not None else (self.data_path or default_data_path())
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            data = self._snapshot()
            fd, tmp = tempfile.mkstemp(dir=str(target.parent), prefix=".baddle_", suffix=".tmp")
            os.close(fd)
            try:
                _pack_binary(data, tmp)
                os.replace(tmp, target)
            except BaseException:
                if os.path.exists(tmp):
                    os.remove(tmp)
                raise
            if activate:
                self.data_path = target
                self._last_save_ts = time.time()
                self._last_save_error = None
            return {"ok": True, "path": str(target), "bytes": target.stat().st_size, "saved_at": time.time()}
        except Exception as exc:
            self._last_save_error = str(exc)
            return {"ok": False, "path": str(target), "error": str(exc)}

    def load(self, path: str | Path | None = None, *, activate: bool = True) -> dict[str, Any]:
        target = Path(path).expanduser().resolve() if path is not None else (self.data_path or default_data_path())
        if not target.exists():
            return {"ok": False, "path": str(target), "error": "file not found"}
        try:
            self._load_from_file(target)
            if activate:
                self.data_path = target
            return {"ok": True, "path": str(target)}
        except Exception as exc:
            return {"ok": False, "path": str(target), "error": str(exc)}

    def _load_from_file(self, path: Path) -> None:
        from hearing.cortex import AuditoryCortex
        from memory.night import Night
        from vision.imagery import VisualCortex

        data = _unpack_binary(path)
        if data.get("version") != BUNDLE_VERSION:
            raise ValueError(f"Unsupported bundle version: {data.get('version')!r}")
        with self._core:
            self.substrate = Substrate.from_dict(data["soul"])
            self.night = Night()
            if "night" in data and isinstance(data["night"], dict):
                self.night.wake(data["night"])
            self.cortex = AuditoryCortex.from_dict(data["cortex"]) if "cortex" in data else AuditoryCortex(self.substrate.core.n)
            self.imagery = VisualCortex.from_dict(data["imagery"]) if "imagery" in data else VisualCortex(self.substrate.core.n)
            self._clock = float(data["clock"]) if "clock" in data else 0.0
            self.turns = list(data["turns"]) if "turns" in data else []
            self.world_state = data["world"] if "world" in data else None
            self.vision.interrupt()

    def persistence_status(self) -> dict[str, Any]:
        return {
            "path": str(self.data_path) if self.data_path else None,
            "last_save_ts": self._last_save_ts,
            "last_error": self._last_save_error,
            "interval_s": self.auto_save_interval_seconds,
        }

    def start_auto_save(self, interval_seconds: float = 300.0) -> None:
        self.auto_save_interval_seconds = float(interval_seconds)
        if self._save_thread is not None and self._save_thread.is_alive():
            return
        stop = self._save_stop_event = threading.Event()

        def _loop():
            while not stop.wait(self.auto_save_interval_seconds):
                try:
                    self.save()
                except Exception:
                    swallowed()

        self._save_thread = threading.Thread(target=_loop, daemon=True, name="baddle-autosave")
        self._save_thread.start()

    def stop_auto_save(self) -> None:
        if self._save_stop_event is not None:
            self._save_stop_event.set()
        self._save_thread = None
