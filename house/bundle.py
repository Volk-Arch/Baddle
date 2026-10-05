"""Сохранение и загрузка одного бандла: душа (субстрат) ⊕ лента реплик ⊕ голоса ⊕ ухо ⊕ вещи и места ⊕ часы.
Примитивы ввода-вывода — в `persistence_io` (лист без импорта рантайма)."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from house.substrate import Substrate
from .bundle_io import (
    BUNDLE_VERSION,
    default_data_path,
    dumps_bundle,
    _load_runtime_config_file,
    _save_runtime_config_file,
)
from house.swallow import swallowed


class PersistenceMixin:
    def _bundle(self) -> dict:
        """Бандл связки. Вектор состояния и буферы мига не сохраняются — оседают заново. Снимается под замком
        ядра: ядро и гиппокамп пишут из потоков мысли, узнавания, речи и уха."""
        import time as _time
        with self._core:
            return {
                "version": BUNDLE_VERSION,
                "saved_at": _time.time(),
                "soul": self.substrate.to_dict(),
                "turns": list(self._chat_turns),
                "voices": self.ear.to_dict(),
                "hearing": self.ear._hearing.to_dict(),
                "things": (self.thing._things.to_dict() if self.thing._things is not None else None),
                "familiar": (self.thing._fam.to_dict() if self.thing._fam is not None else None),   # знакомость видов по словам
                "scene_map": self.place._scene_map_to_dict(),
                "cerebellum": (self._cerebellum.to_dict() if self._cerebellum is not None else None),   # чем тело отвечает на свой акт
                "witness": self.vision.cone.witness_to_dict(),    # свидетели пути — прожитая анатомия глаз (на своей камере)
                "meaning": self.vision.cone.meaning_to_dict(),    # смысл прочтённого — прожитый исходом акта
                "acts": self.acts.to_dict(),                 # что делают звенья — процедурная память
                "mouth": self.mouth.to_dict(),               # порог рта — выучен исходом отчётов
                "loop": {"ts": float(self.loop.ts), "mass_waking": float(self._mass_waking)},   # давление сна — от неё
            }

    def save(self, path: str | Path | None = None) -> dict[str, Any]:
        target = (Path(path).expanduser().resolve() if path is not None
                  else (self.data_path or default_data_path()))
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            data = self._bundle()
            payload = dumps_bundle(data)
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent,
                                             delete=False, suffix=".tmp") as tmp:
                tmp.write(payload)
                tmp_path = tmp.name
            os.replace(tmp_path, target)
            self._last_save_ts = data["saved_at"]
            self._last_save_error = None
            if self.data_path is None:
                self.data_path = target
            return {"ok": True, "path": str(target), "bytes": len(payload.encode("utf-8")),
                    "saved_at": data["saved_at"]}
        except Exception as e:
            self._last_save_error = str(e)
            return {"ok": False, "error": str(e), "path": str(target)}

    def _load_from_file(self, path: str | Path) -> None:
        import time as _time
        import numpy as _np
        source = Path(path).expanduser().resolve()
        with source.open("r", encoding="utf-8") as f:
            data = json.load(f)
        version = data.get("version")
        if version != BUNDLE_VERSION:
            raise ValueError(f"Bundle version mismatch: file={version!r}, current={BUNDLE_VERSION!r}")
        new_substrate = Substrate.from_dict(data["soul"])
        loop_data = data["loop"]
        self.substrate = new_substrate
        self.loop.substrate = self.substrate
        self._chat_turns = [dict(t) for t in (data.get("turns") or [])]
        self.ear.load_dict(data["voices"])
        self.ear._hearing.load_dict(data["hearing"])
        tf = data.get("things")
        if tf:
            from memory.visual import ObjectFiles
            self.thing._things = ObjectFiles.from_dict(tf)
        fm = data.get("familiar")
        if fm:
            from memory.visual import Familiar
            self.thing._fam = Familiar.from_dict(fm)
        self.place._scene_map_from_dict(data.get("scene_map"))
        notes = []
        pf = self.place._places
        if pf is not None and pf.n and int(pf.V.shape[1]) != self.place.layout_width():
            # карта мест другой раскладки (другого кода места) просыпается холодной: её виды этой раскладкой не читаются
            dead = {f"место:p{w}" for w in range(int(pf.lived.size))}
            if self.substrate.belief_core is not None:
                self.substrate.belief_core.forget(dead)
            self.place._places = None
            notes.append(f"places of layout width {int(pf.V.shape[1])} (now {self.place.layout_width()}) wake cold")
        _cb = data.get("cerebellum")
        if _cb:
            from body.cerebellum import Cerebellum
            self._cerebellum = Cerebellum.from_dict(_cb)
        # прожитое тела, которого связка не несёт, просыпается холодным — и говорит об этом (`load` → notes)
        if "witness" not in data:
            notes.append("witness absent: the eye witnesses wake cold")
        elif data["witness"] is not None:
            self.vision.cone.witness_from_dict(data["witness"])
        self.vision.cone.meaning_from_dict(data["meaning"])
        if "acts" not in data:
            notes.append("acts absent: the links wake cold")
        else:
            self.acts.from_dict(data["acts"])
        from speech.mouth import Release
        self.mouth = Release.from_dict(data["mouth"])
        self._last_load_note = notes
        self.loop.ts = float(loop_data["ts"])
        self._mass_waking = float(loop_data["mass_waking"])
        self.data_path = source
        self._last_load_ts = _time.time()

    def load(self, path: str | Path | None = None) -> dict[str, Any]:
        target = (Path(path).expanduser().resolve() if path is not None
                  else (self.data_path or default_data_path()))
        if not target.exists():
            return {"ok": False, "error": "file not found", "path": str(target)}
        try:
            self._load_from_file(target)
            if path is not None:
                self.data_path = target
            return {"ok": True, "path": str(target), "loaded_at": self._last_load_ts, "notes": list(self._last_load_note)}
        except Exception as e:
            self._last_save_error = f"load failed: {e}"
            return {"ok": False, "error": str(e), "path": str(target)}

    def persistence_status(self) -> dict[str, Any]:
        import time as _time
        path = self.data_path or default_data_path()
        exists = path.exists()
        now = _time.time()
        active_resolved = str(path.resolve())
        bundles: list[dict[str, Any]] = []
        try:
            for f in sorted(path.parent.glob("*.json")):
                if f.name == "runtime_config.json":
                    continue
                bundles.append({"name": f.stem, "path": str(f), "active": str(f.resolve()) == active_resolved})
        except Exception:
            bundles = []
        return {
            "path": str(path), "exists": exists,
            "bundles": bundles, "last_save_ts": self._last_save_ts,
            "last_save_age_seconds": (now - self._last_save_ts if self._last_save_ts else None),
            "last_load_ts": self._last_load_ts, "last_error": self._last_save_error,
            "auto_save_running": (self._save_thread is not None and self._save_thread.is_alive()),
            "auto_save_interval_seconds": float(self.auto_save_interval_seconds),
        }

    def start_auto_save(self, interval_seconds: float = 300.0) -> None:
        from house.clocks import start_auto_save
        start_auto_save(self, interval_seconds=interval_seconds)

    def stop_auto_save(self) -> None:
        from house.clocks import stop_auto_save
        stop_auto_save(self)

    def _runtime_config_snapshot(self) -> dict:
        """Только настройки рта — то, что пользователь выбрал и хочет видеть после рестарта."""
        return {
            "llm": {"api_url": self.llm_gateway.config.api_url, "api_key": self.llm_gateway.config.api_key,
                    "model": self.llm_gateway.config.model, "max_tokens": int(self.llm_gateway.config.max_tokens)},
        }

    def persist_runtime_config(self) -> bool:
        return _save_runtime_config_file(self._runtime_config_snapshot())

    def _apply_runtime_config_file(self) -> None:
        cfg = _load_runtime_config_file()
        if cfg is None:
            return
        llm = cfg.get("llm") or {}
        if isinstance(llm, dict):
            if "api_url" in llm:
                self.llm_gateway.config.api_url = str(llm["api_url"])
            if "api_key" in llm:
                self.llm_gateway.config.api_key = str(llm["api_key"])
            if "model" in llm:
                self.llm_gateway.config.model = str(llm["model"])
            if "max_tokens" in llm:
                try:
                    self.llm_gateway.config.max_tokens = max(256, min(32000, int(llm["max_tokens"])))
                except (TypeError, ValueError):
                    swallowed()
