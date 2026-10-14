"""Сохранение и загрузка бандла (всё прожитое организма); примитивы — `bundle_io`."""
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
        """Прожитое органов под замком ядра — каждый отдаёт своё; рабочее (бой, план, файлы вещей, место, голоса) не
        переживает сна."""
        import time as _time
        with self._core:
            return {
                "version": BUNDLE_VERSION,
                "saved_at": _time.time(),
                "soul": self.substrate.to_dict(),
                "turns": list(self.talk.turns),
                "hearing": self.ear.to_dict(),
                "places": self.place.to_dict(),
                "witness": self.path.witness_to_dict(),    # прожитая анатомия глаз — на своей камере
                "meaning": self.path.meaning_to_dict(),    # смысл прочтённого — прожит исходом акта
                "acts": self.acts.to_dict(self.body.t_sum),
                "vestibular": self.vestibular.to_dict(),
                "night": self.night.to_dict(),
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
        """Связка → новая жизнь дома: прожитое органов собирается целиком (отказ на середине прежнюю жизнь не трогает) и
        занимает дом разом под замком ядра; рабочее (бой, план, файлы вещей, место, голоса) — заново; ключи мира гаснут,
        сердце бьётся заново."""
        import time as _time

        from body.acts import Acts
        from body.path import Cone
        from body.vestibular import Vestibular
        from hearing.ear import Ear
        from memory.places import PlaceFloor
        from memory.things import ThingFloor
        from memory.thought import Thought
        from speech.conversation import Talk
        source = Path(path).expanduser().resolve()
        with source.open("r", encoding="utf-8") as f:
            data = json.load(f)
        version = data["version"] if "version" in data else None
        if version != BUNDLE_VERSION:
            raise ValueError(f"Bundle version mismatch: file={version!r}, current={BUNDLE_VERSION!r}")
        substrate = Substrate.from_dict(data["soul"])
        substrate.belief_core.wake_at(self._clock)                 # среда просыпается в час дома; недозвучавшее не прожито
        ear = Ear(lambda: self.substrate.belief_core)
        ear.load(data["hearing"])
        place = PlaceFloor(self)
        notes = place.wake(data["places"], substrate.belief_core)
        path = Cone()
        path.wake(data["witness"], data["meaning"])
        acts = Acts()
        acts.from_dict(data["acts"], self.body.t_sum)              # возраст пар звеньев тела — на часах этого тела
        vestibular = Vestibular(substrate.belief_core.seed, substrate.belief_core.n)   # волны — по среде связки
        vestibular.wake(data["vestibular"])
        talk = Talk()
        talk.wake(data["turns"])
        with self._core:
            self._due.clear()
            self.substrate, self.ear, self.place, self.path, self.acts, self.talk = substrate, ear, place, path, acts, talk
            self.vestibular = vestibular
            self.thing, self.thought = ThingFloor(self), Thought()
            self.night.wake(data["night"])
            self._arm_heart()                                     # ключи мира погасли — сердце бьётся заново
        self._last_load_note = notes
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
        """Только настройки рта."""
        return {
            "llm": {"api_url": self.llm_gateway.config.api_url, "api_key": self.llm_gateway.config.api_key,
                    "model": self.llm_gateway.config.model, "max_tokens": int(self.llm_gateway.config.max_tokens)},
        }

    def configure(self, settings: dict) -> None:
        """Настройки дверью дома: рот языка (адрес, ключ, модель, длина ответа) и имя — разобранные у двери наружу; ложатся в
        конфиг рантайма."""
        cfg = self.llm_gateway.config
        if "api_url" in settings:
            cfg.api_url = str(settings["api_url"])
        if "api_key" in settings:
            cfg.api_key = str(settings["api_key"])
        if "model" in settings:
            cfg.model = str(settings["model"])
        if "max_tokens" in settings:
            cfg.max_tokens = int(settings["max_tokens"])
        if "name" in settings:
            with self._core:
                self.substrate.name = str(settings["name"])
        self.persist_runtime_config()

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
