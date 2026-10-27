"""Сохранение и загрузка бандла (всё прожитое организма): пути, версия, файл настроек рта, атомарная запись."""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from house.substrate import Substrate
from house.swallow import swallowed

# override: BADDLE_DATA_PATH or Runtime(data_path=)
_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_DATA_PATH = _REPO_ROOT / "data" / "v2" / "baddle.json"
# LLM settings (app settings, not lived state): file > ENV > default; an explicit `llm_config` skips the file
_RUNTIME_CONFIG_PATH = _REPO_ROOT / "data" / "v2" / "runtime_config.json"
BUNDLE_VERSION = "baddle-v12.0"   # другую версию загрузка отказывает вслух (вид — событие-ребёнок, связь — доля времени
#   держания, вес впитанного, лестница самосвязи сборки; фаза входа — угол суперпозиции, L1; эпизоды дня до ночи, L12;
#   прежние версии — в git)


def dumps_bundle(data: dict) -> str:
    """Compact JSON, floats rounded in place to 6 decimals (below the substrate's resolution; decimals, not significant
    digits, so a Unix timestamp keeps its integer part)."""
    def _round(obj):
        items = obj.items() if isinstance(obj, dict) else enumerate(obj)
        for k, v in items:
            if isinstance(v, float):
                obj[k] = round(float(v), 6)
            elif isinstance(v, (dict, list)):
                _round(v)
        return obj

    return json.dumps(_round(data), ensure_ascii=False, separators=(",", ":"))


def _load_runtime_config_file() -> dict | None:
    """Config dict, or None if missing, corrupt or not a dict."""
    if not _RUNTIME_CONFIG_PATH.exists():
        return None
    try:
        with _RUNTIME_CONFIG_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _save_runtime_config_file(data: dict) -> bool:
    """Atomic write; False on failure."""
    try:
        _RUNTIME_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data, ensure_ascii=False, indent=2)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8",
            dir=_RUNTIME_CONFIG_PATH.parent, delete=False, suffix=".tmp",
        ) as tmp:
            tmp.write(payload)
            tmp_path = tmp.name
        os.replace(tmp_path, _RUNTIME_CONFIG_PATH)
        return True
    except Exception:
        return False


def default_data_path() -> Path:
    env = os.environ.get("BADDLE_DATA_PATH", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return _DEFAULT_DATA_PATH


class PersistenceMixin:
    def _bundle(self) -> dict:
        """Прожитое органов под замком ядра — каждый отдаёт своё; рабочее (бой, входы глаза, голоса) не переживает сна;
        ночь несёт массу пробуждения (давление сна — прирост над ней)."""
        with self._core:
            return {
                "version": BUNDLE_VERSION,
                "soul": self.substrate.to_dict(),
                "turns": list(self.talk.turns),
                "hearing": self.ear.to_dict(),
                "places": self.place.to_dict(),
                "things": self.thing.to_dict(),
                "witness": self.path.witness_to_dict(),    # прожитая анатомия глаз — на своей камере
                "meaning": self.path.meaning_to_dict(),    # смысл прочтённого — прожит исходом акта
                "acts": self.acts.to_dict(self.body.t_sum),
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
            self._last_save_ts = time.time()
            self._last_save_error = None
            if self.data_path is None:
                self.data_path = target
            return {"ok": True, "path": str(target), "bytes": len(payload.encode("utf-8"))}
        except Exception as e:
            self._last_save_error = str(e)
            return {"ok": False, "error": str(e), "path": str(target)}

    def _load_from_file(self, path: str | Path) -> None:
        """Связка → новая жизнь дома: прожитое органов собирается целиком (отказ на середине прежнюю жизнь не трогает) и
        занимает дом разом под замком ядра; рабочее (бой, входы глаза, голоса) — заново, дом бодрствует, сутки — те же,
        что у мира дома; ключи мира гаснут, сердце бьётся заново."""
        from body.acts import Acts
        from body.path import Cone
        from body.vestibular import Vestibular
        from hearing.ear import Ear
        from memory.night import Night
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
        ear = Ear()
        ear.load(data["hearing"])
        place = PlaceFloor(self)
        place.wake(data["places"])
        path = Cone()
        path.wake(data["witness"], data["meaning"])
        acts = Acts()
        acts.from_dict(data["acts"], self.body.t_sum)              # возраст пар звеньев тела — на часах этого тела
        vestibular = Vestibular(substrate.belief_core.seed, substrate.belief_core.n)   # волны — по среде связки
        talk = Talk()
        talk.wake(data["turns"])
        with self._core:
            self._due.clear()
            self.substrate, self.ear, self.place, self.path, self.acts, self.talk = substrate, ear, place, path, acts, talk
            self.vestibular = vestibular
            self.thing, self.thought = ThingFloor(self), Thought()
            self.thing.wake(data["things"])
            night = Night(self.night.day_s)
            night.wake(data["night"])
            self.night, self._pressure = night, 0.0
            self._arm_heart()                                     # ключи мира погасли — сердце бьётся заново
        self.data_path = source

    def load(self, path: str | Path | None = None) -> dict[str, Any]:
        target = (Path(path).expanduser().resolve() if path is not None
                  else (self.data_path or default_data_path()))
        if not target.exists():
            return {"ok": False, "error": "file not found", "path": str(target)}
        try:
            self._load_from_file(target)
            return {"ok": True, "path": str(target)}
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
            "path": str(path), "exists": exists, "bundles": bundles,
            "last_save_age_seconds": (now - self._last_save_ts if self._last_save_ts else None),
            "last_error": self._last_save_error,
        }

    def start_auto_save(self, interval_seconds: float = 300.0) -> None:
        """Автосохранение — поток-демон: раз в `interval_seconds` (не чаще 10 с) пишет связку; повторный старт ничего не
        меняет."""
        import threading
        if self._save_thread is not None and self._save_thread.is_alive():
            return
        self.auto_save_interval_seconds = float(max(10.0, interval_seconds))
        self._save_stop_event = threading.Event()

        def _loop() -> None:
            self._save_stop_event.wait(timeout=self.auto_save_interval_seconds)
            while not self._save_stop_event.is_set():
                self.save()                            # не бросает: ошибку держит `persistence_status`
                self._save_stop_event.wait(timeout=self.auto_save_interval_seconds)
        self._save_thread = threading.Thread(target=_loop, daemon=True, name="baddle-auto-save")
        self._save_thread.start()

    def stop_auto_save(self) -> None:
        if self._save_stop_event is not None:
            self._save_stop_event.set()
        self._save_thread = None

    def configure(self, settings: dict) -> None:
        """Один сеттер рта (адрес, ключ, модель, длина ответа) и имени дома: всё данное сперва приводится к своему виду —
        плохое значение не меняет ничего и бросает у двери, что его подала; потом ложится разом. Не сохраняет: файл
        настроек пишет только дверь API (`persist_runtime_config`)."""
        llm = {k: str(settings[k]) for k in ("api_url", "api_key", "model") if k in settings}
        if "max_tokens" in settings:
            llm["max_tokens"] = max(256, min(32000, int(settings["max_tokens"])))
        for k, v in llm.items():
            setattr(self.llm_gateway.config, k, v)
        if "name" in settings:
            with self._core:
                self.substrate.name = str(settings["name"])

    def persist_runtime_config(self) -> bool:
        """Настройки рта — в файл конфига; рождение и загрузка его не пишут."""
        c = self.llm_gateway.config
        return _save_runtime_config_file({"llm": {"api_url": c.api_url, "api_key": c.api_key, "model": c.model,
                                                  "max_tokens": int(c.max_tokens)}})

    def _apply_runtime_config_file(self) -> None:
        """Настройки рта из файла — тем же сеттером, что у двери API; плохое значение в файле не ложится ничем."""
        cfg = _load_runtime_config_file()
        if cfg is None or "llm" not in cfg or not isinstance(cfg["llm"], dict):
            return
        try:
            self.configure(cfg["llm"])
        except (TypeError, ValueError, OverflowError):
            swallowed()
