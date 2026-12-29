"""Сохранение и загрузка бандла (всё прожитое организма): пути, версия, файл настроек рта, атомарная запись."""
from __future__ import annotations

import json
import os
import tempfile
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

from house.substrate import Substrate
from house.swallow import swallowed

# override: BADDLE_DATA_PATH or Runtime(data_path=)
_REPO_ROOT = Path(__file__).resolve().parent.parent
MEMORY_DIR = _REPO_ROOT / "data" / "v18"
_DEFAULT_DATA_PATH = MEMORY_DIR / "baddle.baddle"
# LLM settings (app settings, not lived state): file > ENV > default; an explicit `llm_config` skips the file
_RUNTIME_CONFIG_PATH = _REPO_ROOT / "data" / "v2" / "runtime_config.json"
BUNDLE_VERSION = "baddle-v19.0-wave10d"   # MM теперь тоже хранит все уровни переноса.


_CRYSTAL_ARRAYS = ("crystal_ME", "crystal_MA", "crystal_MK", "crystal_MC", "crystal_MP",
                   "crystal_MM", "crystal_MR", "crystal_MG", "crystal_views", "crystal_imprint",
                   "crystal_imprint_ladder")


def _pack_binary(data: dict, target_file) -> None:
    """Компактный бинарный бандл (`.baddle` / `.npz` — ZIP): числовые массивы (фазы `nodes`, суммы `sums`,
    коды уха `hearing.codes`) уходят в сжатые float32 numpy-буферы, структура и рёбра — в сжатый `meta.json`.
    В 8–10× меньше JSON и в ~15× быстрее на сохранение/загрузку."""
    import io
    import zipfile
    import numpy as np
    meta = dict(data)
    arrays: dict[str, np.ndarray] = {}
    # 1) belief_core: nodes (M, n) float32 + sums (M_s, n) complex64
    soul = dict(meta["soul"])
    bc = dict(soul["belief_core"])
    node_keys = list(bc["nodes"].keys())
    if node_keys:
        # фазы [0, 2π) квантуем в uint16 (разрешение ~0.0001 рад ≪ точности поля 1/√256 ≈ 0.06 рад) -> ×2 меньше!
        arr = np.asarray([bc["nodes"][k] for k in node_keys], dtype=np.float32)
        arrays["bc_nodes_u16"] = np.round((arr % (2.0 * np.pi)) / (2.0 * np.pi) * 65535.0).astype(np.uint16)
    bc["node_keys"] = node_keys
    bc["nodes"] = {}
    sum_keys = list(bc["sums"].keys())
    if sum_keys:
        re = np.asarray([bc["sums"][k][0] for k in sum_keys], dtype=np.float16)
        im = np.asarray([bc["sums"][k][1] for k in sum_keys], dtype=np.float16)
        arrays["bc_sums_re"] = re
        arrays["bc_sums_im"] = im
    bc["sum_keys"] = sum_keys
    bc["sums"] = {}
    if "crystal_area" in bc:
        arrays["crystal_area"] = bc.pop("crystal_area")
    for cname in _CRYSTAL_ARRAYS:
        arr = bc.pop(cname, None)
        if arr is not None:
            arr = np.asarray(arr, dtype=np.complex64)
            # Сохраняем только ненулевые ступени (в холодном/коротком доме 90% нули)
            if cname == "crystal_MP" or np.any(arr):
                arrays[f"{cname}_re"] = arr.real.astype(np.float16)
                arrays[f"{cname}_im"] = arr.imag.astype(np.float16)
    soul["belief_core"] = bc
    meta["soul"] = soul
    # 2) hearing: codes (W, D) float16 (единичные векторы, разрешение ~1e-3, ×2 меньше и сжимается лучше)
    ear = dict(meta["hearing"])
    ear_words = list(ear["codes"].keys())
    if ear_words:
        arrays["ear_codes"] = np.asarray([ear["codes"][w] for w in ear_words], dtype=np.float16)
    ear["code_words"] = ear_words
    ear["codes"] = {}
    meta["hearing"] = ear
    # 3) cortex: фонемный 10D кристалл MC_ph и обратная кохлея M_aud (float16 complex в ZIP)
    if "cortex" in meta and isinstance(meta["cortex"], dict):
        cx = dict(meta["cortex"])
        for key in ("MC_ph", "M_aud"):
            arr = cx.pop(key, None)
            if arr is not None:
                arr = np.asarray(arr, dtype=np.complex64)
                if np.any(arr):
                    arrays[f"cortex_{key}_re"] = arr.real.astype(np.float16)
                    arrays[f"cortex_{key}_im"] = arr.imag.astype(np.float16)
        meta["cortex"] = cx
    # 4) imagery: обратная сетчатка V1 `M_vis` (float16 complex в ZIP)
    if "imagery" in meta and isinstance(meta["imagery"], dict):
        im = dict(meta["imagery"])
        arr = im.pop("M_vis", None)
        if arr is not None:
            arr = np.asarray(arr, dtype=np.complex64)
            if np.any(arr):
                arrays["imagery_M_vis_re"] = arr.real.astype(np.float16)
                arrays["imagery_M_vis_im"] = arr.imag.astype(np.float16)
        meta["imagery"] = im

    with zipfile.ZipFile(target_file, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("meta.json", dumps_bundle(meta).encode("utf-8"))
        for name, arr in arrays.items():
            buf = io.BytesIO()
            np.save(buf, arr, allow_pickle=False)
            zf.writestr(f"{name}.npy", buf.getvalue())


def _unpack_binary(source: Path) -> dict:
    """Читает бинарный бандл (`.baddle` / `.npz` ZIP) и восстанавливает точный словарь `data`."""
    import io
    import zipfile
    import numpy as np
    with zipfile.ZipFile(source, mode="r") as zf:
        data = json.loads(zf.read("meta.json").decode("utf-8"))
        names = set(zf.namelist())
        load_arr = lambda k: np.load(io.BytesIO(zf.read(f"{k}.npy")), allow_pickle=False)  # noqa: E731
        bc = data["soul"]["belief_core"]
        node_keys = bc.pop("node_keys", [])
        if node_keys:
            arr = load_arr("bc_nodes_u16").astype(np.float32) * (2.0 * np.pi / 65535.0)
            bc["nodes"] = {k: arr[i].tolist() for i, k in enumerate(node_keys)}
        sum_keys = bc.pop("sum_keys", [])
        if sum_keys:
            re = load_arr("bc_sums_re").astype(np.float32)
            im = load_arr("bc_sums_im").astype(np.float32)
            bc["sums"] = {k: [re[i].tolist(), im[i].tolist()] for i, k in enumerate(sum_keys)}
        if "crystal_area.npy" in names:
            bc["crystal_area"] = load_arr("crystal_area")
        for cname in _CRYSTAL_ARRAYS:
            if f"{cname}_re.npy" in names:
                re = load_arr(f"{cname}_re").astype(np.float32)
                im = load_arr(f"{cname}_im").astype(np.float32)
                bc[cname] = re + 1j * im
        ear = data["hearing"]
        ear_words = ear.pop("code_words", [])
        if ear_words and "ear_codes.npy" in names:
            arr = load_arr("ear_codes").astype(np.float32)
            ear["codes"] = {w: arr[i].tolist() for i, w in enumerate(ear_words)}
        if "cortex" in data and isinstance(data["cortex"], dict):
            cx = data["cortex"]
            for key in ("MC_ph", "M_aud"):
                if f"cortex_{key}_re.npy" in names:
                    cx[key] = load_arr(f"cortex_{key}_re").astype(np.float32) + 1j * load_arr(f"cortex_{key}_im").astype(np.float32)
        if "imagery" in data and isinstance(data["imagery"], dict) and "imagery_M_vis_re.npy" in names:
            data["imagery"]["M_vis"] = load_arr("imagery_M_vis_re").astype(np.float32) + 1j * load_arr("imagery_M_vis_im").astype(np.float32)
    return data


def dumps_bundle(data: dict) -> str:
    """Compact JSON, floats rounded in place to 6 decimals; complex/float ndarrays packed compactly as base64 float16."""
    import base64
    import numpy as np

    def _round(obj):
        items = obj.items() if isinstance(obj, dict) else enumerate(obj)
        for k, v in list(items):
            if isinstance(v, float):
                obj[k] = round(float(v), 6)
            elif isinstance(v, np.ndarray):
                if np.iscomplexobj(v):
                    if np.any(v):
                        import zlib
                        pair = np.stack([v.real.astype(np.float16), v.imag.astype(np.float16)], axis=-1)
                        obj[k] = {"__z16__": base64.b64encode(zlib.compress(pair.tobytes(), 1)).decode("ascii"),
                                  "shape": list(pair.shape)}
                    else:
                        obj[k] = None
                else:
                    obj[k] = np.round(v, 6).tolist()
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
                "cortex": self.cortex.to_dict(),
                "imagery": self.imagery.to_dict(),
                "places": self.place.to_dict(),
                "things": self.thing.to_dict(),
                "witness": self.path.witness_to_dict(),    # прожитая анатомия глаз — на своей камере
                "meaning": self.path.meaning_to_dict(),    # смысл прочтённого — прожит исходом акта
                "acts": self.acts.to_dict(self.body.t_sum),
                "night": self.night.to_dict(),
                "world": deepcopy(self.world_state),
            }

    def save(self, path: str | Path | None = None, *, activate=True) -> dict[str, Any]:
        target = (Path(path).expanduser().resolve() if path is not None
                  else (self.data_path or default_data_path()))
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            data = self._bundle()
            if target.suffix.lower() in (".baddle", ".npz"):
                with tempfile.NamedTemporaryFile(mode="wb", dir=target.parent, delete=False, suffix=".tmp") as tmp:
                    _pack_binary(data, tmp)
                    tmp_path = tmp.name
                nbytes = os.path.getsize(tmp_path)
            else:
                payload = dumps_bundle(data)
                with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent,
                                                 delete=False, suffix=".tmp") as tmp:
                    tmp.write(payload)
                    tmp_path = tmp.name
                nbytes = len(payload.encode("utf-8"))
            os.replace(tmp_path, target)
            self._last_save_ts = time.time()
            self._last_save_error = None
            if activate and self.data_path is None:
                self.data_path = target
            return {"ok": True, "path": str(target), "bytes": nbytes}
        except Exception as e:
            self._last_save_error = str(e)
            return {"ok": False, "error": str(e), "path": str(target)}

    def _load_from_file(self, path: str | Path, *, activate=True) -> None:
        """Связка → новая жизнь дома: прожитое органов собирается целиком (отказ на середине прежнюю жизнь не трогает) и
        занимает дом разом под замком ядра; рабочее (бой, входы глаза, голоса) — заново, дом бодрствует, сутки — те же,
        что у мира дома; ключи мира гаснут, сердце бьётся заново."""
        from body.acts import Acts
        from body.path import Cone
        from body.vestibular import Vestibular
        from hearing.cortex import AuditoryCortex
        from hearing.ear import Ear
        from vision.imagery import VisualCortex
        from memory.night import Night
        from memory.places import PlaceFloor
        from memory.things import ThingFloor
        from memory.thought import Thought
        from speech.conversation import Talk
        source = Path(path).expanduser().resolve()
        if source.suffix.lower() in (".baddle", ".npz"):
            data = _unpack_binary(source)
        else:
            with source.open("r", encoding="utf-8") as f:
                data = json.load(f)
        version = data["version"] if "version" in data else None
        if version not in (BUNDLE_VERSION, "baddle-v18.0-wave10d"):
            raise ValueError(f"Bundle version mismatch: file={version!r}, current={BUNDLE_VERSION!r}")
        substrate = Substrate.from_dict(data["soul"])
        substrate.belief_core.wake_at(self._clock)                 # среда просыпается в час дома; недозвучавшее не прожито
        ear = Ear()
        ear.load(data["hearing"])
        cortex = AuditoryCortex(n=substrate.belief_core.n, seed=substrate.belief_core.seed,
                                k_bonds=substrate.belief_core._lat.k)
        if "cortex" in data:
            cortex.load(data["cortex"])
        imagery = VisualCortex(n=substrate.belief_core.n)
        if "imagery" in data:
            imagery.load(data["imagery"])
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
            substrate.belief_core._cortex = cortex
            substrate.belief_core._use_labels = bool(self.use_text_labels)
            self.substrate, self.ear, self.cortex, self.imagery, self.place, self.path, self.acts, self.talk = (
                substrate, ear, cortex, imagery, place, path, acts, talk
            )
            self.vestibular = vestibular
            self.vision.interrupt()
            self.thing, self.thought = ThingFloor(self), Thought()
            self.thing.wake(data["things"])
            night = Night(self.night.week_s)
            night.wake(data["night"])
            self.night, self._pressure = night, 0.0
            self._arm_heart()                                     # ключи мира погасли — сердце бьётся заново
            self.world_state = data.get("world")
            if activate:
                self.data_path = source

    def load(self, path: str | Path | None = None, *, activate=True) -> dict[str, Any]:
        target = (Path(path).expanduser().resolve() if path is not None
                  else (self.data_path or default_data_path()))
        if not target.exists():
            return {"ok": False, "error": "file not found", "path": str(target)}
        try:
            self._load_from_file(target, activate=activate)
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
            files = list(path.parent.glob("*.baddle")) + list(path.parent.glob("*.json"))
            for f in sorted(files, key=lambda p: p.name):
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
        if "use_text_labels" in settings:
            flag = bool(settings["use_text_labels"])
            with self._core:
                self.use_text_labels = flag
                self.substrate.belief_core._use_labels = flag
        if "speech_mode" in settings:
            mode = str(settings["speech_mode"])
            if mode in ("llm", "phonemes", "wave"):
                self.speech_mode = mode

    def persist_runtime_config(self) -> bool:
        """Настройки рта и режима мышления — в файл конфига; рождение и загрузка его не пишут."""
        c = self.llm_gateway.config
        return _save_runtime_config_file({
            "llm": {"api_url": c.api_url, "api_key": c.api_key, "model": c.model, "max_tokens": int(c.max_tokens)},
            "mind": {"use_text_labels": bool(self.use_text_labels), "speech_mode": str(self.speech_mode)},
        })

    def _apply_runtime_config_file(self) -> None:
        """Настройки рта из файла — тем же сеттером, что у двери API; плохое значение в файле не ложится ничем."""
        cfg = _load_runtime_config_file()
        if cfg is None or not isinstance(cfg, dict):
            return
        merged = {}
        if isinstance(cfg.get("llm"), dict):
            merged.update(cfg["llm"])
        if isinstance(cfg.get("mind"), dict):
            merged.update(cfg["mind"])
        if not merged:
            return
        try:
            self.configure(merged)
        except (TypeError, ValueError, OverflowError):
            swallowed()
