"""Сохранение и загрузка одного бандла: душа (субстрат) ⊕ граф ⊕ органы чувств ⊕ тело ⊕ часы.
Примитивы ввода-вывода — в `persistence_io` (лист без импорта рантайма)."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from core.soul import Substrate
from memory.graph import ActionGraph
from .persistence_io import (
    BUNDLE_VERSION,
    default_data_path,
    dumps_bundle,
    _load_runtime_config_file,
    _save_runtime_config_file,
)
from utils.swallow import swallowed


class PersistenceMixin:
    def _bundle(self) -> dict:
        """Вектор состояния не сохраняется — оседает заново каждый такт. Буферы такта тоже."""
        import math
        import time as _time
        last_seen = float(self.loop._last_seen_ts)
        return {
            "version": BUNDLE_VERSION,
            "saved_at": _time.time(),
            "soul": self.substrate.to_dict(),
            "graph": self.graph.to_dict(),
            "last_user_activity_ts": float(self._last_user_activity_ts),
            "voices": {
                "profiles": [{"voice_sig": [float(x) for x in p["voice_sig"]], "voice_n": float(p.get("voice_n", 1))}
                             for p in self._identity_profiles if p.get("voice_sig") is not None],
                "active": self._active_profile,
                "unfamiliarity": float(self._voice_unfamiliarity),
            },
            "hearing": (self._hearing.to_dict() if self._hearing is not None
                        else getattr(self, "_hearing_saved", None)),
            "things": (self._things.to_dict() if getattr(self, "_things", None) is not None else None),
            "route_places": (self._route_places.to_dict() if self._route_places is not None else None),
            "route_edges": {a: dict(nx) for a, nx in (getattr(self, "_route_place_edges", None) or {}).items()},
            "route_cue": ({"n": int(self._route_cue_n), "mean": [float(x) for x in self._route_cue_mean],
                           "m2": [float(x) for x in self._route_cue_m2]}
                          if self._route_cue_mean is not None else None),
            "route_meta": dict(self._route_place_meta or {}),
            "route_risk": dict(self._route_risk or {}),
            "scene_map": self._scene_map_to_dict(),
            "body_model": {
                "gain_n": int(getattr(self, "_gain_n", 0)),
                "gain_mean": float(getattr(self, "_gain_mean", 0.0)),
                "lag_n": int(getattr(self, "_lag_n", 0)),
                "lag_mean": float(getattr(self, "_lag_mean", 0.0)),
                "tau_act": float(getattr(self, "_tau_act", 0.0)),
            },
            "loop": {"ts": float(self.loop.ts), "tick_count": int(self.loop.tick_count),
                     "last_seen_ts": last_seen if math.isfinite(last_seen) else None},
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
        new_graph = ActionGraph.from_dict(data["graph"])
        loop_data = data.get("loop", {})
        self.substrate = new_substrate
        self.loop.substrate = self.substrate
        self.graph.nodes = new_graph.nodes
        self.graph.edges = new_graph.edges
        self.graph._word_index = new_graph._word_index
        self._last_user_activity_ts = float(data.get("last_user_activity_ts") or 0.0)
        vc = data.get("voices") or {}
        self._identity_profiles = [
            {"voice_sig": _np.asarray(p["voice_sig"], dtype=float), "voice_n": float(p.get("voice_n", 1))}
            for p in (vc.get("profiles") or []) if p.get("voice_sig")]
        self._active_profile = vc.get("active")
        self._voice_unfamiliarity = float(vc.get("unfamiliarity") or 0.0)
        self._hearing_saved = data.get("hearing")
        bm = data.get("body_model") or {}
        if bm:
            self._gain_n = int(bm.get("gain_n", 0))
            self._gain_mean = float(bm.get("gain_mean", 0.0))
            self._lag_n = int(bm.get("lag_n", 0))
            self._lag_mean = float(bm.get("lag_mean", 0.0))
            if bm.get("tau_act"):
                self._tau_act = float(bm["tau_act"])
        tf = data.get("things")
        if tf:
            from adapters.thing_field import ThingField
            self._things = ThingField.from_dict(tf)
        rp = data.get("route_places")
        if rp:
            from core.belief_core import BeliefCore as _BC
            self._route_places = _BC.from_dict(rp)
            self._route_place_edges = {a: {b: float(c) for b, c in nx.items()}
                                       for a, nx in (data.get("route_edges") or {}).items()}
        rc = data.get("route_cue")
        if rc and rc.get("mean") is not None:
            self._route_cue_n = int(rc.get("n", 0))
            self._route_cue_mean = _np.asarray(rc.get("mean"), dtype=float)
            self._route_cue_m2 = _np.asarray(rc.get("m2"), dtype=float)
        if data.get("route_meta"):
            self._route_place_meta = dict(data["route_meta"])
        if data.get("route_risk"):
            self._route_risk = {k: float(v) for k, v in data["route_risk"].items()}
        self._scene_map_from_dict(data.get("scene_map"))
        self.loop.ts = float(loop_data.get("ts", 0.0))
        self.loop.tick_count = int(loop_data.get("tick_count", 0))
        raw_last_seen = loop_data.get("last_seen_ts")
        self.loop._last_seen_ts = float(raw_last_seen) if raw_last_seen is not None else -float("inf")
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
            return {"ok": True, "path": str(target), "loaded_at": self._last_load_ts}
        except Exception as e:
            self._last_save_error = f"load failed: {e}"
            return {"ok": False, "error": str(e), "path": str(target)}

    def reset(self, subtractive_cortex: bool = True) -> dict[str, Any]:
        """Свежий субстрат, пустой граф, ноль часов; файл на диске не тронут до следующего сохранения."""
        self.substrate = Substrate.fresh(subtractive_cortex=subtractive_cortex, sync_time_to_now=True)
        self.graph = ActionGraph()
        self.graph.phase_stamper = self._stamp_substrate_context
        self.graph.embedder = self._embed_node_text
        self.loop.substrate = self.substrate
        self.loop.ts = 0.0
        self.loop.tick_count = 0
        self.loop._last_seen_ts = -float("inf")
        self._emitted_events.clear()
        self._active_sessions.clear()
        self._tick_history.clear()
        self._last_rem_run_ts = -float("inf")
        self._last_rem_summary = {}
        self._things = None
        self._places = None
        self._route_places = None
        self._identity_profiles = []
        self._active_profile = None
        self._hearing = None
        self._hearing_saved = None
        return {"ok": True}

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
                bundles.append({"name": f.stem, "path": str(f), "bytes": f.stat().st_size,
                                "active": str(f.resolve()) == active_resolved})
        except Exception:
            bundles = []
        return {
            "path": str(path), "exists": exists, "bytes": path.stat().st_size if exists else 0,
            "bundles": bundles, "last_save_ts": self._last_save_ts,
            "last_save_age_seconds": (now - self._last_save_ts if self._last_save_ts else None),
            "last_load_ts": self._last_load_ts, "last_error": self._last_save_error,
            "auto_save_running": (self._save_thread is not None and self._save_thread.is_alive()),
            "auto_save_interval_seconds": float(self.auto_save_interval_seconds),
        }

    def start_auto_save(self, interval_seconds: float = 300.0) -> None:
        from api.daemons import start_auto_save
        start_auto_save(self, interval_seconds=interval_seconds)

    def stop_auto_save(self) -> None:
        from api.daemons import stop_auto_save
        stop_auto_save(self)

    def _runtime_config_snapshot(self) -> dict:
        """Только настройки рта и эмбеддера — то, что пользователь выбрал и хочет видеть после рестарта."""
        from adapters.text import APIEmbedder
        return {
            "llm": {"api_url": self.llm_gateway.config.api_url, "api_key": self.llm_gateway.config.api_key,
                    "model": self.llm_gateway.config.model, "max_tokens": int(self.llm_gateway.config.max_tokens)},
            "embedder": {"backend": "api" if isinstance(self.text_encoder, APIEmbedder) else "st",
                         "model": getattr(self.text_encoder, "model_name", "")},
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
        emb = cfg.get("embedder") or {}
        if isinstance(emb, dict):
            backend = str(emb.get("backend", "")).strip().lower()
            model = str(emb.get("model", "")).strip()
            try:
                if backend == "api" and model:
                    from adapters.text import APIEmbedder
                    self.text_encoder = APIEmbedder(api_url=self.llm_gateway.config.api_url, model=model,
                                                    api_key=self.llm_gateway.config.api_key)
                elif backend == "st" and model:
                    from adapters.text import TextEncoder
                    self.text_encoder = TextEncoder(model_name=model)
            except Exception:
                swallowed()
