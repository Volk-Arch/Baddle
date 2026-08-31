"""Bundle save/load + reset + runtime-config persistence, extracted from the
Runtime god-object (mixin). I/O primitives (paths, version, config read/
write) live in the persistence_io leaf so this never imports api.runtime.
Composed back via `class Runtime(PersistenceMixin, ...)`.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from core.action_log import ActionLog
from core.category_calibration import CategoryCalibration
from core.category_readiness import CategoryReadiness
from core.char_encoder import CharEncoder
from core.daily_chem_log import DailyChemLog
from core.event_compressor import EventCompressor
from core.soul import Substrate
from core.state_metrics import HrvSurpriseTracker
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
    # ── Persistence ──────────────────────────────────────────────────────

    def _bundle(self) -> dict:
        """Serialize Substrate + ActionGraph + loop snapshot into single dict.

        State vector S is NOT persisted — substrate re-settles в landscape
        each tick. Transient buffers (_recent_events, _tick_history,
        _posterior_history) also skipped — re-build naturally от ticks.

        -inf sentinel for `last_seen_ts` written как None — standards-compliant
        JSON (Python's json module would emit non-standard `-Infinity`).
        """
        import math
        import time as _time

        last_seen = float(self.loop._last_seen_ts)
        last_seen_serial = last_seen if math.isfinite(last_seen) else None
        return {
            "version": BUNDLE_VERSION,
            "saved_at": _time.time(),
            "soul": self.substrate.to_dict(),
            "graph": self.graph.to_dict(),
            "action_log": self.action_log.to_dict(),
            "category_calibration": self.category_calibration.to_dict(),
            "category_readiness": self.category_readiness.to_dict(),
            "daily_chem_log": self.daily_chem_log.to_dict(),
            "event_compressor": self.event_compressor.to_dict(),
            "last_user_activity_ts": float(self._last_user_activity_ts),
            "hrv_surprise_tracker": self.hrv_surprise_tracker.to_dict(),
            "char_encoder": self.char_encoder.to_dict(),
            # Directed word co-occ — the topological role carrier (process/role_topology.py),
            # so a node's role keeps maturing across sessions. Only out-edges persist; the
            # in-edge mirror is rebuilt as the transpose on load (one source of truth).
            "word_cooc": getattr(self, "_word_cooc", {}),
            # …and the ADJACENCY model beside it — what word FOLLOWS what. Different question, different
            # store: co-occ answers «who are a word's neighbours» (its topological role), this answers
            # «what comes next» (reading forward). Without it the reader starts every life illiterate.
            "word_next": getattr(self, "_word_next", {}),
            # Identity profiles — the known people (hand ⊕ voice) survive a restart so
            # recognition isn't relearned from scratch each boot. Centroids → plain
            # lists; both modalities optional (a voice-only person has no text «sig»).
            "identity": {
                "profiles": [
                    {k: ([float(x) for x in v] if k in ("sig", "voice_sig")
                          else (int(v) if k == "n" else float(v)))
                     for k, v in p.items() if k in ("sig", "n", "voice_sig", "voice_n")}
                    for p in self._identity_profiles
                ],
                "active": self._active_profile,
                "unfamiliarity": float(self._identity_unfamiliarity),
                "voice_unfamiliarity": float(getattr(self, "_voice_unfamiliarity", 0.0)),
            },
            # ⊙ WHAT WAS LEARNED THROUGH THE SENSES — the alphabet, the shapes it can draw, the words
            # it can hear. None of it used to be saved, and that quietly hollowed out the central
            # claim: the «teacher atrophies» curve reset on every boot, so the substrate re-learned
            # «привет» from zero each start and vosk could never really fall silent — only within a
            # session. Maturity that doesn't accumulate across a life isn't maturity.
            # Read through the LAZY organs: if the eye or the ear was never opened this run, the
            # previously-saved dict is passed through untouched rather than lost.
            "vision": (self._video_stream.learned_to_dict()
                       if getattr(self, "_video_stream", None) is not None
                       else getattr(self, "_vision_saved", None)),
            "hearing": (self._hearing.to_dict()
                        if getattr(self, "_hearing", None) is not None
                        else getattr(self, "_hearing_saved", None)),
            # ВЕЩИ — бассейны, вырытые осмотрами, и слова, которые к ним прицепились. Ядро само
            # знает, что у него переживает ночь и перезапуск (`BeliefCore.to_dict`), а имена суть
            # ЧИТАЕМАЯ приписка к бассейну, не хранимое содержимое зрения.
            "thing_views": (self._thing_views.to_dict()
                            if getattr(self, "_thing_views", None) is not None else None),
            "thing_names": dict(getattr(getattr(self, "_thing_views", None), "_chunk_names", {}) or {}),
            # ROUTE MEMORY — the lap as a sequence of turn landmarks (ideothetic). The same place organ
            # every other floor uses; None until the substrate has driven. Its succession COUNTS are the
            # route, so a lived lap outlives the restart the way the ear's words do.
            "route_places": (self._route_places.to_dict()
                             if getattr(self, "_route_places", None) is not None else None),
            "route_edges": {a: dict(nx) for a, nx in
                            (getattr(self, "_route_place_edges", None) or {}).items()},
            # …and the CONSTELLATION normaliser (the cues' running mean/spread) — the places were LEARNT
            # z-scored by it, so a revisit only scores the same if it survives too (like the body's gain/lag).
            "route_cue": ({"n": int(getattr(self, "_route_cue_n", 0)),
                           "mean": [float(x) for x in self._route_cue_mean],
                           "m2": [float(x) for x in self._route_cue_m2]}
                          if getattr(self, "_route_cue_mean", None) is not None else None),
            "route_meta": dict(getattr(self, "_route_place_meta", {}) or {}),   # deictic marks — refer to a place wordlessly
            "route_risk": dict(getattr(self, "_route_risk", {}) or {}),   # the world beyond the turn — harm lived along each STRETCH
            # THE DRIVEN MAP — the place/scene organ («где я», «что за поворотом», «я был там когда X»).
            # Built itself every frame and was thrown away on every restart; now it outlives the boundary
            # like the ear's words and the route's landmarks (Igor 07-23). None until a place is seen.
            "scene_map": self._scene_map_to_dict(),
            # ⊗ ЗДЕСЬ ОПИСЫВАЛАСЬ «ОБЪЕКТНАЯ ПОЛОВИНА» — имена вещей и их следствия. Она снесена 08-31
            # вместе с петлёй активного обучения, а сохранять её перестали ещё раньше: комментарий
            # пережил свой предмет. Что переживёт перезапуск у ЭТАЖА ВЕЩИ, решается там же, где он строится.
            # The BODY it has felt out — how much the world slides per unit of steer (`gain`) and how
            # long it takes to answer (`lag`). Learned from lived command/drift pairs, and until now
            # thrown away on every restart: the substrate woke up unable to predict its own body and
            # had to re-identify it before it could be surprised by a skid again. The ear keeps its
            # words across lives; the body must keep itself.
            "body_model": {
                "gain_n": int(getattr(self, "_gain_n", 0)),
                "gain_mean": float(getattr(self, "_gain_mean", 0.0)),
                "lag_n": int(getattr(self, "_lag_n", 0)),
                "lag_mean": float(getattr(self, "_lag_mean", 0.0)),
                "tau_act": float(getattr(self, "_tau_act", 0.0)),
            },
            "loop": {
                "ts": float(self.loop.ts),
                "tick_count": int(self.loop.tick_count),
                "last_seen_ts": last_seen_serial,
            },
        }

    def save(self, path: str | Path | None = None) -> dict[str, Any]:
        """Atomic JSON write of substrate + graph + loop snapshot.

        Returns {ok, path, bytes, saved_at} или {ok: False, error}.
        Path resolution: explicit arg → self.data_path → default_data_path().
        """
        target = (
            Path(path).expanduser().resolve() if path is not None
            else (self.data_path or default_data_path())
        )
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            data = self._bundle()
            payload = dumps_bundle(data)
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8",
                dir=target.parent, delete=False, suffix=".tmp",
            ) as tmp:
                tmp.write(payload)
                tmp_path = tmp.name
            os.replace(tmp_path, target)
            self._last_save_ts = data["saved_at"]
            self._last_save_error = None
            # Remember path for subsequent saves
            if self.data_path is None:
                self.data_path = target
            return {
                "ok": True,
                "path": str(target),
                "bytes": len(payload.encode("utf-8")),
                "saved_at": data["saved_at"],
            }
        except Exception as e:
            self._last_save_error = str(e)
            return {"ok": False, "error": str(e), "path": str(target)}

    def _load_from_file(self, path: str | Path) -> None:
        """Hydrate substrate + graph + loop от bundle file. Raises на mismatch.

        Mutates self in-place — must be called после __init__ has built
        Substrate.fresh() etc. (Substrate.from_dict + ActionGraph.from_dict
        each rebuild their own sub-state from scratch.)
        """
        import time as _time
        source = Path(path).expanduser().resolve()
        with source.open("r", encoding="utf-8") as f:
            data = json.load(f)
        version = data.get("version")
        if version != BUNDLE_VERSION:
            raise ValueError(
                f"Bundle version mismatch: file={version!r}, "
                f"current={BUNDLE_VERSION!r}"
            )
        # Substrate.from_dict raises ValueError on soul version mismatch.
        new_substrate = Substrate.from_dict(data["soul"])
        new_graph = ActionGraph.from_dict(data["graph"])
        loop_data = data.get("loop", {})

        # The loaded substrate replaces the fresh one WHOLE. This used to copy eight organs across
        # by name «to preserve wirings», and everything that wasn't an organ object silently stayed
        # at its birth value: `self_signature` + its count (documented in soul.py as the
        # lifetime-cumulative invariant self, «я существую», NO decay — the shipped corpus carries
        # 70 observations and every boot zeroed them), felt / felt_precision, energy,
        # novelty_satiation, assertiveness, self_concept, name. `Substrate.from_dict` already
        # rebuilds all of it; the only thing the copy really bought was MainLoop's reference, and
        # reset() has always swapped that the honest way one line below.
        self.substrate = new_substrate
        self.loop.substrate = self.substrate
        # Restore graph nodes/edges into existing instance
        self.graph.nodes = new_graph.nodes
        self.graph.edges = new_graph.edges
        # Reuse the index from_dict already built for these same node objects (no rebuild).
        self.graph._word_index = new_graph._word_index
        # Action log — no external refs, safe to reassign. Older bundles
        # без the key load с an empty log (forward-compatible default).
        self.action_log = ActionLog.from_dict(data.get("action_log", {}))
        self.category_calibration = CategoryCalibration.from_dict(
            data.get("category_calibration", {})
        )
        self.category_readiness = CategoryReadiness.from_dict(
            data.get("category_readiness", {})
        )
        self.daily_chem_log = DailyChemLog.from_dict(
            data.get("daily_chem_log", {})
        )
        self.event_compressor = EventCompressor.from_dict(
            data.get("event_compressor", {})
        )
        try:
            self._last_user_activity_ts = float(
                data.get("last_user_activity_ts") or 0.0,
            )
        except (TypeError, ValueError):
            self._last_user_activity_ts = 0.0
        self.hrv_surprise_tracker = HrvSurpriseTracker.from_dict(
            data.get("hrv_surprise_tracker", {})
        )
        # focus_residue retired 2026-05-18 — see core/state_metrics.py.
        # Old bundles с "focus_residue" key are silently ignored.
        char_enc_data = data.get("char_encoder")
        if char_enc_data:
            self.char_encoder = CharEncoder.from_dict(char_enc_data)
        # Directed word co-occ — rebuild the role carrier + its in-edge mirror. Old
        # bundles without the key → empty store (forward-compatible, like above).
        from process.role_topology import load_cooc
        load_cooc(self, data.get("word_cooc", {}), data.get("word_next", {}))
        # Identity profiles — known «hands» (forward-compatible: old bundles → empty,
        # recognition re-learns from use). Centroids back to arrays.
        import numpy as _np_id
        idn = data.get("identity") or {}
        def _load_profile(p):
            d = {}
            if p.get("sig"):
                d["sig"] = _np_id.asarray(p["sig"], dtype=float)
                d["n"] = int(p.get("n", 1))
            if p.get("voice_sig"):
                d["voice_sig"] = _np_id.asarray(p["voice_sig"], dtype=float)
                d["voice_n"] = float(p.get("voice_n", 1))
            return d
        self._identity_profiles = [
            _load_profile(p) for p in (idn.get("profiles") or [])
            if p.get("sig") or p.get("voice_sig")
        ]
        self._active_profile = idn.get("active")
        try:
            self._voice_unfamiliarity = float(idn.get("voice_unfamiliarity") or 0.0)
        except (TypeError, ValueError):
            self._voice_unfamiliarity = 0.0
        try:
            self._identity_unfamiliarity = float(idn.get("unfamiliarity") or 0.0)
        except (TypeError, ValueError):
            self._identity_unfamiliarity = 0.0
        self._last_hrv_snapshot_ts = -float("inf")
        # What the senses LEARNED. Stashed, not hydrated: the eye and the ear are built lazily, and a
        # runtime that never looks or listens shouldn't pay to reconstruct them. Each organ picks its
        # dict up when it is first opened (VideoStream.__init__ / the `hearing` property), and `_bundle`
        # passes the stash straight back through if it never was. Old bundles → None → learn from zero.
        self._vision_saved = data.get("vision")
        self._hearing_saved = data.get("hearing")
        # The felt-out body — restored directly (no lazy organ owns it). A body that answers
        # DIFFERENTLY after the restart (sim → CARLA) re-seeds itself anyway: `_sense_body_lag` resets
        # its estimate on a residual burst, which is exactly «a different body answered».
        bm = data.get("body_model") or {}
        if bm:
            self._gain_n = int(bm.get("gain_n", 0))
            self._gain_mean = float(bm.get("gain_mean", 0.0))
            self._lag_n = int(bm.get("lag_n", 0))
            self._lag_mean = float(bm.get("lag_mean", 0.0))
            if bm.get("tau_act"):
                self._tau_act = float(bm["tau_act"])
        from core.belief_core import BeliefCore as _BC
        tv = data.get("thing_views")             # вещи — бассейны осмотров, безымянные по построению
        if tv:
            self._thing_views = _BC.from_dict(tv)
            self._thing_views._chunk_names.update({str(k): str(v) for k, v
                                                   in (data.get("thing_names") or {}).items()})
            self._thing_step = 0
        rp = data.get("route_places")            # the driven lap — its basins and its succession counts
        if rp:
            self._route_places = _BC.from_dict(rp)
            self._route_place_edges = {a: {b: float(c) for b, c in nx.items()}
                                       for a, nx in (data.get("route_edges") or {}).items()}
        rc = data.get("route_cue")               # …with the constellation normaliser the places were learnt by
        if rc and rc.get("mean") is not None:
            import numpy as _np_rc
            self._route_cue_n = int(rc.get("n", 0))
            self._route_cue_mean = _np_rc.asarray(rc.get("mean"), dtype=float)
            self._route_cue_m2 = _np_rc.asarray(rc.get("m2"), dtype=float)
        rm = data.get("route_meta")              # …and the deictic marks, so a revived place can still be described
        if rm:
            self._route_place_meta = dict(rm)
        rk = data.get("route_risk")              # …and the risk lived at each place (the world beyond the turn)
        if rk:
            self._route_risk = {k: float(v) for k, v in rk.items()}
        try:
            self._scene_map_from_dict(data.get("scene_map"))   # the driven map — «где я» survives the reload
        except Exception:
            swallowed()
        # Loop continuity. last_seen_ts may be None (serialized sentinel) →
        # restore -inf so first sensor reading «from epoch» counts as new.
        self.loop.ts = float(loop_data.get("ts", 0.0))
        self.loop.tick_count = int(loop_data.get("tick_count", 0))
        raw_last_seen = loop_data.get("last_seen_ts")
        self.loop._last_seen_ts = (
            float(raw_last_seen) if raw_last_seen is not None
            else -float("inf")
        )
        self.data_path = source
        self._last_load_ts = _time.time()
        # phase_memory reference swapped — re-register WaveBridge source
        # closures that captured old object.
        self._wire_wave_bridge_sources()

    def load(self, path: str | Path | None = None) -> dict[str, Any]:
        """Public load. Errors caught + reported в return dict."""
        target = (
            Path(path).expanduser().resolve() if path is not None
            else (self.data_path or default_data_path())
        )
        if not target.exists():
            return {"ok": False, "error": "file not found", "path": str(target)}
        try:
            self._load_from_file(target)
            # Loading an EXPLICIT bundle switches the active session — subsequent
            # saves / auto-save persist to it (the UI session-switcher relies on
            # this). A default-path load (path=None) leaves data_path as-is.
            if path is not None:
                self.data_path = target
            return {
                "ok": True,
                "path": str(target),
                "loaded_at": self._last_load_ts,
            }
        except Exception as e:
            self._last_save_error = f"load failed: {e}"
            return {"ok": False, "error": str(e), "path": str(target)}

    def reset(self, subtractive_cortex: bool = True) -> dict[str, Any]:
        """Blow away learned state — fresh substrate + empty graph + zeroed loop.

        Persistence file untouched until next save. Useful для «start over»
        в UI без killing server.
        """
        self.substrate = Substrate.fresh(
            subtractive_cortex=subtractive_cortex,
            sync_time_to_now=True,
        )
        self.graph = ActionGraph()
        self.graph.phase_stamper = self._stamp_substrate_context
        self.graph.embedder = self._embed_node_text
        # Directed word co-occ — a learned role carrier; «start over» clears it too.
        self._word_cooc = {}
        self._word_cooc_in = {}
        self.action_log = ActionLog()
        self.category_calibration = CategoryCalibration()
        self.category_readiness = CategoryReadiness()
        self.daily_chem_log = DailyChemLog()
        self.event_compressor = EventCompressor()
        self.hrv_surprise_tracker = HrvSurpriseTracker()
        # focus_residue retired 2026-05-18.
        self._last_hrv_snapshot_ts = -float("inf")
        # Re-wire loop substrate reference + reset clock
        self.loop.substrate = self.substrate
        self.loop.ts = 0.0
        self.loop.tick_count = 0
        self.loop._last_seen_ts = -float("inf")
        # Clear transient buffers
        self._emitted_events.clear()
        self._active_sessions.clear()
        self._tick_history.clear()
        self._origin_window.clear()
        self._body_buffer.clear()
        self._chem_trajectory.clear()
        self._drive_history.clear()
        self._cortical_mean_phase_buffer.clear()
        self._last_collapse_ts = None
        self._last_collapse_summary = {}
        self._last_rem_run_ts = -float("inf")
        self._last_rem_summary = {}
        # phase_memory reference swapped during reset — re-register source closures
        self._wire_wave_bridge_sources()
        # Biological antenna trajectory buffer — drop accumulated samples
        self.long_period_observer.reset()
        # System 1/2 cognition load — drop event history
        self.cognition_load.reset()
        # R-C sync_regime tracker reset
        # Projection smoothing buffers — empty restarts from raw observation
        self._named_state_prox_ema = {}
        self._last_smoothed_named_state = None
        self._named_state_pending = None
        self._named_state_pending_ticks = 0
        self._capacity_pressure_ema = {}
        return {"ok": True}

    def persistence_status(self) -> dict[str, Any]:
        """Snapshot для UI: path, exists, last save/load times, age."""
        import time as _time
        path = self.data_path or default_data_path()
        exists = path.exists()
        bytes_on_disk = path.stat().st_size if exists else 0
        now = _time.time()
        # Available session bundles in the data dir — the UI session-switcher
        # lists these (load / save-as reuse /api/load + /api/save, no restart).
        # runtime_config.json is app settings, not a substrate bundle — skip it.
        active_resolved = str(path.resolve())
        bundles: list[dict[str, Any]] = []
        try:
            for f in sorted(path.parent.glob("*.json")):
                if f.name == "runtime_config.json":
                    continue
                bundles.append({
                    "name": f.stem,
                    "path": str(f),
                    "bytes": f.stat().st_size,
                    "active": str(f.resolve()) == active_resolved,
                })
        except Exception:
            bundles = []
        return {
            "path": str(path),
            "exists": exists,
            "bytes": bytes_on_disk,
            "bundles": bundles,
            "last_save_ts": self._last_save_ts,
            "last_save_age_seconds": (
                now - self._last_save_ts if self._last_save_ts else None
            ),
            "last_load_ts": self._last_load_ts,
            "last_error": self._last_save_error,
            "auto_save_running": (
                self._save_thread is not None and self._save_thread.is_alive()
            ),
            "auto_save_interval_seconds": float(self.auto_save_interval_seconds),
        }

    def start_auto_save(self, interval_seconds: float = 300.0) -> None:
        """Background save daemon — delegates к `api.daemons.start_auto_save`."""
        from api.daemons import start_auto_save
        start_auto_save(self, interval_seconds=interval_seconds)

    def stop_auto_save(self) -> None:
        """Stop save daemon — delegates к `api.daemons.stop_auto_save`."""
        from api.daemons import stop_auto_save
        stop_auto_save(self)

    # ── Runtime config persistence (LLM + embedder + assertiveness) ──────

    def _runtime_config_snapshot(self) -> dict:
        """Current LLM + embedder state → serializable dict (app settings only).

        Substrate state (assertiveness, etc.) lives в the bundle через
        Substrate.to_dict — not duplicated here, чтобы избежать конфликта
        bundle ↔ runtime_config при разном содержимом.
        """
        from adapters.text import APIEmbedder, CharTextEncoder
        return {
            "llm": {
                "api_url": self.llm_gateway.config.api_url,
                "api_key": self.llm_gateway.config.api_key,
                "model": self.llm_gateway.config.model,
                "max_tokens": int(self.llm_gateway.config.max_tokens),
            },
            "embedder": {
                "backend": (
                    "char" if isinstance(self.text_encoder, CharTextEncoder)
                    else "api" if isinstance(self.text_encoder, APIEmbedder)
                    else "st"
                ),
                "model": getattr(self.text_encoder, "model_name", ""),
            },
            "learning_mode": bool(self.learning_mode),
            "s2_teaches": bool(getattr(self, "s2_teaches", False)),
            "chat_push_mode": bool(getattr(self, "chat_push_mode", False)),
            "associativity": float(getattr(self, "associativity", 0.5)),
            "proactive_cadence": float(getattr(self, "proactive_cadence", 0.5)),
            "voice": str(getattr(self, "voice", "ruslan")),
            "speak_inner_voice": bool(getattr(self, "speak_inner_voice", False)),
            "speak_thoughts": bool(getattr(self, "speak_thoughts", False)),
        }

    def persist_runtime_config(self) -> bool:
        """Snapshot + atomic write к _RUNTIME_CONFIG_PATH. Called after
        /api/config POST so the chosen LLM/embedder survives the next restart.
        Returns True on success."""
        return _save_runtime_config_file(self._runtime_config_snapshot())

    def _apply_runtime_config_file(self) -> None:
        """Override defaults с values от _RUNTIME_CONFIG_PATH.

        Precedence: config-file > env-var > built-in default. Env-vars are
        launch-time initial defaults (e.g. baddle-v2-preview launch.json sets
        BADDLE_TEXT_ENCODER=api); the file is what the user chose through
        /api/config и хочет видеть после рестарта. Missing / corrupt file
        silently skipped — env defaults stay.
        """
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
                    self.llm_gateway.config.max_tokens = max(
                        256, min(32000, int(llm["max_tokens"])),
                    )
                except (TypeError, ValueError):
                    swallowed()

        emb = cfg.get("embedder") or {}
        if isinstance(emb, dict):
            backend = str(emb.get("backend", "")).strip().lower()
            model = str(emb.get("model", "")).strip()
            try:
                if backend == "char":
                    from adapters.text import CharTextEncoder
                    self.text_encoder = CharTextEncoder(self.char_encoder)
                elif backend == "api" and model:
                    from adapters.text import APIEmbedder
                    self.text_encoder = APIEmbedder(
                        api_url=self.llm_gateway.config.api_url,
                        model=model,
                        api_key=self.llm_gateway.config.api_key,
                    )
                elif backend == "st" and model:
                    from adapters.text import TextEncoder
                    self.text_encoder = TextEncoder(model_name=model)
                # backend == "st" без model → env-default ST уже стоит
            except Exception:
                # Config-file назвал недоступный embedder — env-default stays.
                swallowed()

        if "learning_mode" in cfg:
            self.learning_mode = bool(cfg.get("learning_mode"))

        if "s2_teaches" in cfg:
            self.s2_teaches = bool(cfg.get("s2_teaches"))

        if "chat_push_mode" in cfg:
            self.chat_push_mode = bool(cfg.get("chat_push_mode"))


        if "associativity" in cfg:
            try:
                self.associativity = max(0.0, min(1.0, float(cfg["associativity"])))
            except (TypeError, ValueError):
                swallowed()

        if "proactive_cadence" in cfg:
            try:
                self.proactive_cadence = max(0.0, min(1.0, float(cfg["proactive_cadence"])))
            except (TypeError, ValueError):
                swallowed()

        if "voice" in cfg:
            _v = str(cfg["voice"]).strip()
            if _v:
                self.voice = _v

        if "speak_inner_voice" in cfg:
            self.speak_inner_voice = bool(cfg["speak_inner_voice"])
        if "speak_thoughts" in cfg:
            self.speak_thoughts = bool(cfg["speak_thoughts"])


