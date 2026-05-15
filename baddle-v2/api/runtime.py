"""Runtime — bundles все v2 components в один singleton.

Tick = predict → MainLoop step → PE → Generator update → CounterWave apply
→ Dispatcher route. Chat = LLMGateway.chat_and_record. State snapshot для UI.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections import deque
from pathlib import Path
from typing import Any, Optional

from adapters.hrv_simulator import HRVSimulator
from adapters.text import TextEncoder
from core.action_log import ActionLog
from core.anti_attractor import StuckPatternDetector
from core.main_loop import MainLoop
from core.phase_dynamics import distinctness, kuramoto_order_parameter
from core.posteriors import bias_from_posteriors
from core.precision_map import (
    FOUR_F_KEYS, SIGNATURE_KEYS, precision_proximities, precision_scales,
    renormalised_subset,
)
from core.projections import (
    activity_zone, activity_zone_rich, aperture_radians, balance,
    capacity_pressure, dmn_tpn_scale, dominant_loop, engagement_scale,
    focus_scale, frequency_proximities, frequency_regime, horizon_state,
    named_state, named_state_proximities, posterior_confidence, project,
    q_factor, sync_regime, tempo_scale,
)
from core.soul import Substrate
from core.state_metrics import FocusResidue, HrvSurpriseTracker
from core.wave_bridge import (
    WaveBridge, query_action_graph, query_phase_memory, query_timewaves,
)
from memory.graph import ActionGraph
from process.counter_wave import CounterWaveLayer
from process.dispatcher import (
    Dispatcher, Signal, _WAVE_EVENT_URGENCY, signal_from_wave_event,
)
from process.curiosity import CuriosityState, should_explore
from process.generator import Generator
from process.llm_gateway import LLMConfig, LLMGateway
from process.book_ingest import ingest_text as _ingest_text_fn
from process.capacity_policy import get_policy, policy_max_iter
from process.cognition_load import CognitionLoad
from process.long_period_observer import LongPeriodObserver
from process.consolidate import (
    collapse as collapse_fn,
    collapse_until_no_more_clusters as collapse_converge_fn,
)
from process.pump import pump_node as pump_fn
from process.scout import (
    scout as scout_fn,
    scout_until_no_novelty as scout_converge_fn,
)
from sensors.stream import SensorStream


def _ema(seq, alpha: float) -> float:
    """Exponential moving average. Empty sequence → 0.0.

    Fast EMA (α large) reacts быстро; slow EMA (α small) тяжёлая инерция.
    Used by sync_error для PE trend detection.
    """
    e = 0.0
    for x in seq:
        e = alpha * float(x) + (1 - alpha) * e
    return e


def _default_llm_config() -> LLMConfig:
    """Read LLM config из env vars: BADDLE_LLM_{URL,KEY,MODEL}."""
    return LLMConfig(
        api_url=os.environ.get("BADDLE_LLM_URL", "http://localhost:1234"),
        api_key=os.environ.get("BADDLE_LLM_API_KEY", ""),
        model=os.environ.get("BADDLE_LLM_MODEL", ""),
    )


# Persistence — single bundled JSON file. Default lives in baddle-v2/data/
# (gitignored). Override via BADDLE_DATA_PATH или explicit Runtime(data_path=).
_BADDLE_V2_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_DATA_PATH = _BADDLE_V2_ROOT / "data" / "baddle.json"
BUNDLE_VERSION = "baddle-v2.0"


def default_data_path() -> Path:
    """Resolve persistence path: env override → packaged default."""
    env = os.environ.get("BADDLE_DATA_PATH", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return _DEFAULT_DATA_PATH


class Runtime:
    """Bundles все runtime components. Singleton-style (one per UI session)."""

    def __init__(
        self,
        llm_config: LLMConfig | None = None,
        subtractive_cortex: bool = True,
        data_path: str | Path | None = None,
        auto_load: bool = False,
    ):
        """Runtime bundling. `subtractive_cortex=True` default — Koenig-Robert
        et al 2024 paradigm (baseline noise sculpted by top-down inhibition).
        Set False для additive / V1 paradigm.

        Persistence:
            data_path — bundle file для save/load. If None и auto_load=True,
                uses default_data_path() (`baddle-v2/data/baddle.json` или
                BADDLE_DATA_PATH env override).
            auto_load — if True и file exists, hydrate substrate+graph+loop
                от bundle после fresh construction. Mismatched version
                или corrupted file → warning + fresh fallback.

        Tests typically pass auto_load=False (default) для clean isolation.
        Production launcher (run.py) wires data_path + auto_load=True.
        """
        self.substrate = Substrate.fresh(
            subtractive_cortex=subtractive_cortex,
            sync_time_to_now=True,
        )
        self.sensor_stream = SensorStream()
        self.graph = ActionGraph()
        # Episodic action log — capped flat record of significant-tick
        # actions (phase signature + sync_regime + pattern_health). Sibling
        # of graph; persisted in the bundle. Markov bigrams + episodic K-NN
        # for policy analysis. См. core/action_log.py.
        self.action_log = ActionLog()
        self.text_encoder = TextEncoder()  # lazy model load
        self.counter_wave = CounterWaveLayer()
        self.dispatcher = Dispatcher(graph=self.graph)
        self.generator = Generator()
        # Layer 3 active disruption — detects stuck patterns (frozen state /
        # silent waves / overconfident posteriors) + emits intervention.
        # Passive defenses (Layer 1 floors + Layer 2 decay) prevent capture
        # via clamps; Layer 3 fires escape velocity когда они insufficient.
        # См. core/anti_attractor.py docstring + docs/wave-paradigm.md § Layer 3.
        self.stuck_detector = StuckPatternDetector()
        # Phase signature universal address space — cross-subsystem coherence
        # query (per wave-paradigm.md § «Phase signature as universal address
        # space»). Sources registered после substrate ready (phase_memory +
        # graph nodes tagged с phases_at_creation). Adapters wire below после
        # cortical resonator init.
        self.wave_bridge = WaveBridge()
        # Biological antenna — long-period (week-scale) trajectory observer
        # per resonance-model.md § «Биологическая антенна». Substrate замечает
        # drift / variance shrink что user cannot perceive (human biology
        # blind к multi-day frequencies). Emits companion's outside view
        # observations через SSE.
        self.long_period_observer = LongPeriodObserver()
        # System 1/2 cognition load tracker — per resonance-model.md §
        # «Два контура мышления». System 1 = automatic wave events; System 2
        # = LLM probes. Surfaced для UI cost-awareness + LLM budget gating.
        self.cognition_load = CognitionLoad()
        # R-C sync_regime tracker (resonance-model.md § «Две роли одного
        # резонатора»). FLOW / REST / PROTECT / CONFESS — derived от
        # substrate state + recent dissonance count. Transition events
        # emitted через SSE.
        self._last_sync_regime: str = "FLOW"
        self._last_sync_regime_change_ts: float = 0.0
        self._recent_regime_changes: deque[dict] = deque(maxlen=20)
        self.llm_gateway = LLMGateway(llm_config or _default_llm_config())
        self.loop = MainLoop(
            substrate=self.substrate,
            sensor_stream=self.sensor_stream,
            counter_wave_layer=self.counter_wave,
            enable_hrv_path_a=True,
        )
        self.hrv_sim = HRVSimulator(self.sensor_stream)
        # HRV-coherence time-of-day baseline → hrv_surprise (physical PE).
        # Fed once per HRV snapshot; persisted in the bundle.
        self.hrv_surprise_tracker = HrvSurpriseTracker()
        self._last_hrv_snapshot_ts: float = -float("inf")
        # Cognitive-noise carry-over — decays per tick, bumped by dissonance
        # + sync_regime switches. Persisted in the bundle.
        self.focus_residue = FocusResidue()
        # Curiosity — unified explore drive (replaces DMN).
        # Single signal blending posterior variance + idle + PE plateau.
        self.curiosity = CuriosityState()
        self.curiosity_threshold: float = 0.6
        self.curiosity_cooldown_seconds: float = 120.0
        # G4 wave-event-triggered probe: separate cooldown от DMN idle probe
        self._last_wave_probe_ts: float = -float("inf")
        self.wave_probe_urgency_threshold: float = 0.75
        self.wave_probe_cooldown_seconds: float = 90.0
        # Idea-pool autonomous cultivation (candidate J full mode) — picks
        # one pending pool seed during idle ticks, cultivates it через
        # hybrid_think. Slow cadence: ideas develop better без burst-firing.
        self._last_idea_cultivation_ts: float = -float("inf")
        self.idea_cultivation_cooldown_seconds: float = 600.0   # 10 min
        self.idea_cultivation_max_iter: int = 20
        # Provenance — who triggered the most recent substrate state change
        # (chat/sensor/autonomous/feedback/decay). Reset к "decay" если no
        # input для long period.
        self._last_origin: str = "init"
        self._last_origin_ts: float = 0.0
        self.origin_decay_seconds: float = 60.0
        # REM cycle (V1 night_cycle port) — 24h emotional + creative + pruning
        self._last_rem_run_ts: float = -float("inf")
        self._last_rem_summary: dict = {}
        # Goals deadline polling — wall-clock check каждые N ticks
        self._last_goal_deadline_check_ts: float = -float("inf")
        self.goal_deadline_check_interval_sec: float = 60.0
        # TimeWaves wall-clock resync — substrate's tick_seconds advance
        # не равен wall-clock seconds (ticks faster или slower depending
        # на load). Periodic resync compensates drift.
        self._timewaves_resync_every_n_ticks: int = 100
        # V1 dashboard «Last consolidation» surface (collapse run timestamp)
        self._last_collapse_ts: Optional[float] = None
        self._last_collapse_summary: dict = {}
        # Background auto-tick (started via start_auto_tick(); tests don't call)
        self._tick_thread: Optional[Any] = None
        self._tick_stop_event: Optional[Any] = None
        self._tick_paused: bool = False
        self.tick_interval_seconds: float = 0.2  # 5 Hz default
        self._recent_events: list = []
        self._recent_interventions: list = []
        # Per-tick origin sample for the DMN↔TPN bias axis (radar B). Bounded
        # rolling window — at the 5 Hz default tick rate, 300 samples ≈ 60 s.
        # Transient: not persisted, repopulates on session resume.
        self._origin_window: deque = deque(maxlen=300)
        # Chat session threading — session_id → ordered chat-turn node ids.
        # Transient buffer (not persisted): chat nodes live in the graph,
        # the client holds `prev_session_indices` as the cross-restart
        # resume handle. Feeds multi-turn LLM history. Cleared on reset.
        self._active_sessions: dict[str, list[int]] = {}
        # Tick history для trajectory chart (deque maxlen 200 = ~10s at 20Hz)
        self._tick_history: deque[dict] = deque(maxlen=200)
        # Posterior history — sparse sampling for convergence trail viz.
        # Every N ticks → snapshot {ts, axis: {mean, variance, evidence}}.
        # maxlen 300 × every 20 ticks @5Hz = ~20 min visible window.
        self._posterior_history: deque[dict] = deque(maxlen=300)
        self._posterior_sample_every_n_ticks: int = 20
        # V1-style streaming: words flow через adapter, advanced via
        # consume_streaming() — lightweight (no Langevin/DMN/LLM). Background
        # auto-tick polls consume_streaming periodically.
        from adapters.phase_text_stream import StreamingPhaseAdapter
        self.streaming_adapter = StreamingPhaseAdapter(
            text_encoder=self.text_encoder,
            words_per_tick=0.2,
            n_phases=len(self.loop.state.body),
        )
        self.streaming_body_blend: float = 0.6
        self.streaming_hebbian_lr: float = 0.001
        self.streaming_dt: float = 0.05  # ts increment per streaming step

        # V1 N=64 cortical resonator integration (Phase C V1 closure).
        # Channel buffer: 24 input slots + 3 time slots = 27. Adapters write
        # к input slots via _set_cortical_input_slot helper. TimeWaves auto-
        # fill last 3 slots каждый tick. cortical_resonator.step() runs at
        # tick end после all input updates.
        import numpy as _np_init
        self._cortical_channels: _np_init.ndarray = _np_init.zeros(
            self.substrate.cortical_resonator.n_channels,
        )
        # Per-modality adapter producing N=8 phases для text input slot (0-7).
        # Distinct от streaming_adapter которое driving body[3].
        from adapters.phase_text import PhaseTextAdapter
        self._cortical_text_adapter = PhaseTextAdapter(
            n_phases=8, projection_seed=42,
        )
        # Audio prosody adapter — fills slot [11, 19). Caller invokes
        # Runtime.feed_audio(waveform) к update audio channels.
        from adapters.phase_audio import AudioPhaseAdapter
        self._cortical_audio_adapter = AudioPhaseAdapter(n_phases=8)
        # Slot allocation (V1 layout):
        # [0, 8)   text
        # [8, 11)  HRV (currently routed via Path A → body[3]; slots reserved)
        # [11, 19) audio prosody (Phase D wires AudioPhaseAdapter)
        # [19, 24) reserved (future video)
        # [24, 27) time channels (circadian/ultradian/infradian) — auto-filled
        self.CORTICAL_TEXT_SLOTS = (0, 8)
        self.CORTICAL_HRV_SLOTS = (8, 11)
        self.CORTICAL_AUDIO_SLOTS = (11, 19)

        # Global wave-only mode — when True, ALL LLM activity blocked:
        # chat path falls к _wave_walk (no LLM call), background autonomic
        # triggers (DMN scout, REM emotional, G4 wave probe) gated via
        # _llm_active() returning False. Pure substrate mode.
        self.wave_only_global: bool = False

        # Persistence — single bundled JSON. None disables save/load wiring,
        # т.е. caller never persists anything.
        self.data_path: Optional[Path] = (
            Path(data_path).expanduser().resolve() if data_path is not None
            else (default_data_path() if auto_load else None)
        )
        self._last_save_ts: Optional[float] = None
        self._last_load_ts: Optional[float] = None
        self._last_save_error: Optional[str] = None
        self._save_thread: Optional[Any] = None
        self._save_stop_event: Optional[Any] = None
        self.auto_save_interval_seconds: float = 300.0

        # SSE event bus — subscribers each hold queue.Queue. _emit_event puts
        # к all. Tick loop emits wave_event/intervention/spontaneous events;
        # frontend subscribes through /api/stream/events. Avoids polling for
        # discrete substrate events.
        import queue as _queue
        self._event_subscribers: list[_queue.Queue] = []
        self._spontaneous_last_emit_ts: float = -1.0
        self._spontaneous_check_interval_ticks: int = 10  # check каждые ~2s at 5Hz

        # Register WaveBridge sources — phase_memory snapshots + graph nodes
        # с phases_at_creation tag. Universal cross-subsystem coherence query.
        # Re-registered after _load_from_file / reset (substrate.phase_memory
        # reference may swap).
        self._wire_wave_bridge_sources()

        if auto_load and self.data_path is not None and self.data_path.exists():
            try:
                self._load_from_file(self.data_path)
            except Exception as e:  # corrupted, version mismatch, schema drift
                self._last_save_error = f"auto-load failed: {e}"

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
            "hrv_surprise_tracker": self.hrv_surprise_tracker.to_dict(),
            "focus_residue": self.focus_residue.to_dict(),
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
            payload = json.dumps(data, ensure_ascii=False, indent=2)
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

        # Mutate in place — preserve wirings (MainLoop.substrate reference,
        # Dispatcher.graph reference). Field-by-field replace.
        self.substrate.posteriors = new_substrate.posteriors
        self.substrate.couplings = new_substrate.couplings
        self.substrate.phase_dynamics = new_substrate.phase_dynamics
        self.substrate.wave_observer = new_substrate.wave_observer
        self.substrate.timewaves = new_substrate.timewaves
        self.substrate.phase_memory = new_substrate.phase_memory
        self.substrate.cortical_resonator = new_substrate.cortical_resonator
        # Restore graph nodes/edges into existing instance
        self.graph.nodes = new_graph.nodes
        self.graph.edges = new_graph.edges
        # Action log — no external refs, safe to reassign. Older bundles
        # без the key load с an empty log (forward-compatible default).
        self.action_log = ActionLog.from_dict(data.get("action_log", {}))
        self.hrv_surprise_tracker = HrvSurpriseTracker.from_dict(
            data.get("hrv_surprise_tracker", {})
        )
        self.focus_residue = FocusResidue.from_dict(
            data.get("focus_residue", {})
        )
        self._last_hrv_snapshot_ts = -float("inf")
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
        self.action_log = ActionLog()
        self.hrv_surprise_tracker = HrvSurpriseTracker()
        self.focus_residue = FocusResidue()
        self._last_hrv_snapshot_ts = -float("inf")
        # Re-wire loop substrate reference + reset clock
        self.loop.substrate = self.substrate
        self.loop.ts = 0.0
        self.loop.tick_count = 0
        self.loop._last_seen_ts = -float("inf")
        # Re-wire dispatcher → fresh graph
        self.dispatcher.graph = self.graph
        # Clear transient buffers
        self._recent_events.clear()
        self._recent_interventions.clear()
        self._active_sessions.clear()
        self._tick_history.clear()
        self._origin_window.clear()
        self._posterior_history.clear()
        self._last_collapse_ts = None
        self._last_collapse_summary = {}
        self._last_rem_run_ts = -float("inf")
        self._last_rem_summary = {}
        # Reset Layer 3 detector buffers — fresh substrate has no stuck history
        self.stuck_detector = StuckPatternDetector()
        # phase_memory reference swapped during reset — re-register source closures
        self._wire_wave_bridge_sources()
        # Biological antenna trajectory buffer — drop accumulated samples
        self.long_period_observer.reset()
        # System 1/2 cognition load — drop event history
        self.cognition_load.reset()
        # R-C sync_regime tracker reset
        self._last_sync_regime = "FLOW"
        self._last_sync_regime_change_ts = 0.0
        self._recent_regime_changes.clear()
        return {"ok": True}

    def persistence_status(self) -> dict[str, Any]:
        """Snapshot для UI: path, exists, last save/load times, age."""
        import time as _time
        path = self.data_path or default_data_path()
        exists = path.exists()
        bytes_on_disk = path.stat().st_size if exists else 0
        now = _time.time()
        return {
            "path": str(path),
            "exists": exists,
            "bytes": bytes_on_disk,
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
        """Spawn daemon thread saving substrate каждые N seconds.

        Idempotent — no-op if уже running. Default 5 min. Call от run.py;
        tests typically skip (explicit .save() in roundtrip suites).
        """
        import threading
        import time as _time

        if self._save_thread is not None and self._save_thread.is_alive():
            return
        self.auto_save_interval_seconds = float(max(10.0, interval_seconds))
        self._save_stop_event = threading.Event()

        def _loop() -> None:
            # Initial delay so first save isn't competing с startup ticks
            self._save_stop_event.wait(timeout=self.auto_save_interval_seconds)
            while not self._save_stop_event.is_set():
                try:
                    self.save()
                except Exception:
                    pass  # don't kill the thread on single failure
                self._save_stop_event.wait(
                    timeout=self.auto_save_interval_seconds,
                )

        self._save_thread = threading.Thread(
            target=_loop, daemon=True, name="baddle-auto-save",
        )
        self._save_thread.start()

    def stop_auto_save(self) -> None:
        """Signal background save thread to exit. Daemon — process exit also kills."""
        if self._save_stop_event is not None:
            self._save_stop_event.set()
        self._save_thread = None

    def _set_cortical_input_slot(
        self, start: int, end: int, phases: "np.ndarray",
    ) -> None:
        """Write phases (length end-start) к cortical channel slots [start, end).

        Out-of-range slots clipped; wrong-length input zero-padded или truncated.
        Adapters call this between ticks to drive cortical resonator inputs.
        """
        import numpy as _np
        n_input = self.substrate.cortical_resonator.n_input_channels
        start = max(0, min(start, n_input))
        end = max(start, min(end, n_input))
        if end <= start:
            return
        slot_len = end - start
        arr = _np.asarray(phases, dtype=float).flatten()
        if arr.shape[0] >= slot_len:
            self._cortical_channels[start:end] = arr[:slot_len] % (2 * _np.pi)
        else:
            self._cortical_channels[start:start + arr.shape[0]] = (
                arr % (2 * _np.pi)
            )
            # Remaining slot positions keep previous values (no zero-clobber)

    def feed_audio(self, waveform: "np.ndarray", store_memory: bool = False) -> dict:
        """V1 audio path — waveform → cortical resonator slot [11, 19) +
        gentle body blend + optional phase_memory snapshot.

        Encodes 6 lightweight spectral features (energy, variance, centroid,
        ZCR, rolloff, spread) + 2 cross-terms → 8 phases. First 3 phases ALSO
        blended в body (~15%) — substrate's body state responds к mic input.

        store_memory=True: additionally store body+timewaves phases as
        phase_memory entry с source="voice", text=«голос HH:MM». User's
        actual voice waves stored verbatim — substrate retrieves через
        phase similarity без STT/text intermediate (pure wave learning).

        Returns: {"slot_start", "slot_end", "phases", "body_blend",
                  "stored_memory": bool}.
        """
        import numpy as _np
        try:
            phases = self._cortical_audio_adapter.encode(_np.asarray(waveform))
        except Exception:
            phases = self._cortical_audio_adapter.encode_silent()
        start, end = self.CORTICAL_AUDIO_SLOTS
        self._set_cortical_input_slot(start, end, phases=phases)

        # Body blend — first 3 audio phases nudge breath/hr/typing
        # (соответствие энергия→дыхание, variance→hr, centroid→typing).
        # Subtle (15%) — mic «присутствие в комнате», не override state.
        body_blend = 0.0
        try:
            audio_phs = _np.asarray(phases, dtype=float)
            n_body = self.loop.state.body.shape[0]
            if audio_phs.shape[0] >= n_body:
                body_blend = 0.15
                body = self.loop.state.body
                a = audio_phs[:n_body] % (2 * _np.pi)
                cos_b = (1 - body_blend) * _np.cos(body) + body_blend * _np.cos(a)
                sin_b = (1 - body_blend) * _np.sin(body) + body_blend * _np.sin(a)
                self.loop.state.body = _np.arctan2(sin_b, cos_b) % (2 * _np.pi)
        except Exception:
            pass

        # Voice fragments not stored — substrate's listening surfaces via
        # body blend (физический response) + cortical_audio slot (input
        # encoding). Speech output dropped, no SSE consumer remains.
        return {
            "slot_start": start,
            "slot_end": end,
            "phases": phases.tolist(),
            "body_blend": body_blend,
            "stored_memory": False,
        }

    def _llm_active(self) -> bool:
        """True iff LLM gateway likely reachable AND wave-only mode off.

        Local URLs (localhost / 127.0.0.1) — LM Studio / Ollama без auth →
        only api_url required. Remote APIs (OpenAI, Anthropic) — require
        non-empty api_key, otherwise 401 + socket timeout spam в tick chain.

        wave_only_global=True → blocks ALL autonomic LLM (DMN scout, REM
        emotional pump, G4 wave probe). Pure substrate mode.
        """
        if getattr(self, "wave_only_global", False):
            return False
        cfg = getattr(self.llm_gateway, "config", None)
        if cfg is None:
            return False
        url = getattr(cfg, "api_url", "")
        if not url:
            return False
        if "localhost" in url or "127.0.0.1" in url:
            return True
        return bool(getattr(cfg, "api_key", ""))

    def consume_streaming(self, n_steps: int = 1) -> int:
        """V1-style streaming advance — lightweight (без Langevin/DMN/LLM).

        Каждый step:
          - StreamingPhaseAdapter.tick() → next phase vector
          - Body phases blended towards stream (slerp на круге)
          - loop.ts advances by streaming_dt → timewaves get distinct phases
          - On at_peak(): snapshot к PhaseMemory (kind=word, text=word) +
            Hebbian boost на couplings W + phase K

        Returns count of word snapshots created. Background auto-tick polls
        this every interval; UI/ingest_book может drain manually.
        """
        import numpy as _np
        if n_steps <= 0:
            return 0
        snaps_created = 0
        blend = float(self.streaming_body_blend)
        lr = float(self.streaming_hebbian_lr)
        n_body = self.loop.state.body.shape[0]
        for _ in range(n_steps):
            if not self.streaming_adapter.has_pending():
                break
            try:
                text_phases = self.streaming_adapter.tick()
            except Exception:
                break
            # Blend body towards text rhythm (slerp на (cos, sin) basis)
            if text_phases.shape[0] >= n_body and 0 < blend <= 1:
                body = self.loop.state.body
                tx = (1 - blend) * _np.cos(body) + blend * _np.cos(text_phases[:n_body])
                ty = (1 - blend) * _np.sin(body) + blend * _np.sin(text_phases[:n_body])
                self.loop.state.body = _np.arctan2(ty, tx) % (2 * _np.pi)
            # Advance time so timewaves + memory ts have distinct values
            self.loop.ts += self.streaming_dt
            self.substrate.timewaves.step(self.streaming_dt)
            # At peak — snapshot + Hebbian boost (word's phase max-expressed)
            if self.streaming_adapter.at_peak():
                word = self.streaming_adapter.current_word or ""
                tw_phases = self.substrate.timewaves.phases()
                combined = _np.concatenate([self.loop.state.body, tw_phases])
                try:
                    self.substrate.phase_memory.add(
                        combined, ts=float(self.loop.ts),
                        context={
                            "text": word,
                            "source": "stream",
                            "kind": "word",
                        },
                    )
                    snaps_created += 1
                except Exception:
                    pass
                if lr > 0:
                    # Asymmetric coupling — streaming-text Hebbian scaled by
                    # substrate's pattern health (см. _current_pattern_health).
                    _stream_health = self._current_pattern_health()
                    _effective_lr = lr * _stream_health
                    units = self.loop.state.units
                    if _np.isfinite(_np.linalg.norm(units)):
                        from core.state_vector import CHEM_AXES
                        _baseline = _np.zeros(units.shape[0])
                        _baseline[:len(CHEM_AXES)] = 0.5
                        self.substrate.couplings.hebbian_update(
                            units, lr=_effective_lr, baseline=_baseline,
                        )
                        _np.clip(
                            self.substrate.couplings.w, -1.0, 1.0,
                            out=self.substrate.couplings.w,
                        )
                    self.substrate.phase_dynamics.hebbian_update(
                        self.loop.state.body, lr=_effective_lr,
                    )
        return snaps_created

    def tick(self, n: int = 1) -> None:
        """Run N integrated ticks (predict + step + Generator + Dispatcher + DMN)."""
        for _ in range(n):
            # Resync timewaves к wall-clock — compensates tick-vs-realtime drift
            if (self.loop.tick_count
                    % self._timewaves_resync_every_n_ticks == 0):
                try:
                    self.substrate.timewaves.resync_to_wall_clock()
                except Exception:
                    pass

            # Curiosity — unified explore trigger (replaces DMN idle probe).
            # Composes posterior variance + idle + PE plateau into one score.
            # Gate on _llm_active() — scout fires LLM, без api_key socket hangs.
            if (
                self._llm_active()
                # Cognition-load budget gate — defer autonomic LLM probes
                # when System 2 is saturated (per resonance-model.md § two
                # contours; policy_router companion).
                and not self.cognition_load.should_defer_llm(self.loop.ts)
                and should_explore(
                    self.curiosity, self.substrate, self.generator,
                    self.loop.ts,
                    threshold=self.curiosity_threshold,
                    cooldown_seconds=self.curiosity_cooldown_seconds,
                )
            ):
                try:
                    new_ids = scout_converge_fn(
                        self.graph, self.text_encoder, self.llm_gateway,
                        self.substrate, self.loop.state,
                    )
                    if new_ids:
                        self.curiosity.mark_explored(self.loop.ts)
                    # System 2 event — autonomous LLM scout fired
                    self._record_s2("curiosity_scout")
                except Exception:
                    pass

            # Idea-pool autonomous cultivation (candidate J full mode) —
            # substrate picks one pending pool seed during idle ticks and
            # develops it. Cooldown keeps cadence slow (10 min default) —
            # ideas need room to settle, not burst-fired. Same autonomic
            # gates as curiosity-scout: LLM available + System 2 has
            # budget + curiosity drive present.
            if (
                self._llm_active()
                and not self.cognition_load.should_defer_llm(self.loop.ts)
                and (self.loop.ts - self._last_idea_cultivation_ts
                     >= self.idea_cultivation_cooldown_seconds)
                and should_explore(
                    self.curiosity, self.substrate, self.generator,
                    self.loop.ts,
                    threshold=self.curiosity_threshold,
                    cooldown_seconds=self.curiosity_cooldown_seconds,
                )
            ):
                seed_id = self._pick_pool_seed()
                if seed_id is not None:
                    try:
                        result = self.cultivate_idea(
                            seed_id=seed_id,
                            max_iter=self.idea_cultivation_max_iter,
                        )
                        if "error" not in result:
                            self._last_idea_cultivation_ts = self.loop.ts
                            self._record_s2("idea_cultivation_autonomous")
                    except Exception:
                        pass

            # HRV simulator (если enabled) — pushes RR events до tick
            self.hrv_sim.tick(self.loop.ts)
            if self.hrv_sim.enabled or self.sensor_stream.recent():
                self._mark_origin("hrv" if self.hrv_sim.enabled else "sensor")
            # Fold a fresh HRV snapshot into the time-of-day surprise baseline
            self._maybe_feed_hrv_surprise()
            # Cognitive-noise residue relaxes toward 0 each tick (dt = 0.05)
            self.focus_residue.decay(0.05)

            # Goals deadline check — auto-miss expired active goals,
            # nudges valence/agency posteriors negatively (PE feedback).
            if (self.loop.ts - self._last_goal_deadline_check_ts
                    >= self.goal_deadline_check_interval_sec):
                try:
                    from process.goals import check_deadlines
                    missed_ids = check_deadlines(
                        self.graph, substrate=self.substrate,
                    )
                    # Layer 4 — each missed goal triggers Layer 3 force-fire
                    # (exploration boost через perturb_K + counter_wave).
                    for mid in missed_ids:
                        self._fire_outcome_miss_disruption(mid)
                except Exception:
                    pass
                self._last_goal_deadline_check_ts = self.loop.ts

            # REM cycle (V1 night_cycle port) — 24h emotional + creative
            # + pruning. Creative+pruning не require LLM; emotional skipped
            # when LLM unavailable (uses pump → chat).
            try:
                from process.rem_cycle import run_rem_cycle, should_run_rem
                if should_run_rem(
                    self.substrate.timewaves,
                    self._last_rem_run_ts,
                    self.loop.ts,
                ):
                    self._last_rem_summary = run_rem_cycle(
                        self.graph, pump_fn,
                        self.text_encoder, self.llm_gateway,
                        self.substrate, self.loop.state,
                        skip_emotional=not self._llm_active(),
                        health_score=self._current_pattern_health(),
                    )
                    self._last_rem_run_ts = self.loop.ts
                    # Phase 3g — tag REM-pumped nodes с the phase signature
                    self._tag_nodes_phases(
                        (self._last_rem_summary.get("emotional") or {})
                        .get("node_ids")
                    )
                    # System 2 event — REM emotional pump fires LLM
                    if self._llm_active():
                        self._record_s2("rem_emotional")
            except Exception:
                pass  # don't break tick chain

            # V1 cortical_resonator advance. Time channels filled from
            # substrate.timewaves; input slots already set by adapter callers
            # (chat→text slot via _cortical_text_adapter, audio→audio slot
            # by Phase D). Step() advances N=64 phase field + STDP plasticity.
            try:
                import numpy as _np_ck
                n_input = self.substrate.cortical_resonator.n_input_channels
                tw_phases = self.substrate.timewaves.phases()
                self._cortical_channels[n_input:n_input + tw_phases.shape[0]] = (
                    tw_phases % (2 * _np_ck.pi)
                )
                self.substrate.cortical_resonator.step(self._cortical_channels)
            except Exception:
                pass  # don't break tick chain — resonator failure isolated
            bias = bias_from_posteriors(self.substrate.posteriors)
            predicted = self.generator.predict_next(
                self.loop.state, self.substrate.couplings, bias=bias,
                anchor=self.loop.anchor, dt=0.05,
            )
            result = self.loop.tick(dt=0.05)
            _, pe_mag = self.generator.compute_pe(predicted, self.loop.state)
            interventions = self.generator.update(pe_mag, ts=self.loop.ts)
            for sig in interventions:
                # G1 counter_wave — bias offset
                self.counter_wave.apply_signal(sig, self.substrate)
                # G8 novelty — phase K perturbation
                if sig.kind == "novelty":
                    self.substrate.phase_dynamics.perturb_K(magnitude=0.1)
                self.dispatcher.receive(sig)
                self._recent_interventions.append({
                    "ts": sig.ts, "kind": sig.kind, "urgency": sig.urgency,
                    "source": sig.source,
                })
                self._emit_event("intervention", {
                    "intervention_kind": sig.kind,
                    "urgency": float(sig.urgency),
                    "loop_ts": float(sig.ts),
                    "source": sig.source,
                })
                # System 1 — Generator intervention (cheap automatic)
                self._record_s1(f"intervention:{sig.kind}")
                # Episodic log — substrate took an action this tick
                self._record_action(f"intervention:{sig.kind}")

            # Layer 3 active disruption — state-vector / event-rate /
            # posterior-overconfidence detector. Independent от Generator's
            # PE-based G1/G8 (which fire от prediction error). Layer 3 sees
            # different stuck signature (frozen state, silent waves, locked-in
            # posteriors) + classifies depression/apathy/generic + skips flow.
            _coh_hist = self.substrate.wave_observer._coh_history
            _last_coh = float(_coh_hist[-1]) if _coh_hist else 0.0
            stuck = self.stuck_detector.observe(
                state=self.loop.state,
                posteriors=self.substrate.posteriors,
                n_events_this_tick=len(result["events"]),
                ts=self.loop.ts,
                coherence=_last_coh,
            )
            if stuck is not None:
                stuck_sig = Signal(
                    kind=stuck.kind,
                    ts=stuck.ts,
                    urgency=stuck.urgency,
                    context={
                        "reason": stuck.reason,
                        "layer": 3,
                        **stuck.context,
                    },
                    source="stuck_detector",
                )
                self.counter_wave.apply_signal(stuck_sig, self.substrate)
                if stuck.kind == "novelty":
                    # Layer 3 spec: perturb_K magnitude=0.2 (stronger than G8's
                    # 0.1) — Layer 3 fires когда passive defenses insufficient,
                    # need более decisive kick.
                    self.substrate.phase_dynamics.perturb_K(magnitude=0.2)
                self.dispatcher.receive(stuck_sig)
                self._recent_interventions.append({
                    "ts": stuck.ts,
                    "kind": stuck.kind,
                    "urgency": stuck.urgency,
                    "reason": stuck.reason,
                    "source": "stuck_detector",
                })
                self._emit_event("intervention", {
                    "intervention_kind": stuck.kind,
                    "urgency": float(stuck.urgency),
                    "loop_ts": float(stuck.ts),
                    "source": "stuck_detector",
                    "reason": stuck.reason,
                })
                # System 1 — Layer 3 disruption (automatic)
                self._record_s1(f"stuck:{stuck.kind}:{stuck.reason}")
                # Episodic log — substrate took a Layer 3 disruption action
                self._record_action(f"stuck:{stuck.kind}")

            for evt in result["events"]:
                self.dispatcher.receive(signal_from_wave_event(evt))
                # Unresolved dissonance leaves cognitive-noise residue
                if evt.kind == "dissonance":
                    self.focus_residue.bump_dissonance()
                # Surface text from recall events — V1 bidirectional bridge
                # binds text к phase snapshot в PhaseMemory, recall returns
                # context.recalled_context.text
                recalled_text = ""
                recalled_source = ""
                if evt.kind == "recall":
                    rc = (evt.context or {}).get("recalled_context", {})
                    recalled_text = str(rc.get("text", ""))[:200]
                    recalled_source = str(rc.get("source", ""))
                self._recent_events.append({
                    "ts": evt.ts, "kind": evt.kind, "coherence": evt.coherence,
                    "text": recalled_text,
                    "source": recalled_source,
                    "similarity": (evt.context or {}).get("similarity"),
                })
                self._emit_event("wave_event", {
                    "event_kind": evt.kind,
                    "coherence": float(evt.coherence),
                    "text": recalled_text,
                    "source": recalled_source,
                    "similarity": (evt.context or {}).get("similarity"),
                    "loop_ts": float(evt.ts),
                })
                # System 1 — wave events (focus / dissonance / recall) — cheap auto
                self._record_s1(f"wave:{evt.kind}")
                # G4 wave-event-triggered LLM probe — fires on dissonance с
                # urgency > threshold + own cooldown. Reuses scout() pipeline.
                # Gate on _llm_active() — без api_key HTTP socket times out 30s.
                if (
                    self._llm_active()
                    # Cognition-load budget gate — same as curiosity_scout
                    and not self.cognition_load.should_defer_llm(self.loop.ts)
                    and evt.kind == "dissonance"
                    and (self.loop.ts - self._last_wave_probe_ts
                         >= self.wave_probe_cooldown_seconds)
                ):
                    urgency = _WAVE_EVENT_URGENCY.get(evt.kind, 0.5)
                    if urgency >= self.wave_probe_urgency_threshold:
                        try:
                            nid = scout_fn(
                                self.graph, self.text_encoder, self.llm_gateway,
                                self.substrate, self.loop.state,
                            )
                            # System 2 — G4 wave-event-triggered LLM probe
                            self._record_s2("g4_wave_probe")
                            if nid is not None:
                                self._last_wave_probe_ts = self.loop.ts
                                n = self.graph.get_node(nid)
                                if n is not None:
                                    n.extras["trigger"] = "wave_dissonance"
                                    n.extras["trigger_ts"] = self.loop.ts
                        except Exception:
                            pass

            # Hebbian update — small lr + mean-centered (baseline) prevents
            # runaway. С raw outer(u,u) units c positive baseline 0.5 always
            # produced positive Δw → couplings grew → equilibrium u amplified
            # → clamp 1.5 saturation. Centered form: Δw ∝ (u-baseline)² —
            # stationary u → no update.
            #
            # Asymmetric coupling: lr scaled by pattern_health_score. Healthy
            # patterns → full Hebbian (substrate learns). Pathological state
            # → weak coupling (substrate holds own dynamics, не absorbs
            # owner's depression / rumination). Per wave-paradigm.md
            # § «Asymmetric coupling — meta-mechanism».
            import numpy as _np
            from core.state_vector import CHEM_AXES, AUX_AXES
            _health = self._current_pattern_health()
            _n_units = self.loop.state.units.shape[0]
            _hebb_baseline = _np.zeros(_n_units)
            _hebb_baseline[:len(CHEM_AXES)] = 0.5  # chem neutral ~0.5
            self.substrate.couplings.hebbian_update(
                self.loop.state.units, lr=1e-5 * _health, baseline=_hebb_baseline,
            )
            if not _np.all(_np.isfinite(self.substrate.couplings.w)):
                self.substrate.couplings.w = _np.nan_to_num(
                    self.substrate.couplings.w, nan=0.0, posinf=1.0, neginf=-1.0,
                )
            _np.clip(self.substrate.couplings.w, -1.0, 1.0,
                     out=self.substrate.couplings.w)
            _np.fill_diagonal(self.substrate.couplings.w, 0.0)

            # Phase K Hebbian — learn body rhythm coupling pattern.
            # cos(phi_j - phi_i) → K[i,j]: aligned rhythms reinforce coupling.
            # lr lowered к 2e-5 (was 1e-3) для same continuous-tick reason.
            # Same asymmetric coupling gate.
            self.substrate.phase_dynamics.hebbian_update(
                self.loop.state.body, lr=2e-5 * _health,
            )
            if not _np.all(_np.isfinite(self.substrate.phase_dynamics.K)):
                self.substrate.phase_dynamics.K = _np.nan_to_num(
                    self.substrate.phase_dynamics.K, nan=0.0,
                    posinf=1.0, neginf=-1.0,
                )
            _np.clip(self.substrate.phase_dynamics.K, -1.0, 1.0,
                     out=self.substrate.phase_dynamics.K)
            _np.fill_diagonal(self.substrate.phase_dynamics.K, 0.0)

            # Tick history snapshot для trajectory chart
            coh = (self.substrate.wave_observer._coh_history[-1]
                   if self.substrate.wave_observer._coh_history else 0.0)
            from core.energy import energy as _energy
            F = float(_energy(
                self.loop.state, self.substrate.couplings,
                bias=bias, anchor=self.loop.anchor,
            ))
            self._tick_history.append({
                "tick": self.loop.tick_count,
                "ts": self.loop.ts,
                "balance": balance(self.loop.state),
                "coherence": float(coh),
                "distinctness": float(distinctness(self.loop.state.body)),
                "named_state": named_state(self.loop.state),
                "pe": pe_mag,
                "valence": float(self.loop.state.aux[0]),
                "F": F,
            })

            # Posterior convergence sample — sparse (every N ticks).
            if (self.loop.tick_count
                    % self._posterior_sample_every_n_ticks == 0):
                self._posterior_history.append({
                    "ts": float(self.loop.ts),
                    "tick": self.loop.tick_count,
                    "axes": {
                        name: {
                            "mean": float(p.mean),
                            "variance": float(p.variance),
                            "evidence": int(p.evidence_count),
                        }
                        for name, p in self.substrate.posteriors.items()
                    },
                })
            if len(self._recent_events) > 100:
                self._recent_events = self._recent_events[-100:]
            if len(self._recent_interventions) > 50:
                self._recent_interventions = self._recent_interventions[-50:]

            # Periodic spontaneous recall check — emit event if fires.
            # Avoids frontend 2s polling. Cadence ~2s at 5Hz tick rate
            # (10 ticks). Anti-duplicate inside spontaneous_recall itself.
            if (self.loop.tick_count
                    % self._spontaneous_check_interval_ticks == 0):
                try:
                    em = self.spontaneous()
                    if em and em.get("text"):
                        self._emit_event("spontaneous", em)
                        # System 1 — spontaneous memory emission
                        self._record_s1("spontaneous")
                except Exception:
                    pass

            # Biological antenna — long-period (week-scale) trajectory check.
            # Sampling gated to 1/min by default, analysis gated to 1/h —
            # cheap calls every tick, work only when intervals elapsed.
            try:
                self.long_period_observer.maybe_sample(
                    ts=self.loop.ts,
                    posteriors=self.substrate.posteriors,
                    balance=balance(self.loop.state),
                )
                obs = self.long_period_observer.maybe_analyze(ts=self.loop.ts)
                if obs is not None:
                    self._emit_event("biological_antenna", {
                        "observation_kind": obs.kind,
                        "text": obs.text,
                        "loop_ts": float(obs.ts),
                        "details": dict(obs.details),
                    })
                    # Outside-view observation → user-approvable workspace
                    # draft (Phase 3d). User confirms it into the graph as
                    # a memory, or discards it.
                    draft_id = self._stage_observation_draft(obs)
                    if draft_id is not None:
                        self._emit_event("workspace_draft", {
                            "draft_id": draft_id,
                            "text": obs.text,
                            "draft_kind": "observation_suggestion",
                            "reason": f"biological_antenna:{obs.kind}",
                            "loop_ts": float(obs.ts),
                        })
            except Exception:
                pass  # observer failure isolated — never breaks tick

            # R-C sync_regime detection (Two roles of one resonator).
            # Emit transition event so UI / downstream consumers react.
            try:
                # Count recent dissonance events from last ~60s window
                cutoff = self.loop.ts - 60.0
                recent_diss = sum(
                    1 for evt in self._recent_events[-30:]
                    if evt.get("kind") == "dissonance" and evt.get("ts", 0) >= cutoff
                )
                current_regime = sync_regime(
                    self.loop.state,
                    recent_dissonance_count=recent_diss,
                )
                if current_regime != self._last_sync_regime:
                    transition = {
                        "from": self._last_sync_regime,
                        "to": current_regime,
                        "ts": float(self.loop.ts),
                        "named_state": named_state(self.loop.state),
                        "recent_dissonance": recent_diss,
                    }
                    self._recent_regime_changes.append(transition)
                    self._emit_event("sync_regime", {
                        **transition, "loop_ts": float(self.loop.ts),
                    })
                    self._record_s1(f"regime:{current_regime}")
                    # A context shift leaves cognitive-noise residue
                    self.focus_residue.bump_regime_switch()
                    self._last_sync_regime = current_regime
                    self._last_sync_regime_change_ts = self.loop.ts
            except Exception:
                pass

            # Origin sample for radar axis B (DMN↔TPN bias). Sample the
            # current origin at the END of each tick — after any event
            # handlers in this iteration may have updated `_last_origin`.
            self._origin_window.append(self._current_origin())

    # ── Goal outcome wrappers (Layer 4) ──────────────────────────────────

    def complete_goal(self, goal_id: int) -> bool:
        """Confirm goal completion. α++ + posterior nudge + Layer 4 outcome
        Hebbian (substrate reinforces state pattern at completion).

        Emits SSE 'outcome' intervention event с reason='goal_complete'
        для UI surfacing.
        """
        from process.goals import complete_goal as _complete
        ok = _complete(
            self.graph, goal_id,
            substrate=self.substrate, state=self.loop.state,
        )
        if ok:
            # Phase 3e — the task's cogload cost leaves cognitive residue
            # (closes the capacity loop). _complete recorded realized_cost.
            node = self.graph.get_node(goal_id)
            realized = (node.extras.get("realized_cost") or {}) if node else {}
            self.focus_residue.bump_task_cost(realized.get("cogload", 0.0))
            self._emit_event("intervention", {
                "intervention_kind": "outcome_complete",
                "urgency": 0.5,
                "loop_ts": float(self.loop.ts),
                "source": "outcome",
                "reason": "goal_complete",
                "goal_id": goal_id,
            })
            self._recent_interventions.append({
                "ts": self.loop.ts,
                "kind": "outcome_complete",
                "urgency": 0.5,
                "reason": "goal_complete",
                "source": "outcome",
                "goal_id": goal_id,
            })
        return ok

    def miss_goal(self, goal_id: int) -> bool:
        """Mark goal missed. β++ + negative posterior nudge + Layer 4
        force-disrupt (Layer 3 force_fire — exploration boost через
        perturb_K + counter_wave). NO outcome Hebbian (per spec).
        """
        from process.goals import miss_goal as _miss
        ok = _miss(self.graph, goal_id, substrate=self.substrate)
        if ok:
            self._fire_outcome_miss_disruption(goal_id)
        return ok

    def _fire_outcome_miss_disruption(self, goal_id: int) -> None:
        """Layer 4 trigger: missed goal → Layer 3 force-fire (no gate).

        Per wave-paradigm.md § Layer 4 «exploration_drive += boost (triggers
        Layer 3 disruption)». Reuses StuckPatternDetector.force_fire + same
        intervention routing path as natural Layer 3 fires (counter_wave +
        perturb_K + SSE), tagged source='outcome_miss' + goal_id.
        """
        _coh_hist = self.substrate.wave_observer._coh_history
        _last_coh = float(_coh_hist[-1]) if _coh_hist else 0.0
        intervention = self.stuck_detector.force_fire(
            state=self.loop.state,
            posteriors=self.substrate.posteriors,
            ts=self.loop.ts,
            coherence=_last_coh,
            reason="outcome_miss",
        )
        sig = Signal(
            kind=intervention.kind,
            ts=intervention.ts,
            urgency=intervention.urgency,
            context={
                "reason": intervention.reason,
                "goal_id": goal_id,
                "layer": 4,
                **intervention.context,
            },
            source="outcome_miss",
        )
        self.counter_wave.apply_signal(sig, self.substrate)
        if intervention.kind == "novelty":
            self.substrate.phase_dynamics.perturb_K(magnitude=0.2)
        self.dispatcher.receive(sig)
        self._recent_interventions.append({
            "ts": intervention.ts,
            "kind": intervention.kind,
            "urgency": intervention.urgency,
            "reason": intervention.reason,
            "source": "outcome_miss",
            "goal_id": goal_id,
        })
        self._emit_event("intervention", {
            "intervention_kind": intervention.kind,
            "urgency": float(intervention.urgency),
            "loop_ts": float(intervention.ts),
            "source": "outcome_miss",
            "reason": intervention.reason,
            "goal_id": goal_id,
        })
        # System 1 — Layer 4 force-disrupt (automatic, не LLM)
        self._record_s1(f"outcome_miss:{intervention.kind}")

    # ── Task capacity (Phase 3e) ─────────────────────────────────────────

    def _capacity_pressure(self) -> dict[str, float]:
        """Live per-contour capacity pressure — the `capacity_pressure`
        projection fed the substrate's current posteriors + HRV coherence +
        focus_residue + System-2 saturation."""
        hrv = self._latest_hrv()
        return capacity_pressure(
            self.substrate.posteriors,
            hrv_coherence=hrv.get("hrv_coherence"),
            focus_residue=self.focus_residue.value,
            cognition_pressure=self.cognition_load.system2_pressure(
                self.loop.ts,
            ),
        )

    def task_capacity_check(self, goal_id: int) -> dict[str, Any]:
        """Can the substrate take on this task right now?

        Projects the goal's static Power cost (`estimate_task_cost`) against
        live per-contour `capacity_pressure`, gated by the current
        `sync_regime` (PROTECT → stricter headroom). Returns
        `{ok, blocking_contour, cost, pressure, sync_regime}`, or
        `{ok: False, error}` when `goal_id` is not a goal node.
        """
        from process.task_power import can_take_task, estimate_task_cost
        node = self.graph.get_node(goal_id)
        if node is None or node.type != "goal":
            return {"ok": False, "error": "not a goal node"}
        cost = estimate_task_cost(node)
        pressure = self._capacity_pressure()
        regime = self._last_sync_regime
        ok, blocking = can_take_task(cost, pressure, regime)
        return {
            "ok": ok,
            "blocking_contour": blocking,
            "cost": cost,
            "pressure": pressure,
            "sync_regime": regime,
        }

    def morning_briefing(self) -> dict[str, Any]:
        """Regime-driven morning briefing (Phase 3f) — which active goals
        to surface, shaped by the substrate's current state. The regime +
        dominant_loop set the posture; `capacity_pressure` gates each goal.
        Returns `{text, regime, skip, tasks}`."""
        from process.briefings import render_briefing, select_tasks_for_briefing
        from process.goals import list_goals
        selection = select_tasks_for_briefing(
            list_goals(self.graph, status="active"),
            self._last_sync_regime,
            self._current_dominant_loop(),
            self._capacity_pressure(),
        )
        return {
            "text": render_briefing(selection),
            "regime": selection["regime"],
            "skip": selection["skip"],
            "tasks": selection["tasks"],
        }

    def scout(self) -> list[int]:
        """V1-style convergence: loop scout() until LLM saturates (no novelty
        для consecutive iterations). Returns list of new node ids.
        """
        self._mark_origin("autonomous")
        # System 2 — manual scout call (multi-iteration LLM)
        self._record_s2("scout_manual")
        new_ids = scout_converge_fn(
            self.graph, self.text_encoder, self.llm_gateway,
            self.substrate, self.loop.state,
        )
        self._tag_nodes_phases(new_ids)
        return new_ids

    def pump(self, seed_node_id: int, depth: int = 15) -> list[int]:
        """Pump (elaborate) seed node via iterative LLM с redundancy gate.

        Default depth=15 + internal similarity > 0.95 stop = V1-style
        convergence: continues until LLM repeats itself.
        """
        self._mark_origin("autonomous")
        # System 2 — manual pump call (multi-iteration LLM)
        self._record_s2("pump_manual")
        new_ids = pump_fn(
            self.graph, self.text_encoder, self.llm_gateway,
            self.substrate, self.loop.state,
            seed_node_id=seed_node_id, depth=depth,
        )
        self._tag_nodes_phases(new_ids)
        return new_ids

    def collapse(self, threshold: float = 0.85, min_cluster_size: int = 2) -> list[int]:
        """V1-style convergence: collapse iteratively while clusters still form.

        Каждый pass condenses similar nodes; синтетические могут затем
        cluster again. Returns all new synth ids across passes.
        """
        self._mark_origin("autonomous")
        new_ids = collapse_converge_fn(
            self.graph, self.text_encoder, self.llm_gateway,
            self.substrate, self.loop.state,
            threshold=threshold, min_cluster_size=min_cluster_size,
        )
        self._tag_nodes_phases(new_ids)
        # V1 dashboard «Last consolidation» — surface timestamp + summary
        self._last_collapse_ts = float(self.loop.ts)
        self._last_collapse_summary = {
            "new_synth_count": len(new_ids),
            "threshold": float(threshold),
            "min_cluster_size": int(min_cluster_size),
        }
        return new_ids

    def think(self, query: str, max_iter: int = 50) -> dict:
        """Cognitive Engine — run a query through the convergence orchestrator.

        V1's «пока не сойдётся» loop: observe the substrate (judge) → pick
        the weakest node → route к a thought_tool → execute → converge. Each
        iteration emits a `think_iteration` SSE event («рождение мысли»
        visible); a `think_complete` event fires at the end. The substrate's
        thought_tools degrade gracefully when the LLM is unavailable (the
        loop then just hits max_iter), so this mirrors scout/pump — no
        explicit _llm_active() gate. См. process/cognitive_engine.py.
        """
        from process.cognitive_engine import hybrid_think
        self._mark_origin("user_input")
        # System 2 — deliberate multi-iteration LLM-mediated reasoning
        self._record_s2("cognitive_engine")
        self._record_action("think")
        # Capacity policy caps the deliberate-LLM budget per sync_regime —
        # PROTECT / REST keep the loop short (substrate defensive / resting).
        effective_max_iter = policy_max_iter(
            self._last_sync_regime, max_iter, self._current_dominant_loop(),
        )
        result = hybrid_think(
            self, query, max_iter=effective_max_iter,
            on_iteration=lambda entry: self._emit_event(
                "think_iteration", entry,
            ),
        )
        self._emit_event("think_complete", {
            "query": query,
            "final_text": result["final_text"],
            "iterations": result["iterations"],
            "stop_reason": result["stop_reason"],
        })
        return result

    # ── Idea cultivation (candidate J) ───────────────────────────────────

    def cultivate_idea(
        self,
        text: str | None = None,
        seed_id: int | None = None,
        max_iter: int = 20,
    ) -> dict:
        """Drop a raw idea + develop it через hybrid_think + surface к drafts.

        Two entry points to the same pipeline:
          - `text` only (default) — new seed created from text. The /api/
             idea path.
          - `seed_id` only — cultivate an existing pool seed (no duplicate
            seed). The autonomous-picker path uses this.

        Candidate J. Pipeline:
          1. Idea pool seed — `raw_idea` node tagged `idea_pool` (caller
             retrieves via `idea_pool()`; autonomous cultivation picks
             pending seeds from там during idle ticks).
          2. Cultivation — runs `hybrid_think(text)` synchronously. The
             converged thought subgraph attaches via standard chain
             (hypothesis root, children, edges).
          3. Surface — final_text staged as a workspace draft (Phase 3d
             pending-cards panel). User confirms or discards.

        Composes на cognitive_engine (Phase 3b) + workspace (Phase 3d).
        No new substrate primitive. Per roadmap § Candidate J.

        Returns `{seed_id, draft_id, iterations, final_text, stop_reason,
        cognitive_root_id}`. `draft_id` is None если cultivation produced
        no converged text (LLM unavailable / early-stop).
        """
        if seed_id is not None:
            # Autonomous-picker path — cultivate an existing pool seed.
            existing = self.graph.get_node(seed_id)
            if existing is None or existing.scope == "deleted":
                return {"error": "seed_id not found"}
            text = (existing.text or "").strip()
            if not text:
                return {"error": "seed has no text"}
        else:
            # Explicit-input path — new seed from `text`.
            text = (text or "").strip()
            if not text:
                return {"error": "empty idea"}
            # 1. Seed — `raw_idea` node, idea_pool tag, cultivation_pending.
            seed_id = self.text_encoder.to_graph_node(
                self.graph,
                text,
                node_type="raw_idea",
                topic="idea_pool",
                confidence=0.5,
                extras={"idea_pool": True, "cultivation_pending": True},
            )
            self._tag_node_phases(seed_id)
        # 2. Cultivate. `think` returns the standard hybrid_think result.
        result = self.think(text, max_iter=max_iter)
        final_text = (result or {}).get("final_text") or ""
        cognitive_root_id = (result or {}).get("root_node_id")
        # 3. Surface — stage as draft, link seed.
        draft_id: int | None = None
        if final_text:
            draft_id = self.stage_draft(
                content=final_text,
                kind="idea_cultivation",
                reason=f"developed from idea «{text[:80]}»",
                parent_id=seed_id,
                confidence=float((result or {}).get("avg_confidence", 0.5)),
            )
        # Mark seed as cultivated (or attempted) — closes the pool entry.
        seed = self.graph.get_node(seed_id)
        if seed is not None:
            seed.extras["cultivation_pending"] = False
            if draft_id is not None:
                seed.extras["cultivation_draft_id"] = int(draft_id)
            if cognitive_root_id is not None:
                seed.extras["cognitive_root_id"] = int(cognitive_root_id)
                self.graph.add_edge(
                    seed_id, int(cognitive_root_id), "cultivated_into",
                )
        self._emit_event("idea_cultivated", {
            "seed_id": int(seed_id),
            "draft_id": int(draft_id) if draft_id is not None else None,
            "iterations": int((result or {}).get("iterations", 0)),
            "stop_reason": str((result or {}).get("stop_reason", "")),
            "preview": final_text[:200],
        })
        return {
            "seed_id": int(seed_id),
            "draft_id": int(draft_id) if draft_id is not None else None,
            "iterations": int((result or {}).get("iterations", 0)),
            "final_text": final_text,
            "stop_reason": str((result or {}).get("stop_reason", "")),
            "cognitive_root_id": (
                int(cognitive_root_id) if cognitive_root_id is not None else None
            ),
        }

    def idea_pool(self, pending_only: bool = False) -> list[dict]:
        """List idea-pool seeds (raw_idea nodes). `pending_only=True`
        returns only seeds awaiting cultivation. JSON-safe summary."""
        out: list[dict] = []
        for node in self.graph.nodes:
            if node.scope == "deleted":
                continue
            if not node.extras.get("idea_pool"):
                continue
            if pending_only and not node.extras.get("cultivation_pending"):
                continue
            out.append({
                "id": int(node.id),
                "text": str(node.text),
                "created_at": str(node.created_at or ""),
                "pending": bool(node.extras.get("cultivation_pending")),
                "draft_id": node.extras.get("cultivation_draft_id"),
                "cognitive_root_id": node.extras.get("cognitive_root_id"),
            })
        return out

    def _pick_pool_seed(self) -> int | None:
        """Oldest pending idea-pool seed id, or None if pool is empty.

        «Oldest first» = FIFO — substrate works through the backlog в
        the order ideas were dropped. The autonomous picker (tick loop)
        calls this — explicit /api/idea always passes `text`, never
        `seed_id`, so this is purely for the autonomous path.
        """
        oldest_id: int | None = None
        oldest_created: str = ""
        for node in self.graph.nodes:
            if node.scope != "graph":
                continue
            if not node.extras.get("idea_pool"):
                continue
            if not node.extras.get("cultivation_pending"):
                continue
            created = str(node.created_at or "")
            if oldest_id is None or created < oldest_created:
                oldest_id = int(node.id)
                oldest_created = created
        return oldest_id

    def start_auto_tick(self, interval_seconds: float = 0.2) -> None:
        """Spawn daemon thread that calls tick(1) каждые interval_seconds.

        Called explicitly от run.py для production — tests don't trigger.
        Idempotent: no-op если thread уже running. Pauses via .pause_tick() /
        resume_tick() для debugging.
        """
        import threading
        import time

        if self._tick_thread is not None and self._tick_thread.is_alive():
            return  # already running
        self.tick_interval_seconds = interval_seconds
        self._tick_stop_event = threading.Event()
        self._tick_paused = False

        def _loop() -> None:
            while not self._tick_stop_event.is_set():
                if not self._tick_paused:
                    try:
                        self.tick(1)
                    except Exception:
                        pass  # never break thread на single tick failure
                time.sleep(self.tick_interval_seconds)

        self._tick_thread = threading.Thread(
            target=_loop, daemon=True, name="baddle-auto-tick",
        )
        self._tick_thread.start()

    def stop_auto_tick(self) -> None:
        """Signal background thread to exit. Daemon so process exit kills anyway."""
        if self._tick_stop_event is not None:
            self._tick_stop_event.set()
        self._tick_thread = None

    def pause_tick(self) -> None:
        self._tick_paused = True

    def resume_tick(self) -> None:
        self._tick_paused = False

    def auto_tick_status(self) -> dict:
        return {
            "running": (
                self._tick_thread is not None and self._tick_thread.is_alive()
            ),
            "paused": self._tick_paused,
            "interval_seconds": self.tick_interval_seconds,
        }

    def ingest_book(
        self, text: str, source: str = "book", max_sentences: int = 500,
        ticks_per_fragment: int = 1,
        hebbian_boost_lr: float = 0.005,
    ) -> list[int]:
        """V1-style text↔wave ingestion. Each sentence is a phase rhythm
        presented к substrate alongside the current time wave.

        Pipeline per fragment:
          1. ActionGraph node с embedding (semantic memory)
          2. PhaseTextAdapter: embedding → text_phases (N=body, deterministic)
          3. state.body := text_phases (rhythm injection — substrate «hears»
             text as body oscillation)
          4. tick(ticks_per_fragment) — substrate responds, time + timewaves
             advance, phase K + couplings W learn under normal Hebbian
          5. snapshot (body + timewaves, ts=loop.ts) → PhaseMemory, bound к
             sentence text. Wave observer recall will surface this back.
          6. Boosted Hebbian update — visible W + K changes during ingestion
          7. Engagement signal sensor reading → posterior nudge

        Fragments end up with distinct phase patterns (different text → different
        adapter output) and distinct timestamps (each tick advances time wave) —
        Top resonance + W heatmap visibly change as content streams.

        Args:
            text: long-form input.
            source: tag for snapshot context.
            max_sentences: clamp on fragment count.
            ticks_per_fragment: substrate ticks between fragments (≥0). Default 1.
            hebbian_boost_lr: extra Hebbian learning rate applied per fragment
                (on top of the normal in-tick lr). 0 disables boost.

        Returns new graph node ids.
        """
        import numpy as _np

        from adapters.phase_text import PhaseTextAdapter
        from process.book_ingest import split_sentences
        from sensors.stream import SensorReading

        self._mark_origin("autonomous")
        sentences = split_sentences(text, max_sentences=max_sentences)
        if not sentences:
            return []

        # 8-d text encoding — wider semantic resolution than 3-d (raised от
        # body shape). 384-d → 8 phases via QR-orthonormal — Russian-Russian
        # poetry lines теперь различимы (раньше collapsed в 3-d cluster).
        adapter = PhaseTextAdapter(n_phases=8)
        new_ids: list[int] = []

        for idx, sentence in enumerate(sentences):
            # 1. Semantic memory node
            nid = self.text_encoder.to_graph_node(
                self.graph, sentence,
                node_type="book_text", topic="book", confidence=0.6,
                extras={
                    "source": source,
                    "sentence_idx": idx,
                    "char_count": len(sentence),
                },
            )
            new_ids.append(nid)

            # 2. Text → 8-d phase signature (semantic content, direct storage)
            text_phases = adapter.encode(sentence, self.text_encoder)
            text_phases = _np.asarray(text_phases, dtype=float) % (2 * _np.pi)

            # 3. Substrate advances time (Hebbian, posteriors), NO body hijack
            if ticks_per_fragment > 0:
                try:
                    self.tick(ticks_per_fragment)
                except Exception:
                    pass

            # 4. Store text encoding directly как snapshot signature.
            # No body+timewaves mix — body остаётся physiology (breath/hr/typing),
            # text-bound retrieval works on pure text semantic similarity.
            try:
                self.substrate.phase_memory.add(
                    text_phases, ts=float(self.loop.ts),
                    context={
                        "text": sentence[:300],
                        "source": source,
                        "fragment_idx": idx,
                        "graph_node_id": nid,
                    },
                )
            except Exception:
                pass

            # 6. Boosted Hebbian — ingest event = stronger learning signal
            if hebbian_boost_lr > 0:
                units = self.loop.state.units
                unit_norm = float(_np.linalg.norm(units))
                if _np.isfinite(unit_norm) and unit_norm > 0:
                    self.substrate.couplings.hebbian_update(
                        units, lr=hebbian_boost_lr,
                    )
                    _np.clip(
                        self.substrate.couplings.w, -2.0, 2.0,
                        out=self.substrate.couplings.w,
                    )
                self.substrate.phase_dynamics.hebbian_update(
                    self.loop.state.body, lr=hebbian_boost_lr,
                )

            # 7. Engagement signal — text drives posterior nudge
            try:
                self.sensor_stream.push(SensorReading(
                    ts=float(self.loop.ts),
                    source="book_ingest",
                    kind="text_input",
                    metrics={"engagement_signal": 0.7},
                ))
            except Exception:
                pass

            # 8. V1-style streaming: push words к streaming adapter — substrate
            # will hear them one-by-one over subsequent consume_streaming() steps
            # (driven by background poll или explicit drain below).
            try:
                self.streaming_adapter.push_text(sentence)
            except Exception:
                pass

        # Ingest is autonomous overall; subsequent tick() calls may have
        # marked origin="sensor" due к own engagement reading — re-mark.
        self._mark_origin("autonomous")
        return new_ids

    def wave_thinking(
        self, top_k: int = 5, min_age_seconds: float = 1.0,
    ) -> dict[str, Any]:
        """V1-style continuous resonance — what the wave engine currently
        «hears» in PhaseMemory at sub-threshold (no recall_min_similarity gate).

        These matches don't fire recall WaveEvents but indicate what
        patterns are passively resonating с the current phase configuration.
        Plus recent observer events + Generator interventions.

        min_age_seconds filter excludes self-matches от current tick so Top
        resonance reflects genuine past memories, не just «I'm resonating with
        myself one tick ago».
        """
        import numpy as _np

        body = self.loop.state.body
        tw_phases = self.substrate.timewaves.phases()
        combined = _np.concatenate([body, tw_phases])

        memory = self.substrate.phase_memory
        memory_size = len(memory)
        now = self.loop.ts
        matches: list[dict] = []
        if memory_size > 0:
            try:
                results = memory.retrieve(
                    combined, top_k=top_k, min_similarity=0.0,
                    min_age_seconds=min_age_seconds, now=now,
                )
                for _idx, sim, snap in results:
                    matches.append({
                        "similarity": float(sim),
                        "age_seconds": float(max(0.0, now - snap.ts)),
                        "stored_ts": float(snap.ts),
                        "context": dict(snap.context or {}),
                    })
            except Exception:
                pass

        # Separate text-bound matches — V1-style «к чему substrate сейчас
        # тянется». Sparse text-bound entries lost in dense auto-snapshot
        # noise — scan все text-bound entries explicitly, V1 circular_similarity,
        # return top-K. Same min_age filter to exclude self-matches.
        text_matches: list[dict] = []
        if memory_size > 0:
            try:
                from core.phase_memory import circular_similarity
                text_scored: list[tuple[float, object]] = []
                for snap in self.substrate.phase_memory._snapshots:
                    if not snap.context or not snap.context.get("text"):
                        continue
                    if now - snap.ts < min_age_seconds:
                        continue
                    s = _np.asarray(snap.phases, dtype=float)
                    if s.shape != combined.shape:
                        continue
                    sim = circular_similarity(combined, s)
                    text_scored.append((sim, snap))
                text_scored.sort(key=lambda x: x[0], reverse=True)
                for sim, snap in text_scored[:top_k]:
                    ctx = snap.context
                    text_matches.append({
                        "similarity": float(sim),
                        "age_seconds": float(max(0.0, now - snap.ts)),
                        "text": str(ctx.get("text", ""))[:200],
                        "source": str(ctx.get("source", "")),
                        "fragment_idx": ctx.get("fragment_idx"),
                    })
            except Exception:
                pass

        return {
            "memory_size": memory_size,
            "matches": matches,
            "text_matches": text_matches,
            "current_coherence": float(
                self.loop.state.body.shape[0] > 0 and float(
                    _np.abs(_np.exp(1j * combined).mean()) if len(combined)
                    else 0.0
                ) or 0.0
            ),
            "recent_events": list(self._recent_events[-10:]),
            "recent_interventions": list(self._recent_interventions[-5:]),
            "tick": self.loop.tick_count,
        }

    def imagine(
        self,
        n_steps: int = 10,
        n_samples: int = 5,
        sigma: float = 0.1,
    ) -> dict[str, Any]:
        """G6 active inference rollouts. Returns best trajectory + diagnostics.

        Samples N futures from current state. Each is noisy Langevin rollout
        n_steps deep. Returns the one с lowest final F (most plausible
        attractor). UI/caller may use для planning / what-if scenarios.
        """
        from core.posteriors import bias_from_posteriors

        bias = bias_from_posteriors(self.substrate.posteriors)
        result = self.generator.imagine(
            self.loop.state, self.substrate.couplings,
            bias=bias, anchor=self.loop.anchor,
            n_steps=n_steps, n_samples=n_samples, sigma=sigma,
        )
        # Trajectories aren't JSON-safe (StateVector objects); summarize.
        traj = result["best_trajectory"]
        return {
            "best_F": result["best_F"],
            "all_final_F": result["all_final_F"],
            "n_samples": result["n_samples"],
            "n_steps": result["n_steps"],
            "trajectory_summary": [
                {
                    "chem": [float(v) for v in s.chem],
                    "aux": [float(v) for v in s.aux],
                    "body": [float(v) for v in s.body],
                }
                for s in traj
            ],
        }

    def metrics(self) -> dict[str, Any]:
        """Aggregate snapshot for Metrics tab — synthesizes sync_error,
        posterior detail, goal/task counts, intervention counts.
        """
        from process.goals import goal_stats

        # Posteriors detail с CI
        posteriors_detail = {}
        for name, p in self.substrate.posteriors.items():
            sigma = p.variance ** 0.5
            posteriors_detail[name] = {
                "mean": float(p.mean),
                "variance": float(p.variance),
                "sigma": float(sigma),
                "ci_lower": max(0.0, float(p.mean - 1.96 * sigma)),
                "ci_upper": min(1.0, float(p.mean + 1.96 * sigma)),
                "evidence_count": int(p.evidence_count),
                "prior_mean": float(p._prior_mean),
                "is_confident": p.is_confident(),
            }

        # Intervention counts by kind
        intv_counts: dict[str, int] = {}
        for itv in self._recent_interventions:
            k = itv.get("kind", "unknown")
            intv_counts[k] = intv_counts.get(k, 0) + 1

        # V1 dashboard «last consolidation» — collapse run timestamp + summary
        last_collapse = None
        if self._last_collapse_ts is not None:
            last_collapse = {
                "ts": float(self._last_collapse_ts),
                "age_seconds": float(max(0.0, self.loop.ts - self._last_collapse_ts)),
                "summary": dict(self._last_collapse_summary),
            }

        return {
            "sync_error": self.sync_error(),
            "posteriors": posteriors_detail,
            "goals": goal_stats(self.graph),
            "interventions_by_kind": intv_counts,
            "dispatcher_stats": self.dispatcher.stats(),
            "graph_size": sum(
                1 for n in self.graph.nodes if n.scope == "graph"
            ),
            "tick_count": self.loop.tick_count,
            "last_collapse": last_collapse,
            "phase_memory_size": len(self.substrate.phase_memory),
        }

    def sync_error(self) -> dict[str, Any]:
        """Free energy F at equilibrium + recent PE trajectory + EMA pair.

        F = U(state | couplings, bias, anchor) — energy of current state в
        landscape. Lower = closer к attractor (better fit). Friston FEP frame:
        F ≈ negative log-evidence under Gaussian approximation.

        Recent PE history = predicted vs actual L2 magnitude per tick (Generator).
        Fast/slow EMA pair tracks system learning trend:
        - `pe_ema_fast` α=0.1 — recent (last ~10 ticks dominate)
        - `pe_ema_slow` α=0.01 — background (last ~100 ticks dominate)
        - `pe_ema_delta = fast - slow` — negative → improving (recently lower
          PE than baseline); positive → degrading.
        """
        from core.energy import energy as _energy
        from core.posteriors import bias_from_posteriors

        bias = bias_from_posteriors(self.substrate.posteriors)
        F = _energy(
            self.loop.state, self.substrate.couplings,
            bias=bias, anchor=self.loop.anchor,
        )
        pe = self.generator.pe_history()
        pe_recent = pe[-30:] if pe else []
        fast = _ema(pe, alpha=0.1)
        slow = _ema(pe, alpha=0.01)
        return {
            "F": float(F),
            "balance": float(balance(self.loop.state)),
            "pe_recent": [float(p) for p in pe_recent],
            "pe_mean": float(sum(pe_recent) / len(pe_recent)) if pe_recent else 0.0,
            "pe_count": len(pe),
            "pe_ema_fast": float(fast),
            "pe_ema_slow": float(slow),
            "pe_ema_delta": float(fast - slow),
            "tick": self.loop.tick_count,
        }

    def submit_chat_feedback(
        self, node_id: int, rating: str, note: str = "",
    ) -> dict[str, Any]:
        """Apply user feedback к baddle_response — Bayesian node update + valence
        posterior nudge.

        Rating: 'positive' | 'negative'. Other values treated как negative.
        Positive → reinforce current substrate config (valence target 0.7).
        Negative → drift away (valence target 0.3). Obs_var=0.3 (moderate
        confidence — explicit user signal, single observation per round).
        """
        from core.posteriors import bayesian_update

        node = self.graph.get_node(node_id)
        if node is None or node.type != "baddle_response":
            return {"ok": False, "error": "node not found or wrong type"}

        is_positive = rating == "positive"

        # 1. Graph node confidence (Bayesian)
        self.graph.bayes_update(node_id, supports=is_positive, strength=1.0)

        # 2. Mark в node.extras для UI display + audit trail
        node.extras["feedback"] = rating
        node.extras["feedback_ts"] = self.loop.ts
        if note:
            node.extras["feedback_note"] = note

        # 3. Direct valence posterior nudge — bypass sensor pipeline (explicit
        # user signal, не noisy sensor reading)
        target = 0.7 if is_positive else 0.3
        obs_var = 0.3
        valence_p = self.substrate.posteriors.get("valence")
        if valence_p is not None:
            valence_p.mean, valence_p.variance = bayesian_update(
                valence_p.mean, valence_p.variance, target, obs_var,
            )
            valence_p.evidence_count += 1

        return {
            "ok": True,
            "node_id": node_id,
            "confidence": float(node.confidence),
            "rating": rating,
            "valence_mean": (
                float(valence_p.mean) if valence_p is not None else None
            ),
        }

    # ── Chat session threading (Phase 3d) ────────────────────────────────

    def session_indices(self, session_id: str) -> list[int]:
        """Chat-turn node ids accumulated for a session — the resume handle
        the client persists and passes back as `prev_session_indices`."""
        return list(self._active_sessions.get(session_id, []))

    def _build_chat_history(
        self, node_ids: list[int], max_nodes: int = 20,
    ) -> list[dict]:
        """Map chat-turn node ids → OpenAI-style messages (recent window).

        user_message → user · baddle_response / wave_response → assistant.
        Deleted / missing / non-chat nodes skipped. Capped at the last
        `max_nodes` so a long session doesn't blow up the LLM context.
        """
        out: list[dict] = []
        for nid in node_ids[-max_nodes:]:
            node = self.graph.get_node(int(nid))
            if node is None or node.scope == "deleted":
                continue
            if node.type == "user_message":
                out.append({"role": "user", "content": node.text})
            elif node.type in ("baddle_response", "wave_response"):
                out.append({"role": "assistant", "content": node.text})
        return out

    def _session_history(
        self,
        session_id: str | None,
        prev_session_indices: list[int] | None,
    ) -> list[dict]:
        """LLM conversation history for a session.

        Seeds a fresh session from `prev_session_indices` — the client-held
        cross-restart resume handle (chat nodes persist in the graph; the
        session→ids map is transient). Returns [] when no session_id.
        """
        if not session_id:
            return []
        sess = self._active_sessions.setdefault(session_id, [])
        if not sess and prev_session_indices:
            try:
                sess.extend(int(i) for i in prev_session_indices)
            except (TypeError, ValueError):
                pass
        return self._build_chat_history(sess)

    def _record_session_turn(
        self,
        session_id: str | None,
        user_nid: int | None,
        response_nid: int | None,
    ) -> None:
        """Append a completed turn's chat-node ids to the session index.
        No-op without session_id; negative ids (wave-walk has no response
        node) skipped."""
        if not session_id:
            return
        sess = self._active_sessions.setdefault(session_id, [])
        if user_nid is not None and user_nid >= 0:
            sess.append(int(user_nid))
        if response_nid is not None and response_nid >= 0:
            sess.append(int(response_nid))

    def chat(
        self,
        text: str,
        wave_only: bool = False,
        session_id: str | None = None,
        prev_session_indices: list[int] | None = None,
    ) -> tuple[str, dict, int, list[str], list[dict]]:
        """Chat round. Returns (response, state_snapshot, response_node_id,
        wave_resonance_lines, wave_resonance_items).

        `wave_only=True` — pure wave dialog: skips LLM entirely. Response
        derived от phase_memory resonance retrieval; substrate quotes its own
        text-bound snapshots that match user's stimulus phase pattern. Когда
        memory пуст или не matches → «...тишина...». LLM не calling значит
        мгновенный отклик + zero deps на external model.

        Pipeline (V1-parity):
          1. WaveProxy try_handle — intent-gated memory recall («помнишь…»)
             short-circuits к LLM, surfaces past entries directly.
          2. Falls к LLM chat_and_record если wave не handled.
          3. User text + response (wave-surfaced или LLM-generated) pushed
             к streaming adapter для substrate to «hear» word-by-word.

        wave_resonance_lines = что substrate recall'нул при этом стимуле
        (visible к user, mirrors что LLM got в context).
        """
        self.curiosity.mark_user_activity(self.loop.ts)
        self._mark_origin("user_input")
        # Resolve multi-turn LLM history for this session — seeds a fresh
        # session from the client's prev_session_indices resume handle.
        session_history = self._session_history(
            session_id, prev_session_indices,
        )
        try:
            self.streaming_adapter.push_text(text)
        except Exception:
            pass
        # Cortical resonator text slot — encode user text → 8 phases → slot [0,8)
        try:
            text_cortical = self._cortical_text_adapter.encode(
                text, self.text_encoder,
            )
            self._set_cortical_input_slot(
                *self.CORTICAL_TEXT_SLOTS, phases=text_cortical,
            )
        except Exception:
            pass

        # Compute wave resonance — phase_memory snapshots что отозвались.
        # Same retrieval как LLM context gets. Surface к user explicitly.
        # Structured items carry stored phases — client renders bound text
        # AND synthesizes substrate's «voice» (pent tonal phrase derived от
        # stored phase pattern) синхронно.
        wave_resonance_lines: list[str] = []
        wave_resonance_items: list[dict] = []
        try:
            from process.llm_gateway import (
                _wave_resonance_lines,
                wave_resonance_lines_with_phases,
            )
            wave_resonance_lines = _wave_resonance_lines(
                text, self, self.substrate, self.text_encoder,
                top_k=3, min_similarity=0.25,
            )
            wave_resonance_items = wave_resonance_lines_with_phases(
                text, self, self.substrate, self.text_encoder,
                top_k=3, min_similarity=0.25,
            )
        except Exception:
            wave_resonance_lines = []
            wave_resonance_items = []

        # ──── Wave-only mode: substrate quotes itself, без LLM ──────────
        # Single wave walk — chained retrieval. Substrate's body drifts
        # через text-bound phase space, each step pulls toward closest
        # memory от current position. Continuous (not discrete branches).
        # Global server-side flag override — toggle через /api/wave-mode.
        if wave_only or getattr(self, "wave_only_global", False):
            user_nid = -1
            try:
                user_nid = self.text_encoder.to_graph_node(
                    self.graph, text, node_type="user_message",
                    topic="chat", confidence=1.0,
                )
                # Chain this turn к the previous turn's last chat node
                self.graph.link_chat_continuation(user_nid)
            except Exception:
                pass
            # Substrate учится без LLM — ingest user message как text-bound
            # phase_memory snapshot. Future chats могут retrieve этот input
            # back. Substrate's memory растёт от dialog alone.
            try:
                self._ingest_text_to_wave(text, source="user_message")
            except Exception:
                pass
            try:
                chain = self._wave_walk(text, n_steps=3)
            except Exception:
                chain = []

            if chain:
                response_text = "\n".join(f"  • {it['text']}" for it in chain)
            else:
                response_text = "…тишина… (substrate не помнит ничего похожего)"
            # Persist wave-walk output as wave_response node так chat-thread
            # surface'ит обе стороны диалога симметрично с LLM-mode. Тишина
            # тоже substrate's voice — persist даже когда chain пустой, чтобы
            # session indices не плавали по count в зависимости от substrate's
            # memory state.
            response_nid = -1
            try:
                response_nid = self.text_encoder.to_graph_node(
                    self.graph, response_text, node_type="wave_response",
                    topic="chat", confidence=0.7,
                    extras={"source": "wave_walk"},
                )
                self._tag_node_phases(response_nid)
            except Exception:
                response_nid = -1
            self._record_session_turn(session_id, user_nid, response_nid)
            return (response_text, self.state_snapshot(), response_nid,
                    wave_resonance_lines, chain)

        # V1-style wave-proxy first responder
        wave_response: Optional[str] = None
        try:
            from process.wave_proxy import try_handle as _wave_try_handle
            wave_response = _wave_try_handle(self, text)
        except Exception:
            wave_response = None

        if wave_response is not None:
            # Record user + wave response в graph as chat exchange (no LLM)
            response_nid = -1
            try:
                user_nid = self.text_encoder.to_graph_node(
                    self.graph, text, node_type="user_message",
                    topic="chat", confidence=1.0,
                )
                # Chain this turn к the previous turn's last chat node
                self.graph.link_chat_continuation(user_nid)
                response_nid = self.text_encoder.to_graph_node(
                    self.graph, wave_response, node_type="wave_response",
                    topic="chat", confidence=0.7,
                    extras={"source": "wave_proxy"},
                )
                # Phase signature universal — tag both nodes с substrate's
                # cortical_text phases at creation. Future find_resonant
                # probes surface these nodes when current state resonates.
                self._tag_node_phases(user_nid)
                self._tag_node_phases(response_nid)
                self._record_session_turn(session_id, user_nid, response_nid)
            except Exception:
                pass
            try:
                self.streaming_adapter.push_text(wave_response)
            except Exception:
                pass
            # System 1 — wave-only chat path (no LLM, pure wave_walk)
            self._record_s1("chat:wave_only")
            return (wave_response, self.state_snapshot(), response_nid,
                    wave_resonance_lines, wave_resonance_items)

        # Fallback к LLM. Pass runtime=self для wave-overlay state prefix
        # (recent recall + today's consolidation) + A3 response budget.
        # System 2 — LLM chat round (expensive deliberate mode)
        self._record_s2("chat:llm")
        _u, response_nid, response = self.llm_gateway.chat_and_record(
            text, self.substrate, self.loop.state,
            graph=self.graph, text_encoder=self.text_encoder,
            runtime=self, lang="ru", history=session_history,
        )
        # Phase signature universal — tag chat exchange nodes
        self._tag_node_phases(_u)
        self._tag_node_phases(response_nid)
        # Chain this turn к the previous turn's last chat node
        self.graph.link_chat_continuation(_u)
        self._record_session_turn(session_id, _u, response_nid)
        if response:
            try:
                self.streaming_adapter.push_text(response)
            except Exception:
                pass
            # Substrate hears its own response: sentence-level snapshots →
            # phase_memory с source="baddle_response". Future chats может
            # surface bоlее ранние свои фразы через resonance — continuity
            # самостоятельная, не привязанная к user input alone.
            try:
                self._ingest_response_to_wave(response)
            except Exception:
                pass
        return (response, self.state_snapshot(), response_nid,
                wave_resonance_lines, wave_resonance_items)

    @staticmethod
    def _is_text_polluted(text: str) -> bool:
        """Reject entries с similarity-prefix leak («(0.83) ...») или
        очевидный markdown noise. Past LLM responses sometimes echoed
        wave-resonance internal format back, then ingested себя. Skip them
        от retrieval AND ingestion."""
        if not text:
            return True
        s = text.strip()
        if not s:
            return True
        # «(N.NN) ...» pattern
        import re as _re
        if _re.match(r'^\(\d+(\.\d+)?\)', s):
            return True
        return False

    def _wave_walk(
        self,
        user_text: str,
        n_steps: int = 3,
        min_similarity: float = 0.20,
        body_blend: float = 0.5,
    ) -> list[dict]:
        """Substrate walks через text-bound phase space — chained retrieval.

        Phrase combination emerges naturally от architecture: каждый step's
        retrieval pulls body towards выбранного memory item, next retrieve
        смотрит из той точки. Substrate составляет ответ как ordered chain
        фрагментов, each contextually pulled от previous.

        Pipeline per step:
          1. Query = current body[:3] (substrate's «present thought»)
          2. Scan text-bound snapshots, circular_similarity на first 3 dims
          3. Pick top unseen с sim >= min_similarity
          4. Blend item's phases into body (substrate «becomes» that memory)
          5. Repeat

        Returns ordered chain {text, phases, similarity, age, source} —
        пустой list если memory не помнит ничего similar.
        """
        import numpy as _np
        from core.phase_memory import circular_similarity

        adapter = getattr(self, "_resonance_text_adapter", None)
        if adapter is None:
            from adapters.phase_text import PhaseTextAdapter
            adapter = PhaseTextAdapter(n_phases=8, projection_seed=42)
            self._resonance_text_adapter = adapter

        # Encode user query in same 8-d text space as stored entries
        try:
            cursor_phases = adapter.encode(user_text, self.text_encoder)
            cursor_phases = _np.asarray(cursor_phases, dtype=float) % (2 * _np.pi)
        except Exception:
            return []

        memory = getattr(self.substrate, "phase_memory", None)
        if memory is None or len(memory) < 1:
            return []

        chain: list[dict] = []
        seen_texts: set[str] = set()
        now = float(self.loop.ts)

        for _step in range(n_steps):
            # Scan text-bound — circular_similarity на 8-d text encoding.
            # Skip polluted («(N.NN) ...») entries.
            best_sim = -1.0
            best_snap = None
            for snap in memory._snapshots:
                ctx = snap.context or {}
                text = ctx.get("text")
                if not text:
                    continue
                text_str = str(text).strip()
                if text_str.lower() in seen_texts or len(text_str) < 3:
                    continue
                if Runtime._is_text_polluted(text_str):
                    continue
                if str(ctx.get("source", "")) == "voice":
                    continue  # voice fragments are audio-encoded, not text
                snap_phases = _np.asarray(snap.phases, dtype=float)
                if snap_phases.shape[0] != 8:
                    continue
                sim = float(circular_similarity(cursor_phases, snap_phases))
                if sim < min_similarity:
                    continue
                if sim > best_sim:
                    best_sim = sim
                    best_snap = snap

            if best_snap is None:
                break

            ctx = best_snap.context or {}
            text_str = str(ctx.get("text", "")).strip()
            seen_texts.add(text_str.lower())

            chain.append({
                "text": text_str[:200],
                "phases": [float(p) for p in best_snap.phases],
                "similarity": round(best_sim, 3),
                "age_seconds": round(max(0.0, now - best_snap.ts), 2),
                "source": str(ctx.get("source", "")),
            })

            # Cursor drifts towards chosen item's phases — next retrieval seen
            # from new position. Substrate's «thread of thought» walks через
            # semantic space, не body. Pure text-space traversal.
            chosen_phases = _np.asarray(best_snap.phases, dtype=float)
            cos_b = (1 - body_blend) * _np.cos(cursor_phases) + body_blend * _np.cos(chosen_phases)
            sin_b = (1 - body_blend) * _np.sin(cursor_phases) + body_blend * _np.sin(chosen_phases)
            cursor_phases = _np.arctan2(sin_b, cos_b) % (2 * _np.pi)

        return chain

    def _ingest_response_to_wave(self, response_text: str) -> None:
        """LLM response → sentence-level text-bound snapshots."""
        self._ingest_text_to_wave(response_text, source="baddle_response")

    def _ingest_text_to_wave(self, text: str, source: str) -> None:
        """Generic text → sentence-level phase_memory entries.

        Lighter than ingest_book — no graph node (caller may have added).
        Inject sentence rhythm к body (gentle 40% blend), tick, snapshot
        phases + bind text. Sources: 'baddle_response' (LLM), 'user_message'
        (chat input в wave-only mode), 'snippet' (manual feed).

        Skips polluted entries (similarity-prefix leak) — prevents feedback
        loop где LLM echoed wave format → re-ingested → re-surfaced.
        """
        if not text or not text.strip():
            return
        import numpy as _np
        from adapters.phase_text import PhaseTextAdapter
        from process.book_ingest import split_sentences

        sentences = split_sentences(text, max_sentences=10)
        if not sentences:
            return
        # Filter polluted sentences before ingest
        sentences = [s for s in sentences if not Runtime._is_text_polluted(s)]
        if not sentences:
            return
        # 8-d text encoding — pure semantic signature, no body hijack.
        adapter = PhaseTextAdapter(n_phases=8)
        for sentence in sentences:
            try:
                text_phases = adapter.encode(sentence, self.text_encoder)
                text_phases = _np.asarray(text_phases, dtype=float) % (2 * _np.pi)
            except Exception:
                continue
            try:
                self.tick(1)
            except Exception:
                pass
            try:
                self.substrate.phase_memory.add(
                    text_phases, ts=float(self.loop.ts),
                    context={
                        "text": sentence[:300],
                        "source": source,
                        "kind": "sentence",
                    },
                )
            except Exception:
                pass

    def spontaneous(self) -> Optional[dict]:
        """V1-style spontaneous emission: z-score outlier memory recall.

        Returns dict {text, sim, z, age_seconds, source, kind} если current
        phase config matches a past pattern significantly above noise
        (z > 2σ), иначе None. Anti-duplicate gate prevents re-fire while
        phase stable.

        UI/scout polls this к surface «о чём думает волновая» content.
        """
        try:
            from process.spontaneous import spontaneous_recall
            return spontaneous_recall(self)
        except Exception:
            return None

    def _emit_event(self, kind: str, payload: dict) -> None:
        """Push event к all SSE subscribers (non-blocking, drops on full).
        Called от tick thread (wave events / interventions / spontaneous).
        queue.Queue is thread-safe.
        """
        import time as _time
        # Envelope fields (kind / ts) spread LAST — a payload field named
        # "kind" must never clobber the event kind the subscribers route on.
        evt = {**payload, "kind": kind, "ts": _time.time()}
        for q in list(self._event_subscribers):
            try:
                q.put_nowait(evt)
            except Exception:
                pass

    def _mark_origin(self, origin: str) -> None:
        """Update provenance tracker. Called от input handlers."""
        self._last_origin = origin
        self._last_origin_ts = self.loop.ts

    def _current_origin(self) -> str:
        """Returns active origin or 'decay' if last input was long ago."""
        if self.loop.ts - self._last_origin_ts > self.origin_decay_seconds:
            return "decay"
        return self._last_origin

    def _horizon_chip(self) -> str:
        """Most-deviated chem/aux axis surface as «current horizon».

        Returns 'axis-direction' (e.g. 'gain-high') или 'neutral' если
        все axes within ±0.15 of midpoint.
        """
        from core.state_vector import AUX_AXES, CHEM_AXES
        names = CHEM_AXES + AUX_AXES
        values = list(self.loop.state.chem) + list(self.loop.state.aux)
        best_axis: Optional[str] = None
        best_dir = ""
        best_dev = 0.15
        for name, val in zip(names, values):
            dev = abs(float(val) - 0.5)
            if dev > best_dev:
                best_dev = dev
                best_axis = name
                best_dir = "high" if val >= 0.5 else "low"
        if best_axis is None:
            return "neutral"
        return f"{best_axis}-{best_dir}"

    def trajectory(self, limit: int = 100) -> list[dict]:
        """Return recent N tick history entries."""
        return list(self._tick_history)[-limit:]

    def timeline(self, limit: int = 50) -> list[dict]:
        """Combined chronological timeline: graph nodes + signals + events."""
        items: list[dict] = []
        for n in self.graph.nodes:
            if n.scope == "deleted":
                continue
            items.append({
                "ts": n.created_at, "kind": "node:" + n.type,
                "id": n.id, "text": n.text[:120], "topic": n.topic,
            })
        for sig in self.dispatcher._recent_committed:
            items.append({
                "ts": sig.ts, "kind": "signal:" + sig.kind,
                "urgency": sig.urgency, "source": sig.source,
            })
        for evt in self._recent_events:
            items.append({
                "ts": evt["ts"], "kind": "event:" + evt["kind"],
                "coherence": evt["coherence"],
            })
        for itv in self._recent_interventions:
            items.append({
                "ts": itv["ts"], "kind": "intervention:" + itv["kind"],
                "urgency": itv.get("urgency"),
            })
        # Sort by ts (string ISO sort works для node.created_at; float для signals)
        items.sort(key=lambda x: str(x.get("ts", "")), reverse=True)
        return items[:limit]

    # ── Phase signature universal address space ──────────────────────────

    def _record_s1(self, kind: str) -> None:
        """System 1 event — automatic wave/intervention activity."""
        try:
            self.cognition_load.record_system1(self.loop.ts, kind)
        except Exception:
            pass

    def _record_s2(self, kind: str) -> None:
        """System 2 event — deliberate LLM-mediated probe."""
        try:
            self.cognition_load.record_system2(self.loop.ts, kind)
        except Exception:
            pass

    def _current_pattern_health(self) -> float:
        """Asymmetric coupling helper — Hebbian lr × pattern_health_score.

        Per wave-paradigm.md § «Asymmetric coupling — meta-mechanism»:
        healthy patterns → strong Hebbian (substrate learns); unhealthy →
        weak coupling (substrate holds own dynamics, не absorbs pathological).

        Returns ∈ [0, 1]. Pre-warmup в StuckPatternDetector returns 1.0
        (neutral — no data yet, не handicap learning).
        """
        try:
            return float(self.stuck_detector.pattern_health_score(
                self.substrate.posteriors,
            ))
        except Exception:
            return 1.0

    def _wire_wave_bridge_sources(self) -> None:
        """(Re-)register WaveBridge sources против current substrate refs.

        Called от __init__, _load_from_file, reset() — phase_memory reference
        может swap, source closures need refreshed. Graph object reference
        is stable so its closure persists, но re-registration idempotent.
        """
        self.wave_bridge.register(
            "phase_memory", query_phase_memory(self.substrate.phase_memory),
        )
        self.wave_bridge.register(
            "graph", query_action_graph(self.graph),
        )
        # Timewave-source — time-keyed retrieval (Phase 3g). Derives each
        # node's circadian/ultradian/infradian signature от created_at,
        # ranks by weighted phase_proximity. Queried with a 3-d probe via
        # resonant_at_time.
        self.wave_bridge.register(
            "timewaves", query_timewaves(self.graph),
        )

    def _current_phase_signature(self) -> "np.ndarray":
        """Canonical 8-d cortical_text phase signature — substrate's current
        semantic context. Used для universal-address phase tagging on node
        creation + as default probe для find_resonant.

        Per companion paradigm (8-d text encoding restructure): cortical_text
        slot [0, 8) holds current semantic phase representation.
        """
        import numpy as _np
        lo, hi = self.CORTICAL_TEXT_SLOTS
        return _np.asarray(self._cortical_channels[lo:hi], dtype=float).copy()

    def _record_action(
        self, action: str, outcome_rpe: float | None = None,
    ) -> None:
        """Log one significant-tick action к the episodic ActionLog.

        Captures the substrate context (8-d phase signature, sync_regime,
        pattern_health) at the moment the action fired. Failures isolated —
        episodic logging must never break the tick chain.
        """
        try:
            self.action_log.record(
                tick=self.loop.tick_count,
                ts=self.loop.ts,
                action=action,
                phase_signature=self._current_phase_signature(),
                sync_regime=self._last_sync_regime,
                pattern_health=self._current_pattern_health(),
                outcome_rpe=outcome_rpe,
            )
        except Exception:
            pass

    def _current_hour(self) -> int:
        """Wall-clock hour [0, 24) — time-of-day key for HRV-surprise baseline."""
        import datetime as _dt
        return _dt.datetime.now().hour

    def _latest_hrv(self) -> dict:
        """Most recent HRV snapshot metrics (coherence / rmssd / stress).

        HRVSimulator / Polar push `hrv_snapshot` readings к the sensor
        stream; this surfaces the latest one as a runtime observable.
        Returns {} when no HRV snapshot has arrived yet.
        """
        snapshots = self.sensor_stream.recent(kinds={"hrv_snapshot"})
        return dict(snapshots[-1].metrics) if snapshots else {}

    def _maybe_feed_hrv_surprise(self) -> None:
        """Fold a fresh HRV snapshot into the time-of-day baseline tracker.

        Fed once per snapshot (guarded by ts) — feeding every tick would
        over-weight the EMA. Failures isolated — never break the tick chain.
        """
        try:
            snapshots = self.sensor_stream.recent(kinds={"hrv_snapshot"})
            if not snapshots:
                return
            latest = snapshots[-1]
            if latest.ts <= self._last_hrv_snapshot_ts:
                return
            self._last_hrv_snapshot_ts = latest.ts
            coherence = latest.metrics.get("hrv_coherence")
            if coherence is not None:
                self.hrv_surprise_tracker.feed(
                    float(coherence), self._current_hour(),
                )
        except Exception:
            pass

    def _current_dominant_loop(self) -> str:
        """The substrate's dominant operating loop (Phase 3c) — V1's
        loop-engine label, derived from named_state + activity_zone + the
        HRV frequency regime + the current sync_regime.
        """
        hrv = self._latest_hrv()
        freq = frequency_regime(
            hrv.get("hrv_coherence"), hrv.get("hrv_rmssd"),
            float(self.loop.state.chem[2]),
        )
        return dominant_loop(self.loop.state, freq, self._last_sync_regime)

    def _precision_dict(self) -> dict:
        """Per-axis precision ∈ [0, 1] (narrow posterior CI = high) — the
        input the precision_map anchors weight against (Phase 3c).
        """
        return {
            name: posterior_confidence(p)
            for name, p in self.substrate.posteriors.items()
        }

    def _current_horizon_state(self) -> str:
        """Cognitive-control horizon state (Phase 3c) — derived from mean
        posterior precision + HRV coherence + the anti-attractor detector +
        the recent prediction-error trajectory.
        """
        precision_vals = list(self._precision_dict().values())
        precision = (
            sum(precision_vals) / len(precision_vals)
            if precision_vals else 0.5
        )
        hrv_coh = self._latest_hrv().get("hrv_coherence")
        freeze = self.stuck_detector.last_observation() is not None
        pes = [h["pe"] for h in self._tick_history if "pe" in h]
        recent_surprise = (
            max(0.0, pes[-1] - pes[-2]) if len(pes) >= 2 else 0.0
        )
        pe_degrading = False
        if len(pes) >= 15:
            recent = sum(pes[-5:]) / 5.0
            older = sum(pes[-15:-5]) / 10.0
            pe_degrading = recent > older * 1.15
        return horizon_state(
            precision, hrv_coherence=hrv_coh, freeze_active=freeze,
            recent_surprise=recent_surprise, pe_degrading=pe_degrading,
        )

    def _tag_node_phases(
        self,
        node_id: int,
        phases: "np.ndarray | None" = None,
    ) -> None:
        """Universal address space — tag graph node с phase signature at creation.

        WaveBridge can find resonant nodes когда current state phases align
        с creation-time tag. Skip если node not found, id < 0, or phase
        signature degenerate.
        """
        if node_id is None or node_id < 0:
            return
        node = self.graph.get_node(node_id)
        if node is None:
            return
        import numpy as _np
        if phases is None:
            phases = self._current_phase_signature()
        arr = _np.asarray(phases, dtype=float)
        if arr.size == 0:
            return
        node.extras["phases_at_creation"] = [float(v) for v in arr]
        node.extras["phases_ts"] = float(self.loop.ts)

    def _tag_nodes_phases(self, node_ids: "list[int] | None") -> None:
        """Tag a batch of node ids with the current phase signature.

        Phase 3g — the autonomous generators (scout / pump / collapse /
        REM) produce graph nodes too; tagging them makes those outputs
        findable via `WaveBridge.find_resonant`, not just chat nodes.
        Forward-only — see planning/v3-merger-plan.md § Phase 3g open Q5.
        """
        for nid in node_ids or ():
            self._tag_node_phases(nid)

    def find_resonant(
        self,
        query_text: str | None = None,
        probe_phases: "np.ndarray | None" = None,
        top_k: int = 10,
        sources: list[str] | None = None,
        min_similarity: float = 0.7,
    ) -> list[dict]:
        """Cross-subsystem phase coherence query.

        If `query_text` provided, encode → 8-d phases via PhaseTextAdapter.
        Otherwise если `probe_phases` provided, use it directly.
        Otherwise fall back к current substrate signature
        (`_current_phase_signature`).

        Returns ranked list with cross-source items per WaveBridge contract.
        """
        import numpy as _np
        if probe_phases is not None:
            probe = _np.asarray(probe_phases, dtype=float)
        elif query_text is not None and query_text.strip():
            try:
                probe = self._cortical_text_adapter.encode(query_text)
            except Exception:
                probe = self._current_phase_signature()
        else:
            probe = self._current_phase_signature()
        return self.wave_bridge.find_resonant(
            probe_phases=probe, sources=sources, top_k=top_k,
            min_similarity=min_similarity,
        )

    def resonant_at_time(
        self,
        week_offset_seconds: float | None = None,
        top_k: int = 10,
        min_similarity: float = 0.6,
    ) -> list[dict]:
        """Time-keyed recall (Phase 3g) — graph nodes created at a similar
        point in the circadian / weekly cycles. Useful for «оценка
        динамики» — what was the substrate doing at this time-of-day
        before. `week_offset_seconds` None → the current moment.

        Probes the WaveBridge `timewaves` source with a 3-d timewave
        signature (weighted phase_proximity, NOT circular_similarity).
        """
        from core.timewaves import TimeWaves, week_seconds_from_iso
        if week_offset_seconds is None:
            import datetime as _dt
            week_offset_seconds = week_seconds_from_iso(
                _dt.datetime.now(_dt.timezone.utc).isoformat()
            ) or 0.0
        probe = TimeWaves.phases_at(week_offset_seconds)
        return self.wave_bridge.find_resonant(
            probe_phases=probe, sources=["timewaves"],
            top_k=top_k, min_similarity=min_similarity,
        )

    # ── Workspace — draft/confirm staging (Phase 3d) ─────────────────────

    def stage_draft(
        self,
        content: str,
        kind: str = "observation_suggestion",
        reason: str = "",
        parent_id: int | None = None,
        confidence: float = 0.5,
    ) -> int:
        """Stage a workspace draft — encodes the embedding, then delegates к
        memory.workspace.stage. Draft stays out of RAG retrieval until
        commit_draft flips it к scope='graph'."""
        from memory.workspace import stage
        embedding: list[float] | None = None
        try:
            embedding = self.text_encoder.encode(content).tolist()
        except Exception:
            embedding = None
        return stage(
            self.graph, content, kind=kind, reason=reason,
            parent_id=parent_id, confidence=confidence, embedding=embedding,
        )

    def commit_draft(
        self, draft_id: int, edits: dict[str, Any] | None = None,
    ) -> int | None:
        """Commit a workspace draft к the active graph. Re-encodes the
        embedding if `edits` rewrote the text, then tags the node с the
        substrate's current phase signature (universal address space).

        Returns the node id, or None if `draft_id` is not a pending draft.
        """
        from memory.workspace import commit
        nid = commit(self.graph, draft_id, edits=edits)
        if nid is None:
            return None
        node = self.graph.get_node(nid)
        if node is not None and node.embedding is None:
            try:
                node.embedding = self.text_encoder.encode(node.text).tolist()
            except Exception:
                pass
        self._tag_node_phases(nid)
        return nid

    def discard_draft(self, draft_id: int) -> bool:
        """Discard a workspace draft (soft-delete). Returns False if
        `draft_id` is not a pending draft."""
        from memory.workspace import discard
        return discard(self.graph, draft_id)

    def pending_drafts(self) -> list[dict[str, Any]]:
        """JSON-safe drafts awaiting review — UI pending-cards surface."""
        from memory.workspace import draft_to_dict, pending
        return [draft_to_dict(n) for n in pending(self.graph)]

    # ── § Emission feed — substrate's outward voice (2026-05-15) ────────

    # Graph node types that count as substrate emissions. Per the
    # «1 точка выхода» consolidation (2026-05-15) chat replies are
    # emissions too — kind=chat surfaces prominently in the unified
    # voice feed. Reactive vs proactive is a `kind` tag, не a separate
    # surface. user_message / outcome / signal still excluded — those
    # are inputs / metadata, not substrate's voice.
    _EMISSION_GRAPH_TYPES = {
        "scout_thought": "scout",
        "pump_thought": "pump",
        "consolidated": "collapse",
        "rem_emotional": "rem",
        "rem_creative": "rem",
        "raw_idea": "idea",
        "baddle_response": "chat",
        "wave_response": "chat",
    }

    # Per-kind intrinsic salience — «how valuable is this kind of emission
    # at peak freshness». Antenna + spontaneous + chat replies are at the
    # top — substrate's voice directly to the user. scout/pump are bulk
    # autonomic work. Floor 0.5 для unknown kinds.
    _EMISSION_KIND_SALIENCE = {
        "chat":        1.00,   # substrate's reactive voice к user
        "antenna":     1.00,   # outside-view companion observation
        "spontaneous": 0.90,   # z-score outlier phase recall
        "collapse":    0.85,   # consolidation synthesis
        "rem":         0.85,   # nightly creative output
        "draft":       0.80,   # pending user review
        "idea":        0.65,   # user-seeded pool entry
        "scout":       0.55,   # adjacent thought
        "pump":        0.55,   # iterative elaboration
    }

    # Age decay — `exp(−age_s / HALF_LIFE)`. 1 hour half-life — emissions
    # past their first hour fade to ~37%, past 3h к ~5%.
    _EMISSION_HALF_LIFE_SECONDS = 3600.0

    # Substrate-state floor — minimum salience an emission must clear to
    # surface. PROTECT/CONFESS curate aggressively; FLOW lets more
    # through. The substrate's «emission threshold», per roadmap §
    # Emission «salience — curated, not dumped».
    _EMISSION_REGIME_FLOOR = {
        "FLOW":    0.05,
        "REST":    0.10,
        "CONFESS": 0.15,
        "PROTECT": 0.25,
    }

    def _emission_salience(
        self, kind: str, ts: float, now_ts: float,
    ) -> float:
        """Salience = kind_weight × age_decay. Pure function — caller
        compares к the substrate-state floor to filter the feed."""
        import math
        base = self._EMISSION_KIND_SALIENCE.get(kind, 0.5)
        age = max(0.0, float(now_ts) - float(ts))
        return base * math.exp(-age / self._EMISSION_HALF_LIFE_SECONDS)

    def emissions(
        self,
        since_ts: float | None = None,
        limit: int = 20,
        salience_floor: float | None = None,
    ) -> list[dict[str, Any]]:
        """Unified view over what substrate emits unprompted.

        Composes existing buffers + graph queries — no new store, no new
        emission channel. Sources merged + ranked by ts desc:

          - **antenna** — biological_antenna observations (long-period
            outside view, ~1/hour gated)
          - **spontaneous** — recent_events of kind 'spontaneous'
            (z-score outlier phase recall)
          - **scout / pump / collapse / rem / idea** — graph nodes by
            type from `_EMISSION_GRAPH_TYPES`
          - **draft** — pending workspace drafts (Phase 3d), the
            observation-suggestion path

        `since_ts` filters к items after a wall-clock cursor (client
        passes its «last seen»). `limit` caps returned items.

        Per roadmap § Emission. The «last-seen cursor» lives client-side
        (localStorage) — this endpoint is stateless.
        """
        import datetime as _dt
        out: list[dict[str, Any]] = []

        def _iso_to_epoch(iso: str) -> float | None:
            if not iso:
                return None
            try:
                ts = _dt.datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
            except (ValueError, TypeError):
                return None
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=_dt.timezone.utc)
            return ts.timestamp()

        # 1. Biological antenna — outside view
        try:
            for obs in self.long_period_observer.observations():
                out.append({
                    "kind": "antenna",
                    "ts": float(obs.ts),
                    "text": str(obs.text),
                    "obs_kind": str(obs.kind),
                    "ref_id": None,
                })
        except Exception:
            pass

        # 2. Spontaneous recall — z-score outlier surfaced phase memory
        for evt in self._recent_events:
            if evt.get("kind") != "spontaneous":
                continue
            text = str(evt.get("text") or "")
            if not text:
                continue
            out.append({
                "kind": "spontaneous",
                "ts": float(evt.get("ts") or 0.0),
                "text": text,
                "ref_id": None,
            })

        # 3. Graph nodes — autonomic outputs (scout / pump / collapse /
        # REM / idea). Walk active graph; skip deleted / archived.
        for node in self.graph.nodes:
            if node.scope != "graph":
                continue
            label = self._EMISSION_GRAPH_TYPES.get(node.type)
            if label is None:
                continue
            text = str(node.text or "").strip()
            if not text:
                continue
            ts_epoch = _iso_to_epoch(node.created_at) or 0.0
            out.append({
                "kind": label,
                "ts": ts_epoch,
                "text": text[:300],
                "ref_id": int(node.id),
            })

        # 4. Pending workspace drafts — observation-suggestion path
        for d in self.pending_drafts():
            ts_epoch = _iso_to_epoch(d.get("staged_at") or "") or 0.0
            out.append({
                "kind": "draft",
                "ts": ts_epoch,
                "text": str(d.get("text") or "")[:300],
                "ref_id": d.get("id"),
                "draft_kind": d.get("kind", ""),
            })

        # § Salience gating (2026-05-15). Each emission scored = kind_weight
        # × age_decay; substrate sync_regime sets a floor (PROTECT curates
        # aggressively, FLOW lets more through). Filter + sort by salience
        # — not pure recency. Recency contributes via the age-decay term.
        # `salience_floor` overrides the substrate-derived floor — useful
        # для tests / debugging / explicit «show everything» (`floor=0`).
        import time
        now_ts = time.time()
        if salience_floor is not None:
            floor = max(0.0, float(salience_floor))
        else:
            regime = getattr(self, "_last_sync_regime", None) or "FLOW"
            floor = self._EMISSION_REGIME_FLOOR.get(regime, 0.05)
        for e in out:
            e["salience"] = round(
                self._emission_salience(e["kind"], e["ts"], now_ts), 4,
            )
        # since_ts gate first (client cursor), then salience floor.
        if since_ts is not None:
            out = [e for e in out if e["ts"] > float(since_ts)]
        out = [e for e in out if e["salience"] >= floor]
        out.sort(key=lambda e: e["salience"], reverse=True)
        return out[: max(1, int(limit))]

    def _stage_observation_draft(self, obs: Any) -> int | None:
        """Stage a biological-antenna observation as a workspace draft —
        the substrate's outside-view pattern becomes user-approvable rather
        than a silent emission. Deduped against pending drafts so a
        re-detected pattern doesn't pile up. Returns the draft id, or None
        if skipped (empty text / duplicate) or staging failed.
        """
        from memory.workspace import pending
        text = (getattr(obs, "text", "") or "").strip()
        if not text:
            return None
        if any(n.text == text for n in pending(self.graph)):
            return None
        try:
            return self.stage_draft(
                text,
                kind="observation_suggestion",
                reason=f"biological_antenna:{getattr(obs, 'kind', 'observation')}",
            )
        except Exception:
            return None

    def route_chat_intent(self, text: str) -> dict[str, Any]:
        """Intent prefilter (Phase 3f) — classify chat text + take the light
        side-effect. command → pick a catalog tool; task / observation →
        stage a workspace draft (Phase 3d — reviewable in the Drafts panel,
        surfaced via the workspace_draft SSE). The chat response itself is
        unchanged — this only augments it. Returns
        `{intent, staged_draft_id?, picked_tool?}`.
        """
        from process.intent_router import classify_intent
        from process.tools import pick_tool
        intent = classify_intent(text)
        result: dict[str, Any] = {"intent": intent}
        if intent in ("task", "observation"):
            kind = "goal_draft" if intent == "task" else "observation_suggestion"
            reason = f"intent_router:{intent}"
            did = self.stage_draft(text, kind=kind, reason=reason)
            result["staged_draft_id"] = did
            self._emit_event("workspace_draft", {
                "draft_id": did, "text": text, "draft_kind": kind,
                "reason": reason, "loop_ts": float(self.loop.ts),
            })
        elif intent == "command":
            tool = pick_tool(text)
            if tool is not None:
                result["picked_tool"] = tool.to_dict()
        return result

    def _outcome_summary(self) -> dict:
        """Layer 4 self-eval snapshot — completion rate + counts for state_snapshot.

        Subset of goal_stats() — minimal payload для frequent state polls.
        Detailed breakdown остаётся via /api/metrics.goals.
        """
        from process.goals import goal_stats
        s = goal_stats(self.graph)
        return {
            "success_rate": s.get("completion_rate", 0.0),
            "completed": s.get("by_status", {}).get("done", 0),
            "missed": s.get("by_status", {}).get("missed", 0),
            "active": s.get("by_status", {}).get("active", 0),
        }

    def state_snapshot(self) -> dict[str, Any]:
        """JSON-safe state for UI display."""
        body = self.loop.state.body
        coh = float(kuramoto_order_parameter(body))
        dist = float(distinctness(body))
        # HRV-derived state layer (Phase 3c) — latest snapshot → frequency
        # carrier regime / HRV-aware activity zone / time-of-day surprise PE.
        _hrv = self._latest_hrv()
        _hrv_coh = _hrv.get("hrv_coherence")
        _hrv_rmssd = _hrv.get("hrv_rmssd")
        _ne = float(self.loop.state.chem[2])
        _freq_regime = frequency_regime(_hrv_coh, _hrv_rmssd, _ne)
        _dominant_loop = dominant_loop(
            self.loop.state, _freq_regime, self._last_sync_regime,
        )
        # Precision-weighted state map — anchor proximities over chem +
        # posterior precision (computed once, sliced into the views below).
        _prox = precision_proximities(
            *self.loop.state.chem, self._precision_dict(),
        )
        _hrv_surprise = (
            self.hrv_surprise_tracker.surprise(
                float(_hrv_coh), self._current_hour(),
            )
            if _hrv_coh is not None else 0.0
        )
        # Personality-radar scales — anchor-based 4 (precision_scales) +
        # 2 direct projections (engagement / focus). One unified dict keyed
        # by axis-key for the UI's single read path.
        #
        # Trait/state split: A (truth_source) + D (agency) + E (focus)
        # carry `trait_position` (slow «priors» baseline) alongside
        # `position` (current «likelihood»). UI renders trait as a faded
        # marker the state-dot orbits.
        #
        #   - A/D trait := precision_scales(proximities computed на neutral
        #     chem = (0.5,)*5 + actual precision_dict). Isolates the
        #     slow-precision contribution; chem variation freezes at
        #     midpoint.
        #   - E trait := mean posterior_confidence over chem axes (pure
        #     precision, no coherence layer).
        #   - C/F/B: no separate trait — axes are inherently single time-
        #     scale (C posterior-confidence-only; F/B rolling windows).
        _q_factor = q_factor(
            self.substrate.posteriors,
            body_phases=self.loop.state.body,
            timewave_phases=self.substrate.timewaves.phases(),
        )
        _balance_scales = precision_scales(_prox)
        # Trait variant — neutral chem, same posterior precision.
        _prox_trait = precision_proximities(
            0.5, 0.5, 0.5, 0.5, 0.5, self._precision_dict(),
        )
        _balance_scales_trait = precision_scales(_prox_trait)
        _trait_by_key = {
            s["key"]: s["position"] for s in _balance_scales_trait
        }
        for s in _balance_scales:
            if s["key"] in ("truth_source", "agency"):
                t = _trait_by_key.get(s["key"])
                if t is not None:
                    s["trait_position"] = t
        _radar_scales = {s["key"]: s for s in _balance_scales}
        _radar_scales["engagement"] = engagement_scale(self.substrate.posteriors)
        # E trait — mean posterior_confidence (pure precision; coherence
        # contribution к Q is the «state» half, kept в `position`).
        _chem_axes = ("gain", "hyst", "aperture", "plasticity", "damping")
        _mean_prec = (
            sum(posterior_confidence(self.substrate.posteriors.get(k))
                for k in _chem_axes)
            / max(1, len(_chem_axes))
        )
        _radar_scales["focus"] = focus_scale(
            _q_factor, mean_posterior_precision=_mean_prec,
        )
        _tempo = tempo_scale(frequency_proximities(_hrv_coh, _hrv_rmssd, _ne))
        if _tempo is not None:
            _radar_scales["tempo"] = _tempo
        _tpn_dmn = dmn_tpn_scale(self._origin_window)
        if _tpn_dmn is not None:
            _radar_scales["tpn_dmn"] = _tpn_dmn
        return {
            "tick": self.loop.tick_count,
            "ts": self.loop.ts,
            "chem": [float(v) for v in self.loop.state.chem],
            "aux": [float(v) for v in self.loop.state.aux],
            "body": [float(v) for v in self.loop.state.body],
            "balance": balance(self.loop.state),
            "named_state": named_state(self.loop.state),
            "named_state_proximities": named_state_proximities(self.loop.state),
            "horizon_state": self._current_horizon_state(),
            "activity_zone": activity_zone(self.loop.state),
            # HRV-derived state layer — frequency carrier regime, HRV-aware
            # activity zone, time-of-day surprise. См. Phase 3c chunk 2.
            "frequency_regime": _freq_regime,
            "frequency_proximities": frequency_proximities(
                _hrv_coh, _hrv_rmssd, _ne,
            ),
            "activity_zone_rich": activity_zone_rich(
                self.loop.state, _hrv_coh,
            ),
            "hrv_surprise": round(_hrv_surprise, 4),
            # Dominant operating loop + cognitive-noise residue (Phase 3c).
            "dominant_loop": _dominant_loop,
            "focus_residue": round(self.focus_residue.value, 4),
            # Per-contour capacity pressure (Phase 3e) — the 3-contour
            # capacity readout the task gate (can_take_task) consumes.
            "capacity_pressure": self._capacity_pressure(),
            # Precision-weighted state map (Phase 3c) — 4F trauma-response
            # decomposition, neuropsychiatric signature shifts, the 4
            # bipolar balance scales. См. core/precision_map.py.
            "four_f_response": renormalised_subset(_prox, FOUR_F_KEYS),
            "syndrome_proximities": renormalised_subset(_prox, SIGNATURE_KEYS),
            "balance_scales": _balance_scales,
            # Personality radar — single read path, 4 anchor-based scales
            # (precision_map) + engagement (Σ precision) + focus (Q-factor).
            # B/D/F axes still pending; see memory radar_axes.
            "radar_scales": _radar_scales,
            "origin": self._current_origin(),
            "horizon": self._horizon_chip(),
            "coherence_R": coh,
            "distinctness": dist,
            # Q-factor — resonator quality (precision × coherence) per
            # resonance-model.md § Конус как резонатор. Avatar visualization
            # scales — high Q = sharp focus, low Q = blurry / diffuse.
            "q_factor": _q_factor,
            # Aperture radians — geometric cone width. NE-driven (chem[2]):
            # high NE → narrow (sharp focus), low NE → wide (scanning).
            "aperture_radians": aperture_radians(self.loop.state),
            "posteriors": {
                name: {
                    "mean": p.mean,
                    "variance": p.variance,
                    "evidence": p.evidence_count,
                }
                for name, p in self.substrate.posteriors.items()
            },
            "recent_events": list(self._recent_events[-15:]),
            "recent_interventions": list(self._recent_interventions[-5:]),
            "stuck_observation": self.stuck_detector.last_observation(),
            # Asymmetric coupling — Hebbian lr scaled by this. Surface для
            # UI / telemetry. 1.0 = healthy substrate, learns at full rate.
            # Low = pathological state, Hebbian dampened (companion holds
            # own dynamics rather чем absorbing pathological pattern).
            "pattern_health": self._current_pattern_health(),
            # Layer 4 self-evaluation — substrate's «am I helping owner?»
            # signal. Per wave-paradigm.md § Layer 4: goal completion rate
            # = Baddle's resonance quality metric, more reliable чем
            # sync_error для chat-only owners (outcome discrete + observable).
            "outcome": self._outcome_summary(),
            # Biological antenna — week-scale companion observations.
            # «balance растёт за 5 дн», «настроение снизилось»,
            # «фокус стабилизируется» — emissions surfacing long-period
            # drift / variance shrink что user сам не ловит.
            "antenna": {
                "buffer_size": self.long_period_observer.buffer_size,
                "recent": self.long_period_observer.recent_observations(limit=5),
            },
            # System 1/2 cognition load — per resonance-model.md § «Два
            # контура мышления». System 1 = automatic wave events; System 2
            # = LLM probes (7±2 capacity cap per spec нелинейности среды).
            "cognition": self.cognition_load.snapshot(self.loop.ts),
            # R-C sync_regime — Baddle's resonator role per spec. FLOW =
            # пассивный resonance; REST = низкая активность; PROTECT =
            # counter-wave; CONFESS = substrate slows к user.
            "sync_regime": self._last_sync_regime,
            "sync_regime_change_ts": float(self._last_sync_regime_change_ts),
            # Capacity policy — sync_regime → {tone, budget_mode,
            # filter_urgency_floor}. Routes deliberate-LLM behaviour
            # (Runtime.think max_iter cap); tone / filter consumers wired
            # by later chunks. См. process/capacity_policy.py.
            "policy": get_policy(self._last_sync_regime, _dominant_loop),
            "graph_nodes": len(self.graph.nodes),
            "phase_memory": len(self.substrate.phase_memory),
            "dispatcher_signals": self.dispatcher.stats(),
            "counter_wave_active": self.counter_wave.active_count,
            "hrv_sim_enabled": self.hrv_sim.enabled,
            "hrv_buffer": len(self.hrv_sim._rr_buffer),
            "curiosity": {
                "idle_seconds": self.curiosity.idle_seconds(self.loop.ts),
                "explore_count": self.curiosity.explore_count,
                "score": self._curiosity_score(),
                "should_explore": should_explore(
                    self.curiosity, self.substrate, self.generator,
                    self.loop.ts,
                    threshold=self.curiosity_threshold,
                    cooldown_seconds=self.curiosity_cooldown_seconds,
                ),
            },
            "cortical": {
                "subtractive": self.substrate.cortical_resonator.subtractive,
                "n_units": self.substrate.cortical_resonator.n_units,
                "coherence": self.substrate.cortical_resonator.coherence(),
                "active_coherence": self.substrate.cortical_resonator.active_coherence(),
                "active_units": self.substrate.cortical_resonator.active_unit_count(),
            },
            # Substrate's «sense of time» — decoded от 3 timewaves. UI shows
            # «substrate думает что сейчас 14:35 (пн)» — wall-clock derived
            # от phase configuration, v1 parity.
            "clock": self.substrate.timewaves.decoded_clock(),
        }

    def _curiosity_score(self) -> float:
        from process.curiosity import explore_score
        return explore_score(
            self.substrate, self.generator,
            self.curiosity.idle_seconds(self.loop.ts),
        )
