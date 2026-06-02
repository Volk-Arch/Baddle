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
from core.category_calibration import CategoryCalibration
from core.category_readiness import CategoryReadiness
from core.daily_chem_log import DailyChemLog
from core.event_compressor import EventCompressor
from core.char_encoder import CharEncoder
from core.diffusion_dynamics import total_inhibition
from core.main_loop import MainLoop
from core.phase_dynamics import distinctness, kuramoto_order_parameter
from core.projections import (
    balance, capacity_pressure, named_state,
    named_state_proximities, posterior_confidence, q_factor,
)
from core.soul import Substrate
from core.state_metrics import HrvSurpriseTracker
from core.wave_bridge import (
    WaveBridge, query_action_graph, query_phase_memory, query_timewaves,
)
from memory.graph import ActionGraph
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


# Persistence — single bundled JSON file. Default lives в `data/v2/`
# at repo root (gitignored). V2 moved к root 2026-05-15; V1 still в
# `v1/` subdir с its own `data/` files. Override via BADDLE_DATA_PATH
# или explicit Runtime(data_path=).
_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_DATA_PATH = _REPO_ROOT / "data" / "v2" / "baddle.json"
# Runtime config — LLM + embedder settings persisted separately от substrate
# bundle. Config = app settings (which model, which embedder, api_url/key),
# bundle = substrate's lived state (waves, graph, memory). Distinct domains
# с distinct lifecycles (config rarely changes, bundle every save_interval).
# Precedence at boot: ENV var > config file > built-in default.
_RUNTIME_CONFIG_PATH = _REPO_ROOT / "data" / "v2" / "runtime_config.json"
BUNDLE_VERSION = "baddle-v2.0"


def _load_runtime_config_file() -> dict | None:
    """Read persisted runtime config от _RUNTIME_CONFIG_PATH.

    Returns the parsed dict, или None если file missing / corrupt / wrong shape.
    """
    if not _RUNTIME_CONFIG_PATH.exists():
        return None
    try:
        with _RUNTIME_CONFIG_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _save_runtime_config_file(data: dict) -> bool:
    """Atomic JSON write of `data` к _RUNTIME_CONFIG_PATH (tmp + os.replace)."""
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

# Emitted-event kinds that fold into the daily cold tier (event_compressor) so
# the own-week overlay has per-day "what baddle lived" counts. The rest of
# _emitted_events (wave_event / intervention dups — already folded via
# _recent_events / _recent_interventions) just drop on eviction.
_LIFECYCLE_FOLD_KINDS = frozenset({
    "self_goal_set", "self_goal_resolved", "plan_proposed", "user_action",
    "briefing", "mood_recovery", "rephrase",
})


def default_data_path() -> Path:
    """Resolve persistence path: env override → packaged default."""
    env = os.environ.get("BADDLE_DATA_PATH", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return _DEFAULT_DATA_PATH


class Runtime:
    """Bundles все runtime components. Singleton-style (one per UI session)."""

    # Streaming mic offset hysteresis — quiet frames in a row before a sound is
    # judged finished. The live mic sends ~10 frames/s, so 3 ≈ 300 ms of silence;
    # a shorter gap (a breath between words) keeps the event open. Honest temporal
    # calibration, not a magic energy floor.
    _AUDIO_OFFSET_HYSTERESIS: int = 3
    # «Same sound» bar for repeat de-dup — envelope-weighted cochlear_proximity
    # near its 1.0 self-similarity ceiling. Measured gap to a merely-similar
    # timbre is wide (~0.5), so 0.9 cleanly separates «heard this exact sound
    # again» from «heard something like it». Honest perceptual calibration.
    _AUDIO_IDENTITY_SIM: float = 0.9
    # «Recognised — notably similar timbre» bar (envelope-weighted proximity).
    # Measured: unrelated sounds sit <0.4, a similar timbre 0.5–0.7, so 0.5 cleanly
    # separates «heard something like this» from «unrelated». Honest calibration.
    _AUDIO_FAMILIAR_SIM: float = 0.5
    # Frames in a heard sound's temporal cochlear signature (encode_complex_framed).
    # 4 equal time-slices capture how the sound EVOLVES (rising vs falling, onset
    # order) on top of the whole-signal timbre — enough for recognition, short of
    # phoneme-level time-warp.
    _AUDIO_N_FRAMES: int = 4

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
                uses default_data_path() (`data/v2/baddle.json` или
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
        # Char-level text encoder — substrate's wave-domain understanding of
        # language. Online co-occurrence + SVD. Starts blank; absorbs от
        # chat + book ingest as substrate accumulates user's corpus.
        self.char_encoder = CharEncoder()
        self.sensor_stream = SensorStream()
        self.graph = ActionGraph()
        # Auto-stamp callback — every new graph node tagged с substrate
        # context (phases / sync_regime / pattern_health) at creation. Per
        # § Unifying principle move 2: every artifact = core-sample of
        # substrate by construction (см. docs/paradigm.md).
        self.graph.phase_stamper = self._stamp_substrate_context
        # Episodic action log — capped flat record of significant-tick
        # actions (phase signature + sync_regime + pattern_health). Sibling
        # of graph; persisted in the bundle. Markov bigrams + episodic K-NN
        # for policy analysis. См. core/action_log.py.
        self.action_log = ActionLog()
        # Per-category calibration (Chunk 5b) — substrate's learned priors
        # для estimation accuracy / contour distribution / overrun rate.
        # Three keyed namespaces persisted в bundle. Absorbed on task
        # complete (Chunk 5c wiring); queried by select / suggest / match.
        self.category_calibration = CategoryCalibration()
        # Per-category fuzzy readiness (paradigm decision #4 V1 port) —
        # «substrate ready для work-cat right now?» based on Sugeno-style
        # formula over chem axes + KDE over observed chem-during-completion.
        # Sibling к CategoryCalibration (output side); this is input side.
        self.category_readiness = CategoryReadiness()
        # Daily chem aggregates (Chunk 12) — substrate's «week trend» source.
        # Sampled every _daily_chem_sample_every_n_ticks (default 50) on
        # Runtime.tick, finalized at midnight rollover. Persisted в bundle.
        self.daily_chem_log = DailyChemLog()
        self._daily_chem_sample_every_n_ticks = 50
        # Event compressor (cold tier) — folds evicted _recent_events +
        # _recent_interventions into per-day summaries for week+ retention.
        self.event_compressor = EventCompressor()
        # Goal-driven mood modulation recompute interval (paradigm decision
        # #3) — walks graph nodes так каждые 100 ticks достаточно.
        self._goal_mood_recompute_every_n_ticks = 100
        # Self-goal loop interval (process/self_goals) — substrate sets +
        # resolves its OWN goals. Walks graph nodes; internal cooldowns make
        # the actual set rare, so every ~600 ticks (~2min @ 5Hz) is plenty.
        self._self_goal_check_every_n_ticks = 600
        # Welcome-back delta detector (Chunk 10c) — wall-clock ts of last
        # user-initiated activity (chat / activity router). Build_state_prefix
        # surfaces «absence delta» когда gap ≥ 6h. Persisted.
        self._last_user_activity_ts: float = 0.0
        # Presence window — while the user interacted within this many seconds,
        # the autonomous DMN's LLM hooks pause so the single LLM worker serves
        # the chat (the DMN runs at rest). 0 disables the gate.
        self._user_present_window_seconds: float = 90.0
        # Live-typing tone — the cortical field's response to the in-progress chat
        # buffer pre-tunes the felt cone (converge=engagement / diverge=openness).
        # CONTINUOUS coupling: ΔK = k_gain · dR (signed, ∝ the measured coherence
        # drift) — self-extinguishing, no threshold / cooldown / fixed delta.
        # `_cortical_tone_coh_ema` defines dR (drift vs the field's own recent mean).
        self._live_typing_active: bool = False
        # User-input recency for cortical-tone gate. Three modalities now
        # gated в parity (Igor 2026-05-28): typing (via `_live_typing_active`),
        # mic audio (via `_last_audio_ts`), and HRV/RR sensor input (via
        # `loop._last_rr_inject_ts`). Без any of these, cortex's intrinsic
        # STDP+recurrent noise (probe: idle dR ~0.08) would drag body K.
        self._last_audio_ts: float = -float("inf")
        self._audio_active_window_s: float = 1.0
        self._rr_active_window_s: float = 2.0  # HRV slower than audio/typing
        # Prospective outcome RPE — substrate predicts outcomes based on
        # action_log entries с similar phase signature. When aggregate
        # prospective_rpe drops below substrate's rolling expectation
        # (negative outlier vs mean) AND below absolute floor, LC fires
        # с source="prospective". Substrate genuinely recognizes «this
        # config tends к bad outcomes» BEFORE acting — closes the loop
        # event→consequence vector → future feedback (Igor 2026-05-28).
        self._prospective_rpe_history: list[float] = []
        self._prospective_rpe_history_cap: int = 100
        self._prospective_check_interval_ticks: int = 50  # ~10s @ 5Hz
        self._PROSPECTIVE_MIN_SAMPLES: int = 10
        self.prospective_rpe_ne_gain: float = 0.4
        self._cortical_tone_coh_ema: float = 0.0
        self._cortical_tone_ema_rate: float = 0.15   # EMA rate for the drift baseline
        self._cortical_tone_k_gain: float = 0.1      # structural coupling gain (∝ dR)
        self._cortical_tone_show_eps: float = 0.005  # display-only: chip label gate
        self._last_cortical_tone: dict | None = None
        # User push = vector, not goal (autonomy-framing). A committed message is
        # a FORCE: surprise vs a running input-expectation (minimal predict-input)
        # drives a perturb_chem shove ∝ surprise — the chemistry gets rattled by
        # how much the input violated expectation, then resettles by its own
        # dynamics. The expectation habituates → learns the user's «weather».
        self._input_expectation = None      # circular-EMA of input phase sigs
        self._last_input_surprise: dict | None = None
        self._input_surprise_coupling: float = 0.08  # (legacy v1 anneal scale)
        self._input_expectation_alpha: float = 0.9   # habituation rate (slow «weather»)
        # The substrate's OWN typical input novelty (slow EMA, same «weather» rate) —
        # the operating point the information-gain curve peaks at. Starts high so a
        # cold substrate bootstraps on everything; drops as it learns, sharpening the
        # curve to discriminate noise. See core/appraisal.information_gain.
        self._novelty_mean: float = 1.0
        # State-conditional predict-input: a SECOND, fast expectation tracks the
        # CURRENT thread; the substrate's precision (Q-factor) weights the sharp
        # local predictor vs the broad baseline, so surprise = prediction error
        # under the precision it had when the input arrived (active inference).
        # Cold/open substrate (Q≈0) → falls back to the baseline (hard to surprise);
        # focused substrate (high Q) → a topic jump rattles it.
        self._context_expectation = None    # fast circular-EMA = the current thread
        self._context_expectation_alpha: float = 0.5  # ~2-3 message memory
        # Identity channel — «whose hand» (stylometry + typing cadence). char.embed
        # is person-blind; this is the person-discriminative signature. Multi-PROFILE:
        # a set of known «hands» (centroids), not one flat expectation — so a 2nd user
        # isn't perpetual unfamiliarity but recognised as a different known hand. Each
        # input → nearest known hand: recognised (close) habituates it; a sustained
        # stranger (far from ALL) spawns a new profile. Distance to the nearest known =
        # form-surprise → feeds V3 (stranger → unease) + the recognition voice.
        self._identity_profiles: list[dict] = []     # [{"sig": vec, "n": int}, …]
        self._active_profile: int | None = None      # index of the current hand
        self._identity_unfamiliarity: float = 0.0
        self._last_identity: dict | None = None
        self._pending_cadence: dict | None = None   # client typing-rhythm stats
        self._identity_alpha: float = 0.92           # signature habituation (slow)
        self._identity_unfam_alpha: float = 0.5      # unfamiliarity smoothing
        self._identity_form_weight: float = 1.5      # form drives the unease end
        self._identity_familiar_threshold: float = 0.2  # unfamiliarity → recognition
        self._identity_known_threshold: float = 0.25    # within = this known hand
        self._identity_spawn_threshold: float = 0.30    # sustained stranger → new hand
        self._identity_max_profiles: int = 5            # cap on remembered hands
        # Semantic embedder — pluggable, selected by BADDLE_TEXT_ENCODER env
        # (st|api|char). Default ST (sentence-transformer) keeps tests offline +
        # deterministic. See docs/encoders-pipeline.md.
        #   char — substrate's OWN char encoder (self-grown, no external NN; form
        #          not meaning) from tick 0. Wraps the same char_encoder absorb()
        #          feeds, so retrieval basis == learned basis.
        #   api  — an OpenAI-compatible /v1/embeddings server (LM Studio etc.) via
        #          BADDLE_EMBED_MODEL on the same server as chat (BADDLE_LLM_URL /
        #          BADDLE_LLM_API_KEY) — the user's own embedder.
        _enc_mode = os.environ.get("BADDLE_TEXT_ENCODER", "").strip().lower()
        if _enc_mode == "char":
            from adapters.text import CharTextEncoder
            self.text_encoder = CharTextEncoder(self.char_encoder)
        elif _enc_mode == "api":
            from adapters.text import APIEmbedder
            self.text_encoder = APIEmbedder(
                api_url=os.environ.get("BADDLE_LLM_URL", "http://localhost:1234"),
                model=os.environ.get("BADDLE_EMBED_MODEL", ""),
                api_key=os.environ.get("BADDLE_LLM_API_KEY", ""),
            )
        else:
            self.text_encoder = TextEncoder()  # lazy model load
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
        # sync_regime label теперь computed live от smoothed named_state —
        # see Runtime._current_sync_regime. No cached attrs / SSE watcher;
        # change-strip в UI detects transitions через polling. UI label only
        # (decision-layer reads named_state_proximities directly).
        # Pre-work § projection smoothing (docs/diffusion-paradigm.md).
        # Transient EMA buffers + sync_regime hysteresis counter. Kill
        # bucket-boundary flicker без changing substrate dynamics.
        # All transient — not persisted, repopulates от ticks.
        self._named_state_prox_ema: dict[str, float] = {}
        self._last_smoothed_named_state: Optional[str] = None
        self._named_state_pending: Optional[str] = None
        self._named_state_pending_ticks: int = 0
        # Loop engine deleted 2026-05-27 — 4-class classifier (R1_Flow/
        # R2_Stress/B1_Homeostasis/B3_Recovery) duplicated named_state's
        # job. Tool affinity + llm posture теперь blend по named_state
        # proximities (continuous Mode Blender).
        self._capacity_pressure_ema: dict[str, float] = {}
        self.llm_gateway = LLMGateway(llm_config or _default_llm_config())
        # Apply persisted runtime config (LLM URL/key/model + embedder choice
        # + assertiveness) от prior /api/config POSTs. Env-var still wins, so
        # dev override через BADDLE_* env stays effective for single runs.
        if llm_config is None:    # explicit llm_config arg = test path, skip
            self._apply_runtime_config_file()
        self.loop = MainLoop(
            substrate=self.substrate,
            sensor_stream=self.sensor_stream,
            enable_hrv_path_a=True,
        )
        self.hrv_sim = HRVSimulator(self.sensor_stream)
        # NOTE: default-OFF after Igor's «balance до 150000» catch.
        # HRV simulator emits constant-ish pattern → kernel banks concentrate
        # → anti-attractor pushes chem к extreme corridor (e.g. damping→0,
        # balance blows up). Real Polar data has natural variability; sim
        # doesn't. Keep manual-start (user controls from Settings if needed).
        # Substrate paradigm-correct work под: see docs/diffusion-paradigm.md
        # «healthy substrate needs diverse biological grounding signal».
        # HRV-coherence time-of-day baseline → hrv_surprise (physical PE).
        # Fed once per HRV snapshot; persisted in the bundle.
        self.hrv_surprise_tracker = HrvSurpriseTracker()
        self._last_hrv_snapshot_ts: float = -float("inf")
        # FocusResidue retired 2026-05-18 — see core/state_metrics.py.
        # User cogload = cognition_pressure (rolling-window LLM events).
        # G4 System-1 → System-2 bridge: wave-event-triggered LLM probe.
        # Wave dissonance = substrate's resonator detected pattern collapse;
        # LLM probe investigates. Event-driven (separate cycle от chem-urge
        # drives); own cooldown rate-limits bridge firings.
        self._last_wave_probe_ts: float = -float("inf")
        self.wave_probe_cooldown_seconds: float = 90.0
        # Idea-pool autonomous cultivation (candidate J full mode) — picks
        # one pending pool seed during idle ticks. Cadence managed by chem-
        # urge dispatch (process.autonomic), not magic cooldown.
        self.idea_cultivation_max_iter: int = 20
        # Wave-driven graph development — substrate's current phase signature
        # → find_resonant → pump_node elaborates resonant past content. Idle
        # threshold lets user finish typing before substrate yanks attention.
        self.wave_search_idle_threshold_seconds: float = 30.0
        # Divergence-stuck → converge_K (symmetric to the G8 novelty noise).
        self._last_converge_ts: float = -float("inf")
        self.converge_cooldown_seconds: float = 120.0
        self.converge_K_gain: float = 0.11   # structural: converge_K = gain · severity
        # Dialog-level RPE feedback loop. Substrate's last response IS a
        # prediction of what the user continues with; their actual next message
        # = ground truth. RPE = circular_similarity(now_user, last_response).
        # Drives (a) 5HT chem-axis perturbation (substrate's confidence-in-
        # model — own relaxation gives EMA semantics) and (b) LTP/LTD on the
        # last wave_walk chain's snapshots (used memories strengthen when they
        # anticipated user well, fade when missed). Closes active inference
        # at the conversation scale (per-message already closed by
        # _input_expectation).
        import numpy as _np_init
        self._last_response_phases: "_np_init.ndarray | None" = None
        self._last_chain_snap_refs: list = []
        # Structural gains anchored к chem perturbation scale (sigma_amp ≈ 0.02
        # baseline; 0.05 ~2.5× — felt feedback, не overwhelming). LTP gain
        # equals replay_boost (phase_memory.retrieve), so RPE-driven feedback
        # is comparable к recall-driven LTP. NE gain anchors hub-волна
        # response: large RPE → bigger NE bump → louder hub forcing.
        self.dialog_rpe_5ht_gain: float = 0.05
        self.dialog_rpe_ltp_gain: float = 0.1
        self.dialog_rpe_ne_gain: float = 0.3
        self.task_rpe_ne_gain: float = 0.5
        # F5 (audit 2026-05-28) — dialog RPE prediction expires after this
        # window; comparing against a response from many minutes ago skews
        # 5HT/NE with stale signal. 5 минут — reasonable «one chat session»
        # window: short retries close в window, long pauses drop the stale
        # reference.
        self._last_response_ts: float = -float("inf")
        self._dialog_rpe_max_age_s: float = 300.0
        # Agency loop — the action_log entry for the just-emitted response,
        # held pending its outcome. The reply's dialog-RPE backfills its
        # `outcome_rpe` (→ prospective brake) and feeds the felt-sense agency
        # axis; until then the substrate doesn't yet know how the action landed.
        self._pending_outcome_entry = None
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
        # THE event store — every _emit_event lands here (live SSE bus + queryable
        # history). `_recent_events` (wave) and `_recent_interventions` are READ-only
        # VIEWS over it (see the @property defs below), not separate buffers — one
        # store, clean flow. Trimmed each tick; evicted events fold into the
        # event_compressor cold tier by category so the own-week overlay survives.
        self._emitted_events: list = []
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
        # Body[3] rolling buffer for the FFT lens (workstream b — spectral
        # decomposition). 200 ticks ≈ 40s @ 5 Hz — enough для VLF band
        # (0.04 Hz needs ≥ 25 s window). Transient — not persisted.
        from process.spectral import BODY_BUFFER_SIZE as _BODY_BUF
        self._body_buffer: deque = deque(maxlen=_BODY_BUF)
        # Chem trajectory for phase-space replay (Wave 2). Wall-clock ts
        # + 5 chem axes. maxlen 9000 ≈ 30 min @ 5 Hz tick rate. Transient —
        # restart resets, акceptable для replay-recent demo.
        self._chem_trajectory: deque = deque(maxlen=9000)
        # Rolling (valence, energy) samples (one per _sample_daily_chem) so the
        # self-goal drives self-normalize against baddle's OWN distribution
        # rather than a fixed scale. Rebuilt after reload like the viz buffers.
        self._drive_history: deque = deque(maxlen=1000)
        # Cortical mean-phase rolling buffer для PLV pairs (workstream b.3).
        # Circular mean of cortical_resonator.phases per tick; PLV пары
        # breath↔cortical / hr↔cortical / breath↔hr computed в snapshot.
        self._cortical_mean_phase_buffer: deque = deque(maxlen=_BODY_BUF)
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
        # Phonemic input — text and audio share ONE function into the cortical
        # input. Text → IPA → pseudo-audio → cochlear → 21-d phases; microphone
        # waveform → SAME cochlear → 21-d phases. Substrate doesn't distinguish
        # source. Replaces the V1-era split text(8)/audio(8) projection slots —
        # embedder-projection lost 99% of the information and audio/text lived
        # in different geometries. See docs/encoders-pipeline.md.
        # Episodic text path (PhaseTextAdapter(64) → phase_memory + felt_stamp)
        # is unaffected — that runs from process/chat.py + process/llm_gateway.py
        # against the embedder directly, not through the cortical input slots.
        from adapters.phase_text_phonemic import PhoneticTextAdapter, PHONEMIC_DIM
        from adapters.phase_cochlear import CochlearPhaseAdapter
        from adapters.phase_rag import RAG_DIM
        self._cortical_text_adapter = PhoneticTextAdapter(n_channels=PHONEMIC_DIM)
        self._cortical_audio_adapter = CochlearPhaseAdapter(n_channels=PHONEMIC_DIM)
        # Slot allocation (input channels [0, n_input_channels)):
        # [0, 21)   phonemic — text-as-audio + microphone share these (cochlear)
        # [21, 24)  body broadcast — body[3] (breath/hr/typing) → cortex
        # [24, 28)  RAG — top-K graph retrieval node phases (stable hash)
        # [28, 31)  time (circadian/ultradian/infradian) — auto-filled каждый tick
        self.CORTICAL_PHONEMIC_SLOTS = (0, PHONEMIC_DIM)
        self.CORTICAL_BODY_SLOTS = (PHONEMIC_DIM, PHONEMIC_DIM + 3)
        self.CORTICAL_RAG_SLOTS = (PHONEMIC_DIM + 3, PHONEMIC_DIM + 3 + RAG_DIM)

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
        # Time-keyed rhythmic «déjà vu» recall — parallel к spontaneous но
        # probes via TimeWaves circadian/weekly carriers, surfaces graph
        # nodes от similar past time-of-day. Fires via autonomic urge
        # dispatch (see process.autonomic).
        self._time_recall_last_node_id: int | None = None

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
            "category_calibration": self.category_calibration.to_dict(),
            "category_readiness": self.category_readiness.to_dict(),
            "daily_chem_log": self.daily_chem_log.to_dict(),
            "event_compressor": self.event_compressor.to_dict(),
            "last_user_activity_ts": float(self._last_user_activity_ts),
            "hrv_surprise_tracker": self.hrv_surprise_tracker.to_dict(),
            "char_encoder": self.char_encoder.to_dict(),
            # Identity profiles — the known «hands» survive a restart so recognition
            # isn't relearned from scratch each boot. Centroids → plain lists.
            "identity": {
                "profiles": [
                    {"sig": [float(x) for x in p["sig"]], "n": int(p["n"])}
                    for p in self._identity_profiles
                ],
                "active": self._active_profile,
                "unfamiliarity": float(self._identity_unfamiliarity),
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

        # Mutate in place — preserve wirings (MainLoop.substrate reference).
        # Field-by-field replace.
        self.substrate.posteriors = new_substrate.posteriors
        self.substrate.couplings = new_substrate.couplings
        self.substrate.phase_dynamics = new_substrate.phase_dynamics
        self.substrate.wave_observer = new_substrate.wave_observer
        self.substrate.timewaves = new_substrate.timewaves
        self.substrate.phase_memory = new_substrate.phase_memory
        self.substrate.cortical_resonator = new_substrate.cortical_resonator
        self.substrate.locus_coeruleus = new_substrate.locus_coeruleus
        # Restore graph nodes/edges into existing instance
        self.graph.nodes = new_graph.nodes
        self.graph.edges = new_graph.edges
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
        # Identity profiles — known «hands» (forward-compatible: old bundles → empty,
        # recognition re-learns from use). Centroids back to arrays.
        import numpy as _np_id
        idn = data.get("identity") or {}
        self._identity_profiles = [
            {"sig": _np_id.asarray(p["sig"], dtype=float), "n": int(p.get("n", 1))}
            for p in (idn.get("profiles") or []) if p.get("sig")
        ]
        self._active_profile = idn.get("active")
        try:
            self._identity_unfamiliarity = float(idn.get("unfamiliarity") or 0.0)
        except (TypeError, ValueError):
            self._identity_unfamiliarity = 0.0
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
        self.graph.phase_stamper = self._stamp_substrate_context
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
                    pass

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
                pass


    def _ingest_autonomic_to_wave(
        self, new_node_ids: list[int] | None, source: str,
    ) -> None:
        """Substrate's autonomic outputs (scout_seed / pump_thought) enter the
        hippocampal store too, not just neocortex. The same way an idea you
        just had в the shower can later resurface as «помню, я думал об этом»
        from felt-context resonance, не only as semantic recall.

        Bridges old «scout writes к graph but never к phase_memory» gap so
        the substrate's autonomic thinking has lasting felt trace.
        Best-effort; never breaks the caller's tick chain.
        """
        if not new_node_ids:
            return
        try:
            from process.chat import ingest_text_to_wave
        except Exception:
            return
        for nid in new_node_ids:
            try:
                node = self.graph.get_node(int(nid))
            except Exception:
                continue
            if node is None or not getattr(node, "text", None):
                continue
            try:
                ingest_text_to_wave(self, str(node.text), source=source)
            except Exception:
                continue

    # ── Dialog-level RPE feedback loop ────────────────────────────────────

    def _dialog_resonance_adapter(self):
        """Cached PhaseTextAdapter (64-d) для both ends of the dialog RPE
        loop — encode substrate's last response + the user's current input
        в the same projection space as stored text-bound phase_memory."""
        adapter = getattr(self, "_resonance_text_adapter", None)
        if adapter is None:
            from adapters.phase_text import PhaseTextAdapter, TEXT_PHASE_DIM
            adapter = PhaseTextAdapter(n_phases=TEXT_PHASE_DIM, projection_seed=42)
            self._resonance_text_adapter = adapter
        return adapter

    def _compute_dialog_rpe(self, current_text: str) -> "float | None":
        """RPE = circular_similarity(current_user_phases, last_response_phases)
        ∈ [0, 1]. Returns None если no prior response (first turn — nothing
        к predict against) OR last prediction stale (F5 audit gate —
        comparing against a response from minutes ago skews 5HT/NE)."""
        import numpy as _np
        import time as _t
        from core.phase_memory import circular_similarity
        if self._last_response_phases is None:
            return None
        # F5 — age gate. After `_dialog_rpe_max_age_s` seconds without a
        # follow-up, treat the prediction as expired (no fresh prediction
        # → no RPE). Substrate quiet rather than chasing skewed signal.
        if (
            _t.time() - float(self._last_response_ts)
            > float(self._dialog_rpe_max_age_s)
        ):
            return None
        if not (current_text and current_text.strip()):
            return None
        try:
            cur = self._dialog_resonance_adapter().encode(
                current_text, self.text_encoder,
            )
            cur = _np.asarray(cur, dtype=float) % (2 * _np.pi)
        except Exception:
            return None
        if cur.shape != self._last_response_phases.shape:
            return None
        return float(circular_similarity(cur, self._last_response_phases))

    def _apply_dialog_feedback(self, rpe: "float | None") -> None:
        """Push dialog RPE через three channels:
        (a) chem[1] (5HT axis) — confidence-in-model; substrate's own
            relaxation к baseline integrates the EMA. Pos RPE → 5HT up;
            neg → down. Anchored к neutral ≈ 0.5 (circ_sim midpoint).
        (b) LTP/LTD на phase_memory snaps used в the last wave_walk chain —
            weights drift by `gain · centered_rpe`. Positive: anticipated-
            well snaps strengthen, survive eviction longer. Negative: missed
            snaps fade. Prune emerges from this без separate mechanism.
        (c) NE (chem[2]) → LocusCoeruleus hub-волна. Surprise magnitude
            |delta| bumps NE; hub forcing (slow pacemaker) emerges в next
            phase steps, ripping apart errant gamma cluster через
            destructive interference. Decay через chem mean-reversion.
        (d) Agency — signed `delta` IS the emission's outcome: + = the reply
            landed as anticipated (effective), − = the world went off-
            prediction (less authorship). Feeds the felt-sense agency axis and
            backfills the emission's action_log entry, lighting the prospective
            brake («acting from this felt-config tends to go badly»).
        """
        if rpe is None:
            return
        delta = float(rpe) - 0.5    # center к 0; range ≈ [-0.5, +0.5]
        chem = self.loop.state.chem
        # (a) 5HT axis nudge — clipped к chem corridor.
        try:
            new_5ht = float(chem[1]) + self.dialog_rpe_5ht_gain * delta
            chem[1] = max(0.05, min(1.45, new_5ht))
        except Exception:
            pass
        # (b) LTP/LTD on tracked chain snaps. Weight floor at 0; eviction
        # naturally picks lowest-weight first, so persistently-missed snaps
        # fade out completely without explicit deletion.
        for snap in list(self._last_chain_snap_refs):
            try:
                w = float(getattr(snap, "weight", 1.0))
                snap.weight = max(0.0, w + self.dialog_rpe_ltp_gain * delta)
            except Exception:
                pass
        # (c) NE bump → hub-волна activates. Magnitude (not sign) drives
        # arousal: both positive surprise and disappointment are «something
        # I didn't predict». LocusCoeruleus.trigger handles clamping.
        try:
            self.substrate.locus_coeruleus.trigger(
                chem, abs(delta), gain=self.dialog_rpe_ne_gain,
                source="dialog", ts=self.loop.ts,
            )
        except Exception:
            pass
        # (d) Agency — feed the felt-sense axis + backfill this emission's
        # action outcome so the prospective brake can resonate to it.
        self.loop._pending_felt_agency = delta
        if self._pending_outcome_entry is not None:
            self._pending_outcome_entry.outcome_rpe = delta
            self._pending_outcome_entry = None

    def _check_prospective_outcome_rpe(self) -> None:
        """Substrate predicts outcome от action_log entries с similar phase
        signature. If aggregate prospective_rpe is a substrate-relative
        negative outlier AND below absolute floor, LC fires source='prospective'.

        Substrate genuinely recognizes «I've been в this felt-config before и
        it tended to go badly» — hub-волна fires BEFORE acting, breaking the
        recurring pattern proactively. Closes the «event → consequence vector
        → future feedback» loop Igor 2026-05-28 identified as last gap.

        Gated by warmup + interval + minimum action_log size.
        """
        if self.loop.tick_count < self.loop._SELF_RPE_WARMUP_TICKS:
            return
        if (self.loop.tick_count
                % self._prospective_check_interval_ticks) != 0:
            return
        if len(self.action_log) < self._PROSPECTIVE_MIN_SAMPLES:
            return
        try:
            probe = self._current_phase_signature()
            hits = self.action_log.query_similar(
                probe, k=10, metric="circular",
            )
        except Exception:
            return
        if not hits:
            return
        # Aggregate outcome_rpe weighted by similarity.
        weights, weighted_rpes = [], []
        for _idx, sim, entry in hits:
            if entry.outcome_rpe is None:
                continue
            weights.append(float(sim))
            weighted_rpes.append(float(sim) * float(entry.outcome_rpe))
        if not weights:
            return
        prospective_rpe = sum(weighted_rpes) / max(sum(weights), 1e-9)
        self._prospective_rpe_history.append(prospective_rpe)
        if len(self._prospective_rpe_history) > self._prospective_rpe_history_cap:
            self._prospective_rpe_history.pop(0)
        if len(self._prospective_rpe_history) < self._PROSPECTIVE_MIN_SAMPLES:
            return
        # Substrate-relative negative outlier: prospective_rpe значимо ниже
        # substrate's rolling expectation. Absolute floor (-0.1) keeps
        # paradigm honest — small fluctuations don't fire.
        from core.phase_memory import adaptive_resonance_threshold
        threshold = adaptive_resonance_threshold(
            self._prospective_rpe_history, sigma_k=2.0, lower_tail=True,
        )
        if prospective_rpe < threshold and prospective_rpe < -0.1:
            try:
                self.substrate.locus_coeruleus.trigger(
                    self.loop.state.chem, abs(prospective_rpe),
                    gain=self.prospective_rpe_ne_gain,
                    source="prospective", ts=self.loop.ts,
                )
            except Exception:
                pass

    def _track_response_for_dialog_rpe(
        self, response_text: str, chain_snap_refs: list | None = None,
    ) -> None:
        """Snapshot the response's 64-d projection + chain snap refs + ts
        за next-message RPE computation. Empty / failed response → reset
        (no prediction → no RPE next turn). chain_snap_refs may be empty
        (LLM path без wave_walk)."""
        import numpy as _np
        import time as _t
        text = (response_text or "").strip()
        if not text:
            self._last_response_phases = None
            self._last_chain_snap_refs = []
            self._last_response_ts = -float("inf")
            self._pending_outcome_entry = None
            return
        try:
            ph = self._dialog_resonance_adapter().encode(text, self.text_encoder)
            self._last_response_phases = _np.asarray(ph, dtype=float) % (2 * _np.pi)
        except Exception:
            self._last_response_phases = None
        self._last_chain_snap_refs = list(chain_snap_refs or [])
        # F5 (audit 2026-05-28) — track wall-time of this prediction so
        # `_compute_dialog_rpe` can drop stale references когда user pauses.
        self._last_response_ts = float(_t.time())
        # Agency — the emission IS the substrate's action. Log it now (felt-
        # config at emission = the context the prospective brake resonates to)
        # and hold the entry; _apply_dialog_feedback backfills its outcome when
        # the reply resolves the RPE.
        self._pending_outcome_entry = self._record_action("respond")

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

    def feed_live_text(self, buffer: str) -> dict:
        """Live-typing presence signal — flag + activity mark only.

        In the phonemic-channel layout the cortical input is written ONLY on
        commit (Enter): substrate hears the message as a single audio-like
        event, the way ears do, not letter-by-letter. Live typing still
        registers PRESENCE — typing cadence flows separately into body[2] via
        the typing_phase adapter (POST /api/sensor/keystroke) — and gates
        cortical-tone coupling on a real user being there. Backspace / edits
        don't have to self-correct anymore because nothing is being written
        к cortical slots from the buffer.
        """
        text = (buffer or "").strip()
        if not text:
            self._live_typing_active = False
            self._last_cortical_tone = None
            return {"ok": True, "cleared": True}
        self._live_typing_active = True   # tick pre-tunes the cone while typing
        self._mark_user_activity()        # typing = presence (gates DMN + tone)
        return {"ok": True}

    def _apply_cortical_tone(self) -> None:
        """Live typing pre-tunes the felt cone (cortical → substrate tone).

        While the user types, the cortical field's coherence DRIFT couples into the
        substrate's OWN convergence↔divergence cone every tick — a topic that
        'clicks' (coherence rising vs its own recent mean) leans toward CONVERGENCE
        (engagement); a scattering field leans toward DIVERGENCE (openness). The
        coupling is CONTINUOUS and signed: ΔK = k_gain · dR — proportional to the
        MEASURED drift, so it self-extinguishes as dR→0 and rises/falls cancel (K
        never ratchets). No threshold, no cooldown, no fixed delta — the appraisal
        pattern (response ∝ a measured primitive). converge_K takes a signed
        magnitude (negative = uniform loosen), so one call spans both directions.
        _last_cortical_tone is the observable the chip reads (sign of the drift,
        gated by a DISPLAY-only epsilon — no state mutation hangs on it)."""
        import time as _t
        # Gate honours three user-input modalities — typing (writes phonemic
        # slots via PhoneticTextAdapter), mic audio (writes same slots via
        # CochlearPhaseAdapter), AND RR/HRV (writes body[0,1] phases via
        # `_inject_hrv_phases`, body slots feed cortex too). Все три = ways
        # user влияет on substrate. Outside any user input, cortex's intrinsic
        # STDP + recurrent dynamics produce continuous noise (probe: idle dR
        # ≈ 0.08 vs ≈ 0.15 active — gate protects body K from ungated drift).
        # F2 audit close + Igor 2026-05-28 RR parity.
        audio_recent = (
            (self.loop.ts - self._last_audio_ts)
            < self._audio_active_window_s
        )
        rr_recent = (
            (self.loop.ts - getattr(self.loop, "_last_rr_inject_ts", -float("inf")))
            < self._rr_active_window_s
        )
        if not (self._live_typing_active or audio_recent or rr_recent):
            return
        # Any of the three modalities active IS user presence — fast-loop
        # check, не the 90s DMN presence window. Skip _user_present() здесь.
        cr = self.substrate.cortical_resonator
        try:
            R = float(cr.coherence())
            D = float(cr.distinctness())
        except Exception:
            return
        prev = self._cortical_tone_coh_ema or R
        a = self._cortical_tone_ema_rate
        self._cortical_tone_coh_ema = (1.0 - a) * prev + a * R
        dR = R - prev  # coherence rising vs the field's OWN recent mean
        # Continuous signed coupling into the cone (k_gain · dR). Absolute coherence
        # is always low on a 64-unit field, so it's the DRIFT that carries the tone.
        self.substrate.phase_dynamics.converge_K(self._cortical_tone_k_gain * dR)
        # Observable for the chip — sign of the drift, shown only when notable.
        if abs(dR) < self._cortical_tone_show_eps:
            return
        self._last_cortical_tone = {
            "effect": "engagement" if dR > 0 else "openness",
            "magnitude": round(abs(self._cortical_tone_k_gain * dR), 4),
            "coherence": round(R, 3),
            "distinctness": round(D, 3),
            "ts": _t.time(),
        }
        try:
            self._emit_event("cortical_tone", dict(self._last_cortical_tone))
        except Exception:
            pass

    def _absorb_input_surprise(self, text: str) -> None:
        """User push = a FORCE on the chemistry, not the substrate's goal.

        A committed message is perceived as its phase signature; SURPRISE = a
        prediction error against the substrate's predict-input, computed under its
        current PRECISION (active inference): two expectations — a slow «weather»
        baseline + a fast «current thread» — blended by the Q-factor (focused →
        trusts the sharp local predictor, so a topic jump rattles it; cold/open →
        falls back to the broad baseline, hard to surprise). Surprise then drives
        a DIRECTIONAL appraisal (`_appraise_and_apply`: NE/ACh arousal + signed
        valence = own ΔF + Yerkes-Dodson) — the chemistry is moved «against its
        will», then resettles by its own dynamics. Both expectations habituate →
        a familiar user on a familiar thread stops rattling it. Realises the prime
        directive's `d(prediction, user_action)` on the chem side. See
        core/appraisal.py + the identity channel (core/stylometry.py)."""
        import numpy as _np
        text = (text or "").strip()
        if not text:
            return
        try:
            phases = _np.asarray(
                self._cortical_text_adapter.encode(text),
                dtype=float,
            ) % (2 * _np.pi)
        except Exception:
            return
        if phases.size == 0:
            return
        # State-conditional surprise (active inference): predict the input from TWO
        # expectations — the slow «weather» baseline + the fast «current thread» —
        # and weight them by the substrate's current precision (Q-factor read BEFORE
        # the arousal bump). phase_proximity = mean(cos Δ) ∈ [-1,1] per-channel
        # CLOSENESS (NOT circular_similarity, which is shift-invariant).
        from core.phase_memory import phase_proximity
        from core.projections import q_factor
        from core.appraisal import precision_weighted_surprise
        exp = self._input_expectation
        ctx = self._context_expectation
        focus = 0.0
        prox_global = prox_context = 1.0
        if exp is None or getattr(exp, "shape", None) != phases.shape:
            surprise = 0.0  # first input — nothing to be surprised against yet
        else:
            prox_global = float(phase_proximity(phases, exp))  # vs the «weather»
            prox_context = (  # vs the current thread (falls back cold)
                float(phase_proximity(phases, ctx))
                if ctx is not None and getattr(ctx, "shape", None) == phases.shape
                else prox_global)
            try:
                focus = float(q_factor(
                    self.substrate.posteriors,
                    body_phases=self.loop.state.body,
                    timewave_phases=self.substrate.timewaves.phases()))
            except Exception:
                focus = 0.0
            surprise = precision_weighted_surprise(prox_global, prox_context, focus)
        # Identity channel — «whose hand is this?» (stylometry + typing cadence;
        # char.embed is person-blind). form_surprise = distance from the habitual
        # user's running signature → feeds the appraisal (a stranger = high
        # form-surprise → extreme TOTAL → Yerkes-Dodson unease) + the chunk-3 voice.
        cad = self._pending_cadence
        self._pending_cadence = None  # consume this message's typing rhythm
        form_surprise = 0.0
        try:
            from core.stylometry import form_distance, identity_vector
            ivec = identity_vector(text, cad)
            profs = self._identity_profiles
            prev_active = self._active_profile
            spawned = False
            if not profs:
                # first hand ever — seed it (nothing to be unfamiliar against yet)
                profs.append({"sig": ivec.copy(), "n": 1})
                self._active_profile = 0
            else:
                # nearest known hand by «hand» distance = form-surprise vs the closest
                dists = [form_distance(ivec, p["sig"]) for p in profs]
                nearest = min(range(len(profs)), key=lambda i: dists[i])
                form_surprise = float(dists[nearest])
                ua = self._identity_unfam_alpha
                self._identity_unfamiliarity = (
                    ua * self._identity_unfamiliarity + (1.0 - ua) * form_surprise)
                if form_surprise <= self._identity_known_threshold:
                    # recognised this known hand → habituate it, make it active
                    ia, p = self._identity_alpha, profs[nearest]
                    p["sig"] = ia * p["sig"] + (1.0 - ia) * ivec
                    p["n"] += 1
                    self._active_profile = nearest
                elif (self._identity_unfamiliarity > self._identity_spawn_threshold
                      and len(profs) < self._identity_max_profiles):
                    # a SUSTAINED stranger (far from all known) → a new hand is born
                    profs.append({"sig": ivec.copy(), "n": 1})
                    self._active_profile = len(profs) - 1
                    spawned = True
                # else: far but not yet sustained → stay unfamiliar, corrupt nothing
            switched = bool(
                prev_active is not None and not spawned
                and self._active_profile != prev_active
                and form_surprise <= self._identity_known_threshold)
            self._last_identity = {
                "form_surprise": round(float(form_surprise), 3),
                "unfamiliarity": round(float(self._identity_unfamiliarity), 3),
                "familiar": bool(
                    self._identity_unfamiliarity < self._identity_familiar_threshold),
                "active_profile": self._active_profile,
                "n_profiles": len(profs),
                "switched": switched,
            }
        except Exception:
            pass
        # Directional appraisal (V3): TOTAL surprise = semantic + identity·weight
        # → NE/ACh arousal + signed valence (own ΔF + Yerkes-Dodson).
        total_surprise = max(0.0, min(
            1.0, surprise + self._identity_form_weight * form_surprise))
        # Recognition novelty — how UNfamiliar this input is vs everything stored
        # (1 − closeness to the nearest memory). Distinct from surprise (expectation
        # violation → NE): this is «have I encountered this before» → DA, the
        # dopaminergic novelty / information currency (Lisman-Grace). A cold memory
        # finds everything novel; familiarity narrows it as the substrate learns.
        # Embedder offline (EmbedderUnavailable) → 0, no false novelty.
        novelty = 0.0
        if self.text_encoder is not None:
            try:
                _emb = self.text_encoder.encode(text)
                _hits = self.graph.retrieve_similar(
                    _emb, top_k=1, min_similarity=0.0)
                _top = float(_hits[0][1]) if _hits else 0.0
                novelty = max(0.0, min(1.0, 1.0 - _top))
            except Exception:
                novelty = 0.0
        # Track the substrate's typical novelty (slow «weather» EMA) — the operating
        # point the information-gain curve peaks at (cold → ≈1 bootstrap; sharpens as
        # it learns). Only the external input stream defines «typical», not scout.
        _na = self._input_expectation_alpha
        self._novelty_mean = _na * self._novelty_mean + (1.0 - _na) * novelty
        appraisal: dict = {}
        try:
            appraisal = self._appraise_and_apply(
                total_surprise, novelty, self._novelty_mean)
        except Exception:
            pass
        # Habituate BOTH predictors toward this input (circular-EMA = mean of unit
        # vectors): the slow «weather» baseline + the fast «current thread» the
        # precision blend leans on. Seeded together on the first input.
        a = self._input_expectation_alpha
        if exp is None or getattr(exp, "shape", None) != phases.shape:
            self._input_expectation = phases.copy()
            self._context_expectation = phases.copy()
        else:
            c = a * _np.cos(exp) + (1 - a) * _np.cos(phases)
            s = a * _np.sin(exp) + (1 - a) * _np.sin(phases)
            self._input_expectation = _np.arctan2(s, c) % (2 * _np.pi)
            ca, cx = self._context_expectation_alpha, self._context_expectation
            if cx is None or getattr(cx, "shape", None) != phases.shape:
                self._context_expectation = phases.copy()
            else:
                cc = ca * _np.cos(cx) + (1 - ca) * _np.cos(phases)
                cs = ca * _np.sin(cx) + (1 - ca) * _np.sin(phases)
                self._context_expectation = _np.arctan2(cs, cc) % (2 * _np.pi)
        self._last_input_surprise = {
            "surprise": round(float(surprise), 3),
            "focus": round(float(focus), 3),
            "prox_global": round(float(prox_global), 3),
            "prox_context": round(float(prox_context), 3),
            "form_surprise": round(float(form_surprise), 3),
            "total": round(float(total_surprise), 3),
            **appraisal,
            "ts": float(self.loop.ts),
        }
        try:
            self._emit_event("input_surprise", dict(self._last_input_surprise))
        except Exception:
            pass

    def _appraise_and_apply(
        self, surprise: float, novelty: float = 0.0,
        novelty_optimum: float = 1.0,
    ) -> dict:
        """Directional appraisal of an input (V3) — applied to chem.

        AROUSAL: surprise → NE (aperture) + ACh (plasticity) ↑ (Yu-Dayan). INFORMATION
        GAIN: novelty weighted by reducible uncertainty (Wundt curve, peak at the
        substrate's own typical novelty) → DA (gain) ↑ — dopamine as the novelty /
        information currency (Lisman-Grace; Bromberg-Martin), but noise / the alien
        don't pay. VALENCE (signed): own ΔF across the arousal shove (Friston
        preference; ~0 cold) + Yerkes-Dodson inverted-U cold-start. The user is a
        FORCE — this is the organism's OWN reaction to being moved, not an evaluation
        of the user. Theory-grounded couplings (principle #1), not magic pushes.
        Returns the components for the snapshot. See core/appraisal.py."""
        import numpy as _np
        from core.diffusion_dynamics import total_inhibition
        from core.appraisal import (
            NOVELTY_DA, appraise_valence, arousal_offsets, information_gain,
        )
        st = self.loop.state
        post = self.substrate.posteriors
        s = max(0.0, min(1.0, float(surprise)))
        f0 = total_inhibition(st, post)
        ne, ach = arousal_offsets(s)
        # CHEM_AXES = (gain[DA]=0, hyst, aperture[NE]=2, plasticity[ACh]=3, damping)
        st.chem[2] = float(_np.clip(st.chem[2] + ne, 0.05, 1.45))
        st.chem[3] = float(_np.clip(st.chem[3] + ach, 0.05, 1.45))
        f1 = total_inhibition(st, post)
        valence = appraise_valence(s, f1 - f0)
        # Valence feeds the slow felt-sense as evidence (not a direct aux bump);
        # aux follows the felt-sense via baseline_aux. main_loop.tick consumes it.
        self.loop._pending_felt_valence = float(valence)
        # ACh-thaw — the phasic-ACh injection (the chem[3] bump just applied) also
        # lifts the felt-sense decay for one tick, so a surprising input re-opens
        # the slow feeling (mood timescale state-dependent: idle sticky, surprised
        # labile). Handed in HERE, at the appraisal source, because the chem-noise
        # riding on chem[3] is inertial and can't be told from a real bump once
        # diffusion smears it. See core/felt_sense + main_loop._pending_felt_thaw.
        self.loop._pending_felt_thaw = float(ach)
        # DA (gain) ← INFORMATION GAIN (reducible-uncertainty weight on novelty), not
        # raw novelty — noise and the radically-alien neither reward nor satiate.
        # Applied AFTER the ΔF measurement so valence stays the reaction to AROUSAL.
        gain = information_gain(novelty, novelty_optimum)
        da = NOVELTY_DA * gain
        st.chem[0] = float(_np.clip(st.chem[0] + da, 0.05, 1.45))
        # Only REAL information recharges the satiation high-water mark — noise leaves
        # the substrate hungry, so the autonomic explore gate keeps it seeking. Decays in tick.
        self.substrate.novelty_satiation = max(
            float(self.substrate.novelty_satiation), float(gain))
        return {
            "arousal": round(float(ne), 4),
            "novelty": round(float(novelty), 4),
            "info_gain": round(float(gain), 4),
            "da_novelty": round(float(da), 4),
            "delta_f": round(float(f1 - f0), 4),
            "valence": round(float(valence), 4),
        }

    def _state_phase_signature(self) -> "np.ndarray":
        """The substrate's felt MOMENT as PHASES — body rhythm ⊕ affect, so
        state-resonance recall uses native `phase_proximity` («what surfaced when
        I felt like NOW»). body[0..2] are oscillator phases; the felt-sense
        (aux = valence/agency/burnout) plus arousal (chem[2]) are the slow affect,
        each mapped to [0,2π]. 7-d — the WHOLE felt-sense is now part of the recall
        address, so «when I felt like this» includes how depleted / in-control I
        felt, not just valence. Same space store↔query (both call this)."""
        import numpy as _np
        from core.self_signature import affect_phase
        st = self.loop.state
        body = _np.asarray(st.body, dtype=float)[:3]
        # affect = valence/arousal/agency/burnout as phases (shared with the
        # self-signature — one mapping, one phase space).
        return _np.concatenate([body, affect_phase(st.chem, st.aux)]) % (2 * _np.pi)

    def feed_audio(
        self, waveform: "np.ndarray",
        store_memory: bool = False, streaming: bool = False,
    ) -> dict:
        """Audio path — waveform → cochlear → cortical phonemic slots.

        Microphone audio goes through the SAME CochlearPhaseAdapter that text
        uses on commit (via text → IPA → pseudo-audio). Substrate's cortex sees
        text and voice as one stream, written к the same input range
        CORTICAL_PHONEMIC_SLOTS. No body blend — body stays strictly physiology
        (breath/hr from RR, typing cadence from keystrokes); audio influences
        body only emergently через cortical coherence, not by phase mixing.

        Remembering a heard sound (a cochlear `phase_memory` trace bound to «how I
        felt when I heard it», recallable by a similar sound — see
        `_store_heard_sound`) has two entry modes:
        - `store_memory=True` — a whole CLIP is a single event; store it directly
          (`/api/sensor/audio`).
        - `streaming=True` — the live mic sends ~10 overlapping frames/sec; a frame
          is not an event. Frames accrue and a sound is segmented + stored on its
          offset (`_capture_audio_frame`, VAD on the energy). `/ws/audio` uses this.

        Returns: {"slot_start", "slot_end", "phases", "stored_memory": bool}.
        """
        import numpy as _np
        wf = _np.asarray(waveform)
        try:
            phases = self._cortical_audio_adapter.encode(wf)
        except Exception:
            phases = self._cortical_audio_adapter.encode_silent()
        start, end = self.CORTICAL_PHONEMIC_SLOTS
        self._set_cortical_input_slot(start, end, phases=phases)
        # Mark recent audio so `_apply_cortical_tone` honours mic как
        # user-stimulated input path (parity с typing). Also mark user
        # activity — voice IS presence.
        try:
            self._last_audio_ts = float(self.loop.ts)
            self._mark_user_activity()
        except Exception:
            pass
        stored = False
        try:
            if streaming:
                stored = self._capture_audio_frame(wf)
            elif store_memory:
                stored = self._store_heard_sound(wf, phases)
        except Exception:
            stored = False
        return {
            "slot_start": start,
            "slot_end": end,
            "phases": phases.tolist(),
            "stored_memory": stored,
        }

    def _capture_audio_frame(self, waveform: "np.ndarray") -> bool:
        """Streaming mic auto-capture — accrue frames into a sound EVENT, store on
        offset. Returns True the frame that completes + stores an event.

        The live mic streams ~10 overlapping frames/sec, so a single frame is not
        a memory. Voice-activity segmentation on the frame energy (substrate-
        relative — a sound is a robust outlier over the recent background, which is
        mostly silence) accretes frames while a sound sounds and stores the whole
        event when it returns to background. The store path (`_store_heard_sound`)
        then adds the felt-bound cochlear trace + fires recognition. No fixed dB
        floor — the bar is the substrate's own recent quiet.
        """
        import numpy as _np
        from collections import deque
        from core.phase_memory import adaptive_resonance_threshold
        if not hasattr(self, "_audio_cap_active"):
            self._audio_cap_frames: list = []
            self._audio_cap_bg: deque = deque(maxlen=64)
            self._audio_cap_active = False
            self._audio_cap_quiet = 0
        wf = _np.asarray(waveform, dtype=float)
        energy = float(_np.sqrt(_np.mean(wf ** 2))) if wf.size else 0.0
        self._audio_cap_bg.append(energy)
        if len(self._audio_cap_bg) < 16:
            return False  # warmup — learn the quiet background before segmenting
        # Onset bar — robust outlier (median + MAD) over the recent background, so
        # a brief sound stands out over the quiet the window is mostly made of.
        bar = adaptive_resonance_threshold(
            _np.asarray(self._audio_cap_bg, dtype=float),
            robust=True, min_samples=16,
        )
        if energy > bar and energy > 1e-6:
            self._audio_cap_quiet = 0
            self._audio_cap_frames.append(wf)
            self._audio_cap_active = True
            return False
        # A quiet frame. Background → nothing. Mid-sound → tolerate a brief gap
        # (offset hysteresis) so a pause inside one sound doesn't split it; the gap
        # frames accrue for waveform continuity. Only sustained silence ends it.
        if not self._audio_cap_active:
            return False
        self._audio_cap_quiet += 1
        self._audio_cap_frames.append(wf)
        if self._audio_cap_quiet < self._AUDIO_OFFSET_HYSTERESIS:
            return False
        # Sustained silence → the sound ended. Store the event, dropping the
        # trailing silence frames (≥2 sounding frames so a lone spike isn't a memory).
        body = self._audio_cap_frames[:-self._audio_cap_quiet]
        stored = False
        if len(body) >= 2:
            event = _np.concatenate(body)
            try:
                ev_phases = self._cortical_audio_adapter.encode(event)
                stored = self._store_heard_sound(event, ev_phases)
            except Exception:
                stored = False
        self._audio_cap_frames = []
        self._audio_cap_active = False
        self._audio_cap_quiet = 0
        return stored

    def _store_heard_sound(self, waveform: "np.ndarray", phases: "np.ndarray") -> bool:
        """Store a heard sound as a cochlear `phase_memory` trace + felt binding.

        A heard event becomes a hippocampal trace in the cochlear pathway,
        recallable by the SAME store text already uses — but addressed by «how it
        sounded» and carrying «how I felt when I heard it» (episodic + felt-bound),
        mirroring the text-snap context. Returns whether a snap landed.

        Two design points the probe forced (scripts/sound_memory_probe.py):
        - The recall metric is the envelope-weighted `cochlear_proximity` on
          `encode_complex`, NOT phase_memory's `circular_similarity` (which is
          amplitude-blind and can't tell sounds apart) — so the complex
          fingerprint is stored in context, and the snap is added with
          `merge=False` (circular merge would falsely fold distinct sounds).
        - Silent input is gated out (no trace for silence).
        """
        import numpy as _np
        # Silence gate — encode() returns all-zero on silence / empty input.
        if not _np.any(_np.abs(_np.asarray(phases)) > 1e-9):
            return False
        try:
            c = self._cortical_audio_adapter.encode_complex(waveform)
        except Exception:
            return False
        if not _np.any(_np.abs(c) > 1e-9):
            return False
        # Temporal signature — how the sound evolves over its duration (frames), so
        # recall/recognition can tell a rising sound from a falling one, not just
        # match the whole-signal timbre. See cochlear_sequence_proximity.
        try:
            frames = self._cortical_audio_adapter.encode_complex_framed(
                waveform, n_frames=self._AUDIO_N_FRAMES)
        except Exception:
            frames = None
        # Felt binding — mirror the text-snap context (process/chat.py) so the
        # heard sound carries the moment's chemistry + felt signature.
        try:
            chem = [float(x) for x in self.loop.state.chem]
        except Exception:
            chem = None
        try:
            valence = float(self.substrate.valence)
        except Exception:
            valence = None
        try:
            state_phases = [float(p) for p in self._state_phase_signature()]
        except Exception:
            state_phases = None
        # Recognition + de-dup, BEFORE storing (read before write → no self-match):
        # if this resembles a stored sound at/above the «familiar» bar, surface the
        # familiarity + condition on its remembered valence; a near-identical repeat
        # (identity bar) reinforces that memory instead of storing a duplicate.
        try:
            match = self._match_heard_sound(c, frames)
        except Exception:
            match = None
        if match is not None:
            snap, top_sim = match
            if top_sim >= self._AUDIO_FAMILIAR_SIM:
                mctx = snap.context or {}
                self._emit_event("heard_familiar_sound", {
                    "similarity": round(top_sim, 3),
                    "past_valence": mctx.get("valence"),
                    "past_ts": float(snap.ts),
                })
                # Conditioning — the recognised sound RE-AWAKENS its felt context:
                # feed the remembered valence to the felt-sense as evidence (the
                # same path mood_recovery uses for a recalled positive memory).
                # A sound heard in a good moment lifts the mood when heard again; a
                # sound from a bad moment colours it — Pavlovian, through memory,
                # no magic push. Scaled by recognition strength (top_sim) so a
                # clearer match conditions more.
                past_v = mctx.get("valence")
                if past_v is not None:
                    self.loop._pending_felt_valence = (
                        float(self.loop._pending_felt_valence or 0.0)
                        + float(past_v) * top_sim
                    )
                # De-dup: a near-identical repeat (proximity near the 1.0
                # self-similarity ceiling — the measured gap to a merely-similar
                # sound is wide, ~0.5) reinforces the matched memory rather than
                # storing a duplicate. Identity is an absolute perceptual bar, not
                # a σ-outlier (rest variance can push mean+3σ past 1.0).
                if top_sim >= self._AUDIO_IDENTITY_SIM:
                    snap.weight += 1.0
                    snap.ts = float(self.loop.ts)
                    return False                 # …don't store a duplicate
        ph = _np.asarray(phases, dtype=float) % (2 * _np.pi)
        self.substrate.phase_memory.add(
            ph, ts=float(self.loop.ts),
            context={
                "source": "audio",
                "kind": "heard",
                "chem": chem,
                "valence": valence,
                "state_phases": state_phases,
                # «how it sounded» — production phases (parity with text snaps;
                # also what Q10 replay feeds back into the phonemic cortex).
                "cochlear_phases": [float(p) for p in ph],
                # the analytic fingerprint for envelope-weighted recall.
                "cochlear_complex": [[float(z.real), float(z.imag)] for z in c],
                # the temporal signature (per-frame) for evolution-aware recall.
                "cochlear_frames": (
                    [[float(z.real), float(z.imag)] for z in frames]
                    if frames is not None else None
                ),
            },
            merge=False,
        )
        return True

    def _score_audio_snaps(self, query_complex, query_frames=None):
        """Score every stored audio snap against a query sound — temporal sequence
        proximity when both carry frames, else whole-signal envelope-weighted
        proximity. Returns [(sim, snap)]. One scan + one metric shared by
        `recall_audio` and `_match_heard_sound`.
        """
        import numpy as _np
        from adapters.phase_cochlear import (
            cochlear_proximity, cochlear_sequence_proximity,
        )
        out: list[tuple[float, int, Any]] = []
        for idx, snap in enumerate(self.substrate.phase_memory._snapshots):
            ctx = snap.context or {}
            if ctx.get("source") != "audio":
                continue
            sim = None
            sf = ctx.get("cochlear_frames")
            if query_frames is not None and sf:
                try:
                    of = _np.asarray([complex(p[0], p[1]) for p in sf])
                    if of.shape == query_frames.shape:
                        sim = cochlear_sequence_proximity(
                            query_frames, of, self._AUDIO_N_FRAMES)
                except Exception:
                    sim = None
            if sim is None:  # no frames on one side → whole-signal fallback
                cc = ctx.get("cochlear_complex")
                if not cc:
                    continue
                try:
                    other = _np.asarray([complex(p[0], p[1]) for p in cc])
                except Exception:
                    continue
                if other.shape != query_complex.shape:
                    continue
                sim = cochlear_proximity(query_complex, other)
            out.append((float(sim), idx, snap))
        return out

    def _match_heard_sound(self, query_complex, query_frames=None):
        """Best stored-audio match for a sound — (snap, top_sim), or None when
        fewer than two audio snaps exist to discriminate against.

        Scores via `_score_audio_snaps` (temporal sequence proximity when frames
        are present, else whole-signal). The store reads two ABSOLUTE perceptual
        bars off the score — `_AUDIO_FAMILIAR_SIM` (recognised) and
        `_AUDIO_IDENTITY_SIM` (near-identical repeat) — not a σ-outlier: the
        measured proximity gap is wide and stable (identical ≈1.0, similar ≈0.5–0.7,
        unrelated <0.4), whereas a σ-on-the-rest bar is unstable (high rest variance
        pushes mean+kσ past 1.0, so even an identical match fails — the probe caught
        this).
        """
        scored = self._score_audio_snaps(query_complex, query_frames)
        if len(scored) < 2:
            return None  # need a couple of memories before recognition is meaningful
        top_sim, _idx, top_snap = max(scored, key=lambda x: x[0])
        return top_snap, float(top_sim)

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

    def _user_present(self, window: float | None = None) -> bool:
        """True if the user interacted within the presence window — used to pause
        the autonomous DMN's LLM hooks so the chat owns the single LLM worker.
        Window <= 0 disables the gate (the DMN is always free to run)."""
        import time as _t
        w = self._user_present_window_seconds if window is None else window
        if w <= 0:
            return False
        return (_t.time() - float(self._last_user_activity_ts)) < float(w)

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
        """Run N integrated ticks (predict + step + Generator + DMN)."""
        for _ in range(n):
            # Resync timewaves к wall-clock — compensates tick-vs-realtime drift
            if (self.loop.tick_count
                    % self._timewaves_resync_every_n_ticks == 0):
                try:
                    self.substrate.timewaves.resync_to_wall_clock()
                except Exception:
                    pass

            # Autonomous background cognition — scout / idea-pool / wave-search /
            # analogy bridge / reflections. LLM-firing drives pause while the user
            # is actively here (DMN runs at rest, chat owns the worker); the drive
            # registry + central gating live in process/autonomic.
            from process.autonomic import run_autonomic
            from process.introspection import maybe_evening_briefing
            run_autonomic(self)
            # Evening briefing — once per evening the substrate recaps the day
            # «что за день» от своей прожитой траектории (DailyChemLog +
            # event_compressor), tone by mood; writes a reflection node + posts
            # it to chat (voice-gated). Generalizes the old low-day journal.
            maybe_evening_briefing(self)
            # Daily chem aggregate sample (Chunk 12) — every Nth tick
            # push chem + energy + valence + balance к ringbuffer. Rollover
            # at midnight automatic.
            if (self.loop.tick_count
                    % self._daily_chem_sample_every_n_ticks == 0):
                try:
                    self._sample_daily_chem()
                except Exception:
                    pass
            # Capacity forecast (observe-only) — anticipatory overload warning
            # over the user's capacity contours. Self-gated to a coarse interval;
            # emits a capacity_forecast event, takes no action (reactive path
            # stays). См. process/capacity_forecast.py.
            try:
                from process.capacity_forecast import maybe_forecast_capacity
                maybe_forecast_capacity(self)
            except Exception:
                pass
            # Fragility index (observe-only) — critical-slowing-down early warning
            # (rising autocorrelation + variance, coordinated across chem axes).
            # The «how brittle right now» third observable beside balance +
            # trajectory. Self-gated, emits a `fragility` signal, no action.
            try:
                from process.fragility import maybe_assess_fragility
                maybe_assess_fragility(self)
            except Exception:
                pass
            # Layer 3 valence bias modulation от goals state (paradigm
            # decision #3 V1 goal/task port — substrate's autonomous mood
            # drifts с backlog pressure / deadline urgency / recent lifts).
            # Recompute every Nth tick — projection over graph is cheap но
            # walking N tasks every tick wasteful.
            if (self.loop.tick_count
                    % self._goal_mood_recompute_every_n_ticks == 0):
                try:
                    self._update_goal_mood_modulation()
                except Exception:
                    pass
            # End-of-day satisfaction check — fires once per local day in
            # evening hours if enough goals resolved AND substrate не
            # frustrated. Direct positive valence absorb.
            try:
                from process.goals import maybe_end_of_day_satisfaction
                maybe_end_of_day_satisfaction(self)
            except Exception:
                pass
            # Self-goal loop (process/self_goals) — substrate sets + resolves
            # its OWN goals from character-weighted drives. Resolve first
            # (close yesterday's), then maybe set a new one. Internal
            # cooldown/cap keep setting rare. Paused while the user is here.
            if (not self._user_present() and self.loop.tick_count
                    % self._self_goal_check_every_n_ticks == 0):
                try:
                    from process.self_goals import (
                        maybe_act_for_user,
                        maybe_resolve_own_goals,
                        maybe_set_own_goal,
                    )
                    maybe_resolve_own_goals(self)
                    maybe_set_own_goal(self)
                    # Assertiveness step 2 — baddle acts in the user's world
                    # (reversible) when it senses depletion. Gated by
                    # assertiveness (silent → out of your world).
                    maybe_act_for_user(self)
                    # Morning briefing — once per morning, posted to chat
                    # (rules-based; gated by window + once/day + voice).
                    from process.briefings import maybe_morning_briefing
                    maybe_morning_briefing(self)
                    # Autonomous rephrase — revisit one dormant old node
                    # (LLM + 2h cooldown gated). Keeps the graph fresh.
                    from process.introspection import maybe_rephrase_stale
                    maybe_rephrase_stale(self)
                    # Analogy probe — on a real deficit the substrate reaches
                    # out via a tuning fork from the user's own world (own 6h
                    # cooldown + assertiveness + deficit-level gates).
                    from process.analogy import maybe_probe
                    maybe_probe(self)
                except Exception:
                    pass

            # HRV simulator (если enabled) — pushes RR events до tick
            self.hrv_sim.tick(self.loop.ts)
            if self.hrv_sim.enabled or self.sensor_stream.recent():
                self._mark_origin("hrv" if self.hrv_sim.enabled else "sensor")
            # Fold a fresh HRV snapshot into the time-of-day surprise baseline
            self._maybe_feed_hrv_surprise()
            # focus_residue retired 2026-05-18 — no per-tick decay needed.

            # Goals deadline auto-miss + REM cycle (24h trigger).
            # Extracted 2026-05-15.
            from process.goals import maybe_check_deadlines
            from process.rem_cycle import maybe_run as maybe_rem
            maybe_check_deadlines(self)
            maybe_rem(self)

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
                # Body → cortex (seam #2 — two-way with cortical-tone): the
                # physiological rhythm (breath/hr/typing) drives the body
                # channels so the cortex PERCEIVES the body. With
                # _apply_cortical_tone (cortex coherence → body coupling K) the
                # loop is two-way → phonemic input + body + time genuinely
                # converge in the one N=64 resonator.
                _bs, _be = self.CORTICAL_BODY_SLOTS
                _body = _np_ck.asarray(self.loop.state.body, dtype=float)
                _n_body = min(_be - _bs, _body.shape[0])
                if _n_body > 0:
                    self._cortical_channels[_bs:_bs + _n_body] = (
                        _body[:_n_body] % (2 * _np_ck.pi)
                    )
                self.substrate.cortical_resonator.step(self._cortical_channels)
            except Exception:
                pass  # don't break tick chain — resonator failure isolated
            # Live typing pre-tunes the felt cone (cortical → substrate tone).
            try:
                self._apply_cortical_tone()
            except Exception:
                pass
            result = self.loop.tick(dt=0.05)

            # Divergence → force convergence (anti-attractor escape now rides the
            # substrate's own dynamics — locus_coeruleus hub-reset on self-RPE +
            # SDE inhibition gradient + _adaptive_sigma_phase anti-lock — so the
            # explicit PE→counter_wave/novelty layer was dropped; this cone-collapse
            # guard is the remaining structural convergence pressure):
            # the cone won't collapse → tighten Kuramoto coupling so phases pull
            # together. Own cooldown; pairs homeostatically with
            # _adaptive_sigma_phase (loosens an over-lock). Two triggers:
            # `is_divergence_stuck` (reactive — already low all window) AND
            # `is_divergence_approaching` (anticipatory — coherence trending toward
            # the floor, fire the SAME escape earlier so it doesn't slide there).
            try:
                from core.phase_dynamics import converge_reason
                # Fragility graduates from observe-only → gentle ACTION: when the
                # critical-slowing-down EWS reads «хрупко» (strong, coordinated),
                # the substrate's OWN self-recovery fires earlier (not a quieter
                # voice — feedback_self_recovery_anticipatory). Conservative: only
                # the strongest band, gentler magnitude.
                _fr = getattr(self, "_fragility_latest", None)
                _fragile = bool(_fr and _fr.get("band") == "хрупко")
                reason = converge_reason(
                    self.substrate.wave_observer._coh_history,
                    self.loop.ts, self._last_converge_ts,
                    self.converge_cooldown_seconds,
                    fragile=_fragile,
                )
                if reason:
                    # Magnitude ∝ MEASURED severity, not a two-value switch: fragility
                    # → the EWS index; stuck/approaching → the coherence deficit (how far
                    # below where the cone should hold). Deeper trouble → stronger pull.
                    if reason == "fragility":
                        severity = float((_fr or {}).get("index", 0.0))
                    else:
                        _coh = self.substrate.wave_observer._coh_history
                        severity = (max(0.0, min(1.0, 1.0 - float(_coh[-1])))
                                    if _coh else 0.5)
                    self.substrate.phase_dynamics.converge_K(
                        self.converge_K_gain * severity)
                    self._last_converge_ts = self.loop.ts
                    # Record as a substrate self-intervention (sibling of G8
                    # novelty) so it surfaces in the thinking-stream feed.
                    # reason = "stuck" (reactive) | "approaching" (anticipatory).
                    self._record_action("intervention:converge")
                    self._emit_event("converge", {
                        "loop_ts": float(self.loop.ts), "reason": reason,
                        "urgency": 0.0, "source": "substrate",
                    })
            except Exception:
                pass

            # Layer 3 active disruption retired в c.6 — subtractive paradigm
            # makes attractor structurally hard к form (state denoises к
            # baseline + inhibition gradients repel from kernel-rich regions).
            # `StuckPatternDetector` machinery deleted; Generator G1/G8
            # (PE-driven counter_wave + novelty) covers remaining intervention
            # surface. Layer 4 outcome-miss handler — `_fire_outcome_miss_
            # disruption` ниже.

            for evt in result["events"]:
                # NO focus_residue bump on dissonance — wave_observer's
                # dissonance is substrate's internal phase de-coherence,
                # не USER's cognitive load. Igor's paradigm catch
                # 2026-05-18: capacity_pressure is user-state, substrate's
                # wave activity stays internal.
                # Surface text from recall events — V1 bidirectional bridge
                # binds text к phase snapshot в PhaseMemory, recall returns
                # context.recalled_context.text
                recalled_text = ""
                recalled_source = ""
                if evt.kind == "recall":
                    rc = (evt.context or {}).get("recalled_context", {})
                    recalled_text = str(rc.get("text", ""))[:200]
                    recalled_source = str(rc.get("source", ""))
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
                # System 1 → System 2 bridge: wave dissonance = pattern
                # collapse signal от substrate's own resonator; LLM probe
                # explores что произошло. Different cycle от chem-urge
                # drives — event-triggered, не tick-urge-driven. Own
                # cooldown rate-limits the bridge (wave events fire often;
                # LLM probes can't).
                if (
                    self._llm_active()
                    and not self.cognition_load.should_defer_llm(
                        self.loop.ts, energy=self.substrate.energy,
                    )
                    and evt.kind == "dissonance"
                    and (self.loop.ts - self._last_wave_probe_ts
                         >= self.wave_probe_cooldown_seconds)
                ):
                    # dissonance is the only kind reaching here; the old per-kind
                    # urgency table (0.8) vs 0.75 gate was always-true bookkeeping
                    # left over from the dispatcher. Cooldown above is the real gate.
                    try:
                        nid = scout_fn(
                            self.graph, self.text_encoder, self.llm_gateway,
                            self.substrate, self.loop.state,
                        )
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
            F = total_inhibition(self.loop.state, self.substrate.posteriors)
            self._tick_history.append({
                "tick": self.loop.tick_count,
                "ts": self.loop.ts,
                "balance": balance(self.loop.state),
                "coherence": float(coh),
                "distinctness": float(distinctness(self.loop.state.body)),
                "named_state": named_state(self.loop.state),
                "pe": (self.loop._self_rpe_history[-1]
                       if self.loop._self_rpe_history else 0.0),
                "valence": float(self.loop.state.aux[0]),
                "F": F,
                # Autonomous-life Layers 2+3 — для auto_life_trajectory
                # projection (metrics audit B). energy = reservoir,
                # mood = Layer 3 AR(1) weather (distinct от aux[0] affect).
                "energy": float(getattr(self.substrate, "energy", 0.5)),
                "mood": float(getattr(self.substrate, "valence", 0.0)),
            })
            # Body rolling buffer для FFT lens (workstream b spectral).
            self._body_buffer.append(
                [float(v) for v in self.loop.state.body[:3]],
            )
            # Chem trajectory for phase-space replay viz (Wave 2).
            import time as _time_wc
            self._chem_trajectory.append((
                _time_wc.time(),
                [float(v) for v in self.loop.state.chem],
            ))
            # Cortical-ring circular-mean phase для PLV pairs (b.3).
            try:
                _cph = self.substrate.cortical_resonator.phases
                if _cph.size:
                    _mean_ph = float(
                        _np.angle(_np.mean(_np.exp(1j * _cph)))
                    )
                    self._cortical_mean_phase_buffer.append(_mean_ph)
            except Exception:
                pass

            # Event history cold tier — `_emitted_events` is the single store, so
            # on eviction fold each category into per-day cold summaries (own-week
            # overlay) before dropping. Wave → fold_events (remap event_kind→kind so
            # counts stay per sub-kind); interventions+converge → fold_interventions
            # (by reason); lifecycle → fold_events; everything else just drops.
            if len(self._emitted_events) > 100:
                evicted_em = self._emitted_events[:-100]
                self._emitted_events = self._emitted_events[-100:]
                try:
                    wave = [{"kind": e.get("event_kind", "wave"),
                             "coherence": e.get("coherence"),
                             "text": e.get("text", ""),
                             "similarity": e.get("similarity"),
                             "ts": e.get("loop_ts", e.get("ts"))}
                            for e in evicted_em if e.get("kind") == "wave_event"]
                    life = [e for e in evicted_em
                            if e.get("kind") in _LIFECYCLE_FOLD_KINDS]
                    if wave or life:
                        self.event_compressor.fold_events(wave + life)
                    itv = [{"reason": e.get("reason"),
                            "kind": e.get("intervention_kind", e.get("kind")),
                            "urgency": e.get("urgency"),
                            "ts": e.get("loop_ts", e.get("ts"))}
                           for e in evicted_em
                           if e.get("kind") in ("intervention", "converge")]
                    if itv:
                        self.event_compressor.fold_interventions(itv)
                except Exception:
                    pass

            # Prospective outcome check — substrate predicts от action_log.
            # If similar past phase configs aggregate to a substrate-relative
            # negative outlier, LC fires preemptively. Substrate recognizes
            # recurring bad patterns BEFORE acting (Igor 2026-05-28 close к
            # «event → consequence vector → future feedback» loop).
            try:
                self._check_prospective_outcome_rpe()
            except Exception:
                pass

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
                        # F6 (audit 2026-05-28): substrate's autonomous voice
                        # IS a prediction too — bring it under the dialog-RPE
                        # umbrella. User's next message will compare against
                        # this spontaneous text, just like an LLM/wave reply.
                        # Substrate's «hypothesis voiced» rides full active
                        # inference loop, не special case.
                        try:
                            self._track_response_for_dialog_rpe(
                                em.get("text") or "", [],
                            )
                        except Exception:
                            pass
                except Exception:
                    pass

            # Mood-recovery + time-keyed recall теперь ride на autonomic
            # urge dispatch (process.autonomic) — chem state decides when
            # к fire, не magic cooldowns.

            # Biological antenna + projection smoothing — extracted hooks
            # (2026-05-15 / pre-work 2026-05-16). Each silent on failure
            # (tick chain protected).
            from process.long_period_observer import maybe_tick as maybe_antenna
            from process.projection_smoothing import maybe_smooth_projections
            maybe_antenna(self)
            maybe_smooth_projections(self)

            # Origin sample for radar axis B (DMN↔TPN bias). Sample the
            # current origin at the END of each tick — after any event
            # handlers in this iteration may have updated `_last_origin`.
            self._origin_window.append(self._current_origin())

    # ── Goal outcome wrappers (Layer 4) ──────────────────────────────────

    def complete_goal(self, goal_id: int) -> bool:
        """Confirm goal completion. α++ + posterior nudge + Layer 4 outcome
        Hebbian (substrate reinforces state pattern at completion).

        Task-style RPE binding (Chunk 6) — same multi-source path used by
        complete_task. Goal carries а Beta(α, β) belief = baddle's
        prediction, so expected_success defaults к belief mean when no
        explicit override. Positive RPE = no action (Hebbian already
        runs); negative → anti-attractor + streak + introspection.
        """
        from process.goals import complete_goal as _complete, goal_belief
        node = self.graph.get_node(goal_id)
        # Snapshot expected BEFORE complete bumps α (else expected = post-
        # completion belief, defeating prediction-error semantic).
        if node is not None and node.type == "goal":
            belief = goal_belief(node)
            node.extras.setdefault("expected_success", belief["mean"])
        ok = _complete(
            self.graph, goal_id,
            substrate=self.substrate, state=self.loop.state,
        )
        if ok:
            self._attribute_task_rpe(node, "complete")
            try:
                self.daily_chem_log.record_completion()
            except Exception:
                pass
            self._emit_event("intervention", {
                "intervention_kind": "outcome_complete",
                "urgency": 0.5,
                "loop_ts": float(self.loop.ts),
                "source": "outcome",
                "reason": "goal_complete",
                "goal_id": goal_id,
            })
        return ok

    def miss_goal(self, goal_id: int) -> bool:
        """Mark goal missed. β++ + negative posterior nudge + Layer 4
        force-disrupt (Layer 3 force_fire — exploration boost через
        perturb_K + counter_wave). NO outcome Hebbian (per spec).

        Task-style RPE binding (Chunk 6) — miss = actual 0.0; combined
        с belief-derived expected_success drives anti-attractor learning.
        """
        from process.goals import goal_belief, miss_goal as _miss
        node = self.graph.get_node(goal_id)
        if node is not None and node.type == "goal":
            belief = goal_belief(node)
            node.extras.setdefault("expected_success", belief["mean"])
        ok = _miss(self.graph, goal_id, substrate=self.substrate)
        if ok:
            self._attribute_task_rpe(node, "abandon")  # miss = abandon-shape outcome
            self._fire_outcome_miss_disruption(goal_id)
        return ok

    def record_goal_instance(self, goal_id: int) -> bool:
        """Recurring goal kept («сделал привычку»). Increment instance +
        positive substrate delta + outcome Hebbian + DA-side RPE. SSE emit.
        """
        from process.goals import record_instance as _instance
        ok = _instance(
            self.graph, goal_id,
            substrate=self.substrate, state=self.loop.state,
        )
        if ok:
            node = self.graph.get_node(goal_id)
            # Habit kept = positive outcome → task-style RPE (expected from
            # belief, actual 1.0).
            if node is not None:
                node.extras.setdefault("expected_success", 0.7)
                self._attribute_task_rpe(node, "complete")
            self._emit_event("intervention", {
                "intervention_kind": "outcome_complete",
                "urgency": 0.3,
                "loop_ts": float(self.loop.ts),
                "source": "outcome",
                "reason": "habit_instance",
                "goal_id": goal_id,
            })
        return ok

    def record_goal_violation(self, goal_id: int) -> bool:
        """Constraint goal violated («нарушил границу»). Increment violation
        + negative substrate delta + anti-attractor RPE + Layer 4 disrupt.
        """
        from process.goals import record_violation as _violation
        node = self.graph.get_node(goal_id)
        ok = _violation(self.graph, goal_id, substrate=self.substrate)
        if ok:
            if node is not None:
                node.extras.setdefault("expected_success", 0.7)
                self._attribute_task_rpe(node, "abandon")  # violation = neg outcome
            self._fire_outcome_miss_disruption(goal_id)
        return ok

    def _fire_outcome_miss_disruption(self, goal_id: int) -> None:
        """Layer 4 trigger: missed goal → exploration boost (perturb K),
        tagged source='outcome_miss' + goal_id.

        Per wave-paradigm.md § Layer 4 «exploration_drive += boost». The K
        perturbation IS the escape — the substrate then re-settles via its own
        dynamics. (The old counter_wave bias layer was dropped in the PE-cluster
        collapse; hub-reset + SDE inhibition gradient carry anti-attractor
        pressure now.)
        """
        ts = self.loop.ts
        # Exploration boost — perturb K coupling magnitude (Layer 4 spec).
        self.substrate.phase_dynamics.perturb_K(magnitude=0.2)
        self._emit_event("intervention", {
            "intervention_kind": "novelty",
            "urgency": 0.85,
            "loop_ts": float(ts),
            "source": "outcome_miss",
            "reason": "outcome_miss",
            "goal_id": goal_id,
        })
        # System 1 — Layer 4 outcome-driven exploration boost (automatic).
        self._record_s1("outcome_miss:novelty")

    # ── Task capacity (Phase 3e) ─────────────────────────────────────────

    def _capacity_pressure(self) -> dict[str, float]:
        """Live per-contour capacity pressure — `capacity_pressure`
        projection fed substrate's posteriors + HRV coherence + cognition
        pressure (user-initiated S2 rolling window + goals/tasks carry-
        over projection — replaces retired focus_residue scalar).

        cogload contour combines:
          - cognition_load.system2_pressure (rolling LLM-window load)
          - goals_carry_over (recently-completed work's cogload, time-
            weighted decay) — pure projection over realized_cost records.
        Whichever is higher drives the gate.
        """
        import time as _time
        from process.goals import goals_carry_over
        hrv = self._latest_hrv()
        s2 = self.cognition_load.system2_pressure(self.loop.ts)
        # done_ts на goal/task is wall-clock (datetime.now ISO) — carry-over
        # must compare against wall-clock now. loop.ts is simulation time.
        carry = goals_carry_over(self.graph, now_ts=_time.time())
        cogload_input = max(s2, carry)
        return capacity_pressure(
            self.substrate.posteriors,
            hrv_coherence=hrv.get("hrv_coherence"),
            cognition_pressure=cogload_input,
        )

    def _smoothed_named_state_proximities(self) -> dict[str, float]:
        """EMA-smoothed `named_state_proximities` (pre-work step 1). Falls
        back к the live softmax when the EMA buffer is empty (cold start /
        post-reset). Rounded к 4 decimals to match the live projection."""
        ema = self._named_state_prox_ema
        if not ema:
            return named_state_proximities(self.loop.state)
        return {k: round(float(v), 4) for k, v in ema.items()}

    def _smoothed_named_state(self) -> str:
        """`argmax` over the EMA proximities — smoothed `named_state` label
        for UI surfaces. Cold start → falls back к live `named_state`.

        N-consecutive-ticks hysteresis (same pattern как `sync_regime_
        watcher`): new candidate must be argmax для NAMED_STATE_
        HYSTERESIS_TICKS consecutive ticks before label commits. Kills
        cold-start flicker когда substrate sits at chem-centroid между
        near-equidistant anchors. Without commit pressure, label holds
        regardless of slow EMA proximity drift.
        """
        from process.projection_smoothing import NAMED_STATE_HYSTERESIS_TICKS
        ema = self._named_state_prox_ema
        if not ema:
            return named_state(self.loop.state)
        candidate = max(ema, key=ema.get)
        previous = self._last_smoothed_named_state
        if previous is None:
            self._last_smoothed_named_state = candidate
            self._named_state_pending = candidate
            self._named_state_pending_ticks = 0
            return candidate
        if candidate == previous:
            # Reset pending counter when raw argmax returns к committed.
            self._named_state_pending = None
            self._named_state_pending_ticks = 0
            return previous
        # Different from committed — accumulate pending hysteresis.
        if candidate != self._named_state_pending:
            self._named_state_pending = candidate
            self._named_state_pending_ticks = 1
            return previous
        self._named_state_pending_ticks += 1
        if self._named_state_pending_ticks >= NAMED_STATE_HYSTERESIS_TICKS:
            self._last_smoothed_named_state = candidate
            self._named_state_pending = None
            self._named_state_pending_ticks = 0
            return candidate
        return previous

    def _smoothed_capacity_pressure(self) -> dict[str, float]:
        """EMA-smoothed `capacity_pressure` (pre-work step 3). Falls back
        к the live computation when the EMA buffer is empty."""
        ema = self._capacity_pressure_ema
        if not ema:
            return self._capacity_pressure()
        return {k: round(float(v), 4) for k, v in ema.items()}

    def task_capacity_check(self, goal_id: int) -> dict[str, Any]:
        """Can the substrate take on this task right now?

        Projects the goal's static Power cost (`estimate_task_cost`) against
        live per-contour `capacity_pressure`, gated by the current
        `sync_regime` (PROTECT → stricter headroom). Plus substrate-aware
        match readouts ported от V1 `task_state_match.py` (2026-05-15):
        cognitive_strain_warning + state_bucket — pre-start UX signal.

        Returns `{ok, blocking_contour, cost, pressure, sync_regime,
        strain, bucket}`, or `{ok: False, error}` when `goal_id` is not a
        goal node.
        """
        from process.task_match import (
            cognitive_strain_warning,
            state_bucket,
        )
        from process.capacity_policy import get_policy
        from process.task_power import can_take_task, estimate_task_cost
        node = self.graph.get_node(goal_id)
        if node is None or node.type != "goal":
            return {"ok": False, "error": "not a goal node"}
        cost = estimate_task_cost(node)
        # Smoothed projections — UX-stable goal-card pressure / strain chip.
        pressure = self._smoothed_capacity_pressure()
        headroom = float(get_policy(self.loop.state)["headroom_factor"])
        ok, blocking = can_take_task(cost, pressure, headroom)
        ns_prox = self._smoothed_named_state_proximities()
        strain = cognitive_strain_warning(cost, pressure, ns_prox)
        bucket = state_bucket(pressure)
        return {
            "ok": ok,
            "blocking_contour": blocking,
            "cost": cost,
            "pressure": pressure,
            "sync_regime": self._current_sync_regime(),
            "strain": strain,
            "bucket": bucket,
        }

    # ── Tasks (V1 goal/task port — Chunk 3) ──────────────────────────────

    def complete_task(self, task_id: int) -> bool:
        """User confirmed task done. Four things land:
          - realized_cost recorded on the node (process.tasks)
          - per-category calibration absorbed (Chunk 5c)
          - 4F attribution if substrate under stress (Chunk 5e — fight)
          - SSE intervention event emitted
        """
        from process.tasks import complete_task as _complete, get_task
        ok = _complete(
            self.graph, task_id,
            substrate=self.substrate, state=self.loop.state,
        )
        if ok:
            node = get_task(self.graph, task_id)
            self._absorb_task_calibration(node)
            self._attribute_4f("complete", task_id)
            self._attribute_task_rpe(node, "complete")
            try:
                self.daily_chem_log.record_completion()
            except Exception:
                pass
            self._emit_event("intervention", {
                "intervention_kind": "outcome_complete",
                "urgency": 0.4,
                "loop_ts": float(self.loop.ts),
                "source": "outcome",
                "reason": "task_complete",
                "task_id": task_id,
            })
        return ok

    def abandon_task(self, task_id: int, reason: str | None = None) -> bool:
        """User abandoned task. Calibration absorb skipped (abandon = «не
        подходит» signal, not «дольше чем ожидал»). 4F attribution fires
        if substrate under stress (Chunk 5e — flight pattern).
        """
        from process.tasks import abandon_task as _abandon, get_task
        ok = _abandon(
            self.graph, task_id, reason=reason, substrate=self.substrate,
        )
        if ok:
            self._attribute_4f("abandon", task_id)
            # Abandon = actual 0.0 vs expected 0.7 → strong negative RPE,
            # substrate's biology learns «избегать» через anti-attractor.
            node = get_task(self.graph, task_id)
            self._attribute_task_rpe(node, "abandon")
        return ok

    def touch_task(self, task_id: int) -> bool:
        """User paused task с touched_today flag. If the task was ALREADY
        touched_today before this call (repeat pause без progress) AND
        substrate under stress → 4F freeze attribution. Otherwise no-op
        beyond the lifecycle state change.
        """
        from process.tasks import get_task, touch_task as _touch
        node = get_task(self.graph, task_id)
        was_touched = bool(node and node.extras.get("touched_today"))
        ok = _touch(self.graph, task_id)
        if ok and was_touched:
            # Second touch без progress between → freeze pattern.
            self._attribute_4f("touch_no_progress", task_id)
        return ok

    # Stress signal threshold — when sum of overload + burnout proximities
    # crosses this, the substrate is in а stressed config + task outcomes
    # get tagged как fight/flight/freeze patterns. 0.4 ≈ half-overload OR
    # half-burnout (loose enough к catch real distress, tight enough so
    # green/yellow operating doesn't trigger).
    _4F_STRESS_THRESHOLD = 0.4

    def _attribute_task_rpe(
        self, node: "Any", outcome: str,
    ) -> float | None:
        """Multi-source RPE — task outcome feeds the same hybrid_think
        machinery (Chunk 6).

        outcome ∈ {"complete", "abandon"}. Computes:
            expected = node.extras.get("expected_success", 0.7)
            actual   = 1.0 if completed by deadline (or no deadline)
                       0.5 if completed late
                       0.0 if abandoned
            rpe = actual − expected

        Negative RPE drives substrate's biology через existing primitives
        (same as cognitive_engine.hybrid_think) — paradigm-pure:
          - posteriors[axis].absorb(state.chem[i]) per axis → anti-attractor
            pushes chem AWAY от failed configuration next time similar task.
            No magic numbers; kernel-bank saturation handles weight.
          - substrate.negative_rpe_streak counter ramps. ≥3 → frustrated
            event fires for UI surfacing.
          - introspection.maybe_reflect_on_outcome fires single LLM call
            writing meta_reflection graph node (substrate's «what I'd do
            differently» memory — retrieved through standard RAG next time).

        Positive RPE = no action — Hebbian couplings (per-tick) already
        reinforce the successful state pattern structurally.

        Returns the RPE value or None if node missing.
        """
        if node is None:
            return None
        import time as _time
        expected = float(node.extras.get("expected_success", 0.7))
        if outcome == "abandon":
            actual = 0.0
        else:
            deadline = node.extras.get("deadline_ts")
            if deadline is None:
                actual = 1.0
            else:
                try:
                    actual = 1.0 if _time.time() <= float(deadline) else 0.5
                except (TypeError, ValueError):
                    actual = 1.0
        rpe = actual - expected

        # Agency — task outcome is an action→outcome signal too: did my
        # predicted success materialize? Feeds the felt-sense agency axis
        # (effective ↔ helpless), same sparse channel as the dialog reply.
        self.loop._pending_felt_agency = rpe

        # NE bump on task surprise — large |RPE| triggers LocusCoeruleus
        # hub-волна (network reset on prediction mismatch, either polarity).
        if abs(rpe) >= 0.05:
            try:
                self.substrate.locus_coeruleus.trigger(
                    self.loop.state.chem, abs(rpe),
                    gain=self.task_rpe_ne_gain,
                    source="task", ts=self.loop.ts,
                )
            except Exception:
                pass

        if rpe <= -0.05:
            from core.state_vector import CHEM_AXES
            state = self.loop.state
            for i, axis in enumerate(CHEM_AXES):
                p = self.substrate.posteriors.get(axis)
                if p is None:
                    continue
                try:
                    p.absorb(float(state.chem[i]))
                except Exception:
                    pass
            if hasattr(self.substrate, "negative_rpe_streak"):
                self.substrate.negative_rpe_streak += 1
            streak = getattr(self.substrate, "negative_rpe_streak", 0)
            if streak >= 3:
                try:
                    self._emit_event("substrate_frustrated", {
                        "streak": streak,
                        "last_rpe": round(rpe, 4),
                        "source": "task_outcome",
                        "suggestion": (
                            "Серотонин падает — несколько task outcomes "
                            "ниже ожидаемого подряд. Пересмотри scope или "
                            "уменьши volume."
                        ),
                    })
                except Exception:
                    pass
                # F4 (audit 2026-05-28): substrate notices its own meta-error
                # — 3+ negative RPE outcomes in a row — through the SAME hub
                # mechanism as per-event RPE. Closes meta-loop: substrate's
                # own frustration becomes a NE bump → hub-волна → reset of
                # the failing pattern. Without this, frustration only fires
                # SSE for user; substrate keeps grinding с same chem config.
                try:
                    self.substrate.locus_coeruleus.trigger(
                        self.loop.state.chem, abs(rpe),
                        gain=self.task_rpe_ne_gain,
                        source="frustration_streak", ts=self.loop.ts,
                    )
                except Exception:
                    pass
            try:
                from process.introspection import maybe_reflect_on_outcome
                maybe_reflect_on_outcome(
                    self,
                    query=(node.text or "")[:200],
                    mode_id=f"task_{outcome}",
                    rpe=rpe,
                    final_confidence=actual,
                )
            except Exception:
                pass
        elif rpe > 0.05 and hasattr(self.substrate, "negative_rpe_streak"):
            self.substrate.negative_rpe_streak = 0

        try:
            self._emit_event("intervention", {
                "intervention_kind": "task_rpe",
                "urgency": 0.3,
                "loop_ts": float(self.loop.ts),
                "source": "outcome",
                "reason": f"task_{outcome}",
                "task_id": getattr(node, "id", None),
                "rpe": round(rpe, 4),
                "expected": expected,
                "actual": actual,
            })
        except Exception:
            pass
        return rpe

    def _4f_under_stress(self) -> tuple[bool, float, str | None]:
        """Returns (is_stressed, severity, dominant_named_state). Stress =
        named_state proximity к overload OR burnout above threshold.

        (Dropped the `sync_regime ∈ {PROTECT,REST}` arm: PROTECT just re-derives
        overload/burnout from named_state — the proximity check already catches
        it — and REST meant «quietly resting», which is the opposite of stressed.)"""
        try:
            prox = self._smoothed_named_state_proximities()
        except Exception:
            prox = {}
        overload = float(prox.get("overload", 0.0))
        burnout = float(prox.get("burnout", 0.0))
        severity = max(overload, burnout)
        stressed = severity >= self._4F_STRESS_THRESHOLD
        dominant = (
            "burnout" if burnout >= overload and burnout > 0 else
            "overload" if overload > 0 else None
        )
        return stressed, severity, dominant

    def _attribute_4f(self, action: str, task_id: int) -> str | None:
        """Tag а task outcome action with the appropriate 4F response if
        the substrate is under stress.

          action="complete"           under stress → "fight"  (push through)
          action="abandon"            under stress → "flight" (escape)
          action="touch_no_progress"  under stress → "freeze" (return without progress)

        flight + freeze trigger valence anti-attractor absorb — substrate
        learns «when stressed AND that pattern fires, avoid similar config».
        fight = positive outcome under load → Hebbian (от complete_task) и
        action_log entry alone reinforce structurally; no extra push.

        Action_log gets а tagged entry с current phase signature regardless.
        SSE intervention event emitted для UI surfacing. Returns the 4F
        label (fight/flight/freeze) or None if not stressed.
        """
        stressed, severity, dominant = self._4f_under_stress()
        if not stressed:
            return None
        label_map = {
            "complete": "fight",
            "abandon": "flight",
            "touch_no_progress": "freeze",
        }
        label = label_map.get(action)
        if label is None:
            return None

        # action_log entry — phase signature stamps the moment.
        try:
            phases = self.substrate.timewaves.phases() if hasattr(
                self.substrate, "timewaves",
            ) else None
            self.action_log.record(
                tick=self.loop.tick_count,
                ts=self.loop.ts,
                action=f"4f_{label}",
                phase_signature=phases,
                sync_regime=self._current_sync_regime(),
                pattern_health=float(
                    getattr(self, "_last_pattern_health", 1.0)
                ),
            )
        except Exception:
            pass

        # Anti-attractor absorb on flight/freeze — substrate's valence
        # posterior pulls AWAY от current chem state when stress + give-up
        # co-occur. No magic chem number — biology-emergent via existing
        # kernel-bank.
        if label in ("flight", "freeze"):
            try:
                valence_p = self.substrate.posteriors.get("valence")
                if valence_p is not None:
                    # Pull valence target to 0.3 (low — substrate notes
                    # «this config preceded retreat»). The kernel bank
                    # accumulates these — repeated flight/freeze в similar
                    # config strengthens the avoidance.
                    valence_p.absorb(0.3)
            except Exception:
                pass

        # SSE event for UI — companion notes the pattern, doesn't ping user.
        try:
            self._emit_event("intervention", {
                "intervention_kind": "4f_attribution",
                "urgency": 0.3,
                "loop_ts": float(self.loop.ts),
                "source": "4f",
                "reason": f"4f_{label}",
                "task_id": task_id,
                "severity": severity,
                "dominant": dominant,
            })
        except Exception:
            pass
        return label

    def _absorb_task_calibration(self, node: "Any") -> None:
        """Feed per-category posteriors после а completion event.

        Three signals:
          - estimation_ratio = (accumulated_minutes / base_minutes), absorbed
            if both > 0. Welford log-space accumulator.
          - contours = realized_cost vector normalized к distribution,
            absorbed via EMA. Skipped if all-zero (unestimated task).
          - overrun_rate per (category, bucket), where bucket = current
            peak-pressure band от task_match.state_bucket. EMA toward
            True if ratio ≥ OVERRUN_RATIO.

        No-op if node missing or calibration unavailable (defensive).
        """
        if node is None:
            return
        cal = getattr(self, "category_calibration", None)
        if cal is None:
            return
        from core.category_calibration import overrun_from_ratio
        from process.task_match import state_bucket
        cat = node.extras.get("category")

        # Estimation ratio + overrun — both need actual + estimated minutes.
        accum_sec = float(node.extras.get("accumulated_seconds") or 0.0)
        base_min_raw = node.extras.get("base_minutes")
        ratio: float | None = None
        if accum_sec > 0.0 and base_min_raw is not None:
            try:
                base_min = float(base_min_raw)
                if base_min > 0:
                    ratio = (accum_sec / 60.0) / base_min
            except (TypeError, ValueError):
                ratio = None
        if ratio is not None and ratio > 0:
            cal.absorb_estimation_ratio(cat, ratio)
            # Overrun keyed by current capacity bucket (substrate's load
            # at completion time — overrun-prone slots emerge naturally).
            try:
                pressure = self._smoothed_capacity_pressure()
                bucket = state_bucket(pressure)
            except Exception:
                bucket = None
            cal.absorb_overrun(cat, bucket, overrun_from_ratio(ratio))

        # Contour distribution — normalize realized_cost к а distribution.
        rc = node.extras.get("realized_cost")
        if isinstance(rc, dict):
            cal.absorb_contours(cat, rc)

        # Per-category readiness (paradigm decision #4) — absorb current
        # chem state as «substrate was ready для this cat» evidence.
        # Canonical-cats only (formula must exist) — skip silently otherwise.
        readiness = getattr(self, "category_readiness", None)
        if readiness is not None and cat is not None:
            try:
                readiness.absorb(cat, self.loop.state.chem)
            except Exception:
                pass

    def task_capacity_check_for_task(self, task_id: int) -> dict[str, Any]:
        """Capacity verdict для a task node — same shape as
        `task_capacity_check` (goal), но gated by task.type. Tasks without
        Power inputs return `ok: True, unestimated: True` so UI знает чтобы
        prompt estimate.

        Surfaces `effective_minutes` (Chunk 5d) когда task has base_minutes
        — fatigue multiplier × per-category mean_ratio.
        """
        from process.task_match import (
            cognitive_strain_warning,
            effective_duration_minutes,
            state_bucket,
        )
        from process.capacity_policy import get_policy
        from process.task_power import can_take_task, estimate_task_cost
        node = self.graph.get_node(task_id)
        if node is None or node.type != "task":
            return {"ok": False, "error": "not a task node"}
        if "V" not in node.extras:
            return {"ok": True, "unestimated": True}
        cost = estimate_task_cost(node)
        pressure = self._smoothed_capacity_pressure()
        headroom = float(get_policy(self.loop.state)["headroom_factor"])
        ok, blocking = can_take_task(cost, pressure, headroom)
        ns_prox = self._smoothed_named_state_proximities()
        strain = cognitive_strain_warning(cost, pressure, ns_prox)
        bucket = state_bucket(pressure)
        # effective_minutes уважает per-cat estimation ratio (Chunk 5d).
        category = node.extras.get("category")
        ratio_mean: float | None = None
        cal = getattr(self, "category_calibration", None)
        if cal is not None and category is not None:
            stats = cal.estimation_ratio_stats(category)
            if stats is not None:
                ratio_mean = float(stats["mean_ratio"])
        eff_min = effective_duration_minutes(
            node.extras.get("base_minutes"),
            cost, pressure, ns_prox,
            category_ratio_mean=ratio_mean,
        )
        # Per-category readiness (paradigm decision #4) — substrate's
        # «am I в right chem state для this cat?». Falls back к 0 for
        # non-canonical / missing category.
        readiness_val: float | None = None
        readiness = getattr(self, "category_readiness", None)
        if readiness is not None and category is not None:
            try:
                readiness_val = readiness.readiness(category, self.loop.state.chem)
            except Exception:
                readiness_val = None
        return {
            "ok": ok,
            "blocking_contour": blocking,
            "cost": cost,
            "pressure": pressure,
            "sync_regime": regime,
            "strain": strain,
            "bucket": bucket,
            "effective_minutes": eff_min,
            "category_ratio_mean": ratio_mean,
            "category_readiness": readiness_val,
        }

    def _task_complexity_bias(self) -> dict[str, float]:
        """Per-category multiplier for daily-selection complexity gate.

        Two sources compose:
          - `category_recovery_load` (Chunk 5a) — recently-completed categories
            get bonus → их tasks fall below gate first.
          - `CategoryCalibration.overrun_rate` (Chunk 5d) — categories with
            high historical overrun under the CURRENT bucket get additional
            bonus → «under high-pressure these usually take longer» learning.

        Returns `{category: 1.0 + recovery_w + overrun_bonus}`. Categories
        unseen by both sources default к 1.0 в caller.
        """
        import time as _time
        from process.task_match import state_bucket
        from process.tasks import category_recovery_load
        load = category_recovery_load(self.graph, now_ts=_time.time())
        bias = {cat: 1.0 + w for cat, w in load.items()}
        cal = getattr(self, "category_calibration", None)
        if cal is not None:
            try:
                bucket = state_bucket(self._smoothed_capacity_pressure())
            except Exception:
                bucket = None
            if bucket is not None:
                # Overrun rate ∈ [0, 1] → bonus up к +0.5 of complexity gate.
                # Compounds с recovery_load.
                for (cat, b), rate in cal.overrun.items():
                    if b != bucket:
                        continue
                    bias[cat] = bias.get(cat, 1.0) + 0.5 * float(rate)
        return bias

    def suggest_task_power(
        self, text: str, category: str | None = None,
    ) -> dict[str, Any]:
        """LLM-classified Power inputs (V/U + covers/violates) for an add-task
        UI flow. interest + contours fall back на substrate posteriors /
        median-person prior (Chunk 5 surfaces real per-category posteriors).

        Returns `{ok, V?, U?, reason?, covers?, violates?, interest, contours,
        llm_ok}`. Best-effort — LLM unreachable returns the substrate /
        prior fallback without V/U fields.
        """
        from process.llm_task_power import classify_power_inputs
        from process.goals import list_goals
        from process.task_power import DEFAULT_CONTOURS, DEFAULT_INTEREST

        # Collect active goals — slim payload для LLM prompt.
        open_goals: list[dict] = []
        try:
            for g in list_goals(self.graph, status="active", limit=50):
                open_goals.append({
                    "id": g.id,
                    "text": g.text,
                })
        except Exception:
            pass

        llm = classify_power_inputs(
            self, text, category=category,
            goals=open_goals or None,
        )

        # interest stays median-prior (no per-cat interest namespace —
        # SuppressionPosterior valence kernel already learns from
        # chat_feedback / goals для overall mood, не per-cat motivation).
        interest_val = DEFAULT_INTEREST
        # contours — per-cat EMA от CategoryCalibration (Chunk 5d); falls
        # back к median-person prior когда the category has no completions.
        cal = getattr(self, "category_calibration", None)
        if cal is not None and category is not None:
            contours = cal.contour_distribution(category, prior=DEFAULT_CONTOURS)
        else:
            contours = dict(DEFAULT_CONTOURS)

        out: dict[str, Any] = {
            "ok": True,
            "interest": interest_val,
            "contours": contours,
            "llm_ok": llm is not None,
        }
        # Per-cat estimation calibration hint (если known) — UI surfaces
        # «обычно у тебя X-задачи занимают 1.3× оценки».
        if cal is not None and category is not None:
            stats = cal.estimation_ratio_stats(category)
            if stats is not None:
                out["estimation_ratio_mean"] = stats["mean_ratio"]
                out["estimation_ratio_count"] = stats["count"]
        if llm is not None:
            out["V"] = llm["V"]
            out["U"] = llm["U"]
            if llm.get("reason"):
                out["reason"] = llm["reason"]
            if "covers" in llm:
                out["covers"] = llm["covers"]
            if "violates" in llm:
                out["violates"] = llm["violates"]
        return out

    def morning_briefing(self) -> dict[str, Any]:
        """Regime-driven morning briefing (Phase 3f) — which active goals
        to surface, shaped by the substrate's current state. The regime +
        dominant_loop set the posture; `capacity_pressure` gates each goal.
        Returns `{text, regime, skip, tasks}`."""
        from process.briefings import render_briefing, select_tasks_for_briefing
        from process.goals import list_goals
        selection = select_tasks_for_briefing(
            list_goals(self.graph, status="active"),
            self.loop.state,
            self._smoothed_capacity_pressure(),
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
        # Substrate's autonomic thoughts enter wave-memory too — recallable
        # by felt-context, не only by semantic cosine.
        self._ingest_autonomic_to_wave(new_ids, source="scout_seed")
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
        self._ingest_autonomic_to_wave(new_ids, source="pump_thought")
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
        # V1 dashboard «Last consolidation» — surface timestamp + summary
        self._last_collapse_ts = float(self.loop.ts)
        self._last_collapse_summary = {
            "new_synth_count": len(new_ids),
            "threshold": float(threshold),
            "min_cluster_size": int(min_cluster_size),
        }
        return new_ids

    def think(
        self, query: str, max_iter: int = 50,
        mode_id: str | None = None, args: dict | None = None,
    ) -> dict:
        """Cognitive Engine — run a query through the convergence orchestrator.

        V1's «пока не сойдётся» loop: observe the substrate (judge) → pick
        the weakest node → route к a thought_tool → execute → converge. Each
        iteration emits a `think_iteration` SSE event («рождение мысли»
        visible); a `think_complete` event fires at the end. The substrate's
        thought_tools degrade gracefully when the LLM is unavailable (the
        loop then just hits max_iter), so this mirrors scout/pump — no
        explicit _llm_active() gate. См. process/cognitive_engine.py.

        `mode_id` + `args` — V1-port mode dispatch (`process/modes.py`).
        When supplied: seed shape от `seed_thought(mode, args)`, finalize
        strategy от mode descriptor. None → legacy single-query path.
        """
        from process.cognitive_engine import hybrid_think
        self._mark_origin("user_input")
        # System 2 — deliberate multi-iteration LLM-mediated reasoning
        self._record_s2("cognitive_engine")
        self._record_action("think")
        # Capacity policy caps the deliberate-LLM budget по substrate's
        # continuous chem state — defensive states shrink the loop naturally.
        effective_max_iter = policy_max_iter(self.loop.state, max_iter)
        result = hybrid_think(
            self, query, max_iter=effective_max_iter,
            on_iteration=lambda entry: self._emit_event(
                "think_iteration", entry,
            ),
            # User's explicit research request — bypass autonomic budget gate.
            # Substrate's S2 tracking is для background probe rate-limit;
            # deliberate user-initiated think should run к its convergence.
            bypass_budget=True,
            mode_id=mode_id,
            args=args,
        )
        self._emit_event("think_complete", {
            "query": query,
            "mode": result.get("mode"),
            "final_text": result["final_text"],
            "iterations": result["iterations"],
            "stop_reason": result["stop_reason"],
            "rpe": result.get("rpe", 0.0),
            "final_confidence": result.get("final_confidence"),
        })
        return result

    # ── Idea cultivation (candidate J) ───────────────────────────────────

    # ── Candidate J — idea pool / cultivation ──────────────────────────
    # Logic lives в `process/idea_pool.py` (extracted 2026-05-15 per
    # logic audit (2026-05-15) finding F). Runtime keeps thin
    # delegates so existing API/tests work без изменения.

    def cultivate_idea(
        self,
        text: str | None = None,
        seed_id: int | None = None,
        max_iter: int = 20,
    ) -> dict:
        """Cultivate an idea — delegates к `process.idea_pool.cultivate`."""
        from process.idea_pool import cultivate
        return cultivate(self, text=text, seed_id=seed_id, max_iter=max_iter)

    def idea_pool(self, pending_only: bool = False) -> list[dict]:
        """List idea-pool seeds — delegates к `process.idea_pool.pool`."""
        from process.idea_pool import pool
        return pool(self, pending_only=pending_only)

    def _pick_pool_seed(self) -> int | None:
        """Oldest pending pool seed — delegates к `process.idea_pool.pick_seed`."""
        from process.idea_pool import pick_seed
        return pick_seed(self)

    def start_auto_tick(self, interval_seconds: float = 0.2) -> None:
        """Background tick daemon — delegates к `api.daemons.start_auto_tick`."""
        from api.daemons import start_auto_tick
        start_auto_tick(self, interval_seconds=interval_seconds)

    def stop_auto_tick(self) -> None:
        """Stop tick daemon — delegates к `api.daemons.stop_auto_tick`."""
        from api.daemons import stop_auto_tick
        stop_auto_tick(self)

    def pause_tick(self) -> None:
        from api.daemons import pause_tick
        pause_tick(self)

    def resume_tick(self) -> None:
        from api.daemons import resume_tick
        resume_tick(self)

    def auto_tick_status(self) -> dict:
        from api.daemons import auto_tick_status
        return auto_tick_status(self)

    def ingest_book(
        self, text: str, source: str = "book", max_sentences: int = 500,
        ticks_per_fragment: int = 1,
        hebbian_boost_lr: float = 0.005,
        node_type: str = "book_text",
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
            node_type: graph node type for the fragments. Default "book_text" (a
                KNOWN fork-source). Pass `analogy.SELF_CORPUS_NODE_TYPE` for the
                substrate's own physics corpus → excluded from `find_tuning_forks`
                (no physics→physics bridging) but still in RAG.

        Returns new graph node ids.
        """
        import numpy as _np

        from adapters.phase_text import PhaseTextAdapter, TEXT_PHASE_DIM
        from process.book_ingest import split_sentences
        from sensors.stream import SensorReading

        self._mark_origin("autonomous")
        sentences = split_sentences(text, max_sentences=max_sentences)
        if not sentences:
            return []

        # 8-d text encoding — wider semantic resolution than 3-d (raised от
        # body shape). 384-d → 8 phases via QR-orthonormal — Russian-Russian
        # poetry lines теперь различимы (раньше collapsed в 3-d cluster).
        adapter = PhaseTextAdapter(n_phases=TEXT_PHASE_DIM)
        new_ids: list[int] = []

        for idx, sentence in enumerate(sentences):
            # 1. Semantic memory node. node_type defaults to "book_text" (a KNOWN
            # fork-source); pass SELF_CORPUS_NODE_TYPE for the self-physics corpus so
            # is_known_node excludes it from the analogy forks (still RAG-retrievable).
            nid = self.text_encoder.to_graph_node(
                self.graph, sentence,
                node_type=node_type, topic="book", confidence=0.6,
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
        «hears» in PhaseMemory (raw resonance, no event-emission gate).

        These matches don't fire recall WaveEvents but indicate what
        patterns are passively resonating с the current phase configuration.
        Plus recent observer events + substrate interventions.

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

        Recent PE history = the substrate's own one-tick self-prediction RPE
        (main_loop._self_rpe_history: |actual chem − mean-reversion expectation|).
        Fast/slow EMA pair tracks system learning trend:
        - `pe_ema_fast` α=0.1 — recent (last ~10 ticks dominate)
        - `pe_ema_slow` α=0.01 — background (last ~100 ticks dominate)
        - `pe_ema_delta = fast - slow` — negative → improving (recently lower
          PE than baseline); positive → degrading.
        """
        F = total_inhibition(self.loop.state, self.substrate.posteriors)
        pe = list(self.loop._self_rpe_history)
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
        """User feedback on baddle_response — delegates к
        `process.chat_feedback.submit_feedback`."""
        from process.chat_feedback import submit_feedback
        return submit_feedback(self, node_id, rating, note)

    def _update_goal_mood_modulation(self) -> None:
        """Recompute valence bias modulation as a COUPLING to measured primitives:
        valence drags ∝ `goal_pressure` (the one backlog-load primitive) and dips
        ∝ user-neglect (`understimulation_offset`). No summed per-condition magic
        deltas — completion relief emerges as the load drops. «baddle просел из-за
        тебя» stays mechanical, not narrative. Writes к
        substrate.valence_bias_modulation; main_loop reads on next step_valence."""
        import time as _time
        from process.goals import goal_pressure, GOAL_PRESSURE_GAIN
        from process.self_goals import understimulation_offset
        try:
            mod = -GOAL_PRESSURE_GAIN * goal_pressure(self.graph, now_ts=_time.time())
            mod += understimulation_offset(self)
            self.substrate.valence_bias_modulation = mod
        except Exception:
            self.substrate.valence_bias_modulation = 0.0

    def _sample_daily_chem(self) -> None:
        """Snapshot current chem axes / energy / valence / balance к daily
        ringbuffer (Chunk 12). Called every Nth tick. Rollover automatic."""
        from core.projections import balance as balance_fn
        state = self.loop.state
        self.daily_chem_log.record_sample(
            chem=state.chem,
            energy=float(getattr(self.substrate, "energy", 0.5)),
            valence=float(getattr(self.substrate, "valence", 0.0)),
            balance=float(balance_fn(state)),
        )
        # Same sample seeds the self-goal drive baselines (self-normalization).
        self._drive_history.append((
            float(getattr(self.substrate, "valence", 0.0)),
            float(getattr(self.substrate, "energy", 0.5)),
        ))

    def _mark_user_activity(self) -> None:
        """Update wall-clock ts of last user interaction. Welcome-back delta
        (Chunk 10c) reads this to surface absence summary в state_prefix.
        Fired от chat + activity endpoints."""
        import time as _time
        self._last_user_activity_ts = _time.time()

    # ── Chat session threading (Phase 3d) ────────────────────────────────

    def session_indices(self, session_id: str) -> list[int]:
        """Chat-turn node ids accumulated for a session — the resume handle
        the client persists and passes back as `prev_session_indices`."""
        return list(self._active_sessions.get(session_id, []))

    def chat(
        self,
        text: str,
        wave_only: bool = False,
        session_id: str | None = None,
        prev_session_indices: list[int] | None = None,
        prefer_chat: bool = False,
        history_override: list[dict] | None = None,
        focus_thread: bool = False,
    ) -> tuple[str, dict, int, list[str], list[dict]]:
        """Chat round — delegates к `process.chat.execute`.

        Returns (response, state_snapshot, response_node_id,
        wave_resonance_lines, wave_resonance_items). Pipeline (V1-parity):
        wave-only → wave_proxy → LLM fallback. См. process.chat для detail.

        `prefer_chat=True` — UI told us «пользователь отменил mode-banner,
        хочет именно чат». Bypasses chat.py's auto mode-tool dispatch.
        """
        from process.chat import execute
        # Substrate absorbs user text → char_encoder grows over time
        if text:
            self.char_encoder.absorb(text)
            # User push = a force: surprise vs expectation rattles the chemistry
            # (perturb_chem ∝ surprise), then it resettles by its own dynamics.
            self._absorb_input_surprise(text)
        result = execute(
            self, text, wave_only=wave_only,
            session_id=session_id,
            prev_session_indices=prev_session_indices,
            prefer_chat=prefer_chat,
            history_override=history_override,
            focus_thread=focus_thread,
        )
        # Also absorb substrate's own response — both sides of dialogue feed
        # the basis. response = result[0].
        try:
            response_text = result[0]
            if isinstance(response_text, str) and response_text:
                self.char_encoder.absorb(response_text)
        except Exception:
            pass
        return result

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
        # Envelope carries BOTH clocks: `ts` wall-clock (live UI), `loop_ts`
        # substrate time (the views + cold-tier read this). Spread last so a
        # payload field never clobbers the envelope.
        evt = {**payload, "kind": kind, "ts": _time.time(),
               "loop_ts": float(self.loop.ts)}
        # Buffer EVERY emitted event for history — the change-log + emission
        # feed query this; SSE delivery below is transient (live subscribers
        # only). Bounded deque; oldest drop.
        try:
            self._emitted_events.append(evt)
        except Exception:
            pass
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

    def trajectory(self, limit: int = 100) -> list[dict]:
        """Return recent N tick history entries."""
        return list(self._tick_history)[-limit:]

    # ── Event-log views ──────────────────────────────────────────────────
    # `_emitted_events` is the single event store; these are READ-only views over
    # it (filter by kind + remap к the shape their consumers expect). No separate
    # buffers, no double-writes — one store, derived readers.
    @property
    def _recent_interventions(self) -> list:
        out: list[dict] = []
        for e in self._emitted_events:
            k = e.get("kind")
            if k == "intervention":
                out.append({
                    "ts": e.get("loop_ts", e.get("ts")),
                    "kind": e.get("intervention_kind", "intervention"),
                    "urgency": e.get("urgency"),
                    "source": e.get("source", ""),
                    "reason": e.get("reason"),
                })
            elif k == "converge":
                out.append({
                    "ts": e.get("loop_ts", e.get("ts")),
                    "kind": "converge",
                    "urgency": e.get("urgency", 0.0),
                    "source": e.get("source", "substrate"),
                    "reason": e.get("reason"),
                })
        return out

    @property
    def _recent_events(self) -> list:
        return [
            {
                "ts": e.get("loop_ts", e.get("ts")),
                "kind": e.get("event_kind", ""),
                "coherence": e.get("coherence"),
                "text": e.get("text", ""),
                "source": e.get("source", ""),
                "similarity": e.get("similarity"),
            }
            for e in self._emitted_events if e.get("kind") == "wave_event"
        ]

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

        c.6 paradigm correction: was derived от `StuckPatternDetector.
        pattern_health_score` (retired). Subtractive frame: «health» =
        coherence (waves locked) — high when substrate's rhythms phase-
        sync, low when dissonant. Empty buffer → 1.0 (neutral).
        """
        try:
            _coh_hist = self.substrate.wave_observer._coh_history
            if not _coh_hist:
                return 1.0
            return float(max(0.0, min(1.0, _coh_hist[-1])))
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
        """Substrate's current felt-context signature — 5-d body⊕affect.

        Delegates к `_state_phase_signature()`. Used для universal-address
        phase tagging on node creation (`phases_at_creation`), as default
        probe для `find_resonant`, and to stamp the substrate context на
        action_log entries — «what was the felt moment when this happened».

        History: was a 5-d slice of the «cortical_text» slot pre-todo-29
        (and after the phonemic switch, the slot reference (`CORTICAL_TEXT_
        SLOTS`) stopped existing — every call AttributeError'd silently,
        swallowed by callers' try/except. Action log stamping и universal-
        address tagging quietly broke until the gap E audit caught it).
        """
        return self._state_phase_signature()

    def _record_action(self, action: str) -> "ActionLogEntry | None":
        """Log one significant-tick action к the episodic ActionLog, returning
        the entry so a later outcome can be backfilled onto it (the agency
        loop — `_apply_dialog_feedback` stamps `outcome_rpe` when the reply
        resolves).

        Captures the substrate context (5-d felt phase signature от
        `_current_phase_signature`, sync_regime, pattern_health) at the moment
        the action fired — the felt-config that carries the outcome for the
        prospective brake's resonance lookup. Failures isolated — episodic
        logging must never break the tick chain.
        """
        try:
            return self.action_log.record(
                tick=self.loop.tick_count,
                ts=self.loop.ts,
                action=action,
                phase_signature=self._current_phase_signature(),
                sync_regime=self._current_sync_regime(),
                pattern_health=self._current_pattern_health(),
            )
        except Exception:
            return None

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

    def _latest_rr_buffer(self) -> list:
        """Raw RR intervals (ms) — the human's heart signal for the resonance
        analyzer. Prefers a connected Polar adapter; falls back to the HRV
        simulator buffer (the H10-free test driver)."""
        adapter = getattr(self, "_polar_adapter", None)
        if adapter is not None and getattr(adapter, "is_connected", False):
            buf = adapter.rr_buffer
            if buf:
                return list(buf)
        return list(getattr(self.hrv_sim, "_rr_buffer", []))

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

    def _precision_dict(self) -> dict:
        """Per-axis precision ∈ [0, 1] (narrow posterior CI = high) — the
        input the precision_map anchors weight against (Phase 3c).
        """
        return {
            name: posterior_confidence(p)
            for name, p in self.substrate.posteriors.items()
        }

    def _current_sync_regime(self) -> str:
        """sync_regime UI label derived live от smoothed named_state — no
        cached attribute, no SSE watcher. Inherits UI hysteresis от
        `_smoothed_named_state()` (already EMA + N-tick committed)."""
        from core.projections import sync_regime as _sync_regime_proj
        return _sync_regime_proj(
            self.loop.state,
            named_state_override=self._smoothed_named_state(),
        )

    def _stamp_substrate_context(self) -> dict:
        """Substrate stamp for graph auto-stamper (wired в ActionGraph.
        phase_stamper). Every new graph node gets this tag at creation —
        универсальный address space (phases_at_creation, phases_ts) +
        rich context (sync_regime, pattern_health).

        Per § Unifying principle move 2 (docs/paradigm.md): every
        artifact = core-sample of substrate **by construction**, not
        per-call-site tagging. WaveBridge.find_resonant + future
        queryable surfaces read these directly. Idempotent — graph
        invokes once per add_node.
        """
        out: dict = {
            "phases_ts": float(self.loop.ts),
            "sync_regime": str(self._current_sync_regime()),
            "pattern_health": float(self._current_pattern_health()),
        }
        try:
            import numpy as _np
            arr = _np.asarray(
                self._current_phase_signature(), dtype=float,
            )
            if arr.size > 0:
                out["phases_at_creation"] = [float(v) for v in arr]
        except Exception:
            pass
        return out

    def find_resonant(
        self,
        query_text: str | None = None,
        probe_phases: "np.ndarray | None" = None,
        top_k: int = 10,
        sources: list[str] | None = None,
        min_similarity: float = 0.0,
    ) -> list[dict]:
        """Cross-subsystem phase coherence query.

        If `probe_phases` provided — use directly. Else если `query_text`
        provided — encode → 21-d phonemic phases via PhoneticTextAdapter (text
        → IPA → cochlear). Otherwise fall back к current substrate's 5-d felt
        signature (`_current_phase_signature` → `_state_phase_signature`).

        Returns ranked list with cross-source items per WaveBridge contract.
        WaveBridge filters sources by matching shape — a probe matches only
        sources registered at the same dimension.
        """
        import numpy as _np
        if probe_phases is not None:
            probe = _np.asarray(probe_phases, dtype=float)
        elif query_text is not None and query_text.strip():
            try:
                # PhoneticTextAdapter.encode signature: (text,). text → IPA →
                # pseudo-audio → cochlear → 21-d phases. Same shape as the
                # cortical_resonator's phonemic slot so the probe can be
                # compared apples-to-apples с stored phase signatures.
                probe = self._cortical_text_adapter.encode(query_text)
            except Exception:
                probe = self._current_phase_signature()
        else:
            probe = self._current_phase_signature()
        return self.wave_bridge.find_resonant(
            probe_phases=probe, sources=sources, top_k=top_k,
            min_similarity=min_similarity,
        )

    def recall_audio(
        self,
        waveform: "np.ndarray",
        top_k: int = 5,
        min_similarity: float = 0.0,
    ) -> list[dict]:
        """Audio→audio recall — a heard sound surfaces the past sounds it resembles.

        Scans stored `source="audio"` phase_memory snaps via `_score_audio_snaps`
        (temporal sequence proximity when frames are present, else whole-signal
        envelope-weighted — the correct cochlear metric; phase_memory's
        `circular_similarity` is amplitude-blind and can't tell a whistle from a
        hum). Returns ranked matches WITH their felt context, so «I've heard this
        before» arrives with «how I felt then». Substrate-relative cutoff via the
        shared `adaptive_resonance_threshold`.
        """
        import numpy as _np
        from core.phase_memory import adaptive_resonance_threshold
        wf = _np.asarray(waveform)
        try:
            q = self._cortical_audio_adapter.encode_complex(wf)
        except Exception:
            return []
        if not _np.any(_np.abs(q) > 1e-9):
            return []
        try:
            qf = self._cortical_audio_adapter.encode_complex_framed(
                wf, n_frames=self._AUDIO_N_FRAMES)
        except Exception:
            qf = None
        candidates = self._score_audio_snaps(q, qf)
        if not candidates:
            return []
        sims = _np.array([s for s, _, _ in candidates], dtype=float)
        cutoff = adaptive_resonance_threshold(sims, hard_floor=float(min_similarity))
        hits = [t for t in candidates if t[0] >= cutoff]
        hits.sort(key=lambda x: x[0], reverse=True)
        out: list[dict] = []
        for sim, idx, snap in hits[:top_k]:
            ctx = snap.context or {}
            out.append({
                "similarity": float(sim),
                "kind": "heard_sound",
                "ts": float(snap.ts),
                "valence": ctx.get("valence"),
                "chem": ctx.get("chem"),
                "state_phases": ctx.get("state_phases"),
                "snapshot_idx": int(idx),
            })
        return out

    def resonant_at_time(
        self,
        week_offset_seconds: float | None = None,
        top_k: int = 10,
        min_similarity: float = 0.0,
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
        return nid

    # `discard_draft` / `pending_drafts` wrappers dropped 2026-05-15
    # (logic audit finding E). Callers use `memory.workspace.discard` +
    # `memory.workspace.pending_json` directly. `stage_draft` /
    # `commit_draft` wrappers stay — they add embedding + phase-tagging
    # which is Runtime concern.

    # ── § Emission feed — substrate's outward voice ─────────────────────
    # Logic lives в `process/emissions.py` (extracted 2026-05-15 per
    # logic audit (2026-05-15) finding D). Runtime keeps thin
    # delegates so existing API/tests work без изменения.

    def emissions(
        self,
        since_ts: float | None = None,
        limit: int = 20,
        salience_floor: float | None = None,
    ) -> list[dict[str, Any]]:
        """Unified view over what substrate emits unprompted —
        delegates к `process.emissions.collect`."""
        from process.emissions import collect
        return collect(
            self, since_ts=since_ts, limit=limit,
            salience_floor=salience_floor,
        )

    def _stage_observation_draft(self, obs: Any) -> int | None:
        """Stage a biological-antenna observation as a workspace draft —
        delegates к `process.emissions.stage_observation_draft`."""
        from process.emissions import stage_observation_draft
        return stage_observation_draft(self, obs)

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
            # Pass substrate's named_state proximities — «mood» informs tool
            # pick (state-affinity beyond keyword match). Keyword still
            # dominates when explicit user intent present.
            tool = pick_tool(
                text,
                proximities=self._smoothed_named_state_proximities(),
            )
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
        """JSON-safe state for UI display — delegates к
        `process.state_snapshot.snapshot` which walks the DOMAINS registry.
        Extracted 2026-05-15 per logic audit finding C.

        Shape preserved (flat dict) for back-compat. Future move: nested
        `{domain: {...}}` shape = metrics tree falls out (см. §
        Unifying principle).
        """
        from process.state_snapshot import snapshot
        return snapshot(self)


