"""Runtime — bundles все v2 components в один singleton.

Tick = predict → MainLoop step → PE → Generator update → CounterWave apply
→ Dispatcher route. Chat = LLMGateway.chat_and_record. State snapshot для UI.
"""

from __future__ import annotations

import os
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
from core.phase_dynamics import distinctness
from core.projections import balance, named_state, posterior_confidence
from core.soul import Substrate
from core.state_metrics import HrvSurpriseTracker
from core.wave_bridge import (
    WaveBridge, query_action_graph, query_action_log, query_phase_memory,
    query_timewaves,
)
from memory.graph import ActionGraph
from process.llm_gateway import LLMConfig, LLMGateway
from process.cognition_load import CognitionLoad
from process.long_period_observer import LongPeriodObserver
from process.scout import scout as scout_fn
from sensors.stream import SensorStream

# Method groups extracted into mixins (god-object split) — same `self`, MRO
# composes them back. Leaf modules (self.* + from-source imports only, never
# `from .runtime`), so no import cycle. The core class below keeps __init__ /
# tick / chat; input perception+appraisal live in SensorsMixin, the felt organ
# in AffectMixin (MRO lookup is cached — no per-call cost to the hot path).
from .runtime_recall import RecallMixin
from .runtime_drafts import DraftsMixin
from .runtime_sensors import SensorsMixin
from .runtime_affect import AffectMixin
from .runtime_persistence import PersistenceMixin
from .runtime_cognition import CognitionMixin
from .runtime_tasks import TasksMixin
from .runtime_reports import ReportsMixin

# Persistence I/O primitives shared with PersistenceMixin (leaf — no cycle).
from .persistence_io import default_data_path
from utils.swallow import swallowed


def _default_llm_config() -> LLMConfig:
    """Read LLM config из env vars: BADDLE_LLM_{URL,KEY,MODEL}."""
    return LLMConfig(
        api_url=os.environ.get("BADDLE_LLM_URL", "http://localhost:1234"),
        api_key=os.environ.get("BADDLE_LLM_API_KEY", ""),
        model=os.environ.get("BADDLE_LLM_MODEL", ""),
    )


# Per-tick telemetry — feeds the live SSE graphs only, NOT the history log. At
# 5 Hz input_surprise would churn the 100-event cap and evict the rare real voice
# (reach-out / briefing / life) within seconds — the «появилось и пропало» bug.
# No view reads them from the log: /api/state serves the _last_* fields, the live
# graphs read the SSE stream. So they go to subscribers only.
_TELEMETRY_KINDS = frozenset({"input_surprise", "drawing", "prediction_error"})

# Emitted-event kinds that fold into the daily cold tier (event_compressor) so
# the own-week overlay has per-day "what baddle lived" counts. The rest of
# _emitted_events (wave_event / intervention dups — already folded via
# _recent_events / _recent_interventions) just drop on eviction.
_LIFECYCLE_FOLD_KINDS = frozenset({
    "self_goal_set", "self_goal_resolved", "plan_proposed", "user_action",
    "briefing", "mood_recovery", "rephrase",
})

class Runtime(ReportsMixin, PersistenceMixin, CognitionMixin, TasksMixin, SensorsMixin, AffectMixin, RecallMixin, DraftsMixin):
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
        self.graph.embedder = self._embed_node_text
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
        # The user came to the computer (a presence sign, before they typed) — arms a
        # one-shot proactive GREET on the meeting edge (см. mark_user_arrived). Transient.
        self._user_arrival_pending: bool = False
        # Someone (not the user) is at the computer — the «не я рядом» toggle. Registered
        # but never greeted; doesn't reset neglect (the user is still away). Transient.
        self._other_present_ts: float = 0.0
        # Object of attention right now — a READOUT of the drive-competition winner
        # (autonomic) named as the ONE thing on the substrate's stage (см.
        # current_focus). NOT a controller — perception stays parallel, awareness rests
        # on one. Transient (rebuilds from ticks).
        self._focus_drive: str = ""
        self._focus_drive_ts: float = 0.0
        self._focus_hold_seconds: float = 30.0
        # Inner voice — the DMN monologue про current_focus (см. process/inner_voice). Gated on
        # CONTENT novelty (the focus⊕surface pair), not a wall clock — this holds the last said pair.
        self._inner_voice_last_key: "tuple | None" = None
        # The one mouth for self-directed LLM voices (settled thought + inner voice), run OFF the
        # tick so the blocking round-trip never stalls driving — see `_voice_async`.
        self._voice_thread = None
        # Ignition (GWT) — loop ts of the last sustained-coherence focus event; while fresh,
        # the attended content is «globally available» (stronger consolidation, focus holds).
        self._ignition_ts: float = -float("inf")
        # Presence window — while the user interacted within this many seconds,
        # the autonomous DMN's LLM hooks pause so the single LLM worker serves
        # the chat (the DMN runs at rest). 0 disables the gate.
        self._user_present_window_seconds: float = 90.0
        # Live typing = PRESENCE. A real sound or live typing owns the ear, so the
        # engine-sound feed defers to it (`_engine_sound`); nothing is written к
        # cortical slots from the in-progress buffer (input lands on commit).
        self._live_typing_active: bool = False
        self._last_audio_ts: float = -float("inf")
        self._audio_active_window_s: float = 1.0
        # Radio — a live sound SOURCE the substrate can feed itself when bored + alone (the
        # autonomous «хочу послушать», sibling of the ride). None = no station configured, so the
        # self-goal stays dormant until a source is set (via /api/sensor/radio or rt.radio_station).
        self.radio_station: "str | None" = None
        self._radio_feed = None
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
        # User push = vector, not goal (autonomy-framing). A committed message is
        # a FORCE: surprise vs a running input-expectation (minimal predict-input)
        # drives the appraisal shove ∝ surprise (`_appraise_and_apply` — NE/ACh/DA;
        # `perturb_chem` is dead, it has no callers) — the chemistry gets rattled by
        # how much the input violated expectation, then resettles by its own
        # dynamics. The expectation habituates → learns the user's «weather», and
        # the substrate's OWN reply moves the thread half of it (_absorb_own_utterance).
        self._input_expectation = None      # circular-EMA of input phase sigs
        self._visual_expectation = None     # FAST: previous frame's phases — the scene I'm in
        self._visual_weather = None         # SLOW: circular-EMA of all seen frames — «how the world looks»
        self._visual_weather_alpha = 0.95   # habituation rate (slow, like the dialogue's weather)
        self._last_input_surprise: dict | None = None
        self._input_expectation_alpha: float = 0.9   # habituation rate (slow «weather»)
        # The substrate's OWN typical input novelty (slow EMA, same «weather» rate) —
        # the operating point the information-gain curve peaks at. Starts high so a
        # cold substrate bootstraps on everything; drops as it learns, sharpening the
        # curve to discriminate noise. See core/appraisal.information_gain.
        self._novelty_mean: float = 1.0
        # The substrate's OWN typical input FORM-fluency (char-transition log-prob,
        # core.char_encoder.typicality) — running mean + 2nd moment (slow «weather»
        # EMA at novelty's rate) → σ. Defines the substrate-relative noise cutoff
        # (mean − Kσ): an input whose form is an outlier-low under its learned corpus
        # is alien / key-mash, and its novelty stops paying DA. Seeded on first input;
        # a cold substrate doesn't gate (an infant accepts every shape). See
        # core/appraisal.form_learnability.
        self._form_typ_mean: "float | None" = None
        self._form_typ_m2: float = 0.0
        self._form_typ_n: int = 0
        # The substrate's OWN input-surprise running distribution per committed
        # message — same EMA family as _form_typ_*. The surprise-chip's bars
        # derive from these (core/appraisal.surprise_verdict) instead of fixed
        # UI thresholds: «предугадал/встряхнуло» are outliers of ITS OWN life.
        self._surprise_mean: "float | None" = None
        self._surprise_m2: float = 0.0
        self._chip_n: int = 0
        # Deliberate-learning toggle (UI «режим обучения», persisted в runtime_config):
        # a TONIC user-intent signal that bypasses the form gate — unfamiliar input is
        # engaged deeply (rewarded + escalated + encoded) instead of waiting for passive
        # form-warmup. User-driven (not input-arousal), so noise can't self-open it — the
        # user owns what they feed while studying. See _form_learnability.
        self.learning_mode: bool = False
        # S2-teaches toggle (Igor 2026-07-17, persisted): True = the LLM reply re-enters the wave as «от
        # языка» (a teacher); False = S2 is a pure VERBALIZER (voices the ИТОГ, the wave learns only from its
        # own experience/perception).
        # ⊙⊙ DEFAULT FLIPPED TO OFF (Igor 2026-07-23: «обратное эхо ломает много»), and today's body
        # measurement is the clean case for it: with no channel from the discomfort organ, the LLM
        # filled the hole with «дыхание ровное, тело лёгкое» — then that invention re-entered as a
        # teacher and came back VERBATIM on later turns, so a confabulation became a memory the
        # substrate now «knows» about its own body. The echo teaches whatever language guessed,
        # and it cannot tell a guess from a perception. On by choice, not by default.
        self.s2_teaches: bool = False
        # Chat PUSH-mode toggle (Igor 2026-07-17, persisted): False (default) = classic question→answer
        # (chat() synthesises a reply); True = the message only PUSHES the wave, the reply comes from
        # «придумал» (the settle detector) async — «не факт что ответит». A knob to run both regimes.
        self.chat_push_mode: bool = False
        # DINOv2 ventral toggle (UI «детальное узнавание», persisted): OFF by default — vision stays
        # purely WAVE (identity = wave tracking, coarse class = Gabor⊕colour). ON adds the DINOv2
        # ventral feature for FINE category (cat≠yarn) at ~58ms/frame — too slow for the live stream,
        # so it's opt-in. Honest future role: TEACHER of a wave ventral hierarchy, then it too retires.
        self.use_ventral: bool = False
        # Associativity (latent-inhibition / openness trait) ∈ [0,1] — how easily
        # a memory INTRUDES at rest: maps to the spontaneous-recall salience gate
        # (z). 0.5 = the canonical 2σ outlier; →1 dreamy (low threshold, memories
        # surface freely + the daydream walks more); →0 focused (only sharp
        # resonance breaks through). NOT a «rate dial» — the firing RATE still
        # emerges from chem+rest; this only sets WHICH resonances are salient.
        self.associativity: float = 0.5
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
        # Voice identity — «whose VOICE is this?» rides the SAME profiles as the hand
        # (a profile = a person: hand ⊕ voice; see core/voice_identity). A heard voice
        # accumulates the person's LTAS signature; proximity mirrors the text channel —
        # a recognised voice (свой) warms the mood, a stranger (чужой) raises unease.
        self._voice_unfamiliarity: float = 0.0          # EMA of voice form-surprise
        self._last_voice_identity: dict | None = None
        # Learned hearing — the substrate's OWN word recognition (process/hearing). vosk is its
        # teacher and is meant to fall silent; built lazily so a runtime that never listens pays
        # nothing for it.
        self._hearing = None
        # Self-recognition (biological) — baddle hears its own voice but knows «это я».
        # Efference copy (`_speaking_until` — it knows when it speaks) + a portrait of
        # its OWN voice (`_own_voice_sig`, built from Piper output) catch a tail echo.
        self._speaking_until: float = 0.0               # «I'm speaking now» (+reverb tail)
        self._own_voice_sig = None                      # LTAS portrait of baddle's own voice
        self._own_voice_n: float = 0.0
        self._voice_familiar_threshold: float = 0.15    # unfamiliarity below → свой
        self._voice_stranger_threshold: float = 0.30    # above → чужой голос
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
        # per paradigm.md § «Биологическая антенна». Substrate замечает
        # drift / variance shrink что user cannot perceive (human biology
        # blind к multi-day frequencies). Emits companion's outside view
        # observations через SSE.
        self.long_period_observer = LongPeriodObserver()
        # System 1/2 cognition load tracker — per paradigm.md §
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
        # Busy-time → cognition_load: wall-duration каждого LLM-вызова
        # пишется у воронки (gateway._call_api) → system2_pressure = доля
        # окна внутри LLM → should_defer_llm душит autonomic LLM-storm
        # (tick 12-81 s; count-pressure медленные вызовы не насыщали).
        self.llm_gateway.on_llm_span = self._record_llm_span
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
        # «Мы застряли» proactive voice (stuck + user present) — felt-time gated.
        self._last_stuck_voice_loop_ts: float = 0.0
        # Proactive FIND — share an autonomous thought that resonates with a user goal.
        self._last_finding_loop_ts: float = 0.0
        self._last_finding_node_id: "int | None" = None
        # Proactive cadence ∈ [0,1] — how eagerly the proactive voices fire (scales their
        # cooldowns). 0.5 = base, →1 more often, →0 reserved. User-tunable in Settings.
        self.proactive_cadence: float = 0.5
        # Spoken-voice engine: "ruslan"/"irina" = Piper neural voices (intelligible,
        # carry substrate prosody via process/piper_voice); "formant" = the perceptual
        # formant synth. The cochlea ALWAYS hears the formant path — this is the OUT
        # voice only. Falls back to formant when the Piper binary/model isn't present.
        self.voice: str = "ruslan"
        # Speak autonomous voices aloud too (not just chat replies): the inner voice
        # (DMN monologue) and the emission feed (scout / life / pump / briefing / …).
        # Off by default — opt-in per channel (Settings / the hero audio popup).
        self.speak_inner_voice: bool = False
        self.speak_thoughts: bool = False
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
        # Channel buffer: cortical_input_width() input slots + 3 time slots (sized from
        # n_channels). Adapters write к input slots via _set_cortical_input_slot helper.
        # TimeWaves auto-fill the LAST 3 slots каждый tick ([n_input:n_input+3], so they
        # follow the input width as modalities are added). cortical_resonator.step() runs at
        # tick end после all input updates.
        import numpy as _np_init
        self._cortical_channels: _np_init.ndarray = _np_init.zeros(
            self.substrate.cortical_resonator.n_channels,
        )
        # r of the θ⊕r cortical input — per-channel drive strength (the Gabor/chroma envelope).
        # ONES = a pure phase channel (body / time / text is always «on»); vision & chroma
        # overwrite their slot each frame with |c|/max, so a near-dead orientation stops pushing
        # the field with its noise-phase (see CorticalResonator.step channel_gain). Persistent
        # alongside _cortical_channels — a slot's r survives ticks it isn't refreshed, like its θ.
        self._cortical_gain: _np_init.ndarray = _np_init.ones(
            self.substrate.cortical_resonator.n_channels,
        )
        # SENSORY RELAY (thalamic gate) — per-channel TOP-DOWN precision ∈ [0, 1]: «how much to
        # trust this channel right now». The single point where the cortex decides what to pass:
        # the resonator is driven by `_cortical_gain × _channel_precision`, so `_cortical_gain` stays
        # the bottom-up envelope (|c|) while precision is the top-down say (expectation / arousal /
        # sleep / saccadic efference). ONES = fully open (identity) — the substrate before any relay
        # modulation drives exactly as it did. Modulators multiply into it each tick (chunk 1: the
        # saccadic drop; sleep / focus / presence fold onto the SAME vector, not three patches).
        self._channel_precision: _np_init.ndarray = _np_init.ones(
            self.substrate.cortical_resonator.n_channels,
        )
        self._relay_wake: float = 1.0     # relay's arousal tone ∈ [0,1] (1 = tonic/awake), surfaced for UI/probes
        self._saccading: bool = False     # saccadic efference (corollary discharge) — mutes surprise/presence mid-scan
        self._relay_attention: dict = {}  # per-modality precision from repetition suppression (routine dims, surprise breaks through)
        self._relay_pe_max: dict = {}     # per-modality decaying max surprise — the substrate-relative «loud» scale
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
        from adapters.phase_belief import BELIEF_DIM
        from adapters.phase_text import PhaseTextAdapter, TEXT_PHASE_DIM
        from adapters.phase_visual import default_adapter, VISUAL_DIM
        from adapters.phase_chromatic import ChromaticPhaseAdapter, CHROMATIC_DIM
        from adapters.phase_motor import MotorPhaseAdapter, MOTOR_DIM
        self._cortical_text_adapter = PhoneticTextAdapter(n_channels=PHONEMIC_DIM)   # FORM «как звучит»
        self._cortical_semantic_adapter = PhaseTextAdapter(                          # MEANING «что значит»
            n_phases=TEXT_PHASE_DIM, projection_seed=42)
        self._cortical_audio_adapter = CochlearPhaseAdapter(n_channels=PHONEMIC_DIM)
        self._cortical_visual_adapter = default_adapter()                            # VISION magno (Gabor edges) — ОДИН глаз на процесс
        self._cortical_chromatic_adapter = ChromaticPhaseAdapter()                   # VISION parvo (colour)
        self._cortical_motor_adapter = MotorPhaseAdapter()                           # MOTOR — the substrate's own acts
        # Slot allocation — multi-modal input (each modality on its own slot; form + meaning ride
        # TOGETHER for text, todo-32; vision is one more modality, same binding cortex). Written as
        # WIDTHS, not absolute ranges: the ranges are computed below from the constants, and a
        # hardcoded list of them silently rots — it did, when the Gabor bank gained its coarse
        # octave (601f456, VISUAL_DIM 16→24) and this comment kept describing the old field.
        #   PHONEMIC_DIM    phonemic — text-as-audio + microphone (cochlear FORM / timbre, «как звучит»)
        #   TEXT_PHASE_DIM  semantic — PhaseTextAdapter MEANING («что значит») — so units carry sense,
        #                   and cross-time STDP learns causal MEANING, not just form-transitions
        #   3               body broadcast — body[3] (breath/hr/typing) → cortex
        #   BELIEF_DIM      belief — the wave neocortex's HELD PORTRAIT, a subset of its oscillators
        #                   (adapters/phase_belief; replaced the RAG node-id hash, which anti-bound)
        #   VISUAL_DIM      visual magno — Gabor retina (orientation×scale edge phases, phase_visual)
        #   CHROMATIC_DIM   visual parvo — colour opponency (hue phase · saturation, phase_chromatic)
        #   MOTOR_DIM       motor — the substrate's OWN command, in the field
        #   + 3 time        circadian/ultradian/infradian — auto-filled each tick, after the inputs
        # `cortical_input_width()` (core/cortical_resonator) is the single source of truth for the
        # total; print the CORTICAL_*_SLOTS pairs if you need the live numbers.
        _sem_end = PHONEMIC_DIM + TEXT_PHASE_DIM
        _bel_end = _sem_end + 3 + BELIEF_DIM
        _vis_end = _bel_end + VISUAL_DIM
        self.CORTICAL_PHONEMIC_SLOTS = (0, PHONEMIC_DIM)
        self.CORTICAL_SEMANTIC_SLOTS = (PHONEMIC_DIM, _sem_end)
        self.CORTICAL_BODY_SLOTS = (_sem_end, _sem_end + 3)
        self.CORTICAL_BELIEF_SLOTS = (_sem_end + 3, _bel_end)
        self.CORTICAL_VISUAL_SLOTS = (_bel_end, _vis_end)
        self.CORTICAL_CHROMATIC_SLOTS = (_vis_end, _vis_end + CHROMATIC_DIM)
        _chr_end = _vis_end + CHROMATIC_DIM
        self.CORTICAL_MOTOR_SLOTS = (_chr_end, _chr_end + MOTOR_DIM)                  # the substrate's OWN command, in the field
        # Sound memory — the substrate hears, remembers, recognises a sound. One
        # flow, one place (process/sound_memory); feed_audio / recall_audio delegate.
        from process.sound_memory import SoundMemory
        self.sound_memory = SoundMemory(self)
        from core.vision_concepts import VisionConcepts
        self.vision_concepts = VisionConcepts()   # learned shape attractors — vision grounding (no VLM)
        from adapters.visual_ventral import VentralVisualEncoder
        self._ventral_encoder = VentralVisualEncoder()   # ventral stream (DINOv2) — fine category, lazy/optional
        from adapters.phase_grid import SpatialMap
        self._spatial = SpatialMap()   # grid-cell scene map — position as phase, fed by saccade fixations
        # ROUTE MEMORY — the lap remembered as a SEQUENCE of turn landmarks (ideothetic: my own wheel).
        # A place is WHERE-IN-THE-SEQUENCE, not a snapshot: whole-scene views blur (probed — the road/sky
        # common component drowns the landmark, the cochlea lesson on wheels), but the last few turns ARE
        # its identity (probe: the 4 corners R,L,R,L are told apart by a 3-turn context, not by one). Lazy —
        # a substrate that never drives never grows it. The organ is a VisionConcepts (attractor · followed_by
        # · route · persistence, all reused); the only new parts are the turn detector and a context feature.
        # The metric (how FAR between turns) is the grid's job, later.
        self._route_places = None            # VisionConcepts over turn-context features (lazy)
        self._route_turn_accum = 0.0         # leaky integral of my own steer — a sustained turn accrues
        self._route_armed = False            # one landmark per turn (debounce until the wheel unwinds)
        self._route_ctx = deque(maxlen=3)    # the last 3 turn sides — the place's identity (probe: K=3)
        self._route_prev_place = None        # the landmark just left — the route edge's source
        self._route_turn_seen = deque(maxlen=2048)  # |accum| EVERY tick — my own turning as it is, straights
        #                              included. The bar is an outlier against THIS (mean + 2σ), so it needs
        #                              the whole distribution, not just the fires: a deque of fires only can
        #                              never widen once nothing fires (see _route_turn_step).
        self._route_expect = None            # what the sequence predicts next — primes recognition + can lead
        # A place is not one object but a CONSTELLATION sensed together (Igor: «светофор с перекрёстком и
        # зданием слева» — комплексно, не по одному). Each cue (structure left, structure right, a lamp)
        # is weak alone; normalised to its own running spread so the strong turn angle doesn't drown them
        # (probed: with normalisation the constellation tells all 4 symmetric corners apart; turn alone 0/4).
        self._route_cue_n = 0                # constellations sensed — arms the normalisation
        self._route_cue_mean = None          # running mean of [left, right] cues
        self._route_cue_m2 = None            # running M2 (Welford) → the spread each cue is z-scored by
        self._route_pending = None           # the turn IN PROGRESS: its peak + the constellation averaged
        #                                      over the whole turn (one edge frame jitters; the mean is stable)
        # Knowing the route does NOT steer (the field does) — it lifts CAUTION: on a lap it remembers, the
        # substrate holds pace through a blind turn (it knows what's there) and needn't call S2 to wonder;
        # on an unknown one it eases off (Igor). Familiarity = the running «my route prediction holds».
        self._route_familiarity = 0.0        # EMA of route-prediction hits — how well I know where I am
        # A place has NO word (it is an auto-id attractor, «route#5») — but the substrate can still REFER
        # to it, the way we say «то, за золотым зданием»: deictically, by what stands there. Each place
        # keeps its human-readable marks (turn side/sharpness, which side the built mass sat) so it can be
        # DESCRIBED without a name — a pre-lexical reference to a real-but-unnamed concept (Igor).
        self._route_place_meta = {}          # place id → {side, sharp, left, right} for a deictic description
        # THE WORLD BEYOND THE TURN (Igor): knowledge that serves the DECISION, not a map for its own sake.
        # A place carries the RISK lived there (a crash / a scrape / a hard fight for the line) — so on a
        # blind turn the substrate can ask memory «was it dangerous past here?» and ease off BEFORE it sees,
        # then push again once it confirms clear. It modulates caution, never the wheel; and it is raised by
        # the approach, not imagined for every corner.
        self._route_risk = {}                # STRETCH id → EMA of harm lived along it. ⊙ It used to
        #                                      key on PLACES, and a place does not recognise itself
        #                                      (score 0.422 against a bar of 0.88, 07-28) — harm was
        #                                      being written to a label the next lap never finds. A
        #                                      stretch is recognised 94-100% and predicts at 65%.
        self._route_recent_harm = 0.0        # rolling «how badly it's been going» — stamped onto the place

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
        from core.phase_memory import phase_proximity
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
        # ⊙ CLOSENESS, not shift-invariant similarity. This used to call `circular_similarity`, whose
        # whole point is that a CONSTANT phase offset doesn't matter (|⟨e^{iΔ}⟩| — two distant moments
        # match if their difference vector is uniform). That is the right tool for «are these the same
        # SHAPE of thought», and the wrong one for «did they stay on what I just said» — a reply about
        # something else entirely can sit at a uniform offset and score as a perfect match. The input
        # channel next door already rejects it for exactly this reason («NOT circular_similarity, which
        # is shift-invariant»), and the two cannot both be right about the same question.
        # `phase_proximity` = mean cos Δ ∈ [−1,1]; rescaled to [0,1] so the 0.5 neutral anchor the
        # feedback is calibrated around still means «neither confirmed nor contradicted».
        return float((phase_proximity(cur, self._last_response_phases) + 1.0) / 2.0)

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
            swallowed()
        # (b) LTP/LTD on tracked chain snaps. Weight floor at 0; eviction
        # naturally picks lowest-weight first, so persistently-missed snaps
        # fade out completely without explicit deletion.
        for snap in list(self._last_chain_snap_refs):
            try:
                w = float(getattr(snap, "weight", 1.0))
                snap.weight = max(0.0, w + self.dialog_rpe_ltp_gain * delta)
            except Exception:
                swallowed()
        # (c) NE bump → hub-волна activates. Magnitude (not sign) drives
        # arousal: both positive surprise and disappointment are «something
        # I didn't predict». LocusCoeruleus.trigger handles clamping.
        try:
            self.substrate.locus_coeruleus.trigger(
                chem, abs(delta), gain=self.dialog_rpe_ne_gain,
                source="dialog", ts=self.loop.ts,
            )
        except Exception:
            swallowed()
        # (d) Agency — was the user's move PREDICTED? Refined from echo-of-reply
        # only: a move is anticipated either by the substrate's last reply (the
        # user picked it up) OR by the thread's own drift (a new-but-IN-STREAM
        # development the substrate was already heading toward). A topic JUMP is
        # predicted by neither → agency drops (honest Friston PE). A development
        # within the thread IS predicted by the context → agency holds, even
        # though it's fresh content — so engaged on-topic dialogue stops reading
        # as helplessness (which tanked DA via felt_baseline). `prox_context`
        # (current input vs the thread, computed pre-update in
        # _absorb_input_surprise) is the thread predictor; the best of the two wins.
        prox_ctx = (self._last_input_surprise or {}).get("prox_context")
        if prox_ctx is not None:
            pred = max(float(rpe), (float(prox_ctx) + 1.0) / 2.0)  # →[0,1]
            agency_delta = pred - 0.5
        else:
            agency_delta = delta  # no thread yet → echo-of-reply (prior behaviour)
        self.loop._pending_felt_agency = agency_delta
        if self._pending_outcome_entry is not None:
            self._pending_outcome_entry.outcome_rpe = agency_delta
            self._pending_outcome_entry = None
        # (e) Anti-attractor — the dialog outcome is a lived outcome the
        # posteriors learn from, same primitive as task/think negative RPE:
        # a genuinely-missed turn (reply ignored AND thread broken —
        # agency_delta ≤ −0.05 means both predictors landed below mid)
        # absorbs the current chem config: «conversing from here tends to
        # land badly» repels it next time. Positive turns stay Hebbian
        # (per-tick couplings), as everywhere. ⚠ aux posteriors stay
        # UNFED at dialog cadence. (History: the 2026-06-11 probe showed
        # the SDE consumed aux kernels as repellents — saturated agency
        # mass shoved idle aux[1] to −0.39; that aux force is now DELETED.
        # The standing reason: aux banks are outcome-RECOGNITION stores —
        # per-turn samples would drown the sparse outcome signal capacity
        # affect-pressure and Q precision read. Outcomes only.)
        if agency_delta <= -0.05:
            from core.state_vector import CHEM_AXES
            for i, axis in enumerate(CHEM_AXES):
                p = self.substrate.posteriors.get(axis)
                if p is not None:
                    try:
                        p.absorb(float(chem[i]))
                    except Exception:
                        swallowed()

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
        if self.loop.tick_count < self.loop._PROSPECTIVE_WARMUP_TICKS:
            return
        if (self.loop.tick_count
                % self._prospective_check_interval_ticks) != 0:
            return
        if len(self.action_log) < self._PROSPECTIVE_MIN_SAMPLES:
            return
        try:
            probe = self._current_phase_signature()
            # exclude "drive": motor entries key on PERCEPTION (gaze⊕speed…), same 5-d shape as the felt
            # signature this probe carries — without the kind filter they matched by shape and a random
            # steering outcome could fire (or mask) the prospective brake (audit 2026-07-02).
            hits = self.action_log.query_similar(
                probe, k=10, metric="circular", exclude_action="drive",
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
                swallowed()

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

    def _other_present(self, window: float | None = None) -> bool:
        """True if a non-user presence was marked within the window (mark_other_present
        — the «не я рядом» toggle). Drives a DIFFERENT, polite-distance tone in the
        reply: the substrate doesn't know this person (it knows its OWN — «not mine»)."""
        import time as _t
        w = self._user_present_window_seconds if window is None else window
        if w <= 0:
            return False
        return (_t.time() - float(self._other_present_ts)) < float(w)

    def _proactive_cooldown_factor(self) -> float:
        """Scale the proactive-voice cooldowns by the user's cadence dial: 0.5 = base
        (×1.0), →1 shortens them (speaks more often), →0 lengthens (reserved). One knob
        over probe / stuck / finding / retrospection so the user tunes frequency."""
        return 1.5 - float(getattr(self, "proactive_cadence", 0.5))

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
                    swallowed()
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
            # Timewaves track wall-clock EVERY tick — they ARE the real
            # circadian/ultradian/infradian rhythm, so the substrate's sense of
            # time stays true continuously. Since the dt-fix (2026-06-12) the
            # in-tick body/chem step also runs at 1× realtime (dt = the real tick
            # interval), so this resync no longer corrects a 0.25× drift — it just
            # keeps the carriers phase-true. No-op when sync_to_now is off (tests
            # advance time via step()).
            try:
                self.substrate.timewaves.resync_to_wall_clock()
            except Exception:
                swallowed()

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
                    swallowed()
            # Capacity forecast (observe-only) — anticipatory overload warning
            # over the user's capacity contours. Self-gated to a coarse interval;
            # emits a capacity_forecast event, takes no action (reactive path
            # stays). См. process/capacity_forecast.py.
            try:
                from process.capacity_forecast import maybe_forecast_capacity
                maybe_forecast_capacity(self)
            except Exception:
                swallowed()
            # Fragility index (observe-only) — critical-slowing-down early warning
            # (rising autocorrelation + variance, coordinated across chem axes).
            # The «how brittle right now» third observable beside balance +
            # trajectory. Self-gated, emits a `fragility` signal, no action.
            try:
                from process.fragility import maybe_assess_fragility
                maybe_assess_fragility(self)
            except Exception:
                swallowed()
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
                    swallowed()
            # End-of-day satisfaction check — fires once per local day in
            # evening hours if enough goals resolved AND substrate не
            # frustrated. Direct positive valence absorb.
            try:
                from process.goals import maybe_end_of_day_satisfaction
                maybe_end_of_day_satisfaction(self)
            except Exception:
                swallowed()
            # User just arrived (a presence sign, before they typed) — after a real
            # absence the substrate may GREET first, like looking up when someone walks
            # in. One-shot; neglect is still high here, so maybe_probe's reach-out
            # carries «давно не было». Reactive welcome-back (format_absence_delta)
            # colours the user's FIRST message — this is the PROACTIVE half (speaking
            # before they do). Reuses maybe_probe; no new voice path.
            if self._user_arrival_pending:
                self._user_arrival_pending = False
                try:
                    from process.analogy import maybe_probe
                    maybe_probe(self, on_arrival=True)
                except Exception:
                    swallowed()
            # Proactive FIND — while the user is here, if an autonomous thought resonates
            # with one of their goals, the substrate shares it (the positive mirror of the
            # stuck-voice; presence + cooldown + assertiveness gated inside, bails fast).
            try:
                from process.analogy import maybe_voice_finding
                maybe_voice_finding(self)
            except Exception:
                swallowed()
            # Voice an open QUESTION — a charged gap the substrate couldn't close, now
            # surfaced by state-resonance, asked aloud (process/open_question, #1). The
            # gap came from the wave; the LLM only verbalizes the surfaced one. Gated
            # inside on presence + surfacing + cooldown; tracks dialog-RPE (#2).
            try:
                from process.open_question import maybe_voice_question
                maybe_voice_question(self)
            except Exception:
                swallowed()
            # Inner voice — the DMN monologue про current_focus (idle; cooldown-gated;
            # silent on the interlocutor / diffuse focus). The focus gates WHAT it's about
            # — closes focus→awareness: you can't think about everything at once.
            try:
                from process.inner_voice import maybe_inner_voice
                # OFF the tick, like the settled thought — the inner voice fires while idle/driving
                # (silent on the interlocutor), so its blocking LLM call must not stall the loop.
                self._voice_async(lambda: maybe_inner_voice(self))
            except Exception:
                swallowed()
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
                    # out via a tuning fork from the user's own world (felt-time
                    # marks cooldown + assertiveness + deficit-level gates).
                    from process.analogy import maybe_probe
                    maybe_probe(self)
                    # Purposeful retrospection — on low valence + a lived log, walk own
                    # history into a self_narrative (on the introspection path, NOT a new
                    # drive). Internal 12h cooldown + valence gate keep it rare.
                    from process.introspection import maybe_retrospect
                    maybe_retrospect(self)
                except Exception:
                    swallowed()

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
                # Body → cortex: the physiological rhythm (breath/hr/typing) drives
                # the body channels so the cortex PERCEIVES the body — phonemic input
                # + body + time meet in the one N=64 resonator. Reads the body as of
                # TICK START (loop.tick runs below), which is what keeps the organ
                # update parallel rather than order-dependent.
                # The way BACK (cortex → body) is the divergence guard below:
                # wave_observer measures coherence ON the cortical phases, and
                # converge_reason turns a sustained low into a Kuramoto pull. That is
                # a slow, substrate-relative link. The old per-tick `_apply_cortical_tone`
                # (ΔK ∝ the field's coherence drift) was cut 2026-07-19 — measured, its
                # dR was the 64-unit field's per-step JITTER (lag-1 autocorr −0.5,
                # signed/|d| ≈ 0.01, unchanged by real input), so it random-walked body K
                # while labelling the sign «engagement / openness». A continuous, HONEST
                # cortex→body coupling is an open question, not a solved one.
                _bs, _be = self.CORTICAL_BODY_SLOTS
                _body = _np_ck.asarray(self.loop.state.body, dtype=float)
                _n_body = min(_be - _bs, _body.shape[0])
                if _n_body > 0:
                    self._cortical_channels[_bs:_bs + _n_body] = (
                        _body[:_n_body] % (2 * _np_ck.pi)
                    )
                # belief → cortex: the wave neocortex's HELD PORTRAIT stands in the field the way the
                # body does — continuously, read at TICK START, not pushed on an event. What is being
                # held IS a standing state, so it belongs beside breath and hr rather than arriving as
                # a message. This is the slot the graph's RAG hash used to occupy; that code carried no
                # distance (two близких nodes → unrelated phases) and measured as ANTI-binding, while
                # belief's phases track meaning at +0.83. A SUBSET of its oscillators, not a projection
                # — mixing phases linearly destroys the metric (adapters/phase_belief explains both).
                try:
                    from adapters.phase_belief import encode_portrait
                    _bc = getattr(self.substrate, "belief_core", None)
                    _hp = _bc.held_portrait() if _bc is not None else None
                    _els, _ele = self.CORTICAL_BELIEF_SLOTS
                    self._cortical_channels[_els:_ele] = encode_portrait(
                        _hp[0] if _hp else None, _ele - _els)
                except Exception:
                    swallowed()
                # SLEEP GATE (sensory relay, chunk 2) — thalamic relay cells pass input in TONIC mode
                # while depolarised by the arousal tone, and fall to BURST (sensory input dimmed) as it
                # withdraws in sleep. That tone is the circadian rhythm the substrate ALREADY runs (timewaves:
                # NE-arousal peaks midday, GABA quiets ~11pm; REM itself fires on the night phase) OR a live
                # arousal that keeps it awake (a real jolt / interaction). Deep night AND calm → burst, the
                # eyes/ears dim, so REM stops being perceptually identical to waking; day OR arousal → tonic.
                # Carried onto the SENSORY channels only (phonemic/visual/chroma) — body/time keep driving,
                # which is exactly how dreams run on internal activity while the senses are gated. Not a new
                # rhythm invented: the existing circadian tone reaching the gate where the thalamus applies it.
                _circ = float((1.0 - _np_ck.cos(float(tw_phases[0]))) / 2.0)      # noon→1 tonic, midnight→0 burst
                _ne_ar = min(1.0, abs(float(self.loop.state.chem[2]) - 0.5) * 2.0)  # arousal keeps it awake
                self._relay_wake = _wake = max(_circ, _ne_ar)
                # TOP-DOWN readiness (chunk 5, Feldman-Friston) — attention RAISES precision on the channel
                # it EXPECTS input on, so the expected is not dimmed by the repetition-suppression floor
                # («жду важное на этом канале → готов, не дремлю»). The expectation is not invented — it is
                # what the substrate already predicts: current_focus (the one object of awareness) says a
                # conversation → readiness on hearing; a KNOWN route (route_expect) → readiness on vision,
                # by how well the route is known (_route_familiarity). This is the bottom-up-dim ⊕ top-down-
                # lift pair the relay needed — suppression pulls the routine down, expectation lifts the awaited.
                _ready: dict = {}
                try:
                    _foc = self.current_focus()
                    if _foc == "собеседник":
                        from core.suppression_posterior import MOSTLY_SATURATED
                        _ready["phonemic"] = MOSTLY_SATURATED          # waiting to hear the interlocutor
                    # ⊙ …off the STRETCH, not the place. This read was `_route_familiarity`, which is
                    # exactly 0.000 — measured over 23 laps, a place recognises itself 0% of the time
                    # (self-similarity 0.242 against a bar of 0.88), so visual readiness never once
                    # lifted in the whole history of this code. The stretch is re-recognised 94-100%
                    # and its successor is named right 100% of the time at one and two steps, so
                    # «жду знакомое → канал готов» finally has something to be sure about.
                    if getattr(self, "_stretch_expect", None) is not None:
                        _ready["visual"] = float(getattr(self, "_stretch_expect_conf", 0.0))
                except Exception:
                    swallowed()
                # precision = wake × max(bottom-up attention, top-down readiness). Chroma shares vision.
                _att = self._relay_attention
                for _s, _e, _mod in (
                    (*self.CORTICAL_PHONEMIC_SLOTS, "phonemic"),
                    (*self.CORTICAL_VISUAL_SLOTS, "visual"),
                    (*self.CORTICAL_CHROMATIC_SLOTS, "visual"),
                ):
                    self._channel_precision[_s:_e] = _wake * max(
                        float(_att.get(_mod, 1.0)), float(_ready.get(_mod, 0.0)))
                # ⊙⊙⊙ ONE FIELD — tell the settle how strongly THINKING is holding the mind right now,
                # so a percept and a thought compete instead of living in separate organs (belief_core
                # §6-7). The value is not invented: it is the strongest hold weight in the substrate's
                # own belief working window («что сейчас в голове»), which already decays on its own —
                # a thought that has let go stops blocking anything without a release rule.
                # РЕЛАКСАЦИЯ, а не усталость (Igor 07-27): возмущение держится, пока его держит внешнее
                # давление — слова, кадры; давление ослабло, и поле отпускает само. Удержание стекало
                # только когда окно РАБОТАЕТ (пришёл вход), а не по времени, поэтому одна отпущенная
                # мысль ослепляла восприятие НАВСЕГДА (мерено: MIND_HOLD 1.000 все 40 кадров, личностей
                # 16 → 3). Ничего нового не пишется — пустая аккреция УЖЕ есть как «на этом такте входа
                # не было» (см. `see_place`), просто её никто не звал по времени.
                # ⊘ Счётчик усталости, стоявший здесь до этого, УДАЛЁН: он слабел и когда давление
                # продолжалось (неверно — пока говорят, мысль держится), и не слабел от того, что
                # давление кончилось. Настоящая усталость глобальна и уже есть — это хим и `_relay_wake`.
                # …и СКОРОСТЬ этой релаксации — не константа (Igor 07-27: «в потоке мысли держатся
                # хорошо, часа 2, правда не больше»). Давление, держащее мысль, бывает ВНУТРЕННИМ: в
                # потоке поле подпитывает себя само, и осыпаться портрету незачем. Величина уже есть и
                # читается как определение — `flow = DA·ACh·near(NE,0.6)·near(5HT,0.6)`, — поэтому
                # `fray = 1 − flow`: вне потока обычное стекание, в потоке оно останавливается.
                # ⊙ И потолок «часа два» приходит сам, ничем не заводясь: хим со временем уводит
                # drive/plasticity из окна потока, flow падает, релаксация возвращается.
                try:
                    from core.belief_core import BeliefCore as _BC
                    from core.projections import _named_state_memberships as _nsm
                    _flow = float(_nsm(self.loop.state).get("flow", 0.0))
                    _bc_mind = self.substrate.belief_core
                    # ⚠ НЕ через fray: он зажат снизу единицей (`max(1.0, fray)` — он про «насколько
                    # скакнула тема», ≥1), поэтому 1−flow туда просто не доезжает (мерено: кривые
                    # стекания в потоке, в обычном и в апатии совпадали до третьего знака). Держит
                    # портрет сам `decay`: базовые 0.85 тянутся к 1.0 по мере потока — в полном потоке
                    # осыпания нет вовсе.
                    _bc_mind.accrete_window([], fray=1.0, decay=0.85 + 0.15 * _flow,
                                            capacity=0, chunk_min=3)
                    _h = getattr(_bc_mind, "_hold", None) or {}
                    _BC.MIND_HOLD = max(_h.values()) if _h else 0.0
                    # ЗНАЧИМОСТЬ МОМЕНТА — метка, по которой НОЧЬ потом решает, кого вытягивать у
                    # порога. Не новая величина: тот же «из ряда вон», которым субстрат уже решает,
                    # ляжет ли эпизод. Активное сейчас получает заряд; ночью заряженные ПОГРАНИЧНЫЕ
                    # выживают, а незаряженный слабый след гибнет, как гиб.
                    _BC.MOMENT_CHARGE = 1.0 if getattr(self, "_frame_memorable", False) else 0.0
                except Exception:
                    swallowed()
                # The relay's one gate: bottom-up envelope × top-down precision. A channel the
                # cortex is not trusting right now (a saccade's own visual efference, a dimmed
                # modality) drives the field weakly even when its raw envelope is loud.
                self.substrate.cortical_resonator.step(
                    self._cortical_channels, self._cortical_gain * self._channel_precision)
            except Exception:
                swallowed()  # don't break tick chain — resonator failure isolated
            # dt = the REAL tick interval so model time = wall-clock time (one clock
            # with the timewaves, which already resync to the wall). gamma/sigma are
            # calibrated for this in MainLoop.__init__ (per-real-second invariants).
            result = self.loop.tick(dt=self.tick_interval_seconds)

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
                    # Stuck WHILE the user is here → the substrate may say «мы застряли»
                    # (proactive voice during presence; cooldown + assertiveness gated).
                    if reason == "stuck":
                        try:
                            from process.analogy import maybe_voice_stuck
                            maybe_voice_stuck(self)
                        except Exception:
                            swallowed()
            except Exception:
                swallowed()

            # Meta → CONTROL — biologically honest closing of the monitor→regulate loop.
            # «по кругу» already routes through converge_K above (it IS is_divergence_stuck);
            # a sustained «расфокус» — the substrate NOTICING it's scattered (NOT low
            # coherence) — adds a GENTLE converge nudge (собраться): the metacognitive
            # readout now REGULATES the form, like prefrontal control acting on what it
            # monitors, not just reading it. Soft (0.3×) + the SAME converge cooldown, so it
            # never narrates or thrashes — honest-by-construction holds (it's chem/coupling,
            # not a prompt instruction).
            try:
                if (self._thinking_form().get("label") == "расфокус"
                        and (self.loop.ts - self._last_converge_ts)
                        > self.converge_cooldown_seconds):
                    self.substrate.phase_dynamics.converge_K(self.converge_K_gain * 0.3)
                    self._last_converge_ts = self.loop.ts
                    self._record_action("intervention:refocus")
            except Exception:
                swallowed()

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
                    if recalled_source == "visual":
                        continue     # a DRIVING phase-match, not a cognitive recall — don't
                        #              broadcast it: it floods the events channel (the UI
                        #              re-fetches the thinking-stream per wave_event) + the
                        #              journal + S1. Same exclude-visual rule felt-time uses
                        #              (cbd3eee); recall from driving is sensory noise, not thought.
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
                # Global broadcast / IGNITION (GWT, gap #3): a sustained-coherence «focus»
                # event = content has IGNITED → make it globally available. The focus HOLDS
                # (refresh) and the next Hebbian step consolidates it stronger (below) — the
                # ignited content writes into long-term coupling, like GWT availability.
                if evt.kind == "focus":
                    self._ignition_ts = self.loop.ts
                    self._focus_drive_ts = self.loop.ts   # ignited focus persists
                # System 1 → System 2 bridge: wave dissonance = pattern
                # collapse signal от substrate's own resonator; LLM probe
                # explores что произошло. Different cycle от chem-urge
                # drives — event-triggered, не tick-urge-driven. Own
                # cooldown rate-limits the bridge (wave events fire often;
                # LLM probes can't).
                if (
                    self._llm_active()
                    and not self._llm_busy()
                    and evt.kind == "dissonance"
                    and (self.loop.ts - self._last_wave_probe_ts
                         >= self.wave_probe_cooldown_seconds)
                ):
                    # dissonance is the only kind reaching here; the old per-kind
                    # urgency table (0.8) vs 0.75 gate was always-true bookkeeping
                    # left over from the dispatcher. Cooldown above is the real gate.
                    #
                    # CROSS-SPACE RING (Igor 2026-06-18, step 1): a GLOBAL dissonance (cortical coherence
                    # collapse) first asks the substrate's OWN causal model — what in the causal neighbourhood
                    # of the current thought explains it (belief_core, backward). If the wave KNOWS the cause,
                    # re-enter it («понял, из-за чего сбился») — no LLM. Only when the wave can't complete the
                    # cause do we go to the external oracle (scout). Вес к S1: cortical→causal ring, oracle last.
                    resolved = False
                    try:
                        import numpy as _np2
                        bc = getattr(self.substrate, "belief_core", None)
                        # the current topic = the most recent grounded thought (the embedder thread-EMA
                        # `_thread_emb` retired with the flow line — the held portrait is the live thread now)
                        _recent = [n for n in self.graph.committed_nodes()
                                   if n.embedding
                                   and n.type in ("user_message", "thought", "scout_seed")]
                        topic = _recent[-1].embedding if _recent else None
                        if bc is not None and topic is not None:
                            from process.open_question import _load_belief_window
                            _emb = _np2.asarray(topic, dtype=float)
                            _load_belief_window(self, _emb)   # causal completion (presence decides hold)
                            if bc.n_nodes >= 2:
                                comp = bc.causal_completion_embed(_emb)
                                if comp.get("cause"):
                                    cnode = self.graph.get_node(int(comp["cause"][0]))
                                    if cnode is not None:
                                        self._ingest_autonomic_to_wave(
                                            [int(cnode.id)], source="causal_resolve")
                                        self._emit_event("causal_resolve", {
                                            "cause_node_id": int(cnode.id), "trigger": "dissonance"})
                                        self._last_wave_probe_ts = self.loop.ts
                                        resolved = True
                    except Exception:
                        swallowed()
                    try:
                        # …but the LLM oracle YIELDS to the senses. The wave's own causal completion
                        # above (no LLM) still runs mid-drive; only the external probe — a synchronous
                        # round-trip that would stall the corner — waits for the stream to quiet. The
                        # dissonance keeps its charge; the cooldown is only spent when a probe actually
                        # fires, so a deferred one re-tries the moment the senses are free.
                        if not resolved and not self._senses_live():   # wave didn't know the cause → external oracle
                            nid = scout_fn(
                                self.graph, self.text_encoder, self.llm_gateway,
                                self.substrate, self.loop.state,
                            )
                            # A scout ATTEMPT spends the cooldown — even a BARREN one (3 tries, no novelty).
                            # It tried; a fruitless probe must not leave the clock unmoved and let the next
                            # dissonance re-fire it back-to-back (the storm вектор — scout_storm_probe).
                            self._last_wave_probe_ts = self.loop.ts
                            if nid is not None:
                                n = self.graph.get_node(nid)
                                if n is not None:
                                    n.extras["trigger"] = "wave_dissonance"
                                    n.extras["trigger_ts"] = self.loop.ts
                    except Exception:
                        swallowed()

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
            # Ignition → stronger consolidation (broadcast to memory): content that just
            # ignited (sustained-coherence focus) learns harder — GWT global availability
            # writing into the long-term store. ×1.6 within ~2s of ignition, else ×1.
            _lr_ign = 1.6 if (self.loop.ts - self._ignition_ts) < 2.0 else 1.0
            _n_units = self.loop.state.units.shape[0]
            _hebb_baseline = _np.zeros(_n_units)
            _hebb_baseline[:len(CHEM_AXES)] = 0.5  # chem neutral ~0.5
            self.substrate.couplings.hebbian_update(
                self.loop.state.units, lr=1e-5 * _health * _lr_ign, baseline=_hebb_baseline,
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
                self.loop.state.body, lr=2e-5 * _health * _lr_ign,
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
                swallowed()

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
                    swallowed()

            # Prospective outcome check — substrate predicts от action_log.
            # If similar past phase configs aggregate to a substrate-relative
            # negative outlier, LC fires preemptively. Substrate recognizes
            # recurring bad patterns BEFORE acting (Igor 2026-05-28 close к
            # «event → consequence vector → future feedback» loop).
            try:
                self._check_prospective_outcome_rpe()
            except Exception:
                swallowed()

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
                        # Wave-only daydream — at REST a surfaced memory
                        # reinstates its signature, so the next recall (~2s)
                        # surfaces a NEIGHBOUR: a resonance walk through memory
                        # emerges from the recall that already runs.
                        # Gated to rest — never hijacks the state mid-dialogue.
                        # ⊘ …and REST excludes an active stream: the drift re-hears its text
                        # through the embedder (~seconds), so mid-drive it stalls the loop like
                        # any other rest-time reflection. streaming ≠ rest — the same line the
                        # cochlear consolidation draws (`process/autonomic`). Resumes when quiet.
                        if not self._user_present() and not self._senses_live():
                            try:
                                self._daydream_drift(em)
                            except Exception:
                                swallowed()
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
                            swallowed()
                except Exception:
                    swallowed()

            # «Придумал» — a thought SETTLED (coupling-drive relaxed after a perturbation). NOT a reply to a
            # question: the substrate's own thought dozrela (Igor 2026-07-17 — сообщение только ТОЛКАЕТ; осело
            # = скорость упала). The SAME settle edge drives dialogue (pushed → settled) and rest (drift →
            # settled). Emit the ИТОГ (what the settled portrait carries) — the mind's «закончил мысль».
            try:
                _settled = self._detect_settling()
                if _settled:                            # the settle EDGE is the event; ИТОГ is its content (may be empty on a cold core)
                    self._emit_event("settled", _settled)
                    self._record_s1("settled")
                    if _settled.get("itog"):            # keep a short TRAIL of settled thoughts — the «ход мыслей» for the panel
                        _tr = getattr(self, "_thought_trail", None) or []
                        _tr.append({"itog": list(_settled["itog"])[:5], "t": int(self.loop.tick_count)})
                        self._thought_trail = _tr[-6:]
                    # OFF the tick — the LLM round-trip must not stall driving (`_voice_async`).
                    # One mouth: name a fresh metawell (rare) THEN voice the thought, in one thread.
                    self._voice_async(lambda: self._on_settle_voice(_settled))
            except Exception:
                swallowed()

            # Mood-recovery + time-keyed recall теперь ride на autonomic
            # urge dispatch (process.autonomic) — chem state decides when
            # к fire, не magic cooldowns.

            # Biological antenna + projection smoothing — extracted hooks
            # (2026-05-15 / pre-work 2026-05-16). Each silent on failure
            # (tick chain protected).
            from process.listen_reply import maybe_listen_reply
            from process.long_period_observer import maybe_tick as maybe_antenna
            from process.projection_smoothing import maybe_smooth_projections
            from process.state_episode import maybe_record_state_episode
            maybe_antenna(self)
            maybe_smooth_projections(self)
            # Record a sustained notable named-state dwell as a lived episode («прошёл
            # через выгорание») — the «what I lived through» layer of self-recall.
            maybe_record_state_episode(self)
            # Listening turn-taking — verbalize the accumulated resonance at the
            # silence boundary (the user spoke into the mic; words not parsed —
            # what they STIRRED answers).
            maybe_listen_reply(self)

            # Origin sample for radar axis B (DMN↔TPN bias). Sample the
            # current origin at the END of each tick — after any event
            # handlers in this iteration may have updated `_last_origin`.
            self._origin_window.append(self._current_origin())

    # ── Goal outcome wrappers (Layer 4) ──────────────────────────────────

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
            # Existential floor — at critically low energy a nonlinear «угасаю» dip
            # (homeostatic rootedness, Damasio); it mobilises the recovery drive via the
            # lowered valence, so the felt-sense has a real bottom, not just a colour.
            from core.diffusion_dynamics import existential_floor
            mod += existential_floor(float(getattr(self.substrate, "energy", 0.5)))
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

    def mark_user_arrived(self) -> None:
        """The user came to the computer — a PRESENCE sign (tab focus / motion / a
        sensor), BEFORE they typed. Distinct from _mark_user_activity (real input):
        arrival does NOT touch _last_user_activity_ts, so neglect stays high and the
        substrate can GREET FIRST on the meeting edge — like looking up when someone
        walks in. Arms the one-shot ONLY after a real absence (neglect already onset),
        so a brief step-away doesn't trigger it — substrate-relative, reusing the
        calibrated neglect onset, no new threshold. The reactive welcome-back
        (format_absence_delta) colours the user's first message; this is the proactive
        half."""
        from process.self_goals import understimulation_level
        if understimulation_level(self) > 0.0:
            self._user_arrival_pending = True

    def mark_user_away(self) -> None:
        """Declare / simulate absence (the «никого нет» toggle) — push last-activity
        back so neglect grows and presence reads off, arming the arrival-greet for when
        the user returns. Lets a UI switch test the greet without really leaving."""
        import time as _time
        from process.self_goals import _NEGLECT_SATURATION_HOURS
        self._last_user_activity_ts = (
            _time.time() - (_NEGLECT_SATURATION_HOURS + 1.0) * 3600.0
        )

    def mark_other_present(self) -> None:
        """Someone is at the computer, but NOT the user (the «не я рядом» toggle). The
        companion knows its OWN person — it doesn't model others, «not mine» is enough:
        it registers the presence but does NOT greet and does NOT reset neglect, so the
        user's absence — and the substrate missing them — continues."""
        import time as _time
        self._other_present_ts = _time.time()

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
        wave_resonance_lines, wave_resonance_items). Pipeline:
        wave-only → LLM (grounded in the substrate's own recall channels;
        the keyword first-responders are dissolved). См. process.chat.

        `prefer_chat=True` — UI told us «пользователь отменил mode-banner,
        хочет именно чат». Bypasses chat.py's auto mode-tool dispatch.
        """
        from process.chat import execute
        # Substrate absorbs user text → char_encoder grows over time
        if text:
            self.char_encoder.absorb(text)
            # ANSWER to the substrate's OWN «что это?» — active learning (Igor). If it asked about a
            # nameless object last turn (`_object_asking`), THIS reply teaches it: the substrate initiated,
            # so a bare answer «столб» / «это столб» binds the word to the object it pointed at, then
            # atrophies. Distinct from show-and-tell below (there the USER initiates «это X»).
            if getattr(self, "_object_asking", None):
                import re as _re0
                _ans = _re0.sub(r"^\s*(это|этот|эта|вот|там)\s+", "", text.strip(), flags=_re0.IGNORECASE)
                _ans = _ans.strip(" .!?\"'»«")[:40]
                if _ans:
                    try:
                        self.teach_object_name(_ans)
                    except Exception:
                        swallowed()
            # ANSWER to the substrate's «что с этим делать?» — active learning of the CONSEQUENCE. If it
            # asked what to DO about a named object last turn, this reply teaches the object → action edge.
            elif getattr(self, "_consequence_asking", None):
                _ca = text.strip().strip(" .!?\"'»«")[:40]
                if _ca:
                    try:
                        self.teach_object_consequence(_ca)
                    except Exception:
                        swallowed()
            # Show-and-tell grounding — «это X» while the eye watches names the tracked object on the
            # WAVE feature (no DINOv2); next frames read it as «X» in the hierarchy. Vision learns words
            # the way the rest does — told, while seeing. Isolated: only fires on «это …» with a live stream.
            _vs = getattr(self, "_video_stream", None)
            if _vs is not None:
                import re as _re
                _t = text.strip()
                _nm = _re.match(r"^\s*это\s+(.+)$", _t, _re.IGNORECASE)
                if _nm:
                    _word = _nm.group(1).strip(" .!?\"'»«")[:40]
                    if _word:
                        try:
                            _vs.name_object(_word)
                        except Exception:
                            swallowed()
                # PROPERTY grounding — «цвет серый» / «поверхность пушистая» teach ONE facet by name
                # (one word ↔ one facet keeps the property belief separable), the show-and-tell «какое оно».
                _cm = _re.match(r"^\s*цвет[а-я]*\s+(.+)$", _t, _re.IGNORECASE)
                _tm = _re.match(r"^\s*(?:поверхност[а-я]*|текстур[а-я]*|на ощупь)\s+(.+)$", _t, _re.IGNORECASE)
                try:
                    if _cm:
                        _vs.learn_object_properties(colour=_cm.group(1).strip(" .!?\"'»«")[:40])
                    elif _tm:
                        _vs.learn_object_properties(texture=_tm.group(1).strip(" .!?\"'»«")[:40])
                except Exception:
                    swallowed()
            # User push = a force: surprise vs expectation rattles the chemistry
            # (perturb_chem ∝ surprise), then it resettles by its own dynamics.
            self._absorb_input_surprise(text)
            # Resonance-evoked EMOTION — same «прожитое» mechanism as book ingest, now
            # on chat: the message RE-EVOKES the affect of felt-bound memories it
            # resonates with (valence = the re-fired emotion, intensity → arousal).
            # «мне страшно» re-fires fear, not just a surprise-reaction. Overrides the
            # appraisal's ΔF-valence when something charged resonates; else leaves it.
            try:
                import numpy as _np
                adapter = getattr(self, "_resonance_text_adapter", None)
                if adapter is None:
                    from adapters.phase_text import PhaseTextAdapter, TEXT_PHASE_DIM
                    adapter = PhaseTextAdapter(n_phases=TEXT_PHASE_DIM, projection_seed=42)
                    self._resonance_text_adapter = adapter
                tp = _np.asarray(adapter.encode(text, self.text_encoder), dtype=float) % (2 * _np.pi)
                ev_val, ev_int = self._evoked_affect(tp)
                if ev_int > 0.0:
                    self.loop._pending_felt_valence = float(ev_val)
                    from core.appraisal import arousal_offsets
                    ne, ach = arousal_offsets(ev_int)
                    self.loop.state.chem[2] = float(_np.clip(self.loop.state.chem[2] + ne, 0.05, 1.45))
                    self.loop.state.chem[3] = float(_np.clip(self.loop.state.chem[3] + ach, 0.05, 1.45))
            except Exception:
                swallowed()
        if getattr(self, "chat_push_mode", False) and text and not wave_only:
            # PUSH-mode (Igor 2026-07-17 «чат толчок») — the message PERTURBS the wave (the surprise + evoked
            # affect above already pushed it); we do NOT synthesise a reply here. Tick a few so the
            # perturbation propagates; the reply — IF the thought dozreet — comes from «придумал»
            # (_detect_settling → _maybe_voice_settled, async through the tick loop). «Не факт что ответит.»
            for _ in range(6):
                try:
                    self.tick(1)
                except Exception:
                    break
            return ("", self.state_snapshot(), -1, [], [])
        result = execute(
            self, text, wave_only=wave_only,
            session_id=session_id,
            prev_session_indices=prev_session_indices,
            prefer_chat=prefer_chat,
            history_override=history_override,
            focus_thread=focus_thread,
        )
        # Gap-detection (#1) — an OPEN input (no closing substrate-relative recall) whose FORM
        # is readable becomes an `open_question` open loop (process/open_question; «openness ×
        # форма-своя»). result[3] = wave_resonance_lines (empty = no recall). If a gap is born of
        # THIS turn, voice it in the SAME reply as a [возник вопрос] block — the question arose in
        # the wave and passes straight to the LLM (Igor 2026-06-16). Young substrate → more open
        # gaps → more questions; mature → rarely. Cooldown keeps it punctuating, not peppering.
        try:
            from process.open_question import maybe_note_gap, voice_fresh_question
            _qid = maybe_note_gap(self, text)
            if _qid is not None and _qid >= 0:
                _q = voice_fresh_question(self, _qid)
                if _q and result and isinstance(result[0], str):
                    result = (result[0] + f"\n\n[возник вопрос] {_q}",) + tuple(result[1:])
        except Exception:
            swallowed()
        # Also absorb substrate's own response — both sides of dialogue feed
        # the basis. response = result[0].
        try:
            response_text = result[0]
            if isinstance(response_text, str) and response_text:
                self.char_encoder.absorb(response_text)
                # …and the substrate HEARS ITSELF: its own turn moves the thread's expectation, so the
                # user's next reply is judged against a conversation the substrate actually took part in
                # (it used to be surprised by an answer to its own question). Closes the dialogue loop.
                self._absorb_own_utterance(response_text)
        except Exception:
            swallowed()
        return result

    def _expand_keys(self, key, _depth: int = 0) -> list:
        """Expand a belief chunk-key to its READABLE leaves. ⊙⊙ A NAMED sub-chunk is a LEAF at any depth —
        its name subsumes its members, so the spiral reads through the RUNGS (chunk-of-chunks «животные,
        растения» → «существа»), not down to the raw concretes. An UNNAMED chunk unfolds one level; a
        concrete is itself. This is what makes the subsumption recursive — a named rung participates as a
        concept wherever it sits."""
        bc = getattr(self.substrate, "belief_core", None)
        if bc is None or _depth > 4 or not str(key).startswith("chunk:"):
            return [key]
        if bc.chunk_name(key):                       # named rung → keep the key; `_readable_itog` reads its name
            return [key]
        out = []
        for m in bc.chunk_members(key):
            out.extend(self._expand_keys(m, _depth + 1))
        return out

    def _readable_itog(self, decode) -> list:
        """The settled portrait's concepts, HUMAN-READABLE — expand chunk-slots to their leaves and map each
        leaf to a word: a NAMED (sub-)chunk → its one word (subsumption, any depth), a concrete → its graph
        node text. Turns the raw recursive chunk-keys into «о чём» the thought settled — for the «придумал»
        reply and the panel."""
        concepts, seen = [], set()
        bc = getattr(self.substrate, "belief_core", None)
        keys = list(decode.keys()) if isinstance(decode, dict) else list(decode)
        for key in keys:
            for m in self._expand_keys(key):
                nm = bc.chunk_name(m) if bc is not None else None
                if nm:                               # a named rung reads out as its ONE word, not its parts
                    w = nm.strip()[:50]
                else:
                    try:
                        node = self.graph.get_node(int(m))
                        w = (getattr(node, "text", "") or "").strip()[:50]
                    except Exception:
                        w = ""
                if w and w.lower() not in seen:
                    seen.add(w.lower())
                    concepts.append(w)
                if len(concepts) >= 6:
                    return concepts
        return concepts

    def _detect_settling(self) -> "dict | None":
        """«Придумал» — a thought SETTLED. The coupling-drive (movement OVER the resting baseline = the
        resonator's ext+int tension, `last_velocity − intrinsic_velocity`) rose on a perturbation (the mind
        moving) and has now RELAXED back — the field agreed on an attractor. Igor 2026-07-17: осело = СКОРОСТЬ
        упала, NOT coherence (flow is coherent-but-moving); a reply isn't «to a question» — the substrate's
        own thought dozrela, your message only PUSHES it. Substrate-relative: a slow EMA baseline + spread;
        a REAL rise above baseline+1.5σ ARMS it, a fall back to baseline FIRES once (needs a fresh rise to
        re-arm → can't spam). Same edge fires in dialogue (pushed → settled) and at rest (drift → settled).
        Returns the ИТОГ (what the settled portrait carries) on the settle edge, else None."""
        import numpy as _np
        cr = getattr(self.substrate, "cortical_resonator", None)
        if cr is None or getattr(cr, "last_velocity", None) is None:
            return None
        raw = float(_np.mean(_np.abs(cr.last_velocity - cr.intrinsic_velocity)))
        sm = getattr(self, "_coupling_smooth", None)
        coupling = raw if sm is None else 0.75 * sm + 0.25 * raw    # smooth the per-tick resonator noise
        self._coupling_smooth = coupling
        b = getattr(self, "_coupling_baseline", None)
        if b is None:                                       # first tick — seed the resting scale
            self._coupling_baseline = coupling
            self._coupling_spread = 0.0
            self._coupling_armed = False
            self._settle_cooldown = 0
            return None
        cd = getattr(self, "_settle_cooldown", 0)
        if cd > 0:
            self._settle_cooldown = cd - 1                  # one «придумал» per thought — quiet before the next
        armed = getattr(self, "_coupling_armed", False)
        sp = getattr(self, "_coupling_spread", 0.0)
        if coupling > b + 1.5 * sp:
            if cd <= 0:
                self._coupling_armed = True                 # the mind is MOVING (perturbed) — arm; the RESTING
            return None                                     # baseline is FROZEN while armed (a spike mustn't inflate it)
        if not armed:
            a = 0.05                                         # calm — track the RESTING scale (only when not perturbed)
            self._coupling_baseline = (1 - a) * b + a * coupling
            self._coupling_spread = (1 - a) * sp + a * abs(coupling - self._coupling_baseline)
            return None
        if coupling <= b + 0.5 * sp:                        # armed + fell back near rest → SETTLED = придумал
            self._coupling_armed = False
            self._settle_cooldown = 20                      # a thought takes a few seconds — silence the detector before the next
            bc = getattr(self.substrate, "belief_core", None)
            itog = None
            if bc is not None and getattr(bc, "n_nodes", 0) >= 2:
                try:
                    hp = bc.held_portrait()
                    if hp:
                        # ANTI-DUPLICATE — you do not have the same realisation six times in a row.
                        # The detector re-arms faster than the held portrait moves, so an unchanged
                        # portrait kept settling and re-announcing itself: measured on a warm live
                        # chat, 14 settles produced 3 distinct ИТОГs, one repeated verbatim six times.
                        # The voice cooldown only spaces thoughts in TIME and never asks whether this
                        # is the thought it just had. `spontaneous_recall` already holds the rule —
                        # «skip if current state ≈ last emission signature».
                        # Compared on the ИТОГ — the thought AS ANNOUNCED. Two weaker granularities
                        # were measured first and both let verbatim repeats through: the portrait's
                        # PHASES drift every step (the window accretes and frays), so a 0.95 proximity
                        # bar never fired; and the raw DECODE keys differ while `_readable_itog` — which
                        # caps at six and dedupes by text — still yields the identical list. What
                        # repeats is what gets said, so that is what «the same thought» has to mean.
                        # Exact equality, no threshold to invent. The field genuinely settled (the
                        # detector's state above updates either way); it is only not a NEW thought.
                        itog = self._readable_itog(hp[2])          # concepts (chunks expanded → graph texts), readable
                        if itog and tuple(itog) == getattr(self, "_settled_last_itog", None):
                            return None
                        self._settled_last_itog = tuple(itog)
                except Exception:
                    swallowed()
            return {"itog": itog, "coupling": round(coupling, 3)}
        return None

    def _senses_live(self) -> bool:
        """A live sensorimotor stream (driving, camera) within the last 2 s. While it runs, the
        SENSES own the tick, so heavy autonomous LLM cognition (scout-on-gap, the daydream's
        role-bridge / bind-insight, the deep-think drives) must YIELD — fired mid-corner each is a
        multi-second synchronous chain that stalls the drive loop, the same lesson the cochlear
        synth taught (`process/autonomic`, «streaming ≠ rest»). It resumes the moment the senses
        quiet. `self_goals` already reads `_last_stream_wall` inline for the same judgement; this
        is that judgement named once. The self-directed VOICES don't use this — they dispatch off
        the tick (`_voice_async`), so the substrate still speaks its mind while driving."""
        import time as _t
        return (_t.time() - float(getattr(self, "_last_stream_wall", 0.0))) < 2.0

    def _voice_async(self, fn) -> None:
        """Run a proactive LLM voice OFF the tick. The round-trip is a BLOCKING HTTP call, and
        inline it stalls the loop — `process/video`'s incident ingest carries the same measured
        note («froze the drive loop DEAD for seconds… 0 Hz windows»). ONE MOUTH: while a voice is
        being produced, another cannot start — speaking takes time, which is the honest enforcement
        of what `_llm_busy` only forecasts, and it serialises the self-directed voices (a settled
        thought and the inner monologue share one mouth) instead of racing them. Best-effort daemon;
        the state writes inside `fn` are try/except-guarded exactly like the incident path's."""
        import threading as _th
        t = getattr(self, "_voice_thread", None)
        if t is not None and t.is_alive():
            return                                   # the mouth is busy — one voice at a time

        def _run():
            try:
                fn()
            except Exception:
                swallowed()
        th = _th.Thread(target=_run, daemon=True)
        self._voice_thread = th
        th.start()

    def _maybe_voice_settled(self, settled: dict) -> None:
        """«Придумал» → the LLM VOICES the settled thought. The wave collected the ИТОГ; the language organ
        only puts it into words (like scout voicing a gap / bind_insight a metaphor). NOT an answer to a
        question — the substrate's own thought dozrela, so it speaks. It re-enters the wave as «сам
        додумался» (its own), NOT as «от языка» — and NOT on the reply gate: `s2_teaches` governs
        whether a spoken REPLY teaches the wave, and a settled thought is not a reply.

        NOT on the question cooldown. It used to borrow `QUESTION_COOLDOWN_S` = 90 s, a hand-picked
        number whose stated job is «don't pepper» — but peppering was the SAME thought re-announcing
        itself, and that is now gated on content (b7a6cd3). Measured on a warm drift: the substrate
        produces a genuinely new thought every 27 s on its own (11 in 300 s, intervals 5–56 s), so the
        90 s timer silenced 100% of them — it was suppressing exactly what the content gate had just
        established was worth saying. Two different acts were sharing one constant: asking the USER a
        question is a social act that should be rare, having a thought is not.

        What throttles it now is the substrate's own economics, which already exist: the oracle must be
        free (speaking takes time — `_llm_busy`), the thought must be substantial (≥2 concepts), and it
        must be NEW. Energy depletes per LLM call, so a tired substrate speaks less by construction."""
        itog = settled.get("itog") or []
        if len(itog) < 2:
            return                                            # nothing substantial settled — stay quiet
        import time as _t
        if not (self._llm_active() and not self._llm_busy()):
            return                                            # the voice is busy — speaking takes time
        prompt = (f"У тебя собралась мысль, в ней сошлись: {', '.join(str(x)[:40] for x in itog[:6])}. "
                  "Скажи эту мысль ОДНОЙ живой фразой от первого лица — что именно связалось или пришло; "
                  "не объясняй, не перечисляй, без кавычек.")
        try:
            text = self.llm_gateway.chat(
                prompt, self.substrate, self.loop.state,
                graph=None, text_encoder=None, rag_top_k=0, runtime=self).strip()
        except Exception:
            return
        if not text:
            return
        # Still STAMPS the shared voice clock even though it no longer READS it: having just spoken
        # genuinely occupies the channel, so the paths that should be rare (asking the user a question,
        # a proactive finding) still back off. The asymmetry is the point — a thought is not a question,
        # so it must not inherit the question's rarity budget, but it does use the same mouth.
        self._last_question_ts = _t.time()
        mid = None
        try:
            mid = self.graph.add_node(text[:300], node_type="baddle_response", topic="chat",
                                      extras={"via": "settled_thought"})
        except Exception:
            swallowed()
        self._emit_event("thought", {"text": text[:400], "itog": itog[:6],
                                      "node_id": int(mid) if mid is not None else None})
        try:
            # ⊙⊙ A SETTLED THOUGHT IS NOT A REPLY, so it does NOT ride the reply gate. Both used to
            # go through `ingest_response_to_wave`, so switching the echo off (07-23) silenced this
            # too — and it is the one thing that should never have been silenced: the CONTENT is the
            # wave's own ИТОГ (≥2 concepts, gated on being NEW), only the wording is S2's. Measured
            # over an idle run: with it cut, the wave grew +3 snapshots in 22 minutes while 55
            # thoughts came and went into the graph alone. It enters as «сам додумался», never as
            # «от языка» — the substrate thought this, the mouth only said it.
            # ⊘ The inner voice deliberately stays out: it fires on a 25 s cooldown about whatever
            # holds focus, so it is ambient monologue rather than a formed thought, and ingesting it
            # would fill the wave with one-liners.
            from process.chat import ingest_text_to_wave
            ingest_text_to_wave(self, text, source="settled_thought")
        except Exception:
            swallowed()

    def _on_settle_voice(self, settled: dict) -> None:
        """One voice-thread act on a settle: NAME a fresh nameless metawell (spiral rung), ASK about a
        known-but-nameless OBJECT (active learning — «что это?»), then voice the settled thought. All rare,
        gated, serial — one mouth (`_voice_async`)."""
        try:
            self._maybe_name_chunk()
        except Exception:
            swallowed()
        try:
            self._curious_about_object()          # active learning: point at a nameless object, ask its name
        except Exception:
            swallowed()
        try:
            self._curious_about_consequence()     # …and if it's named but its consequence unknown, ask «что делать?»
        except Exception:
            swallowed()
        self._maybe_voice_settled(settled)

    def _maybe_name_chunk(self) -> None:
        """Give a nameless durable metawell a NAME — the spiral rung (docs/abstraction-spiral.ru.md,
        Igor 2026-07-24). The wave crystallised a chunk-of-chunks (a durable BODY); now S2 proposes a
        word by UNFOLDING its members (name_resonance_probe: S2 GENERATES — the metawell's own resonance
        can't single the name out from its parts), and the WAVE GATES it (`name_gate`: accepted only if
        the word resonates with the metawell above chance — honest-by-construction, place_says_itself's
        rule that the name is READ OFF the result, never written into the key). A named chunk then reads
        out as ONE word (`_readable_itog` subsumes the member list) and can enter the next floor's
        superposition as an element. Silent for a VISION metawell — its members are wordless (the object-
        identity island), so there is nothing to name it FROM yet."""
        import numpy as _np
        bc = getattr(self.substrate, "belief_core", None)
        if bc is None or not getattr(bc, "_durable_chunks", None):
            return
        held = set(bc.held_keys())
        cands = [k for k in bc._durable_chunks
                 if str(k).startswith("chunk:") and not bc.chunk_name(k) and k in held]
        if not cands:
            return
        key = cands[0]
        members = self._readable_itog({key: None})       # unfold to member WORDS (unnamed → its members)
        if len(members) < 2:
            return                                        # wordless members (vision island) — nothing to name from
        if not (self._llm_active() and not self._llm_busy()):
            return                                        # one mouth — the voice is busy
        prompt = (f"Набор понятий, которые сошлись в одну тему: {', '.join(members[:6])}. "
                  "Назови эту тему ОДНИМ обобщающим словом (существительное). "
                  "Только само слово — без кавычек, без пояснений.")
        try:
            raw = self.llm_gateway.chat(prompt, self.substrate, self.loop.state,
                                        graph=None, text_encoder=None, rag_top_k=0, runtime=self).strip()
        except Exception:
            return
        name = (raw.split()[0].strip(".,!?;:«»\"'()[]").lower() if raw else "")
        if not name or len(name) > 40:
            return
        try:
            nph = bc._project(_np.asarray(self.text_encoder.encode(name), dtype=float))
        except Exception:
            return
        # the WAVE decides — a name counts when it SITS in the field, not because S2 said it
        if bc.name_chunk(key, name, nph):
            try:                                          # the name is now a concept too — it can be recalled, linked, analogised
                self.graph.add_node(name, node_type="chunk_name", topic="abstraction",
                                    extras={"names_chunk": str(key), "members": members[:6]})
            except Exception:
                swallowed()
            self._emit_event("chunk_named", {"name": name, "members": members[:6], "chunk": str(key)})
            self._record_s1("chunk_named")

    def spontaneous(self) -> Optional[dict]:
        """V1-style spontaneous emission: z-score outlier memory recall.

        Returns dict {text, sim, z, age_seconds, source, kind} если current
        phase config matches a past pattern significantly above noise
        (z > 2σ), иначе None. Anti-duplicate gate prevents re-fire while
        phase stable.

        UI/scout polls this к surface «о чём думает волновая» content.
        """
        try:
            from process.spontaneous import (
                spontaneous_recall, SPONTANEOUS_Z_THRESHOLD,
            )
            # The associativity trait shifts the salience gate around the
            # canonical 2σ — dreamy (low z, memories intrude) ↔ focused (high z).
            # Bounded so it never fires on pure noise nor goes fully mute.
            a = max(0.0, min(1.0, float(getattr(self, "associativity", 0.5))))
            z = max(0.8, min(3.5, SPONTANEOUS_Z_THRESHOLD + (0.5 - a) * 2.0))
            return spontaneous_recall(self, z_threshold=z)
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
        # Listening-turn tap — while the user SPEAKS, recall-class events
        # accumulate into the turn buffer (the reply verbalizes them at the
        # silence boundary). One tap at the one event funnel.
        try:
            from process.listen_reply import maybe_buffer_event
            maybe_buffer_event(self, kind, evt)
        except Exception:
            swallowed()
        # Buffer real events for history — the change-log + emission feed query
        # this. Telemetry (см. _TELEMETRY_KINDS) is live-SSE-only: persisting its
        # 5 Hz churn would evict the rare real voice from the 100-event cap. SSE
        # delivery below is transient (live subscribers only). Bounded; oldest drop.
        if kind not in _TELEMETRY_KINDS:
            try:
                self._emitted_events.append(evt)
            except Exception:
                swallowed()
        for q in list(self._event_subscribers):
            try:
                q.put_nowait(evt)
            except Exception:
                swallowed()

    def _emit_prediction_error(self, source: str, magnitude, trigger: str = "",
                               verdict=None, ne=None) -> None:
        """A prediction-ERROR spike — the substrate expected one thing and got another. Surfaced live so the
        UI can show WHERE the substrate was surprised (речь / зрение / моторика / …), how big, and by what.
        Only notable spikes, throttled per source (a per-frame trickle would drown the real jolts)."""
        try:
            mag = float(magnitude)
        except (TypeError, ValueError):
            return
        if mag < 0.04:
            return
        import time as _t
        now = _t.time()
        last = getattr(self, "_pe_last_ts", None)
        if last is None:
            last = self._pe_last_ts = {}
        if now - last.get(source, 0.0) < 0.4:            # per-source throttle — keep the real jolts legible
            return
        last[source] = now
        self._emit_event("prediction_error", {
            "source": source, "magnitude": round(mag, 3),
            "trigger": str(trigger or "")[:80], "verdict": verdict,
            "ne": round(float(ne), 3) if ne is not None else None,
        })

    def _mark_origin(self, origin: str) -> None:
        """Update provenance tracker. Called от input handlers."""
        self._last_origin = origin
        self._last_origin_ts = self.loop.ts

    def _current_origin(self) -> str:
        """Returns active origin or 'decay' if last input was long ago."""
        if self.loop.ts - self._last_origin_ts > self.origin_decay_seconds:
            return "decay"
        return self._last_origin

    # ── Phase signature universal address space ──────────────────────────

    def _record_s1(self, kind: str) -> None:
        """System 1 event — automatic wave/intervention activity."""
        try:
            self.cognition_load.record_system1(self.loop.ts, kind)
        except Exception:
            swallowed()

    def _record_s2(self, kind: str) -> None:
        """System 2 event — USER-initiated deliberate probe (chat / manual
        scout/pump/think). НЕ зови из autonomic drives: их occupancy уже
        считает _record_llm_span на gateway; этот счётчик кормит
        capacity_pressure cogload — метрику нагрузки ПОЛЬЗОВАТЕЛЯ."""
        try:
            self.cognition_load.record_system2(self.loop.ts, kind)
        except Exception:
            swallowed()

    def _record_llm_span(self, seconds: float) -> None:
        """Gateway sink — wall-duration одного LLM-вызова (любого: chat,
        autonomic probe, think-итерация) → busy-fraction system2_pressure."""
        try:
            self.cognition_load.record_llm_span(self.loop.ts, seconds)
        except Exception:
            swallowed()

    def _llm_busy(self) -> bool:
        """Live LLM-budget check для converge-циклов (scout/pump) — тот же
        гейт, что run_autonomic, но опрошенный МЕЖДУ медленными вызовами
        внутри одного drive-fire (центральный гейт видит spans только
        постфактум — tick-storm hole #2).

        ALLOSTATIC: the gate judges the reserve the substrate WILL have, not the one it has now
        (`capacity_forecast.forecast_energy` projects the drain — the same crossing search the user's
        overload contours use, aimed at itself). A reserve that is still comfortable but falling fast
        already defers the non-critical LLM, so the substrate eases off BEFORE it burns out instead of
        collapsing and then resting. The floor is unchanged — only the value it is asked about."""
        try:
            e = float(self.substrate.energy)
            proj = float(getattr(self, "_energy_projected", e))
            return self.cognition_load.should_defer_llm(
                self.loop.ts, energy=min(e, proj))
        except Exception:
            return False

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
        # action_log — past ACTIONS join the universal resonance: «я уже
        # поступал так, когда чувствовал похоже» surfaces in find_resonant
        # (analogy / DMN / chat), not only the prospective brake's private
        # lookup. Same felt-7-d probe as graph; reuses query_similar's
        # adaptive `mean + 2σ` threshold — no new resonance metric.
        self.wave_bridge.register(
            "action_log", query_action_log(self.action_log),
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

    def _thinking_form(self) -> dict:
        """Metacognitive readout over the body R-trajectory — the FORM of thinking
        (`thought_form`: ритмично / по кругу / расфокус / ровно) PLUS `shift`, the
        delayed self-distance (how much the wave just diverged from its own recent
        self — the lowest rung of the self-comparison ladder). ONE source for the
        consciousness marker (`state_snapshot`) and the recall form-tag
        (`llm_gateway`), so the form the substrate SHOWS in its reply is the same
        form it observes. Pure readout — no state, silent (label «—») on a cold
        buffer."""
        import numpy as np
        from core.phase_dynamics import kuramoto_order_parameter
        from process.spectral import _META_DEPTH_TICKS, self_distance, thought_form
        buf = list(getattr(self, "_body_buffer", []) or [])
        # R-trajectory from the 200-deep body buffer (same source as _spectral_coherence),
        # not wave_observer._coh_history (capped at 20 — too short for a spectrum).
        coh_traj = ([kuramoto_order_parameter(np.asarray(r, dtype=float)) for r in buf]
                    if len(buf) >= 2 else [])
        form = thought_form(coh_traj)
        # shift reads the PHASE buffer (patterns), not the scalar R-trajectory: the
        # collective dynamics now vs `_META_DEPTH_TICKS` ago.
        form["shift"] = round(self_distance(buf, _META_DEPTH_TICKS), 3)
        return form

    def felt_self_distance(self, hours_ago: float) -> "float | None":
        """Upper rung of the self-comparison ladder — how far the felt-self has drifted
        from who it was ~`hours_ago`. Finds the action_log episode nearest that wall-clock
        offset and takes the felt distance `(1 − phase_proximity)/2 ∈ [0,1]` (the «same
        moment» metric affect needs, normalised to the body rung's range): 0 = I'm who I
        was, →1 = I've changed. The DIFFERENCE-output of the resonance op — recall takes
        similarity (what surfaces), this takes the distance (how much I changed). None
        when no dated episode reaches back that far."""
        import time as _time

        import numpy as np
        from core.phase_memory import phase_proximity
        log = getattr(self, "action_log", None)
        if log is None:
            return None
        then = log.entry_near(_time.time() - hours_ago * 3600.0)
        if then is None or not then.phase_signature:
            return None
        now_sig = np.asarray(self._current_phase_signature(), dtype=float)
        then_sig = np.asarray(then.phase_signature, dtype=float)
        if now_sig.shape != then_sig.shape or now_sig.size == 0:
            return None
        return round((1.0 - phase_proximity(now_sig, then_sig)) / 2.0, 3)

    def current_focus(self) -> "str | None":
        """The ONE object of attention right now — a READOUT of what's on the stage, not
        a controller. Perception runs every channel in parallel; AWARENESS rests on one
        (Igor: «объект фокуса один в момент времени»). When the user is here that's the
        interlocutor; otherwise the winner of the drive competition (autonomic) — the
        thought that fired last, still fresh. None when nothing holds the stage (diffuse).
        This is the AXIS the other markers hang on: мета = focus on own form, ретро =
        focus on the past, проактивность = focus on the interlocutor."""
        import time as _time
        if self._user_present():
            return "собеседник"
        # Meta-form capture — a SIGNIFICANT thinking-form pulls awareness onto the PROCESS
        # itself (по кругу = «застрял на том, КАК думаю»; расфокус = рассеян). The metacog
        # rung IS an object of attention, not only the drive-competition winner.
        try:
            _form = self._thinking_form()
            if _form.get("stuck"):
                return "по кругу"
            if _form.get("label") == "расфокус":
                return "расфокус"
        except Exception:
            swallowed()
        # Active retrospection — the substrate is looking back at itself (introspection
        # path, off the drive competition) → attention on the past.
        if (_time.time() - float(getattr(self, "_last_retrospect_wall_ts", 0.0))
                < float(self._focus_hold_seconds)):
            return "прошлое"
        # Drive name → the object it attends to (Igor's «о чём я сейчас»).
        labels = {
            "scout": "новое", "idea_pool": "идеи", "wave_search": "мысль",
            "analogy_bridge": "связи", "reflect_4f": "себя",
            "reflect_habits": "привычки", "mood_recovery": "состояние",
            "time_recall": "прошлое",
        }
        name = getattr(self, "_focus_drive", "")
        ts = float(getattr(self, "_focus_drive_ts", 0.0))
        if name and (_time.time() - ts) < float(self._focus_hold_seconds):
            return labels.get(name, name)
        return None

    def _predicted_action_outcome(self) -> "float | None":
        """Expected outcome of acting in the CURRENT felt-config, from past actions that
        happened in a similar moment — active inference: predict the consequence BEFORE
        acting (gap #1). Mean `outcome_rpe` of resonant action_log entries; None if no
        rated history. Lets a proactive action be GATED by its predicted result — don't
        repeat what reliably went badly. Closes perception↔action: the action looks
        FORWARD through its own log, not only reacts to a deficit."""
        try:
            log = getattr(self, "action_log", None)
            if log is None:
                return None
            hits = log.query_similar(
                self._current_phase_signature(), k=5, exclude_recent=1,
                metric="proximity", exclude_action="drive")   # drive keys on perception, not felt — same shape, other space
            rpes = [float(e.outcome_rpe) for (_i, _s, e) in hits
                    if e.outcome_rpe is not None]
            hist = sum(rpes) / len(rpes) if rpes else None
            # ⊙ The CONSEQUENCE of what I SEE reaches active inference: a held object whose consequence
            # means STOP/AVOID predicts a NEGATIVE outcome for continuing, GO a positive one — the object →
            # action edge (W_asym) steering the act BEFORE reacting. Combined with the felt-history prediction.
            # …and so does the consequence of what is not in sight YET (`_ahead_outcome_bias`): what I
            # see and what I am about to meet are two readings of the SAME outcome, and the second
            # carries its own uncertainty in its magnitude, so they average without a weight of mine.
            seen = [b for b in (self._consequence_outcome_bias(), self._ahead_outcome_bias())
                    if b is not None]
            cbias = sum(seen) / len(seen) if seen else None
            if cbias is None:
                return hist
            return cbias if hist is None else 0.5 * hist + 0.5 * cbias
        except Exception:
            return None

    def _consequence_outcome_bias(self, oids=None) -> "float | None":
        """Predicted outcome from what I SEE — the object→consequence edge (`object_consequence`) reaching
        active inference. A currently-held object whose consequence resonates with STOP/DANGER biases the
        outcome NEGATIVE (hold back / change the act); one resonant with GO biases positive. This is «что
        делать» steering the motor act, not a reflex: perception predicts the outcome, the act follows
        (Igor: следствие правит действие). Returns a bias in ~[-1, 1], or None if nothing in view carries
        a consequence. Substrate-relative to the semantic axis stop↔go, no hand-set action table.

        `oids` overrides «what is in view» — the same read serves things merely EXPECTED
        (`_ahead_outcome_bias`), because an outcome does not care whether its cause has arrived."""
        try:
            held = (getattr(self, "_object_held", None) or {}) if oids is None else oids
            proj = getattr(self, "_object_proj", None)
            if not held or proj is None:
                return None
            cons = [(c, o) for c, o in ((self.object_consequence(o), o) for o in held) if c]
            if not cons:
                return None
            import numpy as _np

            def ph(w):
                return proj._project(_np.asarray(self.text_encoder.encode(w), dtype=float))
            stop_ph = ph("стоп остановиться опасность нельзя тормозить")
            go_ph = ph("ехать продолжать можно вперёд свободно")
            biases, weights = [], []
            for c, o in cons:
                cph = ph(c)
                s = float(_np.cos(cph - stop_ph).mean())
                g = float(_np.cos(cph - go_ph).mean())
                biases.append(g - s)                          # GO → positive outcome, STOP → negative
                # ⊙ A word LIVED pulls harder than a word merely TOLD (Igor 07-24: символ пуст без
                # пережитого). Grounding never gates — hearsay still steers, as it did — it only wins
                # the tie: an object whose «стоп» was paid for in a crash outweighs one that was
                # described. `consequence_grounding` is substrate-relative, so this adds no scale.
                weights.append(1.0 + self.consequence_grounding(o))
            return float(_np.average(biases, weights=weights))
        except Exception:
            return None

    def _ahead_outcome_bias(self) -> "float | None":
        """FORESEEING THE BLOCK BEFORE CONTACT — the outcome of what the road is ABOUT to hold.

        The grounding arc closed with the break read POST FACTUM: «мой акт сломался при предмете»
        grounds the word once the thing is already under the bumper. The same knowledge is available
        one place EARLIER, and nothing new carries it: the hippocampus binds place⊗object, so the
        view the succession predicts already answers «что там стоит» (`what_is_ahead().expect`) —
        and that thing's consequence is the one `_consequence_outcome_bias` reads for what is in
        sight. The prediction becomes an outcome before the object is visible.

        ⊙ The strength is the PREDICTION'S OWN confidence, not a constant of mine — the same rule the
        top-down visual prior already runs on («no magic mu»), so a foresight the substrate is unsure
        of cannot brake the car. ⚠ Measured, and less discriminating than it sounds: the confidence is
        a product of successor RATIOS, so on a re-driven lap where each view has one successor it sits
        at 1.00 (median over 47 asks). It bites where a view actually forks — a junction — and
        nowhere else. The size that carries information here is the consequence's own semantic
        distance: тормозить −0.131 · стоп −0.109 · объехать −0.016 · ехать +0.056 · обогнать +0.127.

        ⊘ NOT a risk scalar (that layer exists and is a different memory: harm lived AT a place, which
        an empty road can carry with no object in it at all). This one is CONTENT — «за поворотом
        яма», the thing itself, which is why it can steer differently for different things instead of
        only slowing down. Returns a bias in ~[-1, 1], or None when the road ahead holds nothing named.

        The name is the join: a self-learned object teaches its word to the recogniser
        (`teach_object_name`), so the episode's word and the object's address are the same thing seen
        from two ends — and «яма» read off the place ahead finds the address that knows «объехать»."""
        try:
            expect, conf = getattr(self, "_ahead_expect", (None, 0.0))
            if not expect or float(conf) <= 0.0:
                return None
            named = getattr(self, "_object_named", None) or {}
            oid = next((o for o, n in named.items() if n == expect), None)
            if oid is None:
                return None                                   # named by a teacher, never met as an object
            b = self._consequence_outcome_bias([oid])
            return None if b is None else float(b) * float(conf)
        except Exception:
            return None

    def _record_action(self, action: str, subject: str = "", command: "list[float] | None" = None, signature=None, store: bool = True) -> "ActionLogEntry | None":
        """Log one significant-tick action к the episodic ActionLog, returning
        the entry so a later outcome can be backfilled onto it (the agency
        loop — `_apply_dialog_feedback` stamps `outcome_rpe` when the reply
        resolves). `subject` = what the act was ABOUT («paradigm», "burnout") —
        the explicit subject-naming primitive the process-recall channel keys
        on; leave "" for internal bookkeeping (respond / intervention:*).

        Captures the substrate context (5-d felt phase signature от
        `_current_phase_signature`, sync_regime, pattern_health) at the moment
        the action fired — the felt-config that carries the outcome for the
        prospective brake's resonance lookup. Failures isolated — episodic
        logging must never break the tick chain.
        """
        try:
            import time as _time
            return self.action_log.record(
                tick=self.loop.tick_count,
                ts=self.loop.ts,
                action=action,
                phase_signature=self._current_phase_signature() if signature is None else signature,
                sync_regime=self._current_sync_regime(),
                pattern_health=self._current_pattern_health(),
                wall_ts=_time.time(),  # calendar stamp → «что ты делал вчера / по утрам»
                subject=subject,
                command=command,       # the motor DOF values (steer, …) → policy recall
                store=store,           # selective encoding — a redundant cruise tick is felt, not stored
            )
        except Exception:
            return None

    def _current_hour(self) -> int:
        """Wall-clock hour [0, 24) — time-of-day key for HRV-surprise baseline."""
        import datetime as _dt
        return _dt.datetime.now().hour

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

    def _embed_node_text(self, text: str) -> list[float] | None:
        """Embedder for graph auto-embed (wired в ActionGraph.embedder).
        Gives every node born without an explicit embedding a semantic
        address — goals/tasks join the scout pool + RAG by construction.
        Best-effort: returns None on encode failure (node stays addressless,
        same as before this hook existed)."""
        try:
            return self.text_encoder.encode(text).tolist()
        except Exception:
            return None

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
            swallowed()
        return out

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
