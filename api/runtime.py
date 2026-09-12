"""Runtime — ОДИН ПРОЦЕСС: субстрат ⊕ чувства ⊕ язык ⊕ память, такт 5 Гц.

Здесь только сборка органов в один такт и петля самого разговора: субстрат предсказывает ответ,
ответ его удивляет (5HT, LTP/LTD по снимкам, NE). Зрение и слух — `runtime_sensors`, прожитый момент —
`runtime_affect`, сохранение — `runtime_persistence`.

⊗ 09-12: сняты слой приложения (задачи · цели · планы · калибровка · ёмкость · хрупкость · антенна ·
брифинги), оснастка S2 (11 режимов мышления · движки · аналогия · открытые вопросы · свои цели · скаут ·
помпа · идеи · интроспекция), датчики HRV/Polar/клавиатуры, лента эмиссий, ручки личности. Надстройки над
органами, а не органы (Игорь: «должно остаться чистое — мышление по словам, зрение, слух, нейрохимия»).
"""

from __future__ import annotations

import os
from collections import deque
from pathlib import Path
from typing import Any, Optional

from adapters.text import TextEncoder
from core.diffusion_dynamics import total_inhibition
from core.main_loop import MainLoop
from core.phase_dynamics import distinctness
from core.projections import balance, named_state
from core.soul import Substrate
from memory.graph import ActionGraph
from process.llm_gateway import LLMConfig, LLMGateway

from .runtime_sensors import SensorsMixin, _TAU_ACT_PRIOR
from .runtime_affect import AffectMixin
from .runtime_persistence import PersistenceMixin
from .persistence_io import default_data_path
from utils.swallow import swallowed


def _default_llm_config() -> LLMConfig:
    """LLM из окружения: BADDLE_LLM_{URL,KEY,MODEL}."""
    return LLMConfig(
        api_url=os.environ.get("BADDLE_LLM_URL", "http://localhost:1234"),
        api_key=os.environ.get("BADDLE_LLM_API_KEY", ""),
        model=os.environ.get("BADDLE_LLM_MODEL", ""),
    )


_TELEMETRY_KINDS = frozenset({"input_surprise", "drawing", "prediction_error"})


class Runtime(PersistenceMixin, SensorsMixin, AffectMixin):
    """Все органы одним экземпляром (один на сеанс UI)."""

    def __init__(
        self,
        llm_config: LLMConfig | None = None,
        data_path: str | Path | None = None,
        auto_load: bool = False,
    ):
        self.substrate = Substrate.fresh(sync_time_to_now=True)
        self.graph = ActionGraph()
        self.graph.phase_stamper = self._stamp_substrate_context
        self.graph.embedder = self._embed_node_text
        # присутствие собеседника — что чат и слух знают о том, кто рядом
        self._last_user_activity_ts: float = 0.0
        self._user_present_window_seconds: float = 90.0
        self._last_audio_ts: float = -float("inf")
        self._audio_active_window_s: float = 1.0
        self.radio_station: "str | None" = None
        self._radio_feed = None
        self._ignition_ts: float = -float("inf")
        # ожидание входа — медленная «погода» и быстрый «текущий тред» (runtime_sensors)
        self._input_expectation = None
        self._last_input_surprise: dict | None = None
        self._input_expectation_alpha: float = 0.9
        self._novelty_mean: float = 1.0
        self._surprise_mean: "float | None" = None
        self._surprise_m2: float = 0.0
        self._chip_n: int = 0
        self._context_expectation = None
        self._context_expectation_alpha: float = 0.5
        self.s2_teaches: bool = False
        # чей голос — профили людей по тембру (core/voice_identity)
        self._identity_profiles: list[dict] = []
        self._active_profile: int | None = None
        self._identity_unfam_alpha: float = 0.5
        self._voice_unfamiliarity: float = 0.0
        self._last_voice_identity: dict | None = None
        self._hearing = None
        self._speaking_until: float = 0.0
        self._own_voice_sig = None
        self._own_voice_n: float = 0.0
        self._voice_familiar_threshold: float = 0.15
        self._voice_stranger_threshold: float = 0.30
        # семантический эмбеддер: LM Studio (api) или локальный sentence-transformer
        if os.environ.get("BADDLE_TEXT_ENCODER", "").strip().lower() == "api":
            from adapters.text import APIEmbedder
            self.text_encoder = APIEmbedder(
                api_url=os.environ.get("BADDLE_LLM_URL", "http://localhost:1234"),
                model=os.environ.get("BADDLE_EMBED_MODEL", ""),
                api_key=os.environ.get("BADDLE_LLM_API_KEY", ""),
            )
        else:
            self.text_encoder = TextEncoder()
        self.llm_gateway = LLMGateway(llm_config or _default_llm_config())
        if llm_config is None:
            self._apply_runtime_config_file()
        self.loop = MainLoop(substrate=self.substrate)
        self._last_wave_probe_ts: float = -float("inf")
        self.wave_probe_cooldown_seconds: float = 90.0
        self._last_converge_ts: float = -float("inf")
        self.converge_cooldown_seconds: float = 120.0
        self.converge_K_gain: float = 0.11
        # петля разговора: субстрат предсказывает ответ, ответ его удивляет
        import numpy as _np
        self._last_response_phases: "_np.ndarray | None" = None
        self._last_chain_snap_refs: list = []
        self.dialog_rpe_5ht_gain: float = 0.05
        self.dialog_rpe_ltp_gain: float = 0.1
        self.dialog_rpe_ne_gain: float = 0.3
        self._last_response_ts: float = -float("inf")
        self._dialog_rpe_max_age_s: float = 300.0
        self._last_rem_run_ts: float = -float("inf")
        self._last_rem_summary: dict = {}
        self._tick_thread: Optional[Any] = None
        self._tick_stop_event: Optional[Any] = None
        self._tick_paused: bool = False
        self.tick_interval_seconds: float = 0.2
        self._emitted_events: list = []
        self._active_sessions: dict[str, list[int]] = {}
        self._tick_history: deque[dict] = deque(maxlen=200)
        self._voice_thread = None
        # осевшая мысль — движение резонатора над покоем (`_detect_settling`)
        self._coupling_smooth: "float | None" = None
        self._coupling_baseline: "float | None" = None
        self._coupling_spread: float = 0.0
        self._coupling_armed: bool = False
        self._settle_cooldown: int = 0
        self._frame_memorable: bool = False               # событие мира на этом кадре (`_world_step`)
        self._video_stream = None                         # живой поток кадров — рождается первым кадром (`_stream`)
        self._lag_prev_spd: "float | None" = None
        # мозжечок и руль (`_sense_body_lag` · `_motor_emit`): модель своего руля учится из актов
        self._lag_cmd: deque = deque(maxlen=256)          # (t, steer) — команды на своём такте
        self._lag_obs: deque = deque(maxlen=64)           # (t, ego_dx) — по одной на толстую публикацию
        self._lag_seq: int = 0
        self._lag_n: int = 0
        self._lag_mean: float = 0.0
        self._lag_resid: deque = deque(maxlen=12)
        self._lag_clock: float = 0.0
        self._tau_act: float = _TAU_ACT_PRIOR             # упреждение — тождество до прожитого свидетельства
        self._gain_n: int = 0
        self._gain_mean: float = 0.0
        self._body_cmd_n: int = 0
        self._body_cmd_mean: float = 0.0
        self._body_err_n: int = 0
        self._body_err_mean: float = 0.0
        self._motor_steer: float = 0.0
        self._motor_throttle: float = 0.3
        self._prev_crash_kinds: int = 0
        self._route_step_n: int = 0
        self._place_run: float = 0.0
        self._causal_pe_n: int = 0
        self._causal_pe_mean: float = 0.0
        self._causal_pe_m2: float = 0.0
        # кора: одно поле для слуха, смысла, тела, веры, акта и вестибуляра
        self._cortical_channels: _np.ndarray = _np.zeros(self.substrate.cortical_resonator.n_channels)
        self._cortical_gain: _np.ndarray = _np.ones(self.substrate.cortical_resonator.n_channels)
        self._channel_precision: _np.ndarray = _np.ones(self.substrate.cortical_resonator.n_channels)
        self._relay_wake: float = 1.0
        self._saccading: bool = False
        self._relay_attention: dict = {}
        self._relay_pe_max: dict = {}
        from adapters.phase_text_phonemic import PhoneticTextAdapter, PHONEMIC_DIM
        from adapters.phase_cochlear import CochlearPhaseAdapter
        from adapters.phase_belief import BELIEF_DIM
        from adapters.phase_text import PhaseTextAdapter, TEXT_PHASE_DIM
        from adapters.vestibular import VESTIBULAR_DIM
        from adapters.phase_motor import MotorPhaseAdapter, MOTOR_DIM
        self._cortical_text_adapter = PhoneticTextAdapter(n_channels=PHONEMIC_DIM)     # ФОРМА «как звучит»
        self._cortical_semantic_adapter = PhaseTextAdapter(n_phases=TEXT_PHASE_DIM, projection_seed=42)  # СМЫСЛ
        self._cortical_audio_adapter = CochlearPhaseAdapter(n_channels=PHONEMIC_DIM)
        self._cortical_motor_adapter = MotorPhaseAdapter()
        _sem_end = PHONEMIC_DIM + TEXT_PHASE_DIM
        _bel_end = _sem_end + 3 + BELIEF_DIM
        self.CORTICAL_PHONEMIC_SLOTS = (0, PHONEMIC_DIM)
        self.CORTICAL_SEMANTIC_SLOTS = (PHONEMIC_DIM, _sem_end)
        self.CORTICAL_BODY_SLOTS = (_sem_end, _sem_end + 3)
        self.CORTICAL_BELIEF_SLOTS = (_sem_end + 3, _bel_end)
        self.CORTICAL_MOTOR_SLOTS = (_bel_end, _bel_end + MOTOR_DIM)
        _mot_end = _bel_end + MOTOR_DIM
        self.CORTICAL_VESTIBULAR_SLOTS = (_mot_end, _mot_end + VESTIBULAR_DIM)
        self._feel_gravity({})
        from process.sound_memory import SoundMemory
        self.sound_memory = SoundMemory(self)
        from adapters.act_map import ActMap
        self._spatial = ActMap()
        # маршрут — перекрёстки как места, ведомые собственным поворотом (runtime_sensors `_route_*`)
        self._route_places = None
        self._route_turn_accum = 0.0
        self._route_armed = False
        self._route_ctx = deque(maxlen=3)
        self._route_prev_place = None
        self._lived_turn = 0.0
        self._cone_seen = deque(maxlen=2048)
        self._route_turn_seen = deque(maxlen=2048)
        self._route_expect = None
        self._route_cue_n = 0
        self._route_cue_mean = None
        self._route_cue_m2 = None
        self._route_pending = None
        self._route_familiarity = 0.0
        self._route_place_meta = {}
        self._route_risk = {}
        self._route_recent_harm = 0.0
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
        import queue as _queue
        self._event_subscribers: list[_queue.Queue] = []
        if auto_load and self.data_path is not None and self.data_path.exists():
            try:
                self._load_from_file(self.data_path)
            except Exception as e:
                self._last_save_error = f"auto-load failed: {e}"

    # ── такт ──────────────────────────────────────────────────────────────────────────

    def tick(self, n: int = 1) -> None:
        """Один такт: часы мира → кора (время ⊕ тело ⊕ вера в одном поле, реле сна и готовности) →
        субстрат (`MainLoop`) → кора на тело при затянувшейся рассогласованности → события волны →
        хеббовское → ночь → слух."""
        import numpy as _np
        for _ in range(n):
            self.substrate.timewaves.resync_to_wall_clock()
            try:
                from core.projections import q_factor as _qf_tick
                self._cone_seen.append(float(_qf_tick(
                    self.substrate.posteriors, body_phases=self.loop.state.body)))
            except Exception:
                swallowed()
            from process.rem_cycle import maybe_run as maybe_rem
            maybe_rem(self)
            n_input = self.substrate.cortical_resonator.n_input_channels
            tw_phases = self.substrate.timewaves.phases()
            self._cortical_channels[n_input:n_input + tw_phases.shape[0]] = tw_phases % (2 * _np.pi)
            _bs, _be = self.CORTICAL_BODY_SLOTS
            _body = _np.asarray(self.loop.state.body, dtype=float)
            _n_body = min(_be - _bs, _body.shape[0])
            if _n_body > 0:
                self._cortical_channels[_bs:_bs + _n_body] = _body[:_n_body] % (2 * _np.pi)
            # вера → кора: держимый портрет стоит в поле, как дыхание, — читается в начале такта
            from adapters.phase_belief import encode_portrait
            _bc = self.substrate.belief_core
            _hp = _bc.held_portrait()
            _els, _ele = self.CORTICAL_BELIEF_SLOTS
            self._cortical_channels[_els:_ele] = encode_portrait(_hp[0] if _hp else None, _ele - _els)
            # реле: ночь и покой глушат сенсорный вход (burst), день или возбуждение держат (tonic);
            # ожидание собеседника поднимает точность слуха
            _circ = float((1.0 - _np.cos(float(tw_phases[0]))) / 2.0)
            _ne_ar = min(1.0, abs(float(self.loop.state.chem[2]) - 0.5) * 2.0)
            self._relay_wake = _wake = max(_circ, _ne_ar)
            _ready = 0.0
            if self.current_focus() == "собеседник":
                from core.suppression_posterior import MOSTLY_SATURATED
                _ready = MOSTLY_SATURATED
            _s, _e = self.CORTICAL_PHONEMIC_SLOTS
            self._channel_precision[_s:_e] = _wake * max(
                float(self._relay_attention.get("phonemic", 1.0)), float(_ready))
            # одно поле: насколько мысль держит ум сейчас — восприятие и мысль соперничают
            from core.projections import _named_state_memberships as _nsm
            _flow = float(_nsm(self.loop.state).get("flow", 0.0))
            _bc.accrete_window([], fray=1.0, decay=0.85 + 0.15 * _flow, capacity=0, chunk_min=3,
                               charge=1.0 if self._frame_memorable else 0.0)
            self.substrate.cortical_resonator.step(
                self._cortical_channels, self._cortical_gain * self._channel_precision)
            result = self.loop.tick(dt=self.tick_interval_seconds)

            # кора → тело: затянувшаяся низкая когерентность стягивает связь Курамото
            from core.phase_dynamics import converge_reason
            reason = converge_reason(
                self.substrate.wave_observer._coh_history, self.loop.ts,
                self._last_converge_ts, self.converge_cooldown_seconds)
            if reason:
                _coh = self.substrate.wave_observer._coh_history
                severity = max(0.0, min(1.0, 1.0 - float(_coh[-1]))) if _coh else 0.5
                self.substrate.phase_dynamics.converge_K(self.converge_K_gain * severity)
                self._last_converge_ts = self.loop.ts
                self._emit_event("converge", {"loop_ts": float(self.loop.ts), "reason": reason,
                                              "urgency": 0.0, "source": "substrate"})

            for evt in result["events"]:
                recalled_text = ""
                recalled_source = ""
                if evt.kind == "recall":
                    rc = (evt.context or {}).get("recalled_context", {})
                    recalled_text = str(rc.get("text", ""))[:200]
                    recalled_source = str(rc.get("source", ""))
                    if recalled_source == "visual":
                        continue
                self._emit_event("wave_event", {
                    "event_kind": evt.kind, "coherence": float(evt.coherence),
                    "text": recalled_text, "source": recalled_source,
                    "similarity": (evt.context or {}).get("similarity"), "loop_ts": float(evt.ts),
                })
                if evt.kind == "focus":
                    self._ignition_ts = self.loop.ts
                # диссонанс: поле спрашивает себя о причине — окно веры грузится из недавнего и
                # достраивается по `W_asym`; найденная причина входит в волну своим текстом
                if (evt.kind == "dissonance"
                        and (self.loop.ts - self._last_wave_probe_ts >= self.wave_probe_cooldown_seconds)):
                    try:
                        _recent = [nd for nd in self.graph.committed_nodes()
                                   if nd.embedding and nd.type in ("user_message", "book_text")]
                        if _recent:
                            from process.chat import load_belief_window
                            _emb = _np.asarray(_recent[-1].embedding, dtype=float)
                            load_belief_window(self, _emb)
                            if _bc.n_nodes >= 2:
                                comp = _bc.causal_completion_embed(_emb)
                                if comp.get("cause"):
                                    cnode = self.graph.get_node(int(comp["cause"][0]))
                                    if cnode is not None:
                                        self._ingest_node_to_wave(int(cnode.id), source="causal_resolve")
                                        self._emit_event("causal_resolve", {
                                            "cause_node_id": int(cnode.id), "trigger": "dissonance"})
                                        self._last_wave_probe_ts = self.loop.ts
                    except Exception:
                        swallowed()

            # хеббовское — в меру здоровья паттерна, сильнее сразу после зажигания фокуса
            from core.state_vector import CHEM_AXES
            _health = self._current_pattern_health()
            _lr_ign = 1.6 if (self.loop.ts - self._ignition_ts) < 2.0 else 1.0
            _hebb_baseline = _np.zeros(self.loop.state.units.shape[0])
            _hebb_baseline[:len(CHEM_AXES)] = 0.5
            self.substrate.couplings.hebbian_update(
                self.loop.state.units, lr=1e-5 * _health * _lr_ign, baseline=_hebb_baseline)
            if not _np.all(_np.isfinite(self.substrate.couplings.w)):
                self.substrate.couplings.w = _np.nan_to_num(self.substrate.couplings.w, nan=0.0, posinf=1.0, neginf=-1.0)
            _np.clip(self.substrate.couplings.w, -1.0, 1.0, out=self.substrate.couplings.w)
            _np.fill_diagonal(self.substrate.couplings.w, 0.0)
            self.substrate.phase_dynamics.hebbian_update(self.loop.state.body, lr=2e-5 * _health * _lr_ign)
            if not _np.all(_np.isfinite(self.substrate.phase_dynamics.K)):
                self.substrate.phase_dynamics.K = _np.nan_to_num(self.substrate.phase_dynamics.K, nan=0.0, posinf=1.0, neginf=-1.0)
            _np.clip(self.substrate.phase_dynamics.K, -1.0, 1.0, out=self.substrate.phase_dynamics.K)
            _np.fill_diagonal(self.substrate.phase_dynamics.K, 0.0)

            coh = (self.substrate.wave_observer._coh_history[-1]
                   if self.substrate.wave_observer._coh_history else 0.0)
            self._tick_history.append({
                "tick": self.loop.tick_count, "ts": self.loop.ts,
                "balance": balance(self.loop.state), "coherence": float(coh),
                "distinctness": float(distinctness(self.loop.state.body)),
                "named_state": named_state(self.loop.state),
                "valence": float(self.loop.state.aux[0]),
                "F": total_inhibition(self.loop.state, self.substrate.posteriors),
                "energy": float(self.substrate.energy),
            })
            if len(self._emitted_events) > 100:
                self._emitted_events = self._emitted_events[-100:]

            _settled = self._detect_settling()
            if _settled:
                self._emit_event("settled", _settled)
                if _settled.get("itog"):
                    _tr = getattr(self, "_thought_trail", None) or []
                    _tr.append({"itog": list(_settled["itog"])[:5], "t": int(self.loop.tick_count)})
                    self._thought_trail = _tr[-6:]
                self._voice_async(lambda: self._on_settle_voice(_settled))

            from process.listen_reply import maybe_listen_reply
            maybe_listen_reply(self)

    def start_auto_tick(self, interval_seconds: float = 0.2) -> None:
        from api.daemons import start_auto_tick
        start_auto_tick(self, interval_seconds=interval_seconds)

    def stop_auto_tick(self) -> None:
        from api.daemons import stop_auto_tick
        stop_auto_tick(self)

    def pause_tick(self) -> None:
        self._tick_paused = True

    def resume_tick(self) -> None:
        self._tick_paused = False

    def auto_tick_status(self) -> dict[str, Any]:
        from api.daemons import auto_tick_status
        return auto_tick_status(self)

    # ── присутствие ───────────────────────────────────────────────────────────────────

    def _mark_user_activity(self) -> None:
        import time as _t
        self._last_user_activity_ts = _t.time()

    def _user_present(self, window: float | None = None) -> bool:
        import time as _t
        w = self._user_present_window_seconds if window is None else window
        if w <= 0:
            return False
        return (_t.time() - float(self._last_user_activity_ts)) < float(w)

    def current_focus(self) -> "str | None":
        """Один объект внимания: собеседник, пока он здесь; иначе ничего не держит сцену."""
        return "собеседник" if self._user_present() else None

    def session_indices(self, session_id: str) -> list[int]:
        return list(self._active_sessions.get(session_id, []))

    # ── разговор ──────────────────────────────────────────────────────────────────────

    def chat(self, text: str, session_id: str | None = None,
             prev_session_indices: list[int] | None = None,
             history_override: list[dict] | None = None,
             focus_thread: bool = False) -> tuple[str, dict, int, list[str], list[dict]]:
        """Круг разговора (`process.chat.execute`). Возвращает (ответ, снимок, id узла ответа,
        строки резонанса, элементы резонанса)."""
        from process.chat import execute
        if text:
            self._absorb_input_surprise(text)
            import numpy as _np
            tp = _np.asarray(self._dialog_resonance_adapter().encode(text, self.text_encoder),
                             dtype=float) % (2 * _np.pi)
            ev_val, ev_int = self._evoked_affect(tp)
            if ev_int > 0.0:
                self.loop._pending_felt_valence = float(ev_val)
                from core.appraisal import arousal_offsets
                ne, ach = arousal_offsets(ev_int)
                self.loop.state.chem[2] = float(_np.clip(self.loop.state.chem[2] + ne, 0.05, 1.45))
                self.loop.state.chem[3] = float(_np.clip(self.loop.state.chem[3] + ach, 0.05, 1.45))
        result = execute(self, text, session_id=session_id, prev_session_indices=prev_session_indices,
                         history_override=history_override, focus_thread=focus_thread)
        response_text = result[0]
        if isinstance(response_text, str) and response_text:
            self._absorb_own_utterance(response_text)
        return result

    def _dialog_resonance_adapter(self):
        """Один адаптер (64 фазы) на оба конца петли разговора: свой прошлый ответ и нынешний вход."""
        adapter = getattr(self, "_resonance_text_adapter", None)
        if adapter is None:
            from adapters.phase_text import PhaseTextAdapter, TEXT_PHASE_DIM
            adapter = PhaseTextAdapter(n_phases=TEXT_PHASE_DIM, projection_seed=42)
            self._resonance_text_adapter = adapter
        return adapter

    def _compute_dialog_rpe(self, current_text: str) -> "float | None":
        """Близость входа к своему прошлому ответу ∈ [0, 1]; None без предсказания или при устаревшем."""
        import numpy as _np
        import time as _t
        from core.phase_memory import phase_proximity
        if self._last_response_phases is None:
            return None
        if _t.time() - float(self._last_response_ts) > float(self._dialog_rpe_max_age_s):
            return None
        if not (current_text and current_text.strip()):
            return None
        try:
            cur = _np.asarray(self._dialog_resonance_adapter().encode(current_text, self.text_encoder),
                              dtype=float) % (2 * _np.pi)
        except Exception:
            return None
        if cur.shape != self._last_response_phases.shape:
            return None
        return float((phase_proximity(cur, self._last_response_phases) + 1.0) / 2.0)

    def _apply_dialog_feedback(self, rpe: "float | None") -> None:
        """Ошибка предсказания ответа идёт в химию и память: 5HT (уверенность в модели), LTP/LTD по
        снимкам, кормившим прошлый ответ, NE через голубое пятно, авторство в felt-sense; отрицательная —
        впитывается постериорами как состояние, которое привело к промаху."""
        if rpe is None:
            return
        delta = float(rpe) - 0.5
        chem = self.loop.state.chem
        chem[1] = max(0.05, min(1.45, float(chem[1]) + self.dialog_rpe_5ht_gain * delta))
        for snap in list(self._last_chain_snap_refs):
            try:
                snap.weight = max(0.0, float(snap.weight) + self.dialog_rpe_ltp_gain * delta)
            except Exception:
                swallowed()
        self.substrate.locus_coeruleus.trigger(chem, abs(delta), gain=self.dialog_rpe_ne_gain,
                                               source="dialog", ts=self.loop.ts)
        prox_ctx = (self._last_input_surprise or {}).get("prox_context")
        agency_delta = (max(float(rpe), (float(prox_ctx) + 1.0) / 2.0) - 0.5) if prox_ctx is not None else delta
        self.loop._pending_felt_agency = agency_delta
        if agency_delta <= -0.05:
            from core.state_vector import CHEM_AXES
            for i, axis in enumerate(CHEM_AXES):
                p = self.substrate.posteriors.get(axis)
                if p is not None:
                    try:
                        p.absorb(float(chem[i]))
                    except Exception:
                        swallowed()

    def _track_response_for_dialog_rpe(self, response_text: str, chain_snap_refs: list | None = None) -> None:
        """Запомнить проекцию своего ответа и снимки, что его кормили, — судить следующим входом."""
        import numpy as _np
        import time as _t
        text = (response_text or "").strip()
        if not text:
            self._last_response_phases = None
            self._last_chain_snap_refs = []
            self._last_response_ts = -float("inf")
            return
        try:
            ph = self._dialog_resonance_adapter().encode(text, self.text_encoder)
            self._last_response_phases = _np.asarray(ph, dtype=float) % (2 * _np.pi)
        except Exception:
            self._last_response_phases = None
        self._last_chain_snap_refs = list(chain_snap_refs or [])
        self._last_response_ts = float(_t.time())

    def _llm_active(self) -> bool:
        """Есть ли рот: локальный сервер без ключа или удалённый с ключом."""
        cfg = getattr(self.llm_gateway, "config", None)
        url = getattr(cfg, "api_url", "") if cfg is not None else ""
        if not url:
            return False
        if "localhost" in url or "127.0.0.1" in url:
            return True
        return bool(getattr(cfg, "api_key", ""))

    def _llm_busy(self) -> bool:
        """Один рот: пока голос производится, второй не начинается."""
        t = self._voice_thread
        return t is not None and t.is_alive()

    def _ingest_node_to_wave(self, nid: int, source: str) -> None:
        """Текст узла графа входит в гиппокамп своим следом (как реплика)."""
        try:
            node = self.graph.get_node(int(nid))
            if node is not None and getattr(node, "text", None):
                from process.chat import ingest_text_to_wave
                ingest_text_to_wave(self, str(node.text), source=source)
        except Exception:
            swallowed()

    # ── осевшая мысль → слово ─────────────────────────────────────────────────────────

    def _expand_keys(self, key, _depth: int = 0) -> list:
        """Ключ чанка → читаемые листья: именованный подчанк есть лист на любой глубине, безымянный
        раскрывается на уровень, конкрет — сам."""
        bc = self.substrate.belief_core
        if _depth > 4 or not str(key).startswith("chunk:"):
            return [key]
        if bc.chunk_name(key):
            return [key]
        out = []
        for m in bc.chunk_members(key):
            out.extend(self._expand_keys(m, _depth + 1))
        return out

    def _readable_itog(self, decode) -> list:
        """Понятия осевшего портрета словами: именованный чанк — своим словом, конкрет — текстом узла."""
        concepts, seen = [], set()
        bc = self.substrate.belief_core
        keys = list(decode.keys()) if isinstance(decode, dict) else list(decode)
        for key in keys:
            for m in self._expand_keys(key):
                nm = bc.chunk_name(m)
                if nm:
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
        """«Придумал»: движение резонатора над покоем поднялось на возмущении и опустилось обратно —
        поле сошлось. Скорость упала, не когерентность; подъём выше базы+1.5σ взводит, спад к базе даёт
        событие один раз. Возвращает ИТОГ на фронте оседания, иначе None."""
        import numpy as _np
        cr = self.substrate.cortical_resonator
        if getattr(cr, "last_velocity", None) is None:
            return None
        raw = float(_np.mean(_np.abs(cr.last_velocity - cr.intrinsic_velocity)))
        sm = self._coupling_smooth
        coupling = raw if sm is None else 0.75 * sm + 0.25 * raw
        self._coupling_smooth = coupling
        b = self._coupling_baseline
        if b is None:
            self._coupling_baseline = coupling
            self._coupling_spread = 0.0
            self._coupling_armed = False
            self._settle_cooldown = 0
            return None
        cd = self._settle_cooldown
        if cd > 0:
            self._settle_cooldown = cd - 1
        armed = self._coupling_armed
        sp = self._coupling_spread
        if coupling > b + 1.5 * sp:
            if cd <= 0:
                self._coupling_armed = True
            return None
        if not armed:
            a = 0.05
            self._coupling_baseline = (1 - a) * b + a * coupling
            self._coupling_spread = (1 - a) * sp + a * abs(coupling - self._coupling_baseline)
            return None
        if coupling <= b + 0.5 * sp:
            self._coupling_armed = False
            self._settle_cooldown = 20
            bc = self.substrate.belief_core
            itog = None
            if bc.n_nodes >= 2:
                try:
                    hp = bc.held_portrait()
                    if hp:
                        itog = self._readable_itog(hp[2])
                        if itog and tuple(itog) == getattr(self, "_settled_last_itog", None):
                            return None
                        self._settled_last_itog = tuple(itog)
                except Exception:
                    swallowed()
            return {"itog": itog, "coupling": round(coupling, 3)}
        return None

    def _voice_async(self, fn) -> None:
        """Голос вне такта: блокирующий вызов рта не должен держать цикл; один рот — один голос."""
        import threading as _th
        t = self._voice_thread
        if t is not None and t.is_alive():
            return
        th = _th.Thread(target=fn, daemon=True)
        self._voice_thread = th
        th.start()

    def _on_settle_voice(self, settled: dict) -> None:
        """На оседании: назвать свежий безымянный чанк, затем произнести осевшую мысль."""
        try:
            self._maybe_name_chunk()
        except Exception:
            swallowed()
        self._maybe_voice_settled(settled)

    def _maybe_voice_settled(self, settled: dict) -> None:
        """Мысль дозрела — язык кладёт её в слова; она входит в волну как своя («сам додумался»)."""
        itog = settled.get("itog") or []
        if len(itog) < 2:
            return
        import time as _t
        if not (self._llm_active() and not self._llm_busy()):
            return
        prompt = (f"У тебя собралась мысль, в ней сошлись: {', '.join(str(x)[:40] for x in itog[:6])}. "
                  "Скажи эту мысль ОДНОЙ живой фразой от первого лица — что именно связалось или пришло; "
                  "не объясняй, не перечисляй, без кавычек.")
        try:
            text = self.llm_gateway.chat(prompt, self.substrate, self.loop.state,
                                         graph=None, text_encoder=None, rag_top_k=0, runtime=self).strip()
        except Exception:
            return
        if not text:
            return
        mid = None
        try:
            mid = self.graph.add_node(text[:300], node_type="baddle_response", topic="chat",
                                      extras={"via": "settled_thought"})
        except Exception:
            swallowed()
        self._emit_event("thought", {"text": text[:400], "itog": itog[:6],
                                      "node_id": int(mid) if mid is not None else None})
        try:
            from process.chat import ingest_text_to_wave
            ingest_text_to_wave(self, text, source="settled_thought")
        except Exception:
            swallowed()

    def _maybe_name_chunk(self) -> None:
        """Безымянному долговременному чанку — слово: язык предлагает по членам, волна принимает
        (`name_gate`) только если слово резонирует с чанком выше случайного."""
        import numpy as _np
        bc = self.substrate.belief_core
        if not getattr(bc, "_durable_chunks", None):
            return
        held = set(bc.held_keys())
        cands = [k for k in bc._durable_chunks
                 if str(k).startswith("chunk:") and not bc.chunk_name(k) and k in held]
        if not cands:
            return
        key = cands[0]
        members = self._readable_itog({key: None})
        if len(members) < 2:
            return
        if not (self._llm_active() and not self._llm_busy()):
            return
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
        if bc.name_chunk(key, name, nph):
            try:
                self.graph.add_node(name, node_type="chunk_name", topic="abstraction",
                                    extras={"names_chunk": str(key), "members": members[:6]})
            except Exception:
                swallowed()
            self._emit_event("chunk_named", {"name": name, "members": members[:6], "chunk": str(key)})

    # ── события наружу ────────────────────────────────────────────────────────────────

    def _emit_event(self, kind: str, payload: dict) -> None:
        """Событие всем подписчикам SSE (не блокирует); телеметрия в историю не пишется."""
        import time as _time
        evt = {**payload, "kind": kind, "ts": _time.time(), "loop_ts": float(self.loop.ts)}
        from process.listen_reply import maybe_buffer_event
        maybe_buffer_event(self, kind, evt)
        if kind not in _TELEMETRY_KINDS:
            self._emitted_events.append(evt)
        for q in list(self._event_subscribers):
            try:
                q.put_nowait(evt)
            except Exception:
                swallowed()

    def _emit_prediction_error(self, source: str, magnitude, trigger: str = "",
                               verdict=None, ne=None) -> None:
        """Всплеск ошибки предсказания наружу — где удивился, насколько, чем; по источнику не чаще 0.4 с."""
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
        if now - last.get(source, 0.0) < 0.4:
            return
        last[source] = now
        self._emit_event("prediction_error", {
            "source": source, "magnitude": round(mag, 3), "trigger": str(trigger or "")[:80],
            "verdict": verdict, "ne": round(float(ne), 3) if ne is not None else None,
        })

    # ── чтения состояния ──────────────────────────────────────────────────────────────

    def _cone_q(self) -> float:
        """Собранность момента: где `q_factor` стоит относительно своего обычного, ∈ [0, 1]."""
        from core.projections import q_factor as _qf
        q = float(_qf(self.substrate.posteriors, body_phases=self.loop.state.body))
        seen = self._cone_seen
        if len(seen) < 64:
            return q
        import numpy as _np
        a = _np.fromiter(seen, dtype=float)
        m, sd = float(a.mean()), float(a.std())
        if sd < 1e-9:
            return 0.5
        return float(min(1.0, max(0.0, 0.5 + (q - m) / (2.0 * 2.0 * sd))))

    def _current_pattern_health(self) -> float:
        """Здоровье паттерна = когерентность (ритмы сцеплены); пустая история — 1."""
        try:
            _coh_hist = self.substrate.wave_observer._coh_history
            if not _coh_hist:
                return 1.0
            return float(max(0.0, min(1.0, _coh_hist[-1])))
        except Exception:
            return 1.0

    def _current_phase_signature(self) -> "np.ndarray":
        """Прожитый момент как фазы (тело ⊕ аффект) — адрес для памяти и штампов узлов."""
        return self._state_phase_signature()

    def _current_sync_regime(self) -> str:
        from core.projections import sync_regime as _sync_regime_proj
        return _sync_regime_proj(self.loop.state)

    def _embed_node_text(self, text: str) -> list[float] | None:
        try:
            return self.text_encoder.encode(text).tolist()
        except Exception:
            return None

    def _stamp_substrate_context(self) -> dict:
        """Штамп субстрата на каждый новый узел графа: время, режим, здоровье, фазы момента."""
        out: dict = {
            "phases_ts": float(self.loop.ts),
            "sync_regime": str(self._current_sync_regime()),
            "pattern_health": float(self._current_pattern_health()),
        }
        import numpy as _np
        arr = _np.asarray(self._current_phase_signature(), dtype=float)
        if arr.size > 0:
            out["phases_at_creation"] = [float(v) for v in arr]
        return out

    def state_snapshot(self) -> dict[str, Any]:
        from process.state_snapshot import snapshot
        return snapshot(self)

    def trajectory(self, limit: int = 100) -> list[dict]:
        return list(self._tick_history)[-limit:]
