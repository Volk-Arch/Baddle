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

from core.diffusion_dynamics import total_inhibition
from core.main_loop import MainLoop
from core.phase_dynamics import distinctness
from core.projections import balance, named_state
from core.soul import Substrate
from process.llm_gateway import LLMConfig, LLMGateway

from .runtime_sensors import SensorsMixin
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
        self._chat_turns: list[dict] = []                 # лента реплик — своих и собеседника (в бандле)
        # органы и следы чувств, рождающиеся первым кадром или звуком, объявлены на самом органе (`SensorsMixin`,
        # умолчания класса) — их читают и пробы, собирающие глаз без рантайма
        self._drive_run = None                            # живой прогон мира (`routes/sensors`)
        self._listen_turn = None                          # ход слушания (`process/listen_reply`)
        self._thought_trail: list = []                    # последние осевшие итоги
        self._settled_last_itog = None
        self._pe_last_ts: dict = {}                       # последняя ошибка предсказания по источнику
        # присутствие собеседника — что чат и слух знают о том, кто рядом
        self._last_user_activity_ts: float = 0.0
        self._user_present_window_seconds: float = 90.0
        self._last_audio_ts: float = -float("inf")
        self._audio_active_window_s: float = 1.0
        self._radio_feed = None
        self._radio_error: "str | None" = None
        self._ignition_ts: float = -float("inf")
        # вход как речь (process/chat): сюрприз — причинная ошибка ядра, новизна — незнакомые слова
        self._last_input_surprise: dict | None = None
        self._last_llm_params: dict = {}                  # параметры последнего вызова языка (оптика Q → температура…)
        self._last_llm_system_prompt: str = ""            # его системный промпт (окно для проб и царь-прогона)
        self._last_heard: "tuple[str, Any] | None" = None  # последнее слово и его фазы — поле продолжает его само
        self._last_self_estranged: bool = False           # «не я сейчас» — узнавание себя ниже своей истории (`chat._self_estranged`)
        self._theme: list = []                            # держимые слова без хабов (`field_theme`)
        self._thought_steps: int = 0                      # сколько шагов мысль прошла сама (`_think_step`)
        self._self_recognition_hist: list[float] = []
        # чей голос — профили людей по тембру (core/voice_identity)
        self._identity_profiles: list[dict] = []
        self._active_profile: int | None = None
        self._identity_unfam_alpha: float = 0.5
        self._voice_unfamiliarity: float = 0.0
        self._last_voice_identity: dict | None = None
        from process.hearing import LearnedHearing
        self._hearing = LearnedHearing(succession=self._word_after)   # ухо есть с рождения: текст читается им, рот учит его
        self._speaking_until: float = 0.0
        self._own_voice_sig = None
        self._own_voice_n: float = 0.0
        self._voice_familiar_threshold: float = 0.15
        self._voice_stranger_threshold: float = 0.30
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
        self._tick_thread: Optional[Any] = None
        self._tick_stop_event: Optional[Any] = None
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
        self._motor_steer: float = 0.0
        self._motor_throttle: float = 0.3
        self._prev_crash_kinds: int = 0
        # кора: одно поле для слуха, смысла, тела, веры, акта и вестибуляра
        self._cortical_channels: _np.ndarray = _np.zeros(self.substrate.cortical_resonator.n_channels)
        self._cortical_gain: _np.ndarray = _np.ones(self.substrate.cortical_resonator.n_channels)
        import os as _os
        self.substrate.cortical_resonator.clamped = _os.environ.get("BADDLE_CORTEX_CLAMP", "") == "1"   # судья 40: зажим
        self._channel_precision: _np.ndarray = _np.ones(self.substrate.cortical_resonator.n_channels)
        self._relay_wake: float = 1.0
        self._relay_attention: dict = {"phonemic": 1.0}     # реле речи: до первого слова ничего не адаптировано
        self._relay_pe_max: dict = {}
        from adapters.phase_cochlear import PHONEMIC_DIM
        from adapters.phase_belief import BELIEF_DIM
        from adapters.eye import SHARP_CAM
        from adapters.vestibular import VESTIBULAR_DIM
        from adapters.phase_motor import MotorPhaseAdapter, MOTOR_DIM, MOTOR_CHANNELS
        self._cortical_audio_adapter = self._hearing._adapter           # одна улитка: ухо, кора, голос
        self._motor_acts: dict = {c: 0.0 for c in MOTOR_CHANNELS}        # акты есть с рождения — все в покое
        self._disc_scales: dict = {}                                     # шкалы покоя граней дискомфорта — первая проба грани и есть её шкала
        # удержание взгляда потока (`saccade.hold_gaze`): клетка · сколько тактов держится · свой максимум · направление
        self._gaze_hold: dict = {"cell": None, "n": 0.0, "max": 0.0, "dir": None, "land": None, "well": None, "extent": 0.0}
        self._cortical_motor_adapter = MotorPhaseAdapter()
        _bel_end = PHONEMIC_DIM + 3 + BELIEF_DIM
        self.CORTICAL_PHONEMIC_SLOTS = (0, PHONEMIC_DIM)                # как звучит (ухо, рот-внутри, свой мотор)
        self.CORTICAL_BODY_SLOTS = (PHONEMIC_DIM, PHONEMIC_DIM + 3)
        self.CORTICAL_BELIEF_SLOTS = (PHONEMIC_DIM + 3, _bel_end)       # что держит поле — и есть смысл
        self.CORTICAL_MOTOR_SLOTS = (_bel_end, _bel_end + MOTOR_DIM)
        _mot_end = _bel_end + MOTOR_DIM
        self.CORTICAL_VESTIBULAR_SLOTS = (_mot_end, _mot_end + VESTIBULAR_DIM)
        self._feel_gravity(fov_deg=SHARP_CAM[1])            # родился стоя, прямо и без тяги — объявлено, не подставлено
        from process.sound_memory import SoundMemory
        self.sound_memory = SoundMemory(self)
        self._cone_seen = deque(maxlen=2048)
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
                float(self._relay_attention["phonemic"]), float(_ready))
            # одно поле: насколько мысль держит ум сейчас — восприятие и мысль соперничают
            from core.projections import _named_state_memberships as _nsm
            _flow = float(_nsm(self.loop.state)["flow"])
            # ход мысли — внутренняя речь: поле шагает по «что за чем» от самого сильного держимого слова, шаг
            # держит следующее слово (окно освежается им же), а где продолжить нечем — мысль гаснет сама
            _bc.accrete_window(self._think_step(_bc), fray=1.0, decay=0.85 + 0.15 * _flow, capacity=0, chunk_min=0,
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
                        if self._last_heard is not None and _bc.n_nodes >= 2:
                            from process.chat import word_of
                            comp = _bc.causal_completion(self._last_heard[1])
                            if comp.get("cause"):
                                self._emit_event("causal_resolve", {
                                    "word": self._last_heard[0], "cause": word_of(comp["cause"][0]),
                                    "trigger": "dissonance"})
                                self._last_wave_probe_ts = self.loop.ts
                    except Exception:
                        swallowed()

            # хеббовское на связи тела — в меру здоровья паттерна, сильнее сразу после зажигания фокуса
            #   (⊗ 09-14: матрица связей S1 `couplings.w` снята — училась каждый такт с 05-16 без единого читателя)
            _health = self._current_pattern_health()
            _lr_ign = 1.6 if (self.loop.ts - self._ignition_ts) < 2.0 else 1.0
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
                    self._thought_trail.append({"itog": list(_settled["itog"])[:5], "t": int(self.loop.tick_count)})
                    self._thought_trail = self._thought_trail[-6:]
                self._voice_async(lambda: self._on_settle_voice(_settled))

            from process.listen_reply import maybe_listen_reply
            maybe_listen_reply(self)

    def start_auto_tick(self, interval_seconds: float = 0.2) -> None:
        from api.daemons import start_auto_tick
        start_auto_tick(self, interval_seconds=interval_seconds)

    def stop_auto_tick(self) -> None:
        from api.daemons import stop_auto_tick
        stop_auto_tick(self)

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
             history_override: list[dict] | None = None) -> tuple[str, dict, int, list[str]]:
        """Круг разговора (`process.chat.execute`). Возвращает (ответ, снимок, id узла ответа, строки резонанса)."""
        from process.chat import execute
        return execute(self, text, session_id=session_id, prev_session_indices=prev_session_indices,
                       history_override=history_override)

    def _word_after(self, word: str) -> tuple:
        """ЧТО ОБЫЧНО СЛЕДУЕТ ЗА СЛОВОМ — ухо спрашивает общее ядро (`next_of`, тот же закон, что у мысли), а не второй
        словарь в себе (09-15). → (слово | None, уверенность ∈ [0, 1])."""
        k, c = self.substrate.belief_core.next_of(f"слово:{word}", adapt=False)
        return (k[len("слово:"):] if k is not None and k.startswith("слово:") else None), float(min(1.0, max(0.0, c)))

    def _think_step(self, bc) -> list:
        """Один шаг мысли — один закон на двух ярусах (09-14, Игорь: «предложение кладётся как чанк, внутри него
        слова; мышление скачет между чанками и внутренностями»). От самого сильного держимого узла — ВБОК по `W_asym`
        среди своей популяции (слово → слово внутри предложения, чанк → чанк между предложениями; ребро несёт
        информацию, не вес — 38; усталость узла входит в сравнение, петля выдыхается сама); слово в тупике поднимается
        ВВЕРХ — в чанк, где стоит (оседание среди контейнеров); чанк без продолжения спускается ВНИЗ — в свежего члена.
        Всё — резонанс: `W_asym` есть несимметричная часть связи, вверх и вниз — перекрытие суперпозиции с членом.
        Возвращает [(ключ, фазы)] для окна или [] — мысль гаснет, окно только осыпается."""
        import numpy as _np
        kinds = ("слово:", "chunk:")
        held = [k for k in bc.held_keys() if str(k).startswith(kinds)]
        nxt = None
        for k in held:                                # тупик у сильнейшего — следующий держимый
            chunk = str(k).startswith("chunk:")
            lat, lo = bc.next_of(k, adapt=False)                                              # вбок
            ver, vo = (bc.member_of(k, adapt=False) if chunk else bc.container_of(k, adapt=False))   # вниз · вверх
            # ⊙ Проекция по ребру (1…3) и перекрытие суперпозиции с членом (0.2…0.5) — разные единицы, сравнивать их
            #   нельзя (мерено 09-14: вбок всегда побеждало, мысль кружила по кольцу чанков); между ярусами решает
            #   СВЕЖЕСТЬ — тот же закон, что гасит петлю из двух слов: пройденное устало, непройденное манит.
            if lat is not None and lo > 0.0 and (ver is None or bc.freshness(lat) >= bc.freshness(ver)):
                nxt = lat
            elif ver is not None and vo > 0.0:
                nxt = ver
            if nxt is not None and str(nxt).startswith(kinds):
                break
            nxt = None
        if nxt is None:                               # шаг — где ребро несёт хоть что-то (38)
            nxt = self._cortex_reminds(bc)           # …или кора напоминает, что обычно держится при этом теле и виде (40)
        if nxt is None:
            if bc.n_nodes:
                bc._adapt_nodes(_np.zeros(bc.n_nodes))    # шага нет — усталость спадает тем же законом (0.99 за такт)
            return []
        ph = bc._nodes.get(nxt)
        if ph is None:
            return []
        bc.tire(nxt)                                  # шаг есть присутствие: пройденный узел устаёт
        self._thought_steps += 1
        return [(nxt, ph)]

    def _cortex_reminds(self, bc) -> "str | None":
        """ЗРЕНИЕ И ТЕЛО ДВИГАЮТ МЫСЛЬ ЧЕРЕЗ КОРУ (40; Игорь 09-15: «кора — место сцепки всего со всем»): достроенный
        по юнитам слот веры — портрет, который кора привыкла видеть при нынешнем теле, взгляде и звуке; узел ядра, что
        ближе всего к нему, — то, что кора напоминает. Засчитывается, когда уверенность достройки выступает над своей
        историей и узел не хаб; читается в тупике мысли, где ребро не несёт ничего."""
        import numpy as _np
        cr = self.substrate.cortical_resonator
        s, e = self.CORTICAL_BELIEF_SLOTS
        ph, conf = cr.complete(s, e)
        c = float(conf.mean())
        if not cr.completion_bar("belief", c):
            return None
        from adapters.phase_belief import belief_taps
        idx = belief_taps(bc.n, e - s)
        theta = _np.zeros(bc.n)
        theta[idx[:min(e - s, idx.size)]] = ph[:min(e - s, idx.size)]
        best = None
        for k, ov in bc.decode(theta, bar=0.25).items():
            if str(k).startswith(("слово:", "chunk:")):
                best = str(k)
                break
        if best is None:
            return None
        return best

    def _record_turn(self, role: str, text: str, via: str = "") -> int:
        """Реплика в ленту разговора (в бандле). Возвращает её индекс — ручку карточки и сеанса."""
        import time as _t
        self._chat_turns.append({"role": str(role), "text": str(text or "")[:4000], "ts": float(_t.time()),
                                 "via": str(via or "")})
        return len(self._chat_turns) - 1

    def _compute_dialog_rpe(self, query_code) -> "float | None":
        """Близость кода входа к коду своего прошлого ответа ∈ [0, 1]; None без предсказания или при устаревшем."""
        import numpy as _np
        import time as _t
        from core.phase_memory import phase_proximity
        if self._last_response_phases is None or query_code is None:
            return None
        if _t.time() - float(self._last_response_ts) > float(self._dialog_rpe_max_age_s):
            return None
        cur = _np.asarray(query_code, dtype=float) % (2 * _np.pi)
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
        agency_delta = delta
        self.loop._pending_felt_agency = agency_delta
        if agency_delta <= -0.05:
            from core.state_vector import CHEM_AXES
            for i, axis in enumerate(CHEM_AXES):
                self.substrate.posteriors[axis].absorb(float(chem[i]))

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
        from process.chat import text_code
        try:
            ph = text_code(self, text)                   # свой ответ слышу: ухо учит его слова, ядро не трогается
            self._last_response_phases = None if ph is None else _np.asarray(ph, dtype=float) % (2 * _np.pi)
        except Exception:
            self._last_response_phases = None
        self._last_chain_snap_refs = list(chain_snap_refs or [])
        self._last_response_ts = float(_t.time())

    def _llm_active(self) -> bool:
        """Есть ли рот: локальный сервер без ключа или удалённый с ключом."""
        cfg = self.llm_gateway.config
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
        """Понятия осевшего портрета словами: именованный чанк — своим словом, конкрет — своим словом."""
        from process.chat import word_of
        concepts, seen = [], set()
        bc = self.substrate.belief_core
        keys = list(decode.keys()) if isinstance(decode, dict) else list(decode)
        for key in keys:
            for m in self._expand_keys(key):
                nm = bc.chunk_name(m)
                w = (nm.strip() if nm else word_of(m))[:50]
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
        if cr.last_velocity is None:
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
                        if itog and tuple(itog) == self._settled_last_itog:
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
            text = self.llm_gateway.chat(prompt, self.substrate, self.loop.state, runtime=self).strip()
        except Exception:
            return
        if not text:
            return
        mid = self._record_turn("baddle", text[:300], via="settled_thought")
        self._emit_event("thought", {"text": text[:400], "itog": itog[:6], "node_id": int(mid)})
        try:
            from process.chat import read_into_field
            read_into_field(self, text, source="settled_thought", tick=False)   # своя мысль входит в поле — «сам додумался»
        except Exception:
            swallowed()

    def _maybe_name_chunk(self) -> None:
        """Безымянному долговременному чанку — слово: язык предлагает по членам, волна принимает
        (`name_gate`) только если слово резонирует с чанком выше случайного."""
        import numpy as _np
        bc = self.substrate.belief_core
        if not bc._durable_chunks:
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
            raw = self.llm_gateway.chat(prompt, self.substrate, self.loop.state, runtime=self).strip()
        except Exception:
            return
        name = (raw.split()[0].strip(".,!?;:«»\"'()[]").lower() if raw else "")
        if not name or len(name) > 40:
            return
        nph = self._word_phases(name)                            # имя — звук в своём голосе: рот учит ухо
        if nph is None:
            return
        if bc.name_chunk(key, name, nph):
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
        last = self._pe_last_ts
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

    def state_snapshot(self) -> dict[str, Any]:
        from process.state_snapshot import snapshot
        return snapshot(self)

    def trajectory(self, limit: int = 100) -> list[dict]:
        return list(self._tick_history)[-limit:]
