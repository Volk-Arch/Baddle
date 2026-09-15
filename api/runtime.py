"""Runtime — ОДИН ПРОЦЕСС: субстрат ⊕ чувства ⊕ язык ⊕ память, такт 5 Гц.

Здесь только сборка органов в один такт и петля самого разговора: субстрат предсказывает ответ,
ответ его удивляет (5HT, LTP/LTD по снимкам, NE). Вход глаза и два расписания мига — `runtime_sensors`,
сами органы (ухо · место · вещь · взгляд · руль · эпизоды · вестибуляр) — `process/`, прожитый момент —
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
        self._thought_trail: list = []                    # последние бои мысли — их путь словами (UI, царь)
        # ⊙ БОЙ МЫСЛИ (09-16, Игорь: «мышление толкается одним из чувств, движется, субстрат говорит, потом оседает и
        #   останавливается»): толчок чувства — узел, вошедший в окно НЕ ходом мысли — открывает бой; ход идёт от курсора
        #   по «за чем», перенося энергию держимого, а не создавая её; бой кончается, когда хода нет; закрытый бой
        #   озвучивается один раз, если его не озвучил ответ собеседнику или он не есть эхо своих же слов (`voiced`).
        self._bout: dict = {"open": False, "voiced": True, "cursor": None, "path": [], "ticks": 0, "id": 0}
        # ⊙ ПЛАН — «куда домыслил» (09-16, Игорь: «действия направляются тем, куда домыслил, относительно сейчас»): места,
        #   по которым прошёл ПОСЛЕДНИЙ бой, ходивший по местам, — держится, пока мысль не пройдёт по местам снова (взгляд
        #   на вещь или слово открывает свой бой, но план не стирает). Читают руль (`Wheel._pursuit`) и судья.
        self._plan: list = []
        self._plan_id: int = -1                           # бой, чей путь лежит в плане
        self._held_seen: set = set()                      # что окно держало в конце прошлого такта (толчок = новое сверх этого)
        # ⊙ ДАВЛЕНИЕ СНА (09-16, Игорь: «отключать мышление по мере накопления… когда всё забито и новое сливается со
        #   старым»): масса всех хранилищ (ямы, рёбра, чанки, экземпляры уха, снимки гиппокампа, ямы вещей и мест)
        #   растёт за день — SHY Тонони буквально: давление = прирост массы над массой пробуждения. Оно гасит бой
        #   мысли (энергия шага делится на 1 + давление) и зовёт ночь: в циркадном окне — при любом приросте, а
        #   удвоившаяся масса зовёт её в любой час (двухпроцессная модель сна: S ⊕ C). `_mass_waking` едет в связке.
        self._mass_waking: float = 0.0
        self._pressure: float = 0.0
        self._pe_last_ts: dict = {}                       # последняя ошибка предсказания по источнику
        # вход как речь (process/chat): сюрприз — причинная ошибка ядра, новизна — незнакомые слова
        self._last_input_surprise: dict | None = None
        # ⊙ ПРОЖИТАЯ НЕОЖИДАННОСТЬ ВХОДА (09-16): вход «из ряда вон» над своей же историей — единственный учитель
        #   постериоров (химия, приведшая к промаху, впитывается) и фазический залп голубого пятна. ⊗ Прежде постериоры
        #   учила только «диалоговая ошибка» — близость кода реплики собеседника к коду моего прошлого ответа.
        from core.primitives import Lived
        self._surprise_lived = Lived(200, 30, 2.0, robust=True)
        self._last_llm_params: dict = {}                  # параметры последнего вызова языка (оптика Q → температура…)
        self._last_llm_system_prompt: str = ""            # его системный промпт (окно для проб и царь-прогона)
        self._last_heard: "tuple[str, Any] | None" = None  # последнее слово и его фазы — поле продолжает его само
        self._theme: list = []                            # держимые слова без хабов (`field_theme`)
        self._thought_steps: int = 0                      # сколько шагов мысль прошла сама (`_think_step`)
        self._cone_seen = Lived(2048, 64)                 # добротность по тактам — «где стоит относительно обычного» (`_cone_q`)
        # ⊙ УХО — ЦЕЛЫЙ ОРГАН (`process.ear.Ear`): слышимое, радио, свой голос, чей голос, книга речью.
        #   Рождается ЗДЕСЬ, а не вместе с прочими (`_birth_organs`): ему нужна связь, которой у зрения
        #   нет — «что обычно следует за словом» читается общим ядром рта (`_word_after`).
        from process.ear import Ear
        self.ear = Ear(self)
        self.llm_gateway = LLMGateway(llm_config or _default_llm_config())
        if llm_config is None:
            self._apply_runtime_config_file()
        self.loop = MainLoop(substrate=self.substrate)
        # ⊗ 09-16: «стяжка связи тела при затянувшейся низкой когерентности» (`converge_K`, кулдаун, усиление) и
        #   «диалоговая ошибка предсказания» (5HT · LTP снимков · залп NE · авторство по близости реплики к своему
        #   прошлому ответу) сняты: первая крутила тело по собранности МЫСЛИ (провод, трижды менявший смысл),
        #   вторая была перекрытием слов двух реплик под именем предсказания. Удивление входа — одно на всех.
        self._last_rem_run_ts: float = -float("inf")
        self._tick_thread: Optional[Any] = None
        self._tick_stop_event: Optional[Any] = None
        self.tick_interval_seconds: float = 0.2
        self._emitted_events: list = []
        self._active_sessions: dict[str, list[int]] = {}
        self._tick_history: deque[dict] = deque(maxlen=200)
        self._voice_thread = None
        self._frame_memorable: bool = False               # событие мира на этом кадре (`_world_step`)
        self._video_stream = None                         # живой поток кадров — рождается первым кадром (`_stream`)
        self._cochlear_adapter = self._hearing._adapter    # одна улитка: ухо и голос
        # ⊗ 09-16: словарь своего акта (`_motor_acts` ← `_feel_act`) снят — его не читал никто, кроме пробы; акт взгляда
        #   живёт в самой фиксации (`gaze` · `verge`), акт руля — у руля (`_MotorAct`, ждущий исхода)
        # удержание взгляда потока (`saccade.hold_gaze`): клетка · сколько тактов держится · свой максимум · направление ·
        #   масштаб запуска посадки · её рунг · яма под взглядом · протяжённость найденного · кто тянул взгляд сверху
        #   («ahead» — ожидание следующего места, «held» — держимая вещь, None — никто; руль идёт за «ahead», 09-16)
        self._gaze_hold: dict = {"cell": None, "n": 0.0, "max": 0.0, "dir": None, "land": None, "k": 0,
                                 "well": None, "extent": 0.0, "pull": None}
        # ⊙ ОРГАНЫ ЗРЕНИЯ И ТЕЛА — здесь
        self._birth_organs()
        from process.sound_memory import SoundMemory
        self.sound_memory = SoundMemory(self)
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
        """Один такт: часы мира → ход мысли по полю веры → субстрат (`MainLoop`) → стяжка связи на тело
        при затянувшейся рассогласованности → события волны → хеббовское → ночь → слух."""
        import numpy as _np
        for _ in range(n):
            self.substrate.timewaves.resync_to_wall_clock()
            try:
                from core.projections import q_factor as _qf_tick
                self._cone_seen.add(float(_qf_tick(
                    self.substrate.posteriors, body_phases=self.loop.state.body)))
            except Exception:
                swallowed()
            from process.rem_cycle import maybe_run as maybe_rem
            maybe_rem(self)
            self._pressure = self._sleep_pressure()
            _bc = self.substrate.belief_core
            # одно поле: насколько мысль держит ум сейчас — восприятие и мысль соперничают
            from core.projections import _named_state_memberships as _nsm
            _flow = float(_nsm(self.loop.state)["flow"])
            # ход мысли — внутренняя речь: от курсора боя по «что за чем», шаг несёт энергию курсора (окно им не
            # освежается — оно остывает тем же законом), а где продолжить нечем или энергии нет — мысль гаснет сама
            _decay = 0.85 + 0.15 * _flow
            _step = self._think_step(_bc, _decay)
            _bc.accrete_window(_step, fray=1.0, decay=_decay, capacity=0, chunk_min=0,
                               charge=1.0 if self._frame_memorable else 0.0)
            result = self.loop.tick(dt=self.tick_interval_seconds)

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
                # ⊗ 09-16: на диссонансе здесь достраивалась причина последнего слова и уходила событием
                #   `causal_resolve` — его не читал никто (ни UI, ни проба): оседание ядра ради записи в никуда.

            # хеббовское на связи тела — в меру ПЛАСТИЧНОСТИ (ACh относительно покоя 0.5: гейт учёбы Хассельмо, та же
            #   ось, что открывает и постериорам, и чувству). ⊗ 09-16: прежде «здоровье» = собранность МЫСЛИ ⊕ ×1.6 две
            #   секунды после её фокуса — тело училось по чужому органу; ⊗ 09-14: `couplings.w` снята, читателя не было
            self.substrate.phase_dynamics.hebbian_update(self.loop.state.body, lr=2e-5 * float(self.loop.state.chem[3]) / 0.5)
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

            _settled = self._bout_tick(_bc, _step)
            if _settled:
                self._emit_event("settled", _settled)
                self._thought_trail.append({"itog": list(_settled["itog"])[:5], "t": int(self.loop.tick_count)})
                self._thought_trail = self._thought_trail[-6:]
                if not _settled["voiced"]:
                    self._voice_async(lambda: self._on_settle_voice(_settled))

            from process.listen_reply import maybe_listen_reply
            maybe_listen_reply(self)

    def start_auto_tick(self, interval_seconds: float = 0.2) -> None:
        from api.daemons import start_auto_tick
        start_auto_tick(self, interval_seconds=interval_seconds)

    def stop_auto_tick(self) -> None:
        from api.daemons import stop_auto_tick
        stop_auto_tick(self)

    # ⊗ 09-16: отметки присутствия собеседника («когда был здесь», «когда звучал») сняты вместе с их последним
    #   читателем — готовностью фонемного канала реле, ушедшей с корой (09-15). Присутствие не хранится
    #   числом: собеседник есть то, что он сейчас пишет и говорит, и это уже входит в поле речью.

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

    _THOUGHT_DROP = 0.2                               # держимое ниже этого окно забывает (`accrete_window(drop=)`) — и мысль от него не идёт

    def _think_step(self, bc, decay: float = 0.85) -> list:
        """Один шаг мысли — один закон на двух ярусах (09-14, Игорь: «предложение кладётся как чанк, внутри него
        слова; мышление скачет между чанками и внутренностями»). От КУРСОРА боя — ВБОК по `W_asym` среди своей
        популяции (слово → слово внутри предложения, чанк → чанк между предложениями; ребро несёт информацию, не вес —
        38; усталость узла входит в сравнение, петля выдыхается сама); слово в тупике поднимается ВВЕРХ — в чанк, где
        стоит; чанк без продолжения спускается ВНИЗ — в свежего члена; в тупике поле напоминает, что лежит рядом.
        Всё — резонанс: `W_asym` есть несимметричная часть связи, вверх и вниз — перекрытие суперпозиции с членом.
        ⊙ ПЛАН (09-16, Игорь: «мышление уходит вперёд и возвращается в сейчас»): рода узла у шага нет — место, толкнувшее
          бой, ходит по рёбрам место → место (карта), вещь — к своему слову; чем дальше, тем меньше перенесённой энергии,
          и цепочка впереди гаснет сама, а «сейчас» освежает зрение. Путь боя читает руль (`Wheel._pursuit`).
          ⊗ Прежде здесь стоял литерал родов (`слово:` · `chunk:`) — мысль по карте обрывалась на первом шаге.
        ⊙ Шаг НЕСЁТ энергию курсора (09-16): следующий узел держится тем, чем держался курсор, — энергия толчка
          переносится по ребру и остывает тем же законом, что всё окно, поэтому бой мысли кончается сам. Прежде шаг
          освежал следующий узел до полного, и мысль была своим же толчком — 300 шагов из 300, никогда не вставала.
        Возвращает [(ключ, фазы, энергия)] для окна или [] — хода нет."""
        import numpy as _np
        b = self._bout
        cur = b["cursor"]
        h = float(bc._hold.get(cur, 0.0)) if (b["open"] and cur is not None) else 0.0
        nxt = None
        if h >= self._THOUGHT_DROP:
            chunk = str(cur).startswith("chunk:")
            lat, lo = bc.next_of(cur, adapt=False)                                                # вбок
            ver, vo = (bc.member_of(cur, adapt=False) if chunk else bc.container_of(cur, adapt=False))   # вниз · вверх
            # ⊙ Проекция по ребру (1…3) и перекрытие суперпозиции с членом (0.2…0.5) — разные единицы, сравнивать их
            #   нельзя (мерено 09-14: вбок всегда побеждало, мысль кружила по кольцу чанков); между ярусами решает
            #   СВЕЖЕСТЬ — тот же закон, что гасит петлю из двух слов: пройденное устало, непройденное манит.
            if lat is not None and lo > 0.0 and (ver is None or bc.freshness(lat) >= bc.freshness(ver)):
                nxt = lat
            elif ver is not None and vo > 0.0:
                nxt = ver
            if nxt is None:                           # шаг — где ребро несёт хоть что-то (38)
                nxt = self._field_reminds(bc)        # …или поле напоминает, что лежит РЯДОМ с держимым
        if nxt is None:
            if bc.n_nodes:
                bc._adapt_nodes(_np.zeros(bc.n_nodes))    # шага нет — усталость спадает тем же законом (0.99 за такт)
            return []
        ph = bc._nodes.get(nxt)
        if ph is None:
            return []
        bc.tire(nxt)                                  # шаг есть присутствие: пройденный узел устаёт
        self._thought_steps += 1
        # энергия курсора переносится УЖЕ остывшей на этот такт (иначе шаг обгонял бы остывание и бой не кончался бы
        # никогда — мерено 09-16: курсор стоял на 0.875 сорок тактов) и в меру давления сна
        return [(nxt, ph, h * float(decay) / (1.0 + self._pressure))]

    def _mass(self) -> float:
        """МАССА ВСЕХ ХРАНИЛИЩ — сумма весов того, что ночь спускает: ядро (рёбра · звёзды · чанки · концепты), ухо
        (экземпляры), гиппокамп (снимки), ямы вещей и мест. Одна величина, которой живёт давление сна."""
        m = float(self.substrate.belief_core.mass()) + float(self.hearing.mass()) + float(self.substrate.phase_memory.mass())
        for f in (self._things, self._places):
            if f is not None:
                m += float(f.mass())
        return m

    def _sleep_pressure(self) -> float:
        """Прирост массы над массой пробуждения, в долях её; 0, пока пробуждения не было (первую ночь зовут часы)."""
        m0 = float(self._mass_waking)
        return max(0.0, (self._mass() - m0) / m0) if m0 > 0.0 else 0.0

    def _bout_tick(self, bc, step: list) -> "dict | None":
        """БОЙ МЫСЛИ ЗА ТАКТ: узел, вошедший в окно не ходом (речь, вещь, место, своё слово — между тактами, из любого
        органа и потока), есть ТОЛЧОК — он открывает бой и ставит курсор; ход двигает курсор; такт без хода закрывает
        бой. Закрытый бой — «мысль прошла и встала»: событие `settled` с путём словами; озвучивается, если бой не был
        озвучен ответом (`chat.execute`) и не есть эхо своих же слов (`_maybe_voice_settled`), и если в нём был хоть
        один переход (одинокий перцепт — не мысль). Никаких порогов на собранности, кулдаунов и дедупов: бой кончается,
        когда кончается энергия толчка."""
        b = self._bout
        held = set(bc.held_keys())
        stepped = {str(k) for k, *_ in step}
        pushed = [k for k in bc._hold if k in held and k not in self._held_seen and k not in stepped]
        self._held_seen = held
        if pushed:
            if not b["open"]:
                b.update(open=True, voiced=False, path=[], ticks=0, id=b["id"] + 1)
            b["cursor"] = pushed[-1]                  # последним вошедшее — конец толчка: чанк точки, узел вещи
            b["ticks"] += 1
            return None                               # такт толчка: ход начнётся следующим тактом
        if not b["open"]:
            return None
        b["ticks"] += 1
        if step:
            k = str(step[0][0])
            b["path"].append(k)
            b["cursor"] = k
            if k.startswith("место:"):                 # мысль прошла по карте — это и есть план, до следующего такого боя
                if self._plan_id != b["id"]:
                    self._plan, self._plan_id = [], b["id"]
                self._plan.append(k)
            return None
        out = {"itog": self._readable_itog(b["path"]) if len(b["path"]) >= 1 else [],
               "path": list(b["path"]), "steps": len(b["path"]), "ticks": int(b["ticks"]),
               "voiced": bool(b["voiced"]) or len(b["path"]) < 2}
        b.update(open=False, cursor=None)
        return out

    def _field_reminds(self, bc) -> "str | None":
        """ЧТО ЛЕЖИТ РЯДОМ С ТЕМ, ЧТО ДЕРЖИТСЯ, — БОКОВОЕ ЧТЕНИЕ САМОГО ПОЛЯ (`related`): суперпозиция
        держимых слов и чанков спрашивается о своей окрестности среди членов вместилища — «что приходит на ум рядом»,
        не «что за чем» (это `next_of`, оно уже сказало «ничего»). Бар — своё же распределение перекрытий
        (робастная медиана+MAD внутри `related`), не число; берётся первое родственное слово или чанк,
        которого сейчас в окне нет. Читается в тупике мысли, где ребро не несёт ничего.
        ⊗ 09-15: здесь стояла достройка слота веры второй верой — корой; она сцепляла портрет с телом,
          взглядом и звуком, но напоминала СВОИМ полем, а не тем, в котором мысль живёт."""
        kinds = ("слово:", "chunk:")
        held = [str(k) for k in bc.held_keys() if str(k).startswith(kinds)]
        if not held:
            return None
        cue = held if len(held) > 1 else held[0]
        for k, _ov in bc.related(cue):
            ks = str(k)
            if ks.startswith(kinds) and ks not in held:
                return ks
        return None

    def _record_turn(self, role: str, text: str, via: str = "") -> int:
        """Реплика в ленту разговора (в бандле). Возвращает её индекс — ручку карточки и сеанса."""
        import time as _t
        self._chat_turns.append({"role": str(role), "text": str(text or "")[:4000], "ts": float(_t.time()),
                                 "via": str(via or "")})
        return len(self._chat_turns) - 1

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
        """Понятия осевшего портрета словами: именованный чанк — своим словом, конкрет — своим словом. Узлы мест и
        вещей слов не имеют — ход мысли по карте рту и ленте не читается (09-16: бой по местам молчит)."""
        from process.chat import word_of
        concepts, seen = [], set()
        bc = self.substrate.belief_core
        keys = list(decode.keys()) if isinstance(decode, dict) else list(decode)
        for key in keys:
            for m in self._expand_keys(key):
                if not (str(m).startswith("слово:") or str(m).startswith("chunk:")):
                    continue
                nm = bc.chunk_name(m)
                w = (nm.strip() if nm else word_of(m))[:50]
                if w and w.lower() not in seen:
                    seen.add(w.lower())
                    concepts.append(w)
                if len(concepts) >= 6:
                    return concepts
        return concepts

    # ⊗ 09-16: здесь стоял детектор «придумал» — три EMA собранности держимого, два бара, кулдаун 20 тактов и дедуп
    #   итога: второй судья той же когерентности рядом с наблюдателем волны. Мысль теперь кончается сама (`_bout_tick`).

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
        """Бой мысли кончился — язык кладёт его путь в слова; сказанное входит в волну как своё («сам додумался»)
        и продолжает бой уже озвученным: эхо своих слов второго голоса не рождает."""
        itog = settled.get("itog") or []
        if len(itog) < 2:
            return
        if not (self._llm_active() and not self._llm_busy()):
            return
        prompt = (f"У тебя прошла мысль, она шла так: {' → '.join(str(x)[:40] for x in itog[:6])}. "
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
            self._bout.update(open=True, voiced=True, path=[], ticks=0,
                              cursor=(f"слово:{self._last_heard[0]}" if self._last_heard else None))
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
        if not self._cone_seen.lived:
            return q
        a = self._cone_seen.values()
        m, sd = float(a.mean()), float(a.std())
        if sd < 1e-9:
            return 0.5
        return float(min(1.0, max(0.0, 0.5 + (q - m) / (2.0 * 2.0 * sd))))

    def state_snapshot(self) -> dict[str, Any]:
        from process.state_snapshot import snapshot
        return snapshot(self)

    def trajectory(self, limit: int = 100) -> list[dict]:
        return list(self._tick_history)[-limit:]
