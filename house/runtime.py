"""Runtime — дом: органы одним экземпляром, две двери чувств (кадр и закон источника — `feed_video_frame`; речь — у
разговора), время мира (`live`): поле мысли — среда, живущая зерном уха, химия и ночь — на своём миге (`MOMENT_S`); мысль —
чтение потока среды; аппрайзал входа — один на речь и кадр; события наружу."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

from chem.loop import MainLoop
from house.laws import MOMENT_S
from house.substrate import Substrate
from speech.language import LLMConfig, LLMGateway

from .bundle import PersistenceMixin
from .bundle_io import default_data_path
from house.swallow import swallowed


def _default_llm_config() -> LLMConfig:
    """LLM из окружения: BADDLE_LLM_{URL,KEY,MODEL}."""
    return LLMConfig(
        api_url=os.environ.get("BADDLE_LLM_URL", "http://localhost:1234"),
        api_key=os.environ.get("BADDLE_LLM_API_KEY", ""),
        model=os.environ.get("BADDLE_LLM_MODEL", ""),
    )


class Runtime(PersistenceMixin):
    #: миг тела и химии, с мира (`house.laws`); у поля мысли мига нет
    MOMENT_S = MOMENT_S

    def __init__(
        self,
        llm_config: LLMConfig | None = None,
        data_path: str | Path | None = None,
        auto_load: bool = False,
    ):
        self.substrate = Substrate.fresh(sync_time_to_now=True)
        self._chat_turns: list[dict] = []
        self._drive_run = None
        # мысль — куда течёт поток среды (`_thought`): бой открывается, когда поток держит слышимым что-то не из чувств,
        #   и оседает, когда иссяк; `voiced` — уже озвучен
        self._bout: dict = {"open": False, "voiced": True, "path": [], "at": [], "t0": 0.0, "id": 0}
        # план — места последнего боя, ходившего по местам; бой по вещи или слову его не стирает
        self._plan: list = []
        self._plan_id: int = -1
        # давление сна (Tononi SHY): прирост массы над массой пробуждения; приём потока делится на 1 + давление;
        #   зовёт ночь (`memory.night`)
        self._mass_waking: float = 0.0
        self._pressure: float = 0.0
        self._slept_tonight: bool = False
        from house.laws import Lived
        # вход «из ряда вон» над своей историей учит постериоры и даёт залп NE (`_appraise`)
        self._surprise_lived = Lived(200.0, 30, 2.0, robust=True)   # единица — входы
        self._n_inputs: int = 0
        self._last_heard: "tuple[str, Any] | None" = None  # слово и его фазы
        # реплика, на которую отвечает круг разговора (`speech.conversation.execute`): голос боя молчит
        self._addressed: "str | None" = None
        from hearing.ear import Ear
        self.ear = Ear(self)
        self.llm_gateway = LLMGateway(llm_config or _default_llm_config())
        if llm_config is None:
            self._apply_runtime_config_file()
        self.loop = MainLoop(substrate=self.substrate)
        # часы мира: держит источник кадров (харнесс объявляет свой поток `clock_owner`) или стенка
        self._clock: float = 0.0
        self._chem_at: float = self.MOMENT_S
        self._frame_dt: float = self.MOMENT_S          # кадр глаза держит увиденное на своё время
        self.clock_owner = None
        self._speech: dict = {}                        # голос → с мира, когда смолкнет поставленное им
        self._due: list = []                           # ключи мира во времени: (с мира, порядок, что ложится)
        self._due_n = 0
        self._clock_thread: Optional[Any] = None
        self._clock_stop: Optional[Any] = None
        self._active_sessions: dict[str, list[int]] = {}
        self._voice_thread = None
        self._birth_organs()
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
                # отказанная связка уходит в сторону, прежде чем автосейв запишет холодную
                import json as _json
                import sys as _sys
                try:
                    with self.data_path.open("r", encoding="utf-8") as f:
                        ver = str(_json.load(f)["version"])
                except Exception:
                    ver = "unreadable"
                aside = self.data_path.with_name(f"{self.data_path.stem}.{ver}.json")
                os.replace(self.data_path, aside)
                self._last_save_error = f"auto-load failed: {e}; the bundle is kept as {aside}"
                print(f"[baddle] auto-load refused {self.data_path}: {e} — kept as {aside}", file=_sys.stderr)

    def _birth_organs(self) -> None:
        """Органы тела и зрения — по одному на дом. `_core` — один RLock ядра и гиппокампа (их пишут несколько потоков);
        сессия записи держит его целиком, рот зовётся вне его."""
        import threading
        self._core = threading.RLock()
        from body.acts import Acts
        from body.cerebellum import Cerebellum
        from body.heart import Heart
        from body.reflexes import Wheel
        from body.path import Cone
        from body.self_motion import Body, Head
        from body.vestibular import Vestibular
        from memory.places import PlaceFloor
        from memory.things import ThingFloor
        from vision.colliculus import Gaze
        from vision.look import Vision
        self.body = Body(self.MOMENT_S)    # своё движение: интегралы каналов и отолитов, путь в своей одометрии
        self.head = Head()                 # шея и часы кадра
        self.path = Cone(self)             # пространство тела
        self.law = None                    # закон источника последнего тонкого тика (вход, не орган)
        self.cerebellum = Cerebellum()     # чем тело отвечает на свою тягу и чего бояться
        self.vision = Vision(self)
        self.place = PlaceFloor(self)
        self.thing = ThingFloor(self)
        self.gaze = Gaze(self)
        self.wheel = Wheel(self)
        self.vestibular = Vestibular(self)
        self.acts = Acts(self)
        Heart(self)                        # интероцепция: живёт своими ударами — ключами мира (`at`)

    # ── дверь кадра ──

    def feed_video_frame(self, frame, frame_right=None, depth_law=None, crashed=False, crash_speed=0.0,
                         dt=0.18, parvo=False, below=False) -> dict:
        """Кадр пары ⊕ закон источника → след. Тонкий такт (`parvo` ложно) — тело: чем кадр прожит (`Wheel.live_frame`),
        каналы ⊕ отолиты (`Body.sense`), руль по пути (`_motor_emit`); глазной миг (`house/moment.eye_moment`) — у кого есть кадр:
        `frame` None — тонкий такт без глаза. `parvo` — поток глаза: тело не чувствует (поворот копился бы вдвое) и не
        рулит. `below` — боль снизу (колёса о край земли), не удар о тело. Увиденное держит свою сборку в поле на `dt`.
        `scripts/_tracts.py` passes only the keywords named here: a renamed parameter silently drops out."""
        self.wheel.live_frame(crashed, crash_speed, depth_law, dt, parvo, below)
        if not parvo:
            self.body.sense(depth_law or self.law or {}, dt, (depth_law or {}).get("t"))
        if depth_law is not None:
            self.law = depth_law
        if frame is not None:
            self._frame_dt = float(dt)
        from house.moment import eye_moment
        trace = {"thin": True} if frame is None else eye_moment(self, frame, frame_right, depth_law, dt)
        if not parvo:
            self.wheel._motor_emit(trace, depth_law)
        return trace

    def sense(self, items) -> None:
        """Увиденное (вещь, её имя, место) держит свою сборку в поле, пока длится кадр; под замком ядра."""
        self.substrate.belief_core.sense(items, self._clock, self._clock + self._frame_dt)

    # ── аппрайзал входа ──

    def _appraise_and_apply(self, surprise: float, novelty: float = 0.0, novelty_optimum: float = 1.0) -> dict:
        """Аппрайзал под замком ядра (`chem/appraisal`), `surprise` в [0, 1]: удивление → NE ⊕ ACh; новизна → DA по
        приросту знания, не сырой новизне. → составляющие."""
        with self._core:
            return self._appraise(surprise, novelty, novelty_optimum)

    def _appraise(self, surprise: float, novelty: float, novelty_optimum: float) -> dict:
        from chem.appraisal import AROUSAL_NE, NOVELTY_DA, arouse, information_gain
        from chem.state import CHEM_AXES, nudge
        st = self.loop.state
        post = self.substrate.posteriors
        s = max(0.0, min(1.0, float(surprise)))
        # из ряда вон над прожитым (одна ось речи и кадра): залп NE и впитывание постериорами — их единственный учитель;
        #   тоническое возбуждение ниже — на всякий вход
        if self._surprise_lived.out_of_ordinary(s):
            nudge(st.chem, 2, AROUSAL_NE * s)
            for i, axis in enumerate(CHEM_AXES):
                post[axis].absorb(float(st.chem[i]))
        self._n_inputs += 1
        self._surprise_lived.add(s, self._n_inputs)
        ne, _ach = arouse(st.chem, s)
        gain = information_gain(novelty, novelty_optimum)
        da = NOVELTY_DA * gain
        nudge(st.chem, 0, da)
        return {
            "arousal": round(float(ne), 4),
            "novelty": round(float(novelty), 4),
            "info_gain": round(float(gain), 4),
            "da_novelty": round(float(da), 4),
        }

    def sleep_wave_organs(self) -> dict:
        """Ночь мест и вещей → {орган: {pruned, left}}."""
        out = self.place.sleep_places()
        out.update(self.thing.sleep_things())
        return out

    # ── время ──

    def live(self, dt: float) -> float:
        """Прошло `dt` с мира: среда живёт зёрнами до нового часа; ключи мира (`at`) ложатся в свой час, химия и ночь — на
        своих мигах; мысль читается из потока. → с до следующего мига химии."""
        import heapq
        with self._core:
            self._clock += float(dt)
            bc = self.substrate.belief_core
            while True:
                t = min(self._chem_at, self._due[0][0] if self._due else float("inf"), self._clock)
                self._thought(bc.live_to(t, self._pressure))
                if self._due and self._due[0][0] <= t + 1e-9:          # 1e-9 — округление суммы шагов
                    heapq.heappop(self._due)[2]()
                elif self._chem_at <= t + 1e-9:
                    self._chem_at += self.MOMENT_S
                    self._chem_moment()
                else:
                    break
            return self._chem_at - self._clock

    def at(self, t: float, fn) -> None:
        """Ключ мира: `fn` ложится, когда время мира дойдёт до `t`."""
        import heapq
        self._due_n += 1
        heapq.heappush(self._due, (float(t), self._due_n, fn))

    def _chem_moment(self) -> None:
        """Миг химии (под замком ядра): ночь или давление сна → субстрат (`MainLoop`)."""
        from memory.night import maybe_run as maybe_rem
        mass = self._mass()
        self._pressure = 0.0 if maybe_rem(self, mass) else self._sleep_pressure(mass)
        self.loop.tick(dt=self.MOMENT_S)

    def speaks_until(self, voice: str) -> float:
        """С мира, когда смолкнет поставленное голосом `voice` (собеседник, книга, свой) — не раньше, чем сейчас."""
        return max(float(self._clock), float(self._speech.get(voice, 0.0)))

    def hear_out(self, until: "float | None" = None) -> None:
        """Сказанное звучит до `until` (всё поставленное — без него): часы держит мир (стенка, кадры) — ждать, пока
        прозвучит; никто или держатель ушёл — прожить самому."""
        import time as _time
        end = max(self._speech.values(), default=0.0) if until is None else float(until)
        while self._clock < end - 1e-9:
            if not self._clock_owned():
                self.live(end - self._clock)
                return
            _time.sleep(0.02)

    def _clock_owned(self) -> bool:
        """Часы держит кто-то, кроме того, кто говорит: стенка, ведущий кадры прогон или живой поток харнесса."""
        wall = self._clock_thread is not None and self._clock_thread.is_alive()
        run = self._drive_run is not None and self._drive_run.running
        own = self.clock_owner is not None and self.clock_owner.is_alive()
        return wall or run or own

    def start_wall_clock(self) -> None:
        from house.clocks import start_wall_clock
        start_wall_clock(self)

    def stop_wall_clock(self) -> None:
        from house.clocks import stop_wall_clock
        stop_wall_clock(self)

    def session_indices(self, session_id: str) -> list[int]:
        return list(self._active_sessions.get(session_id, []))

    # ── мысль ──

    def _thought(self, foci: list) -> None:
        """Мысль — чтение потока среды (`BeliefCore.live_to`): фокус — куда поток льётся сильнее всего, не из чувств; бой
        открывается с первым фокусом, путь — смены фокуса по синапсам, бой оседает, когда продолжение сломалось — поток иссяк
        или фокус встал туда, куда от прежнего синапса нет (среда активна и в тишине не иссякает, Игорь 10-08) → итог и
        голос; сломавшее продолжение открывает следующий бой."""
        b = self._bout
        bc = self.substrate.belief_core
        for t, key in foci:
            if key is not None and b["open"] and b["path"] and b["path"][-1] != key and not bc.follows(b["path"][-1], key):
                self._settle(b, t)
            if key is not None:
                if not b["open"]:
                    b.update(open=True, voiced=bc.own_last(t), path=[], at=[], t0=float(t), id=b["id"] + 1)
                if not b["path"] or b["path"][-1] != key:
                    b["path"].append(key)
                    b["at"].append(round(float(t), 3))
                    if str(key).startswith("место:"):
                        if self._plan_id != b["id"]:
                            self._plan, self._plan_id = [], b["id"]
                        self._plan.append(key)
                continue
            if b["open"]:
                self._settle(b, t)

    def _settle(self, b: dict, t: float) -> None:
        """Бой оседает: итог, событие, свой голос."""
        from speech.inner_voice import said
        out = {"itog": said(self, b["path"]), "path": list(b["path"]), "at": list(b["at"]), "steps": len(b["path"]),
               "seconds": round(float(t) - b["t0"], 3),
               # одинокий перцепт — не мысль; реплике собеседника отвечает круг разговора
               "voiced": bool(b["voiced"]) or (len(b["path"]) < 2 and self._addressed is None)}
        b.update(open=False)
        self._emit_event("settled", out)
        if not out["voiced"]:
            from speech.inner_voice import voice
            voice(self, out)

    def theme(self, k: int = 64) -> list:
        """О чём мысль — чтение поля (`speech.conversation.field_theme`)."""
        from speech.conversation import field_theme
        with self._core:
            return field_theme(self, k)

    # ── разговор ──

    def chat(self, text: str, session_id: str | None = None,
             prev_session_indices: list[int] | None = None) -> tuple[str, int, list[str]]:
        """→ (ответ, id узла ответа, строки резонанса)."""
        from speech.conversation import execute
        return execute(self, text, session_id=session_id, prev_session_indices=prev_session_indices)

    def _mass(self) -> float:
        """Масса хранилищ, которые спускает ночь."""
        m = float(self.substrate.belief_core.mass()) + float(self.substrate.hippocampus.mass())
        for f in (self.thing._things, self.place._places):
            if f is not None:
                m += float(f.mass())
        return m

    def _sleep_pressure(self, mass: float) -> float:
        """Прирост массы над пробуждением, доля; 0 до первого пробуждения (первую ночь зовут часы)."""
        m0 = float(self._mass_waking)
        return max(0.0, (float(mass) - m0) / m0) if m0 > 0.0 else 0.0

    def _record_turn(self, role: str, text: str, via: str = "") -> int:
        """→ индекс реплики."""
        import time as _t
        self._chat_turns.append({"role": str(role), "text": str(text or "")[:4000], "ts": float(_t.time()),
                                 "via": str(via or "")})
        return len(self._chat_turns) - 1

    # ── события наружу ──

    def _emit_event(self, kind: str, payload: dict) -> None:
        """Событие всем подписчикам, не блокирует."""
        import time as _time
        evt = {**payload, "kind": kind, "ts": _time.time(), "loop_ts": float(self.loop.ts)}
        for q in list(self._event_subscribers):
            try:
                q.put_nowait(evt)
            except Exception:
                swallowed()
