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
        self.drive_run = None                          # прогон, что ведёт кадры мира (api, судья живого мира)
        # мысль — чтение потока среды: бой и план (`memory.thought`)
        from memory.thought import Thought
        self.thought = Thought()
        # разговор: лента реплик, сессии, голоса во времени мира, последнее услышанное (`speech.conversation.Talk`)
        from speech.conversation import Talk
        self.talk = Talk()
        # давление сна (Tononi SHY): прирост массы над массой пробуждения; приём потока делится на 1 + давление; зовёт ночь
        from memory.night import Night
        self.night = Night()
        self._pressure: float = 0.0
        self._fed_at = float("-inf")                    # с мира, когда двери кадра кормили дом последний раз
        from hearing.ear import Ear
        self.ear = Ear(lambda: self.substrate.belief_core)   # ухо слышит в ширину среды дома
        self.llm_gateway = LLMGateway(llm_config or _default_llm_config())
        if llm_config is None:
            self._apply_runtime_config_file()
        self.loop = MainLoop()
        # часы мира: держит источник кадров (харнесс объявляет свой поток `clock_owner`) или стенка
        self._clock: float = 0.0
        self._chem_at: float = self.MOMENT_S
        self._frame_dt: float = self.MOMENT_S          # кадр глаза держит увиденное на своё время
        self.clock_owner = None
        self._due: list = []                           # ключи мира во времени: (с мира, порядок, что ложится)
        self._due_n = 0
        self._clock_thread: Optional[Any] = None
        self._clock_stop: Optional[Any] = None
        self.voice_thread = None                       # внутренний голос — вне такта, один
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
        self._subscribers: list[_queue.Queue] = []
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
        from body.path import Cone
        from body.self_motion import Body, Head
        from body.vestibular import Vestibular
        from memory.places import PlaceFloor
        from memory.things import ThingFloor
        from vision.colliculus import Gaze
        from vision.look import Vision
        self.body = Body(self.MOMENT_S)    # своё движение: интегралы каналов и отолитов, путь в своей одометрии
        self.head = Head()                 # шея и часы кадра
        self.path = Cone()                 # пространство тела
        self.law = None                    # закон источника последнего тонкого тика (вход, не орган)
        self.acts = Acts()                 # орган акта — один на тело: звенья, их мышцы, чем набегание грозит
        self.vision = Vision()
        self.place = PlaceFloor(self)
        self.thing = ThingFloor(self)
        self.gaze = Gaze()
        self.vestibular = Vestibular()
        self._arm_heart()                  # интероцепция: живёт своими ударами — ключами мира (`at`)

    def _arm_heart(self) -> None:
        """Сердце по волне среды — его удары ложатся ключами мира (`at`), час следующего даёт удар; загрузка гасит ключи мира
        и будит его заново."""
        from body.heart import Heart
        bc = self.substrate.belief_core
        self.heart = Heart(bc.seed, bc.n, self._clock)
        self.at(self.heart.t_next, self._heartbeat)

    def _heartbeat(self) -> None:
        """Удар: следующий взводится прежде систолы — упавшая систола сердца не останавливает."""
        bc = self.substrate.belief_core
        t0 = self.heart.beat(bc)
        self.at(self.heart.t_next, self._heartbeat)
        self.heart.systole(bc, t0)

    # ── дверь кадра ──

    def feed_video_frame(self, frame, frame_right=None, depth_law=None, crashed=False, crash_speed=0.0,
                         dt=0.18, parvo=False, below=False) -> dict:
        """Кадр пары ⊕ закон источника → след. Удар — испуг, входом химии. Тонкий такт (`parvo` ложно) — тело: чем такт прожит
        (`house/moment.lived_moment`), каналы ⊕ отолиты (`Body.sense`), звенья (`motor_moment`, в след `motor`); глазной миг
        (`eye_moment`) — у кого есть кадр: `frame` None — тонкий такт без глаза. `parvo` — поток глаза: тело не чувствует
        (поворот копился бы вдвое) и не рулит. `below` — боль снизу (колёса о край земли), не удар о тело. Увиденное держит
        свою сборку в поле на `dt`. `scripts/_tracts.py` passes only the keywords named here: a renamed parameter silently
        drops out."""
        from house.moment import eye_moment, lived_moment, motor_moment
        self._fed_at = self._clock                      # дверь кормится — дом бодрствует (Moruzzi & Magoun 1949)
        if crashed:
            self.appraise(min(1.0, float(crash_speed)))                 # удар — испуг
        if not parvo:
            lived_moment(self, depth_law, dt, bool(crashed), bool(below))
            self.body.sense(depth_law, dt)
        if depth_law is not None:
            self.law = depth_law
        if frame is not None:
            self._frame_dt = float(dt)
        trace = {} if frame is None else eye_moment(self, frame, frame_right, depth_law, dt)
        if not parvo:
            trace["motor"] = motor_moment(self, depth_law, dt)
        return trace

    def sense(self, items) -> None:
        """Увиденное (вещь, её имя, место) держит свою сборку в поле, пока длится кадр; под замком ядра."""
        self.substrate.belief_core.sense(items, self._clock, self._clock + self._frame_dt)

    # ── аппрайзал входа ──

    def appraise(self, surprise: float, novelty: float = 0.0, optimum: float = 1.0) -> None:
        """Вход химии — аппрайзал (`MainLoop.appraise`) под замком ядра: реплика, событие мира, удар."""
        with self._core:
            self.loop.appraise(self.substrate.posteriors, surprise, novelty, optimum)

    def sleep(self) -> dict:
        """Ночь — консолидация без языка, под замком ядра: спад веры (ям и рёбер), гиппокампа, мест, вещей (что отпустила
        среда, этаж вещей забывает); проснулся — масса пробуждения нынешняя. → {belief, hippocampus, scene_views, things}."""
        with self._core:
            released = self.substrate.belief_core.rem_downscale()
            out: dict = {"belief": {"pruned": len(released)},
                         "hippocampus": {"atrophied": self.substrate.hippocampus.rem_downscale()}}
            out.update(self.place.sleep_places())
            out.update(self.thing.sleep_things(released))
            self.night.woke(self._mass())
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
                for settled in self.thought.moment(bc.live_to(t, self._pressure), bc, self.talk.addressed):
                    self._settled(settled)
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
        """Миг химии (под замком ядра): ночь или давление сна (`Night.moment`) → субстрат (`MainLoop.moment`)."""
        p = self.night.moment(self._mass(), self.substrate.timewaves, self._held())
        if p is None:
            self.sleep()
        self._pressure = 0.0 if p is None else p
        self.loop.moment(self.substrate, dt=self.MOMENT_S)

    def _held(self) -> bool:
        """Дверь кадра кормила дом в этот миг или речь ещё звучит — сна нет: бодрствование держит вход чувств (Moruzzi &
        Magoun 1949; Saper, Scammell & Lu 2005), не знание о прогоне."""
        return self._clock - self._fed_at < self.MOMENT_S or self.talk.end() > self._clock

    def speaks_until(self, voice: str) -> float:
        """С мира, когда смолкнет поставленное голосом `voice` (собеседник, книга, свой) — не раньше, чем сейчас."""
        return max(float(self._clock), float(self.talk.voice_end(voice)))

    def hear_out(self, until: "float | None" = None) -> None:
        """Сказанное звучит до `until` (всё поставленное — без него): часы держит мир (стенка, кадры) — ждать, пока
        прозвучит; никто или держатель ушёл — прожить самому."""
        import time as _time
        end = self.talk.end() if until is None else float(until)
        while self._clock < end - 1e-9:
            if not self._clock_owned():
                self.live(end - self._clock)
                return
            _time.sleep(0.02)

    def _clock_owned(self) -> bool:
        """Часы держит кто-то, кроме того, кто говорит: стенка, ведущий кадры прогон или живой поток харнесса."""
        wall = self._clock_thread is not None and self._clock_thread.is_alive()
        run = self.drive_run is not None and self.drive_run.running
        own = self.clock_owner is not None and self.clock_owner.is_alive()
        return wall or run or own

    def start_wall_clock(self) -> None:
        from house.clocks import start_wall_clock
        start_wall_clock(self)

    def stop_wall_clock(self) -> None:
        from house.clocks import stop_wall_clock
        stop_wall_clock(self)

    def session_indices(self, session_id: str) -> list[int]:
        return self.talk.session(session_id)

    # ── мысль ──

    def _settled(self, settled: dict) -> None:
        """Бой осел (`Thought.moment`): итог — меткам рта, событие наружу; неозвученный — внутреннему голосу вне такта."""
        from speech.inner_voice import said
        out = {"itog": said(self.substrate.belief_core, settled["path"]), **settled}
        self.emit("settled", out)
        if not out["voiced"]:
            self._voice(out["itog"])

    def _voice(self, itog: list) -> None:
        """Внутренний голос вне такта: назвать свежий чанк, произнести мысль; пока звучит первый — второго нет."""
        import threading
        t = self.voice_thread
        if t is not None and t.is_alive():
            return

        def speak():
            try:
                self._name_chunk()
            except Exception:
                swallowed()
            self._say(itog)
        self.voice_thread = threading.Thread(target=speak, daemon=True)
        self.voice_thread.start()

    def _say(self, itog: list) -> None:
        """Путь боя → фраза рта (`inner_voice.phrase`) → лента и событие; своё слово — в поле своим голосом: бой, что оно
        откроет, уже озвучен. Пока отвечает круг разговора — молчит."""
        from speech.conversation import read_into_field
        from speech.inner_voice import phrase
        if self.talk.addressed is not None or len(itog) < 2:
            return
        text, own = phrase(itog, self.llm_gateway, self.held() if self.llm_gateway.active() else None)
        mid = self.talk.record("baddle", text[:300], via="settled_thought")
        self.emit("thought", {"text": text[:400], "itog": itog[:6], "node_id": int(mid)})
        if own:
            try:
                read_into_field(self, text, source="settled_thought")   # «сам додумался»
            except Exception:
                swallowed()

    def _name_chunk(self) -> None:
        """Слово рта безымянному держимому чанку (`inner_voice.theme_word`); среда принимает, если резонанс с членами выше бара
        (`name_gate`); имя звучит своим голосом — рот учит ухо."""
        from speech.inner_voice import said, theme_word
        with self._core:
            cands = self.substrate.belief_core.unnamed_held_chunks()
            if not cands:
                return
            key = cands[0]
            members = said(self.substrate.belief_core, [key])
        if len(members) < 2 or not self.llm_gateway.active():
            return
        name = theme_word(members, self.llm_gateway, self.held())
        nph = self.ear.wave(name) if name is not None else None
        if nph is None:
            return
        with self._core:
            named = self.substrate.belief_core.name_chunk(key, name, nph)
        if named:
            self.emit("chunk_named", {"name": name, "members": members[:6], "chunk": str(key)})

    def theme(self, k: int = 64) -> list:
        """О чём мысль — чтение среды (`speech.conversation.field_theme`)."""
        from speech.conversation import field_theme
        with self._core:
            return field_theme(self.substrate.belief_core, k)

    def held(self) -> dict:
        """Что дом держит сейчас — рту (`LLMGateway.chat`), под замком ядра: каждая строка — выход своего органа."""
        from speech.language import causal_lines, held_names
        with self._core:
            bc = self.substrate.belief_core
            theme = [str(w) for w in self.theme()]
            return {"name": self.substrate.name, "theme": theme, "names": held_names(bc, theme),
                    "causal": causal_lines(bc, self.talk.last_heard),
                    "body": self.vestibular.how_is_my_body(self.loop.strained),
                    "going": self.acts.how_i_go(self.law, self.body.flow, self.path.reading),
                    "where": self.place.where_am_i(),
                    "looking": self.thing.looking_at(self.gaze.fixation, self.law)}

    def hear(self, text: str, source: str = "book", max_sentences: "int | None" = None) -> dict:
        """Текст звучит дому дверью текста (`speech.conversation.read_into_field`): книга, реплика, своя мысль."""
        from speech.conversation import read_into_field
        return read_into_field(self, text, source=source, max_sentences=max_sentences)

    # ── разговор ──

    def chat(self, text: str, session_id: str | None = None,
             prev_session_indices: list[int] | None = None) -> tuple[str, int, list[str]]:
        """→ (ответ, id узла ответа, строки резонанса)."""
        from speech.conversation import execute
        return execute(self, text, session_id=session_id, prev_session_indices=prev_session_indices)

    def _mass(self) -> float:
        """Масса хранилищ, которые спускает ночь."""
        return (float(self.substrate.belief_core.mass()) + float(self.substrate.hippocampus.mass())
                + self.thing.mass() + self.place.mass())

    # ── события наружу ──

    def forget_episodes(self) -> None:
        """Гиппокамп забывает эпизоды (связи и постериоры остаются) — под замком ядра."""
        with self._core:
            self.substrate.hippocampus.clear()

    def subscribe(self, q) -> None:
        """Слушать организм снаружи: события ложатся в очередь `q`."""
        self._subscribers.append(q)

    def unsubscribe(self, q) -> None:
        if q in self._subscribers:
            self._subscribers.remove(q)

    def emit(self, kind: str, payload: dict) -> None:
        """Событие всем подписчикам, не блокирует."""
        import time as _time
        evt = {**payload, "kind": kind, "ts": _time.time(), "loop_ts": float(self.loop.ts)}
        for q in list(self._subscribers):
            try:
                q.put_nowait(evt)
            except Exception:
                swallowed()
