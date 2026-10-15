"""Runtime — дом: органы одним экземпляром, две двери чувств — тела (тонкий такт, `thin`) и света (кадр пары, `see`); речь — у
разговора; время мира (`live`): поле мысли — среда, живущая зерном уха, сон — состояние на своём миге (`MOMENT_S`); мысль
— чтение потока среды; события наружу."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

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
    #: миг тела, с мира (`house.laws`); у поля мысли мига нет
    MOMENT_S = MOMENT_S

    def __init__(
        self,
        llm_config: LLMConfig | None = None,
        data_path: str | Path | None = None,
        auto_load: bool = False,
    ):
        self.substrate = Substrate.fresh()
        # прогон, что кормит двери чувств и держит часы мира; объявляет себя сам, стартуя (харнесс — свой поток)
        self.drive_run = None
        # мысль — чтение потока среды: бой зажиганий (`memory.thought`)
        from memory.thought import Thought
        self.thought = Thought()
        # разговор: лента реплик, голоса во времени мира, рот — один моторный канал (`speech.conversation.Talk`)
        from speech.conversation import Talk
        self.talk = Talk()
        # сон — состояние: флип-флоп давления среды против порогов часа суток (`memory.night`)
        from memory.night import Night
        self.night = Night()
        self._fed_at = float("-inf")                    # с мира, когда двери чувств кормили дом последний раз
        from hearing.ear import Ear
        self.ear = Ear()                                # слух: код и время звука слова; в фазы проецирует среда
        self.llm_gateway = LLMGateway(llm_config or _default_llm_config())
        # часы мира: держит источник кадров (`drive_run`) или стенка
        self._clock: float = 0.0
        self._night_at: float = self.MOMENT_S
        self._frame_dt: float = self.MOMENT_S          # кадр глаза держит увиденное на своё время
        self._due: list = []                           # ключи мира во времени: (с мира, порядок, что ложится)
        self._due_n = 0
        self._clock_thread: Optional[Any] = None
        self._clock_stop: Optional[Any] = None
        self.voice_thread = None                       # внутренний голос — вне такта, один
        self._birth_organs()
        if llm_config is None:
            self._apply_runtime_config_file()          # сеттер рта берёт имя под замком ядра — после рождения органов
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
        from house.device import host_threads
        host_threads()                                 # BLAS хоста — один поток; ставится заново на каждое рождение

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
        self.body = Body()                 # своё движение: интегралы каналов и отолитов, путь в своей одометрии
        self.head = Head()                 # шея и часы кадра
        self.path = Cone()                 # пространство тела
        self.law = None                    # последний закон источника, вошедший дверью (вход, не орган)
        self.acts = Acts()                 # орган акта — один на тело: звенья, их мышцы, чем набегание грозит
        self.vision = Vision()
        self.place = PlaceFloor(self)
        self.thing = ThingFloor(self)
        self.gaze = Gaze()
        self.vestibular = Vestibular(self.substrate.belief_core.seed, self.substrate.belief_core.n)
        self._arm_heart()                  # интероцепция: живёт своими ударами — ключами мира (`at`)

    def _arm_heart(self) -> None:
        """Сердце по волне среды — его удары ложатся ключами мира (`at`), час следующего даёт удар; загрузка гасит ключи мира
        и будит его заново."""
        from body.heart import Heart
        bc = self.substrate.belief_core
        self.heart = Heart(bc.seed, bc.n, self._clock)
        self.at(self.heart.t_next, self._heartbeat)

    def _heartbeat(self) -> None:
        """Удар: следующий взводится прежде систолы — упавшая систола сердца не останавливает; ритм ускоряет тонус тела (страх
        ⊕ усилие, `Acts.tone`)."""
        bc = self.substrate.belief_core
        t0 = self.heart.beat(bc, self.acts.tone)
        self.at(self.heart.t_next, self._heartbeat)
        self.heart.systole(bc, t0)

    # ── двери чувств: тело и свет ──

    def thin(self, law: dict, touch, dt: float) -> dict:
        """Тонкий такт — закон тика ⊕ касание (исход акта) за шаг мира `dt`: чем такт прожит (`house/moment.lived_moment`),
        каналы ⊕ отолиты (`Body.sense`), звенья (`motor_moment`). → тяги {steer, throttle, neck}. Одни ворота тела —
        здесь: закон без отолитов (`lives`) дверь отказывает вслух; источник без тела входит дверью света (`see`)."""
        from body.self_motion import lives
        from house.moment import lived_moment, motor_moment
        if not lives(law):
            raise ValueError("тонкий такт без отолитов (`g_lat` закона) — тела нет; источник без тела входит дверью света "
                             "(`Runtime.see`)")
        self._fed_at = self._clock                      # дверь кормится — дом бодрствует (Moruzzi & Magoun 1949)
        lived_moment(self, law, dt, bool(touch))
        self.body.sense(law, dt)
        self.law = law
        return motor_moment(self, law, dt)

    def see(self, frame, frame_right, law: dict, dt: float) -> dict:
        """Кадр пары ⊕ закон этого кадра → миг глаза (`house/moment.eye_moment`) → след {paired, pulls}. Тело здесь не
        чувствует (поворот копился бы вдвое) и не рулит; увиденное держит свою сборку в поле на `dt`."""
        from house.moment import eye_moment
        self._fed_at = self._clock
        self.law = law
        self._frame_dt = float(dt)
        return eye_moment(self, frame, frame_right, law, dt)

    def feel(self, felt, dt: float) -> None:
        """Ощущения тела (ключ, волна, сила) тянут подачу среды на время такта `dt`; под замком ядра."""
        with self._core:
            bc = self.substrate.belief_core
            for key, ph, a in felt:
                bc.afferent(key, ph, self._clock, self._clock + float(dt), a)

    def sense(self, items) -> None:
        """Увиденное держит свою сборку в поле, пока длится кадр (`items` — (ключ, волна входа | None — своя волна узла));
        под замком ядра."""
        bc = self.substrate.belief_core
        for key, ph in items:
            bc.sound(key, ph, self._clock, self._clock + self._frame_dt)

    def sleep(self, span_s: float) -> dict:
        """НАВЯЗАННАЯ НОЧЬ — факт мира, не ручка органа: мир закрыл двери на `span_s` с (прибор, мир без своих суток); дом
        засыпает сейчас (`Night.impose`), за ночь всё, что живёт часами мира, проживает свой медленный закон: среда —
        масштабирование за всю ночь, быстрое — у покоя (`BeliefCore.wake_at`; вещи и места — сборки среды), кора знакомости
        вещи и места — то же масштабирование своих весов (`Familiarity.rest`); сутки уходят вперёд; часы мира держит
        источник — ночь их не двигает. Просыпается дом своим законом (`_night_moment`): дверь, кормящая дом, будит. Под
        замком ядра. → {pressure — давление сна до и после, nodes — живых сборок среды}."""
        with self._core:
            bc = self.substrate.belief_core
            p0 = bc.pressure()
            was = self.night.asleep
            self.night.impose(span_s)
            if not was:
                self._turn(self._clock)
            bc.wake_at(bc.lived_to, span_s)
            self.thing.cortex.rest(span_s)
            self.place.cortex.rest(span_s)
            return {"pressure": [p0, bc.pressure()], "nodes": int(bc.live.sum())}

    # ── время ──

    def live(self, dt: float) -> float:
        """Прошло `dt` с мира: среда живёт зёрнами до нового часа; ключи мира (`at`) ложатся в свой час, сон — на своём
        миге; мысль читается из потока. → с до следующего мига сна."""
        import heapq
        with self._core:
            self._clock += float(dt)
            bc = self.substrate.belief_core
            while True:
                t = min(self._night_at, self._due[0][0] if self._due else float("inf"), self._clock)
                for settled in self.thought.moment(bc.live_to(t)):
                    self._settled(settled)
                if self._due and self._due[0][0] <= t + 1e-9:          # 1e-9 — округление суммы шагов
                    heapq.heappop(self._due)[2]()
                elif self._night_at <= t + 1e-9:
                    self._night_at += self.MOMENT_S
                    self._night_moment(t)
                else:
                    break
            return self._night_at - self._clock

    def at(self, t: float, fn) -> None:
        """Ключ мира: `fn` ложится, когда время мира дойдёт до `t`."""
        import heapq
        self._due_n += 1
        heapq.heappush(self._due, (float(t), self._due_n, fn))

    def _night_moment(self, t: float) -> None:
        """Миг сна в час мира `t` (под замком ядра): давление среды против порогов часа (`Night.moment`); вход мира — дверь
        кормила дом в этот миг или звук ещё звучит — полон: бодрствование держит вход чувств (Moruzzi & Magoun 1949), не
        знание о прогоне."""
        was = self.night.asleep
        fed = t - self._fed_at < self.MOMENT_S or self.talk.end() > t
        if self.night.moment(self.substrate.belief_core.pressure(), float(fed), self.MOMENT_S) != was:
            self._turn(t)

    def _turn(self, t: float) -> None:
        """Флип-флоп перекинулся в час мира `t`: сон держит рот (атония сна — Chase & Morales 1990), пробуждение его
        отпускает; событие наружу — {asleep, at}."""
        if self.night.asleep:
            self.talk.take(self.night)
        else:
            self.talk.said(self.night, t)
        self.emit("night", {"asleep": self.night.asleep, "at": float(t)})

    def speaks_until(self, voice: str) -> float:
        """С мира, когда смолкнет поставленное голосом `voice` (собеседник, книга, свой) — не раньше, чем сейчас."""
        return max(float(self._clock), float(self.talk.voice_end(voice)))

    def hear_out(self, until: "float | None" = None) -> None:
        """Сказанное звучит до `until` (всё поставленное — без него): часы держит мир (стенка или прогон `drive_run`) — ждать,
        пока прозвучит; никто или держатель ушёл — прожить самому."""
        import time as _time
        end = self.talk.end() if until is None else float(until)
        while self._clock < end - 1e-9:
            if not self._clock_owned():
                self.live(end - self._clock)
                return
            _time.sleep(0.02)

    def _clock_owned(self) -> bool:
        """Часы держит кто-то, кроме того, кто говорит: стенка или живой прогон `drive_run` (харнесс — свой поток)."""
        wall = self._clock_thread is not None and self._clock_thread.is_alive()
        return wall or (self.drive_run is not None and self.drive_run.is_alive())

    def start_wall_clock(self) -> None:
        from house.clocks import start_wall_clock
        start_wall_clock(self)

    def stop_wall_clock(self) -> None:
        from house.clocks import stop_wall_clock
        stop_wall_clock(self)

    # ── мысль ──

    def _settled(self, settled: dict) -> None:
        """Бой осел (`Thought.moment`): итог — меткам рта, событие наружу; бой, что продолжился (одинокое зажигание — не
        мысль) и где есть чему звучать, — внутреннему голосу вне такта."""
        from speech.inner_voice import said
        out = {"itog": said(self.substrate.belief_core, settled["path"]), **settled}
        self.emit("settled", out)
        if len(settled["path"]) > 1 and out["itog"]:
            self._voice(out["itog"])

    def _voice(self, itog: list) -> None:
        """Внутренний голос вне такта: рот — один моторный канал (`Talk.busy`): занят — молчит; свободен — акт берёт его до
        конца своего звука (`Talk.take`)."""
        import threading
        if self.talk.busy(self._clock):
            return
        act = object()
        self.talk.take(act)
        self.voice_thread = threading.Thread(target=self._say, args=(itog, act), daemon=True)
        self.voice_thread.start()

    def _say(self, itog: list, act) -> None:
        """Что прошёл бой → фраза рта (`inner_voice.phrase`) → лента и событие. В поле своё слово не входит, и ухо его не
        учит: копия акта речи предсказывает его звук целиком, удивиться нечему (von Holst & Mittelstaedt 1950; Houde et al.
        2002; Eliades & Wang 2008), акт длится своим синтезом (`mouth.act_s`). Рот взял другой акт (круг разговора, сон),
        пока шёл вызов, — своя фраза отпадает (`Talk.said`); упавший вызов рот отпускает."""
        from speech.inner_voice import phrase
        from speech.mouth import act_s
        T = 0.0
        try:
            text = phrase(itog, self.llm_gateway, self.held() if self.llm_gateway.active() else None)
            T = act_s(text)
        finally:
            with self._core:
                spoke = self.talk.said(act, self._clock + T)
        if not spoke:
            return
        mid = self.talk.record("baddle", text[:300], via="settled_thought")
        self.emit("thought", {"text": text[:400], "itog": itog, "node_id": int(mid)})

    def theme(self, k: int = 64) -> list:
        """О чём мысль — чтение среды (`speech.conversation.field_theme`)."""
        from speech.conversation import field_theme
        with self._core:
            return field_theme(self.substrate.belief_core, k)

    def held(self) -> dict:
        """Что дом держит сейчас — рту (`LLMGateway.chat`), под замком ядра: только присутствующее в среде, не рассказ о
        состоянии (`docs/principles.md`, «не нарративом в промпте»): тема — звезда держимого (`field_theme`); тело — его
        сборки, что среда держит, адресом своего чувства (`тело:бок` → «бок»); место — знакомость вида, градуированно;
        вещь — имя ведомой глазом и её азимут от тела."""
        with self._core:
            bc = self.substrate.belief_core
            return {"name": self.substrate.name, "theme": [str(w) for w in self.theme()],
                    "body": [str(k).split(":", 1)[1] for k in bc.held_keys() if str(k).startswith("тело:")],
                    "where": self.place.where_am_i(),
                    "looking": self.thing.looking_at(self.law)}

    def hear(self, text: str, source: str = "book", max_sentences: "int | None" = None) -> dict:
        """Текст звучит дому дверью текста (`speech.conversation.read_into_field`): книга, реплика."""
        from speech.conversation import read_into_field
        return read_into_field(self, text, source=source, max_sentences=max_sentences)

    # ── разговор ──

    def chat(self, text: str) -> tuple[str, int, list[str]]:
        """→ (ответ, индекс ответа в ленте, строки резонанса)."""
        from speech.conversation import execute
        return execute(self, text)

    # ── события наружу ──

    def forget_episodes(self) -> None:
        """Гиппокамп забывает голоса эпизодов (целые и синапсы среды остаются) — под замком ядра."""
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
        evt = {**payload, "kind": kind, "ts": _time.time()}
        for q in list(self._subscribers):
            try:
                q.put_nowait(evt)
            except Exception:
                swallowed()
