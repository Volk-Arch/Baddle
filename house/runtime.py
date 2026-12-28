"""Runtime — дом: органы одним экземпляром, две двери чувств — тела (тонкий такт, `thin`) и света (кадр пары, `see`); речь — у
разговора; время мира (`live`): поле мысли — среда, живущая зерном уха, сон — состояние на своём миге (`MOMENT_S`); мысль
— чтение потока среды; события наружу."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from house.laws import MOMENT_S
from house.substrate import Substrate
from speech.language import LLMConfig, LLMGateway

from .bundle import PersistenceMixin, default_data_path
from house.swallow import swallowed
from memory.night import SLEEP_S


class Runtime(PersistenceMixin):
    #: миг тела, с мира (`house.laws`); у поля мысли мига нет
    MOMENT_S = MOMENT_S

    def __init__(
        self,
        data_path: str | Path | None = None,
        auto_load: bool = False,
    ):
        self.substrate = Substrate.fresh()
        # прогон, что кормит двери чувств и держит часы мира; объявляет себя сам, стартуя (харнесс — свой поток)
        self.drive_run = None
        self.radio_feed = None                         # потоковый слуховой вход (радио / аудиофайл — `world.radio.RadioFeed`)
        # мысль — чтение потока среды: бой зажиганий (`memory.thought`)
        from memory.thought import Thought
        self.thought = Thought()
        # разговор: лента реплик, голоса во времени мира, рот — один моторный канал (`speech.conversation.Talk`)
        from speech.conversation import Talk
        self.talk = Talk()
        # ночь — давление сна (прирост синаптической массы среды с пробуждения) ⊕ сутки тела (`memory.night`)
        from memory.night import Night
        self.night = Night()
        self._pressure: float = 0.0                     # давление сна: им делится приём потока мысли
        self._fed_at = float("-inf")                    # с мира, когда двери чувств кормили дом последний раз
        from hearing.ear import Ear
        from hearing.cortex import AuditoryCortex
        self.ear = Ear()                                # слух: код и время звука слова; в фазы проецирует среда
        bc_init = self.substrate.belief_core
        # Режим речи и памяти (можно переключать на лету из UI без перезапуска):
        #   • use_text_labels: True — читать текстовые бирки `_labels` (для LLM и старых сборок);
        #                      False — игнорировать `_labels` и расшифровывать мысли ТОЛЬКО через 10D кристалл MC_ph!
        #   • speech_mode: "llm" (текстом в LLM → озвучка),
        #                  "phonemes" (без LLM и без текста: фонемный 10D кристалл MC_ph → напрямую в рот piper),
        #                  "wave" (сырая волна H(t) → обратная кохлея M_aud → живой звук волны)
        self.use_text_labels: bool = True
        self.speech_mode: str = "llm"
        bc_init._use_labels = True
        self.cortex = AuditoryCortex(n=bc_init.n, seed=bc_init.seed, k_bonds=bc_init._lat.k)   # слухо-моторная кора (фонемный MC_ph + обратная кохлея M_aud)
        from vision.imagery import VisualCortex
        self.imagery = VisualCortex(n=bc_init.n)                       # обратная сетчатка V1 (внутренние визуальные образы M_vis)
        bc_init._cortex = self.cortex                                  # резервный безтекстовый декодер для Now.voice()
        self.llm_gateway = LLMGateway(LLMConfig())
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
        self._apply_runtime_config_file()              # сеттер рта берёт имя под замком ядра — после рождения органов
        self.world_state = None  # Optional operator checkpoint, separate from the sensory inputs.
        self.data_path: Optional[Path] = (
            Path(data_path).expanduser().resolve() if data_path is not None
            else (default_data_path() if auto_load else None)
        )
        self._last_save_ts: Optional[float] = None
        self._last_save_error: Optional[str] = None
        self._save_thread: Optional[Any] = None
        self._save_stop_event: Optional[Any] = None
        self.auto_save_interval_seconds: float = 300.0
        import queue as _queue
        self._subscribers: list[_queue.Queue] = []
        if auto_load and self.data_path is not None and self.data_path.exists():
            self._load_from_file(self.data_path)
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
        # При смене стороны обзора кадры принадлежат разным полям зрения.
        self.gaze = Gaze(on_reset=self.vision.interrupt)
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

    def see(self, frame, frame_right, law: dict, dt: float, *, defer_gaze=False, road=True) -> dict:
        """Кадр пары ⊕ закон этого кадра → миг глаза (`house/moment.eye_moment`) → след {paired, pulls}. Тело здесь не
        чувствует (поворот копился бы вдвое) и не рулит; увиденное держит свою сборку в поле на `dt`."""
        from body.self_motion import lives
        from house.moment import eye_moment
        # У пары без часов и тела нет тактов Body.sense. Временная метка
        # такой камеры — конец текущей экспозиции на часах дома.
        if "t" not in law and not lives(law):
            law = dict(law, t=self._clock + float(dt))
        self._fed_at = self._clock
        self.law = law
        self._frame_dt = float(law.get("exposure_s", dt))
        return eye_moment(self, frame, frame_right, law, dt, defer_gaze=defer_gaze,
                          path=self.path if road and lives(law) else None)

    def feel(self, felt, dt: float) -> None:
        """Ощущения тела (ключ, волна, сила) тянут подачу среды на время такта `dt`; под замком ядра."""
        with self._core:
            bc = self.substrate.belief_core
            for key, ph, a in felt:
                bc.feel(key, ph, self._clock, self._clock + float(dt), a)

    def sleep(self, span_s: float = SLEEP_S) -> dict:
        """Сон переносит зрительный опыт по лестнице MK и повторяет фразы перед переносом MA."""
        with self._core:
            bc = self.substrate.belief_core
            p0 = self.night.pressure(bc.now().mass())
            t = bc.lived_to
            speech = self.substrate.hippocampus.replay_speech(bc, span_s)
            bc.wake_at(t, span_s)
            self.thought.reset()
            self.vision.interrupt()
            if span_s > 0:
                bc._sweep()
            self.night.woke(bc.now().mass())
            self._pressure = 0.0
            return {"pressure": p0, "replayed": speech, "speech_replayed": speech}

    # ── время ──

    def live(self, dt: float) -> float:
        """Прошло `dt` с мира: среда живёт зёрнами до нового часа; ключи мира (`at`) ложатся в свой час, сон — на своём
        миге; мысль читается из потока. → с до следующего мига сна."""
        import heapq
        with self._core:
            end = self._clock + float(dt)
            if not self._clock <= end < float("inf"):
                raise ValueError("Expected a finite, nonnegative elapsed time")
            bc = self.substrate.belief_core
            while True:
                # A callback inside a long packet must see its own instant,
                # including when it schedules a second event relative to now.
                t = min(self._night_at, self._due[0][0] if self._due else float("inf"), end)
                self._clock = max(self._clock, t)
                for stamp, keys, field in bc.live_to(t, self._pressure, with_activity=True):
                    settled = self.thought.grain(stamp, keys)
                    if settled is not None:
                        self._settled(settled, field)
                if self._due and self._due[0][0] <= t + 1e-9:          # 1e-9 — округление суммы шагов
                    heapq.heappop(self._due)[2]()
                elif self._night_at <= t + 1e-9:
                    self._night_at += self.MOMENT_S
                    self._night_moment()
                else:
                    break
            return self._night_at - self._clock

    def at(self, t: float, fn) -> None:
        """Ключ мира: `fn` ложится, когда время мира дойдёт до `t` — на той же сетке, что начала и концы входов мира (ближайшая
        граница зерна среды, `BeliefCore.sound`): точка после слова слышна после слова, а не в зерне, где оно ещё звучит."""
        import heapq
        from memory.field import GRAIN_S
        self._due_n += 1
        heapq.heappush(self._due, (round(float(t) / GRAIN_S) * GRAIN_S, self._due_n, fn))

    def _night_moment(self) -> None:
        """Миг сна (под замком ядра): ночь или давление сна (`Night.moment`); давление делит приём потока мысли. Дверь кадра
        кормила дом в этот миг или речь ещё звучит — сна нет: бодрствование держит вход чувств (Moruzzi & Magoun 1949)."""
        held = self._clock - self._fed_at < self.MOMENT_S or self.talk.end() > self._clock
        p = self.night.moment(self.substrate.belief_core.now().mass(), held, self.MOMENT_S)
        if p is None:
            self.sleep()
            self.emit("night", {"at": float(self._clock)})
        else:
            self._pressure = p

    def hear_out(self, until: "float | None" = None) -> None:
        """Сказанное звучит до `until` (всё поставленное — без него): часы держит мир (стенка или прогон `drive_run`) — ждать,
        пока прозвучит; никто или держатель ушёл — прожить самому."""
        import time as _time
        end = self.talk.end() if until is None else float(until)
        while True:
            with self._core:
                if self._clock >= end - 1e-9:
                    return
                if not self._clock_owned():
                    self.live(end - self._clock)
                    return
            _time.sleep(0.02)

    def _clock_owned(self) -> bool:
        """Часы держит кто-то, кроме того, кто говорит: стенка или живой прогон `drive_run` (харнесс — свой поток)."""
        wall = self._clock_thread is not None and self._clock_thread.is_alive()
        return wall or (self.drive_run is not None and self.drive_run.is_alive())

    def start_wall_clock(self) -> None:
        """Часы, когда мира нет: поток-демон живёт время стены; мир с кадрами держит часы сам — у времени один источник."""
        import threading
        import time as _time
        if self._clock_thread is not None and self._clock_thread.is_alive():
            return
        stop = self._clock_stop = threading.Event()

        def _loop() -> None:
            last = _time.monotonic()
            while not stop.is_set():
                now = _time.monotonic()
                run = self.drive_run
                if run is not None and run.is_alive():
                    last = now
                    stop.wait(self.MOMENT_S)
                    continue
                try:
                    # При отставании отдаём замок приёмнику после каждого
                    # события мира. Время расчёта входит в прошедшее время.
                    with self._core:
                        boundary = min(self._night_at, self._due[0][0]) if self._due else self._night_at
                        dt = min(now - last, max(0., boundary - self._clock))
                        wait = self.live(dt)
                    last = min(now, last + dt)
                    if last < now:
                        _time.sleep(0)
                    else:
                        stop.wait(max(0., wait - (_time.monotonic() - last)))
                except Exception:
                    swallowed()
                    last = now
                    stop.wait(self.MOMENT_S)
        self._clock_thread = threading.Thread(target=_loop, daemon=True, name="baddle-wall-clock")
        self._clock_thread.start()

    def stop_wall_clock(self) -> None:
        if self._clock_stop is not None:
            self._clock_stop.set()
        self._clock_thread = None

    # ── мысль ──

    def _settled(self, settled: dict, field) -> None:
        """Бой осел (`Thought.moment`): итог — голоса его пути (`speech.language.voices`), событие наружу; бой, что
        продолжился (одинокое зажигание — не мысль) и где есть чему звучать, — внутреннему голосу вне такта, если рот —
        один моторный канал — свободен (`Talk.busy`): акт берёт его до конца своего звука (`Talk.take`)."""
        import threading
        bc = self.substrate.belief_core
        out = {"itog": bc.now().voices(settled["path"]), **settled}
        self.emit("settled", out)
        if settled["at"][-1] == settled["at"][0] or self.talk.busy(self._clock):
            return
        mode = self.speech_mode
        spectrum = None
        if mode == "wave":
            # The ear can learn a sound in the absence of names or IPA.
            # Capture the projection here, before H or the auditory memory
            # changes. Only the synthesis runs off the physical clock.
            spectrum = self.cortex.decode_logspec(field)
            if not spectrum.any():
                return
        elif not out["itog"]:
            return
        act = object()
        self.talk.take(act)
        self.voice_thread = threading.Thread(target=self._say, args=(out["itog"], act, mode, spectrum), daemon=True)
        self.voice_thread.start()

    def _say(self, itog: list, act, mode=None, spectrum=None) -> None:
        """Фиксируем звучание до того, как поле продолжит движение."""
        from speech.language import phrase
        from speech.mouth import render
        T = 0.0
        mode = self.speech_mode if mode is None else mode
        try:
            gist = ", ".join(itog)
            text = phrase(self.llm_gateway, gist, self.held()) if mode == "llm" and self.llm_gateway.active() else gist
            ipa, T, audio = render(self, mode, text, spectrum=spectrum)
            if mode == "phonemes" and ipa:
                text = f"/{ipa}/"
            elif mode == "wave":
                text = f"〰 волна H(t) · {gist}" if gist else "〰 волна H(t)"
        finally:
            with self._core:
                spoke = self.talk.said(act, self._clock + T)
        if not spoke or (spectrum is not None and not audio):
            return
        self.talk.record("baddle", text, via="settled_thought")
        self.emit("thought", {"text": text, "itog": itog, "mode": mode, "ipa": ipa, "audio": audio})

    def theme(self, k: int = 64) -> list:
        """О чём мысль — ЗВЕЗДА держимого (`BeliefCore.star`: держимое потоком слово весом своей роли — соседи по
        со-удержанию внутри целого знают друг друга), до `k` голосов рта по убыванию веса; служебное выдаёт себя формой
        соседства (и учит среду слабее своим коротким звуком), не списком и не баром."""
        with self._core:
            return self.substrate.belief_core.now().theme(k)

    def held(self) -> dict:
        """Что дом держит сейчас — рту (`LLMGateway.chat`), под замком ядра: только присутствующее в среде, не рассказ о
        состоянии (`docs/principles.md`, «не нарративом в промпте»): тема — звезда держимого (`theme`); тело — его
        сборки, что среда держит, адресом своего чувства (`тело:бок` → «бок»); место — знакомость вида, градуированно;
        вещь — имя ведомой глазом (её самой или её рода) и её азимут от тела."""
        with self._core:
            now = self.substrate.belief_core.now()
            return {"name": self.substrate.name, "theme": now.theme(),
                    "body": [str(k).split(":", 1)[1] for k, _x in now.held() if str(k).startswith("тело:")],
                    "where": self.place.where_am_i(),
                    "view_familiarity": now.view_familiarity(),
                    "looking": self.thing.looking_at(self.law)}

    def speak_wave_phonemes(self, target=None) -> tuple[str, int, "np.ndarray"]:
        """Способ 1 (без текста!): разворачивает мысль/чанк/держимые сборки через фонемный 10D кристалл
        `AuditoryCortex.MC_ph` (`H_play`) в поток моторных IPA-фонем и озвучивает напрямую голосом `piper`
        (`phoneme_type="text"`), даже если `bc._labels` полностью пуст!
        `target`: ключ сборки (`chunk:#...` / `слово:#...`), список ключей или None (берёт текущее держимое).
        → (ipa_text, sr, wav_float32)."""
        import numpy as _np
        from memory.core import WORD
        from speech import mouth as piper_voice
        with self._core:
            bc = self.substrate.belief_core
            now = bc.now()
            keys: list[str] = []

            def unfold(k):
                # MC всегда спускается на один этаж. Повтор слова или фразы значим.
                if k in bc and bc._r(k) in bc._spectral:
                    for member in now.members(k):
                        unfold(member)
                else:
                    keys.append(k)

            if isinstance(target, (str, list, tuple)):
                for item in ([target] if isinstance(target, str) else target):
                    unfold(str(item))
            else:
                for k, _x in now.held():
                    ks = str(k)
                    if ks.startswith("chunk:"):
                        keys.extend(list(now.concrete(ks)))
                    elif ks.startswith("слово:"):
                        keys.append(ks)
                    if len(keys) >= 12:
                        break
            seen: set[str] = set()
            ipa_words: list[str] = []
            for k in keys:
                if (target is None and k in seen) or k not in bc:
                    continue
                seen.add(k)
                r = bc._row[k]
                if int(bc.area[r]) != WORD:
                    continue
                ipa = self.cortex.decode_phonemes(bc.Z[r])
                if ipa:
                    ipa_words.append(ipa)
        ipa_text = " ".join(ipa_words)
        if not ipa_text:
            return "", 22050, _np.zeros(0, dtype=_np.float32)
        sr, wav = piper_voice.synthesize_ipa(ipa_text)
        return ipa_text, sr, wav

    def hear_wave_thought(self, wave=None, n_iter: int = 40) -> tuple[int, "np.ndarray"]:
        """Способ 2 (без текста и без фонем!): прямая обратная кохлея `M_aud` проецирует текущую 10D волну `bc.H`
        (или суперпозицию активных сборок / переданную волну `wave`) в спектрограмму и живой звук `.wav`."""
        with self._core:
            bc = self.substrate.belief_core
            if wave is None:
                # Берём живую комплексую волну H(t); если тишина (H≈0) — суперпозицию держимых сборок x·Z
                h_nrm = float(bc.H.abs().sum().item())
                if h_nrm > 1e-4:
                    w = bc.H.clone()
                else:
                    m = bc._m
                    w = (bc.x[:m].to(bc.Z.dtype)[:, None] * bc.Z[:m]).sum(dim=0) if m > 0 else bc.H.clone()
            elif isinstance(wave, str) and wave in bc:
                w = bc.Z[bc._row[wave]].clone()
            else:
                w = wave
            return self.cortex.decode_audio(w, n_iter=n_iter)

    def _visual_wave(self, wave):
        """V1 записана в фазах Z. Если активен зрительный вход — читаем напрямую;
        если звучит слово без зрительной строки (глаза закрыты / после сна) —
        вызываем зрительную волну вещи из ассоциативных связей MA 10D кристалла."""
        from memory.core import PLACE, THING
        bc = self.substrate.belief_core
        m = bc._m
        visual_live = False
        if wave is None:
            w = bc.x[:m].to(bc.Z.dtype) @ bc.Z[:m] if m > 0 else bc.H * 0
            if m > 0:
                vis_mask = bc.live[:m] & ((bc.area[:m] == THING) | (bc.area[:m] == PLACE)) & (bc.x[:m] > 0)
                visual_live = bool(vis_mask.any())
        elif isinstance(wave, str) and wave in bc:
            r = bc._row[wave]
            w = bc.Z[r]
            visual_live = int(bc.area[r]) in (THING, PLACE)
        else:
            w = wave
        if visual_live or w is None or not hasattr(w, "numel") or float(w.norm()) <= 1e-6:
            return w
        z = bc._cue(w)
        evoked = bc._residual(z, bc._bond_read(bc._MA_tot, z))
        if float(evoked.norm()) * bc.x_min <= float(bc._floor(z)):
            return w
        return evoked

    def imagine_wave(self, wave=None) -> "np.ndarray":
        """Внутренний визуальный образ V1 из активных сборок или заданной волны."""
        with self._core:
            return self.imagery.imagine(self._visual_wave(wave))

    def imagine_jpeg(self, wave=None, out_size: int = 192) -> bytes:
        """Внутренний визуальный образ из 10D волны → JPEG для веб-интерфейса."""
        with self._core:
            return self.imagery.imagine_jpeg(self._visual_wave(wave), out_size=out_size)

    def crystal_jpeg(self, size: int = 240) -> bytes:
        """Живая 2D-проекция 10D квазикристалла Z[τ]¹⁰ (H, H_play, H_echo) → JPEG."""
        with self._core:
            bc = self.substrate.belief_core
            return self.imagery.crystal_jpeg(bc.H, bc.H_play, bc.H_echo, size=size)

    def strip_text_labels(self) -> int:
        """Удаляет все текстовые ярлыки `bc._labels` (перевод памяти в 100% безтекстовый режим:
        расшифровка мыслей работает только через фонемный кристалл `MC_ph` и обратную кохлею `M_aud`)."""
        with self._core:
            n_del = len(self.substrate.belief_core._labels)
            self.substrate.belief_core._labels.clear()
            return n_del

    def hear(self, text: str, source: str = "book", max_sentences: "int | None" = None) -> dict:
        """Текст звучит дому дверью текста (`speech.conversation.read_into_field`): книга, реплика."""
        from speech.conversation import read_into_field
        return read_into_field(self, text, source=source, max_sentences=max_sentences)

    def hear_stream(self, stream, pcm, source="radio", live_out=True, final=False, *, exposure=None):
        """Один голос. Рёбра живут непрерывно, память получает отметки уже прозвучавшего."""
        from math import ceil
        from hearing.cochlea import SR
        from memory import echo
        from memory.core import GRAIN_S, WORD, grain_of
        from speech.conversation import _sentence_heard

        currents = []
        if exposure is None:
            grains, marks = stream.listen(pcm, final, currents=currents)
        with self._core:
            bc = self.substrate.belief_core
            if stream.core is not bc:
                raise ValueError("После смены дома нужен новый поток")
            start = max(self.talk.voice_end(source), self._clock)
            k = ceil(start / GRAIN_S - 1e-7)
            ratio = 1.
            if exposure is not None:
                # Улитка сама снимает один контакт на каждой границе зерна тела.
                k = max(bc._k, grain_of(start))
                grains, marks = stream.listen(pcm, final, window=(start, start + exposure), currents=currents)
                ratio = exposure * stream.sr / len(pcm) if len(pcm) else 1.
            end = (k + len(grains)) * GRAIN_S if grains else start
            laid = {"events": sum(z is not None for _, z, _ in marks), "grains": len(grains),
                    "episodes": [], "end": end}

            def store(wave, wav):
                if wave is None:
                    _sentence_heard(self, source, laid)
                    return
                # Волна уже была в H и MA. Повторная подача слова исказила бы опыт.
                phase = wave.angle().cpu().numpy()
                key = bc._coherent(WORD, phase, 0)
                r = bc._r(key)
                bc.span[r] = len(wav) / SR
                echo.onset(bc, source, r, start=bc._k - round(ratio*len(wav)/(SR*GRAIN_S)))
                self.cortex.imprint(key, phase, wav=wav)

            for i, ((wave, strength), current) in enumerate(zip(grains, currents, strict=True)):
                if strength > 0:
                    self.at((k + i) * GRAIN_S,
                            lambda z=wave, a=strength, j=current: bc.incident(z, a, stream=source, fresh=j))
            for i, wave, wav in marks:
                if not grains and end <= self._clock:
                    store(wave, wav)
                else:
                    self.at((k + i) * GRAIN_S, lambda z=wave, x=wav: store(z, x))
            if final:
                for level in (2, 3):
                    if end <= self._clock:
                        bc.wrap(level, stream=source)
                    else:
                        self.at(end, lambda floor=level: bc.wrap(floor, stream=source))
            self.talk.sounds(source, end)
        if live_out:
            self.hear_out(end)
        return laid

    def hear_audio(self, wav, sr: int = 22050, source: str = "radio", live_out: bool = True) -> dict:
        """Целый файл проходит тот же тракт, что непрерывное радио. Конец файла закрывает голос."""
        from hearing.stream import SoundStream
        stream = SoundStream(self.substrate.belief_core, sr)
        return self.hear_stream(stream, wav, source, live_out, final=True)

    def motor_step(self, channels: list[str], cue=None, reward: float = 0.0, explore: float = 0.25) -> dict[str, float]:
        """Универсальный 10D моторный шаг (`BeliefCore.motor_step`): принимает произвольное число моторных каналов
        (`рука_Л`, `рука_П`, `нога`, `шея`, …) и сигнал 3-факторной пластичности `reward ∈ [-1, 1]` (боль/награда).
        → {channel: тяга ∈ [-1, 1]}."""
        with self._core:
            return self.substrate.belief_core.motor_step(channels, cue=cue, reward=reward, explore=explore)

    # ── разговор ──

    def chat(self, text: str) -> tuple[str, list[str]]:
        """→ (ответ, строки резонанса)."""
        from speech.conversation import execute
        return execute(self, text)[:2]

    # ── события наружу ──

    def forget_episodes(self) -> None:
        """Гиппокамп забывает адреса речевых эпизодов (целые и синапсы среды остаются) — под замком ядра."""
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
