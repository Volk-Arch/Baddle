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
                bc.feel(key, ph, self._clock, self._clock + float(dt), a)

    def sleep(self, span_s: float = SLEEP_S) -> dict:
        """НОЧЬ — консолидация без языка, под замком ядра: гиппокамп проигрывает коре эпизоды дня (`Hippocampus.replay`,
        L12: вещь рождается из повтора) во времени сна, не мира — часы мира стоят; часы сна `span_s` проходят по лестнице
        сосудов синапсов (`BeliefCore._age`: однократное стекает и выцветает, повторённое держится в глубине),
        быстрое отдыхает до покоя (`BeliefCore.wake_at`; вещи и места — сборки среды);
        проснулся — масса пробуждения нынешняя. Её зовут давление и сутки (`_night_moment`) или мир прибора — навязанная
        ночь. Перед старением MA закрепляет связь слов с фразой.
        Возвращает давление, число всех проигранных эпизодов и отдельно число речевых."""
        with self._core:
            bc = self.substrate.belief_core
            p0 = self.night.pressure(bc.now().mass())
            t = bc.lived_to
            n = self.substrate.hippocampus.replay(bc, span_s)
            speech = self.substrate.hippocampus.replay_speech(bc, span_s)
            bc.wake_at(t, span_s)
            self.night.woke(bc.now().mass())
            self._pressure = 0.0
            return {"pressure": p0, "replayed": n + speech, "speech_replayed": speech}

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
                for settled in self.thought.moment(bc.live_to(t, self._pressure)):
                    self._settled(settled)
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
        """Часы, когда мира нет: поток-демон живёт время стены; мир с кадрами держит часы сам — у времени один источник."""
        import threading
        import time as _time
        if self._clock_thread is not None and self._clock_thread.is_alive():
            return
        self._clock_stop = threading.Event()

        def _loop() -> None:
            last = _time.monotonic()
            while not self._clock_stop.is_set():
                now = _time.monotonic()
                run = self.drive_run
                wait = self.MOMENT_S                    # мир держит часы — стенка лишь смотрит, не кончился ли он
                if run is None or not run.is_alive():
                    try:
                        wait = self.live(now - last)
                    except Exception:
                        swallowed()
                last = now
                self._clock_stop.wait(max(0.0, wait))
        self._clock_thread = threading.Thread(target=_loop, daemon=True, name="baddle-wall-clock")
        self._clock_thread.start()

    def stop_wall_clock(self) -> None:
        if self._clock_stop is not None:
            self._clock_stop.set()
        self._clock_thread = None

    # ── мысль ──

    def _settled(self, settled: dict) -> None:
        """Бой осел (`Thought.moment`): итог — голоса его пути (`speech.language.voices`), событие наружу; бой, что
        продолжился (одинокое зажигание — не мысль) и где есть чему звучать, — внутреннему голосу вне такта, если рот —
        один моторный канал — свободен (`Talk.busy`): акт берёт его до конца своего звука (`Talk.take`)."""
        import threading
        out = {"itog": self.substrate.belief_core.now().voices(settled["path"]), **settled}
        self.emit("settled", out)
        if len(settled["path"]) > 1 and out["itog"] and not self.talk.busy(self._clock):
            act = object()
            self.talk.take(act)
            self.voice_thread = threading.Thread(target=self._say, args=(out["itog"], act), daemon=True)
            self.voice_thread.start()

    def _say(self, itog: list, act) -> None:
        """Что прошёл бой → автоматический вывод по выбранному `speech_mode`:
          • "llm":      фраза рта через LLM (`speech.language.phrase`) → текст + озвучка;
          • "phonemes": без LLM и без текста — фонемный кристалл `MC_ph` (`speak_wave_phonemes`) → поток IPA;
          • "wave":     сырая волна `bc.H` → обратная кохлея `M_aud` (фронт сам играет `/api/voice/wave_audio`)."""
        from speech.language import phrase
        from speech.mouth import act_s
        T = 0.0
        mode = str(self.speech_mode)
        ipa = ""
        try:
            gist = ", ".join(itog)
            if mode == "phonemes":
                ipa, sr, wav = self.speak_wave_phonemes()
                text = f"/{ipa}/" if ipa else gist
                T = (wav.size / float(sr)) if wav.size else act_s(gist)
            elif mode == "wave":
                sr, wav = self.hear_wave_thought(n_iter=15)
                text = f"〰 волна H(t) · {gist}" if gist else "〰 волна H(t)"
                T = (wav.size / float(sr)) if wav.size else 0.7
            else:
                text = phrase(self.llm_gateway, gist, self.held()) if self.llm_gateway.active() else gist
                T = act_s(text)
        finally:
            with self._core:
                spoke = self.talk.said(act, self._clock + T)
        if not spoke:
            return
        self.talk.record("baddle", text, via="settled_thought")
        self.emit("thought", {"text": text, "itog": itog, "mode": mode, "ipa": ipa})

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
                    "looking": self.thing.looking_at(self.law)}

    def speak_wave_phonemes(self, target=None) -> tuple[str, int, "np.ndarray"]:
        """Способ 1 (без текста!): разворачивает мысль/чанк/держимые сборки через фонемный 10D кристалл
        `AuditoryCortex.MC_ph` (`H_play`) в поток моторных IPA-фонем и озвучивает напрямую голосом `piper`
        (`phoneme_type="text"`), даже если `bc._labels` полностью пуст!
        `target`: ключ сборки (`chunk:#...` / `слово:#...`), список ключей или None (берёт текущее держимое).
        → (ipa_text, sr, wav_float32)."""
        import numpy as _np
        from memory.core import CHUNK, WORD
        from speech import mouth as piper_voice
        with self._core:
            bc = self.substrate.belief_core
            now = bc.now()
            keys: list[str] = []
            if isinstance(target, (str, list, tuple)):
                for item in ([target] if isinstance(target, str) else target):
                    k = str(item)
                    if k in bc and bc._r(k) in bc._spectral:
                        keys.extend(now.members(k))
                    elif k.startswith("chunk:"):
                        keys.extend(now.concrete(k))
                    else:
                        keys.append(k)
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
                if int(bc.area[r]) not in (WORD, CHUNK):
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

    def imagine_wave(self, wave=None) -> "np.ndarray":
        """Внутренний визуальный образ V1 (`VisualCortex`): проецирует живую 10D волну `bc.H`
        (или активные сборки `вещь:*`/`место:*`) обратно в RGB-картинку `(32, 32, 3)`."""
        with self._core:
            bc = self.substrate.belief_core
            if wave is None:
                # Берём живую волну H(t), усиленную активными зрительными сборками (если есть)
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
            return self.imagery.imagine(w)

    def imagine_jpeg(self, wave=None, out_size: int = 192) -> bytes:
        """Внутренний визуальный образ из 10D волны → JPEG для веб-интерфейса."""
        with self._core:
            bc = self.substrate.belief_core
            if wave is None:
                h_nrm = float(bc.H.abs().sum().item())
                w = bc.H.clone() if h_nrm > 1e-4 else (
                    (bc.x[: bc._m].to(bc.Z.dtype)[:, None] * bc.Z[: bc._m]).sum(dim=0) if bc._m > 0 else bc.H.clone()
                )
            elif isinstance(wave, str) and wave in bc:
                w = bc.Z[bc._row[wave]].clone()
            else:
                w = wave
            return self.imagery.imagine_jpeg(w, out_size=out_size)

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

    def hear_stream(self, stream, pcm, source="radio", live_out=True):
        """Продолжение PCM одного источника. На границе пакета ни паузы, ни свёртки MC."""
        from math import ceil
        from memory.core import GRAIN_S
        grains = stream.feed(pcm)
        with self._core:
            bc = self.substrate.belief_core
            if stream.core is not bc:
                raise ValueError("После смены дома нужен новый поток")
            start = max(self.talk.voice_end(source), self._clock)
            if not grains:
                return {"events": 0, "episodes": [], "end": start}
            k = ceil(start / GRAIN_S - 1e-7)
            for i, (wave, strength) in enumerate(grains):
                self.at((k + i) * GRAIN_S, lambda z=wave, a=strength: bc.incident(z, a))
            end = (k + len(grains)) * GRAIN_S
            self.talk.sounds(source, end)
        if live_out:
            self.hear_out(end)
        return {"events": len(grains), "episodes": [], "end": end}

    def hear_audio(self, wav, sr: int = 22050, source: str = "radio", live_out: bool = True) -> dict:
        """ЕДИНЫЙ СЛУХОВОЙ ТРАКТ (без текста!): принимает сырой звук (радио, микрофон, WAV/MP3) →
        улитка + VAD (`Ear.hear_audio_events`) → 10D фазы в `BeliefCore` (`WORD` → временная волна → `wrap(1)` на паузах)
        + одновременное впекание звука в обратную кохлею `AuditoryCortex.M_aud` (0 строк текста!).
        → {events, episodes, end}."""
        from memory.field import GRAIN_S, WORD
        from speech.conversation import _sentence_heard
        events = self.ear.hear_audio_events(wav, sr=sr)
        laid = {"events": len(events), "episodes": [], "end": float(self._clock)}
        if not events:
            return laid
        bc0 = self.substrate.belief_core
        projected = [(bc0.project(ev["code"]), ev["dur"], ev["wav"], ev["pause_after"]) for ev in events]
        with self._core:
            bc = self.substrate.belief_core
            t = max(self.talk.voice_end(source), float(self._clock) + GRAIN_S)
            for ph, dur, w_seg, pause_after in projected:
                k_word = bc.input(WORD, ph, t, t + dur, label=None, stream=source)
                self.cortex.imprint(k_word, ph, ipa="", wav=w_seg)
                t += dur
                if pause_after:
                    self.at(t, lambda: _sentence_heard(self, source, laid))
                    t += GRAIN_S
            for floor in (2, 3):
                self.at(t, lambda level=floor: self.substrate.belief_core.wrap(level, stream=source))
                t += GRAIN_S
            self.talk.sounds(source, t)
            laid["end"] = t
        if live_out:
            self.hear_out(laid["end"])
        return laid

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
