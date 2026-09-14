"""Органы чувств рантайма (`SensorsMixin`): слух и голос · глаз, стоячее поле, вещи и места · тело за рулём ·
книга входит речью."""
from __future__ import annotations
from utils.swallow import swallowed

# ENGINE-SOUND (auditory speed proprioception) — the car's own engine heard faintly into the
# phonemic slot. The cochlear response to a STEADY tone is a fixed transfer of its frequency
# content, so the whole speed→phases map is precomputed ONCE over these bins and looked up — no
# per-tick synth+FFT on the drive's hot thick tick.
_ENGINE_BINS = 16
_ENGINE_GAIN = 0.12   # how faintly the hum drives the phonemic slot — an engine you stop
#                       noticing. Low r = weak resonator drive AND weak Hebbian imprint (§step),
#                       so a steady note never dominates the cortical field nor spikes it into
#                       deliberate thought; speed still binds, just slowly (habituated ambient).


# The place organ's field. ⚠ The result VARIES WITH THE PROJECTION DRAW and that is a property, not
# a bug: `_project` throws ~900-d layout into this many phases, and how much structure survives
# depends on the random matrix. Across four seeds at 256 units the runtime probe reads a 2.4-6.7 m
# median with 67-100% inside 10 m. Widening to 512 does NOT settle it (54-100%) — so the width stays
# at the house default and the seed is BeliefCore's own, chosen for being unchosen rather than for
# scoring well. Read the probe's number as one draw, not as the expectation.
_SCENE_UNITS = 256
_SCENE_SEED = 42


class _MotorAct:
    """Один акт руля: когда, какая команда, чем окупился (проставляется задним числом)."""
    __slots__ = ("ts", "command", "outcome_rpe")

    def __init__(self, ts: float, command: list):
        self.ts, self.command, self.outcome_rpe = float(ts), list(command), None


class SensorsMixin:
    # ⊙ ОРГАНЫ И СЛЕДЫ, РОЖДАЮЩИЕСЯ ПЕРВЫМ КАДРОМ ИЛИ ЗВУКОМ, — ОБЪЯВЛЕНЫ ЗДЕСЬ, не угадываются `getattr`-ом (09-12,
    #   118 → 1). Умолчания класса, а не конструктора: методы этого органа зовут и пробы на голом стубе (`_Eye`), и
    #   поле обязано существовать у всякого, кто носит орган. Изменяемых умолчаний здесь нет — только None и False.
    _inner_eye = None                # стоячее поле (`_inner_field`)
    _video_stream = None             # живой поток кадров — рождается первым кадром (`_stream`)
    _things = None                   # этаж вещи (`adapters/thing_field`)
    _places = None                   # этаж места
    _places_proj = None
    _place_cur = None
    _place_prev = None
    _place_dug_since = 0.0             # путь тела от последнего вырытого вида места
    _pursuit_why = ""                  # почему у руля нет цели на этом тике (прибор судьи 6)
    _incidents: list = []              # эпизоды удара, ждущие потока ядра (пишет тонкий путь, читает узнавание)
    _cerebellum = None                 # ожидаемое чувство своего акта против прожитого (`process.cerebellum`; рождается с потоком, как тело)
    _crashed_now = False               # удар на этом тонком тике
    _applied_act = None                # чем вели машину этот тик (руль, педаль) — из закона источника; None без него
    _pursuit_geo = None                # (d, β°, κ, v, v_max) выбранной точки пути — прибор судьи, не орган
    _episode_shape = None
    _pending_motor_entry = None
    _inner_frame = None
    _world_appraised = None
    _seen_surprise_hist = None
    _seen_charge_hist = None
    _eye_frame_memo = None
    _expect_snap = None
    _engine_phase_table = None       # гул мотора по скорости (`_engine_table`)
    _engine_fracs = None
    _engine_hum_on = False           # гул мотора сейчас в фонемном слоте (`hear_self_motion`)
    _saccading = False               # идёт скан: его фиксация — не человек у камеры (`look_moment`)
    _offroad = False                 # полотно под колёсами — уровень, переходы которого проживаются (`feed_video_frame`)
    _parvo_owns_scan = False         # живой мир: взгляд и шаг мира у парво-потока, тонкий тик — тело и руль (`FreeRun`)

    def _prosodic_arousal(self, wf: "np.ndarray") -> float:
        """Heard PROSODY → arousal (NOT valence). Real voice carries arousal in its
        ENVELOPE DYNAMICS — agitated/exclamatory speech swings loud↔soft fast, calm
        speech is steady. Coefficient of variation of short-frame energy = gain-
        INVARIANT (a ratio, blind to mic volume). Subcortical, pre-semantic (the
        startle path). READ text can't have this (flat TTS carries no prosody) — this
        is the heard-audio channel. Returns ∈ [0,1]; 0 on silence / too-short."""
        import numpy as _np
        x = _np.asarray(wf, dtype=float).reshape(-1)
        F = 512                                       # ~23 ms at 22050 Hz
        n = x.size // F
        if n < 2:
            return 0.0
        frames = x[:n * F].reshape(n, F)
        rms = _np.sqrt((frames * frames).mean(axis=1) + 1e-12)
        mean = float(rms.mean())
        if mean < 1e-5:                               # silence
            return 0.0
        return max(0.0, min(1.0, float(rms.std()) / mean))   # gain-invariant dynamism

    def feed_audio(
        self, waveform: "np.ndarray",
        store_memory: bool = False, streaming: bool = False,
    ) -> dict:
        """Audio path — the substrate HEARS a sound. Perception (the cochlear
        phonemic cortical slot, shared with text) + presence; REMEMBERING it is the
        sound-memory organ — this delegates to `self.sound_memory`
        (process/sound_memory.py), which holds the whole hear → remember → recognise
        flow. One place, one flow.

        - default — perceive only (the mic feeding the cortex, nothing stored).
        - store_memory=True — a whole CLIP is one event; remember it (radio, probes).
        - streaming=True — the live mic's overlapping frames are segmented into
          events and remembered on each offset (/ws/audio). A frame is not a memory.
        """
        import numpy as _np
        wf = _np.asarray(waveform)
        # Self-recognition (biological) — baddle HEARS its own voice (the cochlea
        # perceives it below, the way the brain hears its own inner voice) but
        # recognises «это я» and doesn't REACT to it as if a person spoke. Efference
        # copy — it knows when IT is speaking, because it triggered Piper — is the
        # reliable signal; the learned voice portrait catches a reverb tail. This
        # replaces the old ear-muting echo gate: the ear stays OPEN, only the reaction
        # (presence, turn, identity, startle, sound-memory) is withheld for own voice.
        is_self = self._is_own_voice(wf)
        if not is_self:
            # A real OTHER — voice IS presence (parity with typing) + open/extend a
            # listening turn whose words get decoded at the silence boundary.
            try:
                self._last_audio_ts = float(self.loop.ts)
                self._mark_user_activity()
            except Exception:
                swallowed()
            try:
                from process.listen_reply import VOICED_RMS, mark_voiced
                if wf.size and float(_np.sqrt(_np.mean(wf.astype(float) ** 2))) > VOICED_RMS:
                    mark_voiced(self, wf)        # accumulate turn audio for word decode
            except Exception:
                swallowed()
        # Cochlea ALWAYS perceives — hears itself AND others. But remembering the sound
        # as an episode + reading the speaker identity is only for a real OTHER
        # (`react=not is_self`): you don't store your own voice as an external sound or
        # read it as a person. _hear_voice runs inside hear()'s _remember (react-gated).
        stored = False
        try:
            if streaming or store_memory:
                stored = self.sound_memory.hear(wf, streaming=streaming, react=not is_self)
            else:
                self.sound_memory.perceive(wf)   # perceive only — no memory
        except Exception:
            stored = False
        # Heard PROSODY → arousal (NOT valence): a real voice carries arousal in its
        # envelope dynamics (gain-invariant) — subcortical, pre-semantic. Only an
        # OTHER's voice startles; my own doesn't. Drives NE/ACh; valence still comes
        # from meaning/resonance, never from prosody.
        if not is_self:
            try:
                ar = self._prosodic_arousal(wf)
                if ar > 0.0:
                    from core.appraisal import arousal_offsets
                    ne, ach = arousal_offsets(ar)
                    stA = self.loop.state
                    stA.chem[2] = float(_np.clip(stA.chem[2] + ne, 0.05, 1.45))
                    stA.chem[3] = float(_np.clip(stA.chem[3] + ach, 0.05, 1.45))
                    self.loop._pending_felt_thaw = float(ach)
            except Exception:
                swallowed()
        start, end = self.CORTICAL_PHONEMIC_SLOTS
        return {"slot_start": start, "slot_end": end, "stored_memory": stored,
                "is_self": bool(is_self)}

    # ── radio — a live sound source the substrate can feed itself ──────────────
    def tune_radio(self, source, loop: bool = True,
                   duration_s: "float | None" = None) -> "object | None":
        """Tune the ear to a LIVE stream — a clean digital feed at real-time pace, the difference
        from the mic being that the substrate can turn it on ITSELF (no human playing sound aloud).
        `source`: a file path (WAV via stdlib, mp3/aac via soundfile) or a mono waveform already at
        the cochlear sr. Replaces any current feed; perception is the existing sound_memory organ."""
        import numpy as _np
        self.stop_radio()
        from process.radio import RadioFeed, load_audio
        try:
            samples = (load_audio(source) if isinstance(source, str)
                       else _np.asarray(source, dtype=_np.float32))
        except Exception as e:
            self._radio_error = f"{type(e).__name__}: {e}"
            return None
        self._radio_error = None
        feed = RadioFeed(self, samples, loop=loop, duration_s=duration_s)
        self._radio_feed = feed
        feed.start()
        return feed

    def stop_radio(self) -> None:
        """Silence the radio (hand the ear back). Idempotent."""
        feed = self._radio_feed
        if feed is not None:
            try:
                feed.stop()
            except Exception:
                swallowed()
            self._radio_feed = None

    # ── auditory speed proprioception — the engine the car hears itself make ──
    def _engine_table(self) -> "np.ndarray":
        """speed_frac → the phonemic cochlear phases of my engine at that pace, precomputed once
        (16 bins). Built lazily on the first drive tick so an idle server pays nothing."""
        import numpy as _np
        tbl = self._engine_phase_table
        if tbl is not None:
            return tbl
        engine_tone = _engine_tone
        ad = self._cortical_audio_adapter
        start, end = self.CORTICAL_PHONEMIC_SLOTS
        slot = end - start
        fracs = _np.linspace(0.05, 1.0, _ENGINE_BINS)
        tbl = _np.zeros((_ENGINE_BINS, slot))
        for i, s in enumerate(fracs):
            try:
                ph = _np.asarray(ad.encode(engine_tone(float(s))), dtype=float).flatten()
            except Exception:
                ph = _np.asarray(ad.encode_silent(), dtype=float).flatten()
            tbl[i, :min(slot, ph.size)] = ph[:slot]
        self._engine_fracs = fracs
        self._engine_phase_table = tbl
        return tbl

    def hear_self_motion(self, speed_frac: float) -> None:
        """The substrate HEARS its own engine — a faint, steady note whose pitch/timbre rides my
        speed, written straight to the phonemic cortical slot. NOT via feed_audio: my own engine
        is efference-known body sound («это я еду»), so it perceives WITHOUT presence, without a
        prosodic-arousal jolt, without a sound-memory episode. Speed binds to the sound across
        slots (the motor + phonemic slots are co-active); effort stays in the motor slot. A REAL
        ear event (a voice, live typing) MASKS the hum — it yields the slot back at full gain,
        exactly as you stop hearing the engine the moment someone speaks."""
        import numpy as _np
        start, end = self.CORTICAL_PHONEMIC_SLOTS
        try:
            audio_recent = (self.loop.ts - self._last_audio_ts) < self._audio_active_window_s
        except Exception:
            audio_recent = False
        if audio_recent:
            self.release_self_motion()                 # a real sound owns the ear — hand it back
            return
        tbl = self._engine_table()
        i = int(_np.argmin(_np.abs(self._engine_fracs - float(_np.clip(speed_frac, 0.05, 1.0)))))
        self._set_cortical_input_slot(start, end, phases=tbl[i],
                                      gain=_np.full(end - start, _ENGINE_GAIN))
        self._engine_hum_on = True

    def release_self_motion(self) -> None:
        """Drive over (or a voice took the ear) — restore the phonemic slot to full gain so a
        later voice isn't left faint by the hum's lingering low drive. Idempotent."""
        if self._engine_hum_on:
            start, end = self.CORTICAL_PHONEMIC_SLOTS
            self._cortical_gain[start:end] = 1.0
            self._engine_hum_on = False

    def _eye_frame(self, image, right=None, wide=None):
        """КАДР РАСКЛАДЫВАЕТСЯ ПО РАЗУ, И ПРЯМОЙ ВЗГЛЯД СНИМАЕТСЯ ПО РАЗУ → (arr, frames, взгляд).

        ⊙⊙⊙ Один и тот же прямой взгляд нужен ДВОИМ, и оба брали его себе сами: `saccade.priority_map`
        звал `eye.look(кадр)` ДВАЖДЫ (энергия и биение во времени), каждый раз заново раскладывая
        источник, а `_visual_features` — в третий. Четыре разложения кадра по 17 мс на тик там, где
        физика требует одного: это ровно `redundancy_probe` — орган ВЫВОДИТ свой вход вместо того,
        чтобы ПОЛУЧИТЬ его.
        ⊙ И прямой взгляд не служебная величина: он ЕСТЬ предсаккадная периферия — грубая ступень
        лестницы сведения и ландшафт, по которому саккадное поле ищет свой минимум. Одна вещь, один
        расчёт, два читателя."""
        import numpy as _np
        from adapters.eye import default_eye
        # ⊙ Спрошенный БЕЗ пары берёт уже снятый со ВТОРЫМ глазом: моды левого глаза от него не
        # зависят, зависит только биение. Обратное неверно — мигу без пары биения взять негде.
        _memo = self._eye_frame_memo
        if (_memo is not None and _memo[0] is image and (right is None or _memo[3] is right)
                and (wide is None or _memo[5] is wide)):
            return _memo[1], _memo[2], _memo[4]
        # ⊙ глаз читает источник как есть: сетка размечена в углах (`eye.md` §3), широкий кадр — та же сетка
        arr = _np.asarray(image)
        fr = default_eye().frames(arr, None if right is None else _np.asarray(right),
                                  wide=None if wide is None else _np.asarray(wide))
        pre = default_eye().look(fr)
        self._eye_frame_memo = (image, arr, fr, right, pre, wide)
        return arr, fr, pre

    def _inner_field(self):
        """СТОЯЧЕЕ ПОЛЕ — одно на весь дом, в системе головы (`adapters/inner_eye`)."""
        _inner = self._inner_eye
        if _inner is None:
            from adapters.inner_eye import InnerEye
            _inner = self._inner_eye = InnerEye()
        return _inner

    def field_picture(self):
        """Картинка поля (роадмап 34): кадр · глаз · ждало · необъяснённое — сопряжённый глаза
        (`adapters.eye.field_strip`) на текущем стоячем поле. None, пока глаз не смотрел."""
        import numpy as _np
        from adapters.eye import _grey, field_strip
        vs, ie = self._video_stream, self._inner_eye
        if vs is None or ie is None or ie._s0 is None or ie._P0 is None or ie._mu0 is None:
            return None
        if vs._last_frame_arr is None or vs._depth_law is None:
            return None
        g = _grey(_np.asarray(vs._last_frame_arr))
        strip, _e, _x = field_strip(ie.eye, g, ie._s0.z, ie._P0, ie._mu0, float(vs._depth_law["fov_deg"]), ie._g0)
        return strip

    def _world_step(self, fr, pre, turn=None, body=None, at=None) -> dict:
        """ШАГ МИРА — РАЗ НА КАДР: стоячее поле переносится ходом мира и впитывает ПРЯМОЙ взгляд.
        Кадр узнаётся по своему разложению (`_eye_frame` держит его с кадром), и второй раз за кадр
        поле не шагает — кто бы ни спросил первым: толстый тик, выбирающий взгляд, или сам скан.
        `turn` — собственный поворот головы за кадр (рад), если тело его объявило (эфферентная
        копия): входит ПРИОРОМ чтения хода мира, и от своего поворота поле не пугается; невязка
        «ждал X, мир повернулся на Y» уходит наружу. Наружу — прожитое кадра: сдвиг, чего перенос
        не объяснил, невязка объявленного поворота.
        `body` — тело (`process.body.Body`), если оно есть: его каналы, накопленные с прошлого шага
        (`Body.take`: поворот ⊕ тангаж), суть тот же поворот, когда он не объявлен иначе; его охват — сколько
        оно способно пройти за кадр (`V_REACH_MS` × прожитое, в разносах глаз), — диапазон ландшафта хода;
        прочитанный ход (`InnerEye.advance`: вершина ландшафта клеток — радиальный ход ⊕ дальность пары, как у
        пчелы) становится его скоростью,
        и тело делает шаг пути (`Body.advance`) — раз на шаг мира, здесь и больше нигде (09-10, Игорь:
        тело — человек, не машина; спидометра и компаса у него нет).
        `at` — время мира кадра, на котором шаг стоит (живьём — время симуляции пары, которую сравнивает глаз):
        интегралы тела берутся на нём (`Body.take(at)`), у тела и глаза одни часы; без него — всё прочувствованное
        (единственный путь: запись, камера)."""
        if self._inner_frame is fr:
            return self._inner_world
        reach = took = None
        if body is not None:
            # ⊙ ОДНО ЧТЕНИЕ ИНТЕГРАЛОВ ТЕЛА НА ШАГ (`Body.take`): его поворот — приор поля, его время — масштаб
            #   хода и шаг пути; что каналы доложат, пока шаг идёт, достанется следующему. ⊗ Прежде накопители
            #   читались здесь и обнулялись в конце шага — живьём тонкий путь докладывал, пока парво шагал, и
            #   стиралось 6% поворота и 4% времени тела (Ⓓ 09-10); ⊗ и читались в миг стенки, а не на кадре глаза
            #   (09-11: приор мимо позы на 0.21…0.31° на поворотах, на резком повороте путь 0.19…0.24)
            body.take_fix()                    # поправки позы от узнанного места — хозяин тела вносит их здесь
            took = body.take(at)
            if turn is None:
                turn = took[:2]
            if float(body.baseline) > 0.0:
                from process.body import V_REACH_MS
                reach = V_REACH_MS * took[2] / float(body.baseline)   # сколько тело способно пройти за этот шаг
        w = self._inner_field().step(pre, turn=turn, reach=reach)
        self._inner_frame = fr
        self._inner_world = {"shift": (float(w["shift"][0]), float(w["shift"][1])),
                             "surprise": float(w["surprise"]), "explained": float(w["explained"]),
                             "act_residual": w.get("act_residual"), "advance": w.get("advance")}
        if body is not None:
            adv = w.get("advance")
            if body.v == body.v and (float(w["surprise"]) >= 1.0 or self._crashed_now):
                body.v = 0.0                       # разрыв мира и удар гасят ИЗВЕСТНУЮ скорость; неизвестную (рождение, сон) первый
                #                                    кадр не обнуляет — ноль здесь снова кормил отказ глаза у прожитого мозжечка
            elif adv is not None and adv == adv and took[2] > 0.0 and float(body.baseline) > 0.0:
                # ⊙ МОЗЖЕЧОК, СКОРОСТЬ (09-15, роадмап 6): между чтениями поля тело интегрирует отолиты (`stream.py`) —
                #   ожидание своей скорости; ход глаза — притязание; невязка за прожитой шириной — ложь глаза (наплыв
                #   стены как 16 м/с при отолитах в нуле), и скорость остаётся за отолитами (`process.cerebellum`)
                body.v = self._cerebellum.speed(float(body.v), float(adv) * float(body.baseline) / took[2], self._crashed_now)
            body.advance(took[0], took[2])
        # ⊙ СОБЫТИЕ КАДРА — «из ряда вон»: неожиданность шага мира сверх нормы своего же потока
        #   (mean+2σ, примитив дома; редкие кадры — старт с голого бара). Одна калитка на всех, кто
        #   спрашивает «стоит ли это памяти»: место кончается на событии (`see_place`), эпизод
        #   место ⊗ вещь ложится только на событие (`_lay_episodes`), аппрайзал прибавляет к нему
        #   заряд момента (`feed_image`). Смотришь ≠ запоминаешь (Игорь 07-21).
        from collections import deque
        hist = self._seen_surprise_hist
        if hist is None:
            hist = self._seen_surprise_hist = deque(maxlen=120)
        bar = 0.1
        if len(hist) >= 30:
            # ⊙ норма РОБАСТНА к своим же выбросам: кадр-разрыв (неожиданность ≥ 1) в окне поднимал
            #   mean+2σ так, что 200 кадров после него событий не было вовсе (мерено 09-09 на границе
            #   круга записи). Медиана ⊕ 2·1.4826·MAD — тот же k, устойчивый центр и разброс.
            import numpy as _np
            h = _np.asarray(hist, dtype=float)
            med = float(_np.median(h))
            bar = max(0.1, med + 2.0 * 1.4826 * float(_np.median(_np.abs(h - med))))
        sp = float(self._inner_world["surprise"])
        norm = len(hist) >= 30                      # пока нормы нет, «из ряда вон» сказать не о чем
        hist.append(sp)
        # ⊙ ДВА ВОПРОСА — ДВА ИМЕНИ: событие МИРА (кадр не объяснён сверх нормы потока) кончает место;
        #   памятный кадр = событие мира ⊕ заряд аппрайзала (`feed_image`) — кладёт эпизод. Место не
        #   кончается от того, что тело взволновалось (мерено 09-09: путь скана и путь одного взгляда
        #   резали дорогу в разных местах, и карта после перезагрузки рыла 4 новых места)
        self._world_event = bool(norm and sp > bar)
        self._frame_memorable = self._world_event
        t = self._things                      # объектные файлы едут с миром и гаснут его остатком
        if t is not None:
            # ⊙ …кроме того, за которым весь шаг следил взгляд потока (`Stream._select_gaze` держит его яму)
            t.step(self._inner_field().shift_at, self._inner_field().unexplained_at,
                   attended=self._gaze_hold["well"])
        return self._inner_world

    def _visual_features(self, image, gaze=(0.0, 0.0), right=None, wide=None) -> dict:
        """Gabor bank ⊕ chroma computed ONCE → {phases (cortical-slot input), envelope (recognition)}.
        foveate + feed_image share a crop but each recomputed the Gabor pass (≈3× per fixation) — the eye's
        dominant cost; sharing these features cuts it to 1×."""
        import numpy as _np
        # ⊙⊙ ВЫХОД ЗДЕСЬ ФИКСИРОВАН ПО РАЗМЕРУ (огибающая ⊕ фазы слота), значит плотность источника
        # в него не входит: сетчатка размечена в УГЛАХ. Источник подробнее — те же клетки мерят
        # точнее; грубее — те же клетки зажимаются в `_SIGMA_MIN`, и `indep` сам снимает им вес.
        from adapters.eye import default_eye, gaze_px
        # ⊙ КАДР РАСКЛАДЫВАЕТСЯ ПО РАЗУ, ВЗГЛЯДЫ ХОДЯТ ПО НЕМУ ДАРОМ. Скан из трёх фиксаций
        # спрашивает ОДИН кадр трижды, и пирамида от взгляда не зависит — от него зависит только
        # сетка. Мерено: разложение 17.4 мс, каждый следующий взгляд 2.7.
        # ⊙ ПРЕДСАККАДНЫЙ ВЗГЛЯД ДЕРЖИТСЯ С КАДРОМ, ОДИН НА КАДР. Он и есть грубая ступень лестницы:
        # пока цель ещё в периферии, на неё смотрит БОЛЬШАЯ клетка, и её ответ груб, но однозначен.
        arr, _fr, _pre = self._eye_frame(image, right, wide)
        # ⭐⭐ ОДИН ВЗГЛЯД ГЛАЗА ВМЕСТО ДВУХ ПУЛИНГОВ БАНКА (`adapters/eye`). Прежний вход в кору
        # брал среднее по всему кадру на пару (ориентация, октава) — 24 числа, в которых нет
        # «где», и `eye_probe` намерил ему AUC «свой/чужой» **0.522 на буквах при узнавании 3.0%**:
        # канал, которым субстрат смотрит, нёс монетку. Лог-полярные моды дают 0.966 / 85.9% на
        # буквах и 0.957 / 75.0% на местах — тем же слотом той же ширины 24, потому что полосы
        # теперь несут ЭКСЦЕНТРИСИТЕТ, а не октаву.
        # ⭐ ФОВЕАЦИЯ — ВЗГЛЯД, А НЕ ВЫРЕЗКА: `gaze` назван долей ПОЛУКАДРА, как всякий моторный
        # канал, и сетчатка сама даёт разрешение туда, куда посмотрела. Кроп менял УГЛОВОЙ РАЗМЕР
        # вещи и оттого ронял узнавание тем сильнее, чем дальше вещь от центра (27.3% против 75.8%
        # на ±40% кадра).
        # ⭐⭐ ФИКСАЦИЯ ЕСТЬ ОДИН АКТ ИЗ ДВУХ ЧТЕНИЙ: глаз поворачивается И СВОДИТСЯ разом, из
        # предсаккадного периферийного сигнала (`Eye.fixate`). Мерено на живой стереопаре:
        # медиана |ошибки| дальности 1.87 → 0.90 px, «в 1 px» 33.3% → 53.3%; одна фовея без
        # сведения даёт corr −0.20 — её фаза заворачивается ближе двадцати метров.
        sight = default_eye().fixate(_fr, gaze=gaze_px(gaze[0] * arr.shape[1] * 0.5,
                                                       gaze[1] * arr.shape[0] * 0.5, arr.shape),
                                     prior=_pre)
        # ⭐⭐⭐⭐⭐ В КОРУ ИДЁТ ПОЛЕ, ПРОЧИТАННОЕ ЭТИМ ВЗГЛЯДОМ, А НЕ ОДИН ВЗГЛЯД. `Sight` считался
        # заново на каждом кадре и не помнил ничего. `adapters/inner_eye` стои́т В СИСТЕМЕ ГОЛОВЫ:
        # его кормит ПРЯМОЙ взгляд раз на кадр (`_world_step`), переносит его ход МИРА (читается из
        # биения во времени — «может не быть собственного акта, ты просто едешь в поезде», Игорь
        # 08-29), а фиксация его ЧИТАЕТ своей сеткой и метит своё направление ОСМОТРЕННЫМ.
        # ⊗⊗⊗⊗ Прежде поле шагало КАЖДОЙ фиксацией, и её саккада входила эфферентной копией в
        #   перенос. Мерено 09-03 (`field_carry_probe`): перенос актом в градусы уничтожает
        #   измеренное (возврат 0.82 при поле 0.02), полосы колец не перекрываются — фиксация
        #   поле не носит. Тонкое содержимое уходит на этаж вещи ЦЕЛЫМ ВИДОМ, а не в поле.
        # ⊗ 09-09 (Игорь): слота сырых мод в кору нет. Прежде отсюда уходили 24 формы ⊕ 3 цвета —
        #   энергия полосы по секторам азимута, прямым чтением, без оседания: величина этажа
        #   НАПРАВЛЕНИЯ в поле, где единица есть ПОНЯТИЕ, и цену её спросить было нечем. Наверх идёт
        #   ОСЕВШЕЕ — узел вещи и узел места в общем ядре (слот ВЕРЫ), АКТ — моторным слотом,
        #   ПРОЖИТОЕ КАДРА — шагом мира в аппрайзал.
        _inner = self._inner_field()
        self._world_step(_fr, _pre)
        _pc = _inner.percept(sight)
        _inner.inspect(sight.gaze)

        def _u(v):
            n = float(_np.linalg.norm(v))
            return v / n if n > 1e-9 else v
        # ⊗ «Предсказание из своего акта» (взгляд на прошлый кадр новым взглядом, `expect`) снято
        #   09-09 вместе со слотом: от своей саккады не пугается САМО стоячее поле — оно стои́т на
        #   голове и фиксацией только читается, а неожиданность кадра идёт от его шага (`world`).
        # ⊙ СВЕДЕНИЕ ЕСТЬ АКТ, И ГЛАЗ ДОКЛАДЫВАЕТ О НЁМ, КАК О ВСЯКОМ ДРУГОМ. Оно же и есть
        # дальность фиксируемой вещи: у пары глаз «на сколько свёлся» и «как далеко» — одно число.
        # ⚠ ФОВЕЯ СПРАШИВАЕТСЯ У ОРГАНА, А НЕ РЕЖЕТСЯ СРЕЗОМ: `[:2]` — два кольца по НОМЕРУ, и при
        # смене числа колец это уже другая фовея. Полоса объявлена глазом (`_BAND_EDGES`).
        from adapters.eye import _BAND_EDGES as _BE
        _fov = _np.nanmedian(sight.disparity[:_BE[1]]) if sight.beat is not None else _np.nan
        # ⭐⭐⭐⭐ И РЯДОМ — ТА ЖЕ ВЕЛИЧИНА ПО ВСЕЙ СЦЕНЕ, ЧТОБЫ ПОТРЕБИТЕЛЬ МОГ СПРОСИТЬ ОТНОШЕНИЕМ.
        # У зверя точной дальности нет (`docs/vision-laws.md` §9bis), а у нашего биения мерен
        # масштабный перекос 18% (пол 0.989 против биения 1.179). Абсолют несёт его целиком,
        # ОТНОШЕНИЕ двух медиан ОДНОГО оценщика сокращает его по построению.
        # ⊙ Спрашиваются только те, кто МОЖЕТ ответить: диспаритет меньше пикселя источника не есть
        #   измерение (тот же закон, которым живёт `indep`) — правило дома про медиану по населению,
        #   которое ответить не может.
        # ⊗ 42: `depth_scene_px` (медиана диспаритета по всей сцене) и `depth_sigma_px` (σ фовеальной клетки) считались
        #   каждую фиксацию и не читались никем — ни органом, ни пробой.
        out = {"gaze": tuple(gaze),
               "verge": sight.verge_norm,
               "depth_px": (None if not _np.isfinite(_fov) else float(_fov)),
               # ⊙ ПРОЖИТОЕ ЭТОГО ВЗГЛЯДА — чего поле при нём объяснить не могло. Прожитое КАДРА —
               #   шаг мира прямым взглядом (`world`): им и судится акт (роадмап ②), а не фиксацией:
               #   у фиксации тонкое необъяснено по построению, у прямого взгляда кадр к кадру
               #   переносится и предсказывает.
               "field": {"surprise": float(_pc["surprise"]), "explained": float(_pc["explained"])},
               "world": dict(self._inner_world)}
        # …и признак узнавания — модули ТЕХ ЖЕ мод ⊕ оппонентность ТЕХ ЖЕ клеток, а не второй
        # проход чужим банком по чужой сетке. Мерено против прежнего признака на тех же карточках:
        # 0.981 / 84.8% против 0.828 / 34.3%.
        # ⊗⊗⊗⊗ И ЛИЧНОСТЬ ЧИТАЕТСЯ У ВЗГЛЯДА, А НЕ У СТОЯЧЕГО ПОЛЯ — ЭТО ОШИБКА УРОВНЯ, И ОНА
        # МЕРЕНА. Поле ретинотопно: саккада в сторону переносит фовеальные моды вещи в ПЕРИФЕРИЮ,
        # где клетки грубые, и содержимое честно огрубляется. Спрашивать «что это» у такого поля —
        # всё равно что спрашивать личность у V1: тракт на буквах 86.4% → 83.3%, вещь не в центре
        # 83.3% → 77.3%.
        # ⊙ И ЭТО НЕ ДОВОД ПРОТИВ ПОЛЯ, А СВИДЕТЕЛЬСТВО О НЕДОСТАЮЩЕЙ СТУПЕНИ (Игорь 08-29: «не
        #   вздумай откатывать биологически правильное — значит, мы не нашли ещё примитив»). У
        #   зверя личность живёт там, где единицей является ВЕЩЬ, а не НАПРАВЛЕНИЕ. Этой ступени в
        #   тракте нет, и она названа: роадмап ③ «вещь есть то, за что голосует скан» ⊕ ④ «место
        #   есть акт». Пока её нет, личность берётся у фиксации, которая вещь ВИДЕЛА фовеей.
        return {**out, "envelope": _np.concatenate([_u(sight.env), _u(sight.colour)])}

    def _scene_layout(self, image) -> "np.ndarray":
        """МЕСТО ЧИТАЕТСЯ ПЕРИФЕРИЕЙ — тем же глазом, но не тем же чтением, что вещь.

        ⭐⭐ Диссоциация мерена, а не объявлена (30 видов маршрута, промах В МЕТРАХ, случайный ноль
        73 м): **фовея места не берёт вовсе — 64.9 м, то есть монетка**; периферия берёт — 4.18 м,
        78.6% в десяти метрах. Причина в предмете: место есть геометрия ВСЕГО ПОЛЯ, а не
        фовеированная сцена, и у зверя scene gist потому и не фовеальный.

        ⊗⊗⊗⊗ ЗДЕСЬ СТОЯЛ ВТОРОЙ БАНК — `encode_both(grid=6)`: равномерная сетка 6×6, три октавы на
        клетку, свой цветовой грид. Он и сейчас точнее (3.81 м, 96.4% в десяти метрах), и цена
        замены названа вслух. Но точность эта куплена структурой, которую глаз отвергает по своему
        единственному закону: **масштаб клетки задан её эксцентриситетом**, а у клетки равномерной
        сетки эксцентриситета нет — значит нет и принципиального масштаба, и октавы приходится
        объявлять рукой. Второй банк есть второй глаз; за уход от него платится 0.37 м.
        ⊙ Цвет приходит с ТЕХ ЖЕ клеток (`Sight.colour`), а не своим гридом."""
        import numpy as _np
        from adapters.eye import RINGS
        # ⊙ ТОТ ЖЕ ПРЯМОЙ ВЗГЛЯД, ЧТО У САККАДЫ И У СВЕДЕНИЯ. Здесь стояло ЧЕТВЁРТОЕ за тик
        # разложение кадра ради того же самого взгляда: место читается периферией ПРЯМОГО взгляда,
        # а он уже снят и держится с кадром.
        _, _, s = self._eye_frame(image)

        def _u(v):
            n = float(_np.linalg.norm(v))
            return v / n if n > 1e-9 else v
        return _np.concatenate([_u(_np.abs(s.z[2 * RINGS // 3:]).ravel()), _u(s.colour)])

    # ── ЭТАЖ МЕСТА — ЯМЫ ИЗ ЦЕЛЫХ РАСКЛАДОК, ФАЙЛ МЕСТА В ОДОМЕТРИИ ТЕЛА (09-09) ─────────────
    def _places_core(self):
        """ЯДРО МЕСТ — ВТОРОЙ ЭКЗЕМПЛЯР ТОГО ЖЕ ОРГАНА ЯМ, ЧТО У ВЕЩИ (`adapters/thing_field`). Вид места есть
        РАСКЛАДКА периферии прямого взгляда (`_scene_layout`), яма — бассейн раскладок одного места,
        чтение — лучевой конец. «То же место» решают два источника, и ни один не есть сходство:
          НЕПРЕРЫВНОСТЬ — пока шаг мира объясняет кадр (нет события), место продолжается;
          ФАЙЛ — яма помнит, ГДЕ её рыли, в одометрии самого тела (интеграл своей скорости по своему
                 курсу, решётчатые клетки), и протяжённость — сколько пути прошло, пока место длилось;
                 на втором круге кандидаты суть ямы, чей файл накрывает положение тела, и среди них
                 решает чтение раскладки. Та же — что тело ПЕРЕНЕСЛО (роадмап ⑦, тот же закон у вещи).
        Разделение органов вынуждено семьёй признаков (`vision-laws` §6): у вещи — целый вид фовеи, у
        места — раскладка периферии; механизм ямы один, экземпляра два.
        ⊗ Снесено 09-09: свой `BeliefCore` мест с чанкером окна (capacity 5 · chunk_min 3), погода
          EMA 0.98/0.02, граница по разбросу изменений раскладки (fray), этаж перегонов
          (`_lay_stretch`: рекурсия чанков ⊕ счётчики рёбер ⊕ медиана пролётов). Перегон и есть место
          между двумя событиями; «что за чем» — направленное ребро общего ядра (`plant_edge`)."""
        pf = self._places
        if pf is None:
            from adapters.thing_field import ThingField
            pf = self._places = ThingField(band=0.0)
            self._place_cur = None             # яма, в которой тело сейчас
            self._place_known = False          # на последнем событии узнана известная яма
            self._place_pos = None             # положение тела на прошлом кадре
            self._place_unc = float("inf")     # неуверенность одометрии с последнего замыкания, ед. тела — до первого ∞
            self._place_rho = 0.0              # худший дрейф на единицу пути из измеренных замыканиями
            self._place_since = 0.0            # путь с последнего замыкания
            self._place_prev = None            # место, кончившееся последним событием — начало ребра
        return pf

    def _path_gap(self, w, p):
        """Зазор между положением `p` и файлом места `w` — его путём (позы тела при видах ямы,
        `ThingField.pose`): (расстояние, ближайшая точка пути).
        ⊗ Касательная пути в точке посадки как замыкание по КУРСУ отвергнута прогоном (09-09): путь —
        множество точек с двумя направлениями прохода у перекрёстка, и ложная «потеря» на крутом
        повороте поворачивала нулевой круг на 90° (7 ям, 2 на ≥ 2 кругах). Курс после потери отдаёт
        не геометрия пути, а УЗНАННЫЙ ВИД — своей позой (`see_place`).
        Диск «середина ⊕ полпути» отвергнут замером: пробег вокруг квартала (хорда 22 м, путь 220 м)
        давал радиус 110 м, и один файл накрывал всю карту (09-09)."""
        import numpy as _np
        pf = self._places_core()
        arr = pf.pose[pf.well == int(w)][:, :2]
        arr = arr[_np.isfinite(arr).all(axis=1)]
        if arr.shape[0] == 0:
            return float("inf"), None
        d = _np.hypot(arr[:, 0] - p[0], arr[:, 1] - p[1])
        k = int(_np.argmin(d))
        return float(d[k]), arr[k]

    def _place_proj(self):
        """ПРОЕКТОР ГИППОКАМПА — фазы раскладки и вида в ширине эпизодов (`_SCENE_UNITS`): одна проекция
        на обе половины эпизода место ⊗ вещь, чтобы они жили в одном пространстве."""
        pr = self._places_proj
        if pr is None:
            from core.belief_core import BeliefCore
            pr = self._places_proj = BeliefCore(n_units=_SCENE_UNITS, seed=_SCENE_SEED, mind=self.substrate.belief_core)
        return pr

    @staticmethod
    def _place_index(view) -> "int | None":
        v = str(view or "")
        return int(v[1:]) if v.startswith("p") and v[1:].isdigit() else None

    def _place_phases(self, view) -> "np.ndarray | None":
        """Фазы места для эпизодов — проекция средней раскладки ямы."""
        import numpy as _np
        w = self._place_index(view)
        look = self._places_core().portrait(w) if w is not None else None    # декоррелирован — как у вещи
        if look is None:
            return None
        return _np.asarray(self._place_proj()._project(look), dtype=float) % (2 * _np.pi)

    def see_place(self, image, body=None, right=None, wide=None) -> dict:
        """ОДИН КАДР ПОТОКА → ЯМА МЕСТА. `body` — тело с его одометрией (`process.body.Body`: положение и
        курс, каналы в накопителях), если тело её ведёт (`Stream.body`, `Recording.body`); без него место
        живёт одной непрерывностью, и второй круг не узнаётся — честно, а не выдумкой. `right` — второй
        глаз, `wide` — широкий кадр: без пары полю не прочесть ход тела, и путь у тела не растёт.
        Событие — кадр, который шаг мира не объяснил сверх нормы потока (`_world_event`; памятный
        кадр `_frame_memorable` — событие мира ⊕ заряд аппрайзала — другой вопрос, он кладёт
        эпизод). Между событиями раскладка ложится в ту же яму. На событии текущее место
        КОНЧАЕТСЯ (событие и есть его граница), и пока мир не объяснён, тело В ПЕРЕХОДЕ: ряд
        необъяснённых кадров — одна граница, а не граница на кадр, и раскладка кадра-разрыва не
        роется никуда (мерено 09-09: четыре события подряд перебрасывали тело между двумя ямами).
        РАЗРЫВ МИРА — предсказание бесполезно (неожиданность ≥ 1, названный конец шкалы) — значит
        тело не знает ни где оно, ни куда смотрит: неуверенность ∞, все ямы — кандидаты (телепорт
        записи 1.05…1.08 при обычном максимуме 0.9). ⊗ Детектор рывка курса снят 09-10: курс у тела
        свой, каналами, и рывка в нём не бывает — рывок был артефактом компаса, дара судьи.
        Следующее место начинается первым объяснённым кадром: кандидаты — ямы, чей файл — ПУТЬ тела
        (его позы при видах ямы, `ThingField.pose`) — проходит от тела не дальше шага ⊕ неуверенности
        одометрии (кончившееся место кандидатом не бывает — событие и есть его граница; ⊗ обе формы
        «оно тоже кандидат» сцепляли места по сходству, 09-10); среди них решает чтение раскладки, и оно
        умеет отказать — «никто», когда вид сел дальше нормы одного шага (`ThingField.read`), потому окно
        вправе быть широким (∞ до первого замыкания); никого — новая яма.
        ОДОМЕТРИЯ ЧЕСТНА О СЕБЕ: её неуверенность растёт с путём по дрейфу, измеренному на последнем
        замыкании петли (узнанное место говорит, на сколько ушла одометрия, — поправка, и путь с
        неё делит дрейф). Узнанное после потери место отдаёт положение и КУРС — позой того ВИДА, к
        которому осела раскладка (клетки направления головы перестраиваются по знакомому виду), с
        точностью до всего пути места: следующее узнавание сажает. Поправки пишутся в само тело
        (место сбрасывает решётчатые клетки), второй системы координат нет.
        Смена ямы сажает направленное долговременное ребро «место → место» в общее ядро и публикует
        место узлом; каждый кадр место освежается в окне ядра. Отдаёт {view, known, n_views, stretch}."""
        # ⊙ событие кадра — у шага мира; кто не шагнул этим кадром (судья без скана), шагает здесь:
        #   шаг раз на кадр, повторный запрос отдаёт то же прожитое; тело делает шаг пути там же
        _arr, _fr, _pre = self._eye_frame(image, right, wide)
        world = self._world_step(_fr, _pre, body=body)
        ev = bool(self._world_event)
        return self._place_moment(self._scene_layout(image), body, ev, ev, float(world["surprise"]) >= 1.0)

    def _place_moment(self, f, body, event: bool, event_since: bool, cut_since: bool) -> dict:
        """«ГДЕ Я» ПО РАСКЛАДКЕ ОДНОГО МИГА — всё, что `see_place` делает после шага мира. `f` — раскладка
        периферии прямого взгляда (`_scene_layout`); `event` — сам этот миг есть событие мира; `event_since` —
        событие было с прошлого чтения места (медленный путь конвейера читает не каждый миг, и событие
        пропущенного мига всё равно кончает место — защёлка, как бегущие интегралы тела); `cut_since` — с
        прошлого чтения мир рвался (неожиданность ≥ 1). `body` — тело либо поза того мига (`process.body.Pose`):
        место правит её, а в живое тело поправку вносит его хозяин (`Body.take_fix`)."""
        import numpy as _np
        pf = self._places_core()
        if f.size == 0 or not _np.any(f):
            return {"view": None, "known": False, "n_views": pf.n_wells, "stretch": None}
        p = None
        step = 0.0
        if body is not None:
            p = _np.array([float(body.x), float(body.y)])
            if self._place_pos is not None:
                step = float(_np.hypot(*(p - self._place_pos)))
            self._place_pos = p
            self._place_unc += step * self._place_rho
            self._place_since += step
            self._place_dug_since += step
        cur = self._place_cur
        if event_since:
            # ГРАНИЦА: место кончилось, тело в переходе — до первого объяснённого кадра ничего не роется.
            # ⊗ Граница «где раскладка перестала быть той же» (событие — лишь повод спросить, кадр события
            #   читается против видов своего места) мерена 09-10 и отвергнута: раскладка меняется медленно,
            #   и каждый кадр похож на предыдущий — места сцепились по сходству в 4 ямы на 4 круга (2 на
            #   ≥ 2 кругах); та же отрава сходства, что у вещи 09-02. Границу ставит СОБЫТИЕ МИРА, не сходство.
            if cur is not None:
                self._place_prev = cur
            self._place_cur, self._place_known = None, False
            cur = None
            self._place_dug_since = 0.0                      # переход: путь до рождения нового места считается от границы
            if cut_since:
                self._place_unc = float("inf")               # разрыв мира: ни где я, ни куда смотрю
            if event:
                return {"view": None, "known": False, "n_views": pf.n_wells, "stretch": None}
            # ⊙ событие было на пропущенном миге, а этот объяснён — он и есть первый кадр следующего места
        prev = self._place_prev
        known = False
        same = cur
        if cur is None:
            same, hit = None, None
            if p is not None and pf.where.shape[0]:
                # БЫЛ ЛИ Я ЗДЕСЬ ПРЕЖДЕ — чтение среди ям, чей путь проходит в окне шага ⊕ неуверенности
                # одометрии; чтение умеет отказать (норма одного шага), поэтому окно вправе быть широким —
                # до первого замыкания оно бесконечно, дальше растёт худшим измеренным дрейфом.
                # ⊗ Кончившееся место кандидатом (09-10, две формы мерены на 4 кругах): в общем чтении оно
                #   побеждало повтор прежнего круга свежестью своих видов, и замыкание на него мерило дрейф
                #   нулём (окно сжималось до шага); вторым чтением после перехода — сцепляло перегоны по
                #   сходству (p1 глотал стретч p2 на каждом круге). Событие мира и есть граница; кто хочет
                #   быть тем же местом после него, узнаётся, как все, — а кончившееся место кандидатом не бывает.
                gaps = {int(w): self._path_gap(w, p) for w in pf.alive() if w != prev}
                near = [w for w, (dist, _q) in gaps.items() if dist <= step + self._place_unc]
                if near:
                    same, _share, _ev, hit = pf.read([f], among=near)
            known = same is not None
            if known:
                if not _np.isfinite(self._place_unc):
                    # ПЕРЕСТАВЛЕННОЕ ТЕЛО УЗНАЛО ВИД, А ВИД ПОМНИТ, ОТКУДА БЫЛ УВИДЕН: положение и курс — его
                    # поза; точность — весь путь места (ближайшая точка пути не лучше любой другой: посадка
                    # на неё промахивалась на 12 м, и круг рыл вторую карту, мерено 09-09)
                    q = _np.asarray(pf.pose[int(hit)], dtype=float)
                    body.x, body.y, body.heading = float(q[0]), float(q[1]), float(q[2]) % (2 * _np.pi)
                    p = q[:2].copy()
                    pts = pf.pose[pf.well == int(same)][:, :2]
                    pts = pts[_np.isfinite(pts).all(axis=1)]
                    self._place_unc = float(_np.hypot(pts[:, 0] - q[0], pts[:, 1] - q[1]).max()) if pts.size else 0.0
                else:
                    # ЗАМЫКАНИЕ ПЕТЛИ: узнанный ВИД говорит, где тело, — своей позой, тем же источником, что и
                    # после разрыва мира. Поправка — ИЗБЫТОК за шагом: ближе шага положение не уточняется
                    # (поправка до центра файла давала rho 5.2 на единицу пути, мерено 09-09). Дрейф на единицу
                    # пути мерится с точностью до шага (разрешение файла): замыкание без избытка говорит «дрейф
                    # меньше шага», а не «дрейфа нет» — ρ = 0 давало окно в один шаг, и судья эпизодов падал 2/4 → 0/4.
                    # ⊗ 09-14: посадка на БЛИЖАЙШУЮ ТОЧКУ ПУТИ файла правила один поперечный зазор, а шов карты лежит
                    #   ВДОЛЬ улицы: на втором круге тело после разрыва было переставлено на позу вида одним скачком
                    #   (+10 м, −3.1°), ямы до и после перестановки живут в двух одометриях, третий круг пересекает шов
                    #   на яме 4 — и после замыкания на ней видел следующие ямы в 11…12 м вдоль пути при 0.1…0.7 м
                    #   поперёк (диагноз `record_places` ⊕ разложение зазора); поправка одного курса этого не трогала
                    #   (третий круг 15% до и после, промахов окна 5 и 5). Вид помнит, откуда был увиден, — и вдоль тоже.
                    q = _np.asarray(pf.pose[int(hit)][:2], dtype=float)
                    dist = float(_np.hypot(*(q - p)))
                    corr = (q - p) * (max(0.0, dist - step) / dist) if dist > step else (q - p) * 0.0
                    if self._place_since > 0.0:
                        # ⊙ тело помнит ХУДШИЙ свой дрейф: окно кандидатов вправе быть широким — отказать
                        #   умеет чтение; узкое окно (дрейф последнего замыкания) теряло повтор в 3.4 м
                        self._place_rho = max(self._place_rho,
                                              max(float(_np.hypot(*corr)), step) / float(self._place_since))
                    body.x, body.y = float(body.x + corr[0]), float(body.y + corr[1])
                    p = p + corr
                    # ⊙ 09-14: КУРС ПРАВИТ УЗНАННЫЙ ВИД, а не только положение (клетки направления головы садятся по
                    #   знакомому виду — тот же источник, что после разрыва мира): замыкание, правившее одно положение,
                    #   оставляло курсу плыть +3°/круг (carla_live20s: 3.2° → 6.3° к третьему кругу), одометрия уходила
                    #   на 10 м при окне 3 м, и пять стартов из двенадцати третьего круга не видели своей ямы в
                    #   кандидатах (диагноз `record_places`). Файл плотен — вид на кадр, — и курс победившего вида есть
                    #   курс тела в той точке пути; поправка полная, как у позы после разрыва.
                    body.heading = float(pf.pose[int(hit)][2]) % (2 * _np.pi)
                    self._place_unc = 0.0
                self._place_pos = p
                self._place_since = 0.0
        if cur is None and same is None and body is not None and self._place_dug_since < float(self._video_stream._depth_law["eye_h"]):
            # ⊙ МЕСТО РОЖДАЕТСЯ ВТОРЫМ ВИДОМ (09-15): после границы тело в переходе — читает каждый миг среди ям в окне, а
            #   новая яма роется, лишь когда пройдена высота глаза пути без узнавания: путь из одной точки — не место.
            #   ⊗ Яма первым же кадром: два события мира подряд (0.2 с) рожали яму в один вид (7 из 12 ям карты круга — сироты);
            #   сирота кончала прежнее место, и следующий старт снова видел его кандидатом — та же улица 47 м назад читалась
            #   тем же видом, тело прыгало в неё (шов карты: +47 м, −76°); узнанная сирота давала неуверенность 0 и окно в
            #   один шаг — после сна и загрузки 16 стартов из 18 мимо окна (сырьё судьи памяти зрения).
            return {"view": None, "known": False, "n_views": pf.n_wells, "stretch": None}
        pose = None if p is None else (float(p[0]), float(p[1]), float(body.heading))
        # ⊙ ФАЙЛ МЕСТА — ПУТЬ, НЕ ВРЕМЯ (09-14): вид роется, когда тело прошло от прошлого вырытого вида высоту своего
        #   глаза (единица пути тела в законе источника); стоя тело вида не добавляет. ⊗ Вид на кадр: на записи со
        #   стоянками 55% кадров стояли, норма шага поля (cos вид → следующий вид, одна на все ямы) сжималась к 1, и на
        #   третьем круге чтение отказывало 5 стартам из 12 при кандидате в окне — отказы суть стоянки (пути 410 · 930 ·
        #   967 кадров), мерено по сырью прогона 09-14. Первый вид места роется всегда.
        dug = False
        if cur is not None and body is not None and self._place_dug_since < float(self._video_stream._depth_law["eye_h"]):
            w = cur
        else:
            w = pf.dig([f], same=same, pose=pose)
            self._place_dug_since = 0.0
            dug = True
        if cur is None:
            self._place_publish(w, prev=prev, dug=True)         # старт: узел места входит в окно
            self._place_prev = None
        else:
            self._place_publish(w, prev=cur, dug=dug)
        self._place_cur, self._place_known = w, known
        return {"view": f"p{w}", "known": known, "n_views": pf.n_wells, "stretch": f"p{w}"}

    def _place_publish(self, w: int, prev: "int | None", dug: bool) -> None:
        """ОСЕВШЕЕ МЕСТО — УЗЛОМ ОБЩЕГО ЯДРА, тем же путём, что вещь (`publish_thing`): узел «место:p», портрет —
        средняя раскладка ямы проекцией ядра; в кору он уезжает слотом ВЕРЫ. На смене места — направленное
        ДОЛГОВРЕМЕННОЕ ребро прежнее → новое (`plant_edge(durable=…)`): «что за чем» живёт там, где у
        дома есть этот примитив, а не во втором графе."""
        import numpy as _np
        bc = self.substrate.belief_core
        # ⊙ 42: СОБЫТИЕ — старт и вырытый вид (портрет сменился); между ними тот же перцепт держит узел в окне (`touch`)
        if not dug and prev == w and bc is not None and bc.touch(f"место:p{w}"):
            return
        # ⊙ ПОРТРЕТ ДЕКОРРЕЛИРОВАН — чем это место отличается от всех виденных (зубчатая, как у вещи):
        #   раскладки мест делят дорогу и небо, и без вычитания среднего направленное ребро одного
        #   места читалось у всех (мерено 09-09: из p3 «впереди p7» при силе 1.0)
        pf = self._places_core()
        look = pf.portrait(w)
        if bc is None or look is None:
            return
        xt = _np.asarray(bc._project(look), dtype=float) % (2 * _np.pi)
        bc.accrete_window([(f"место:p{w}", xt)], charge=1.0 if self._frame_memorable else 0.0)
        if prev is not None and prev != w:
            lp = pf.portrait(prev)
            if lp is not None:
                xf = _np.asarray(bc._project(lp), dtype=float) % (2 * _np.pi)
                bc.plant_edge(xf, xt, durable=(f"место:p{prev}", f"место:p{w}"))

    # ── ЭТАЖ ВЕЩИ ────────────────────────────────────────────────────────────────────────────
    @property
    def n_things(self) -> int:
        t = self._things
        return int(t.n_wells) if t is not None else 0

    def _things_core(self):
        """ЯДРО ВЕЩЕЙ — своё, как у места и у слова, и это биология: периринальная кора берёт вход от
        областей, опознающих НЕПРОСТРАНСТВЕННУЮ личность, парагиппокампальная — пространственное;
        сходятся они дальше, в энторинальной коре (`planning/fields.md` §2). Орган —
        `adapters/thing_field`: ямы из целых видов, чтение оседанием, объектные файлы через кадры.
        ⚠ ЧЕГО ЗДЕСЬ НЕТ И БЫТЬ НЕ ДОЛЖНО — СЛОВ. Слово есть шестерёнка ОБЩЕГО ядра: узел ⊕ долговременное
        ребро «вещь → слово» (`publish_thing`); читается `thing_word`, обратно — `thing_of_word`.
        ⊗ 09-06 снесён этаж на словарях (`_thing_src`, `_thing_names`) с чтением «ближайший член ⊕ голос
          ⊕ тай-брейк» — альбом с вердиктом, а не поле (`planning/rejected.md`)."""
        t = self._things
        if t is None:
            from adapters.eye import _BAND_EDGES, default_eye
            from adapters.thing_field import ThingField
            t = self._things = ThingField(band=float(default_eye()._ang[1][_BAND_EDGES[1]]))
        return t

    def _read_thing(self, views) -> "tuple[str | None, str | None, float]":
        """(ключ ямы, слово шестерёнкой, доля массы) — оседание видов в ядре вещей."""
        t = self._things
        vs = [v for v in (views or []) if v is not None]
        if t is None or not vs:
            return None, None, 0.0
        w, share, _ev, _hit = t.read(vs)
        if w is None:
            return None, None, 0.0
        key = f"t{w}"
        return key, self.thing_word(key)[0], float(share)

    def see_thing(self, views, label: "str | None" = None, at=None, extent: float = 0.0) -> dict:
        """ОСМОТР → ЯМА ВЕЩИ. Виды осмотра суть ОДНА вещь по НЕПРЕРЫВНОСТИ — внутри осмотра и через
        кадры (объектный файл: направление ямы едет с ходом мира и гаснет его остатком, `ThingField.step`;
        новый осмотр в живом файле роет ту же яму, `at_well`) — либо по СЛОВУ учителя (обратная
        шестерёнка общего ядра, `thing_of_word`). Ни по какому сходству (09-02: слияние по сходству —
        отрава; «одно да дороже ста нет»). Чтение — оседание (`ThingField.read`), наружу СРАВНЕНИЕ:
        яма, в которую осело, и доля массы; вердикта здесь нет.
        `at` — акт прибытия осмотра (рад от оси источника), `extent` — масштаб его посадки (что клетка
        запуска увидела целиком, рад): протяжённость объектного файла; у карточки их нет.
        Отдаёт {key, name, known, n_things, share}."""
        return self._read_dug(self._dig_thing(views, label, at, extent))

    def _dig_thing(self, views, label: "str | None" = None, at=None, extent: float = 0.0) -> "dict | None":
        """РЫТЬ — быстрая половина осмотра: виды ложатся в яму по НЕПРЕРЫВНОСТИ (живой файл под актом, `at_well`)
        либо по слову учителя, ни по какому сходству. Наружу — что вырыто и каким орган был ДО рытья (число видов
        и норма одного шага): чтение (`_read_dug`) спрашивает ядро вещей таким, каким оно было до этого осмотра,
        когда бы оно ни шло. `None` — видов нет."""
        import numpy as _np
        t = self._things_core()
        vs = [v for v in (views or []) if v is not None and _np.any(_np.asarray(v))]
        if not vs:
            return None
        n0, steps0 = t.n, list(t.steps)
        word = str(label or "").strip()
        same = self.thing_of_word(word) if word else t.at_well(at)
        w = t.dig(vs, at=at, same=same, extent=extent)
        return {"w": int(w), "same": same, "n0": n0, "steps0": steps0, "views": vs, "word": word}

    def _read_dug(self, dug) -> dict:
        """ЧИТАТЬ — медленная половина осмотра: оседание видов в ядре вещей, каким оно было до рытья (первые `n0`
        видов при норме шага того мига, `ThingField.read`), и слово — шестерёнкой. Наружу — сравнение, не
        вердикт: {key, name, known, n_things, share}."""
        t = self._things_core()
        if dug is None:
            return {"key": None, "name": None, "known": False, "n_things": t.n_wells, "share": 0.0}
        rw, share, _ev, _hit = t.read(dug["views"], upto=dug["n0"], steps=dug["steps0"])
        read_key = f"t{rw}" if rw is not None else None
        read_name = self.thing_word(read_key)[0] if read_key is not None else None
        key = f"t{dug['w']}"
        name = dug["word"] or (self.thing_word(key)[0] if dug["same"] is not None else None) or read_name
        return {"key": key, "name": name,
                "known": dug["same"] is not None or read_key == key, "n_things": t.n_wells,
                "share": float(share) if rw is not None else 0.0}

    def publish_thing(self, key: "str | None", word: "str | None" = None) -> bool:
        """ОСЕВШАЯ ВЕЩЬ САДИТСЯ УЗЛОМ В ОБЩЕЕ ЯДРО, И ТУТ ЖЕ ПРОВОРАЧИВАЕТСЯ ШЕСТЕРЁНКА СЛОВА.

        ⭐⭐⭐⭐⭐ ШЕСТЕРЁНКИ, А НЕ ПЕРЕВОДЧИК (Игорь 08-31): «мышление при подаче портрета должно ВЫДАТЬ
        слово, а не хранить в зрении слова ещё». Сцепление в кору уже было: узел общего ядра →
        `held_portrait` → слот ВЕРЫ, 64 канала, 34% входа (`vision_loop_probe` ⓐ, ⓑ). Чего не было —
        самой шестерёнки: слово лежало ярлыком в ключе узла («вещь:А») и читалось из словаря.
        ⊙ ТЕПЕРЬ (09-02): слово учителя есть УЗЕЛ общего ядра («слово:А», фазы — проекция его же
          текстового вложения, тем же телом, каким имя чанка получает фазы), вещь и слово держатся в
          ОДНОМ окне (со-присутствие — `W_sym`, и чанкер вправе сложить их в одну метаяму), а от вещи к
          слову посажено НАПРАВЛЕННОЕ ребро: увидел — и слово ПОСЛЕДОВАЛО. Читается оно ровно тем, чем
          дом читает «что за чем» — `predict` по `W_asym` (`thing_word`), и у вещи без слова та же
          операция отдаёт ПУСТОТУ честно: ребра нет, проекция ≈ 0 — тот самый «пробел», из которого
          `causal_completion` растит вопрос «что это?».
        ⊙ РЕБРО ДОЛГОВРЕМЕННО (09-06): парная ассоциация «вещь → слово» входит в стоячую базу ядра вместе
          с обоими узлами (`plant_edge(durable=…)`) и переживает свап окна — как рёбра я-ядра. Прежде
          ребро жило только в окне и пересаживалось из СЛОВАРЯ имён в зрении при каждой публикации —
          то есть шестерёнка была декорацией над словарём. Слово приходит сюда от учителя ЭТОЙ
          публикации (`word`), а не из памяти зрения: у зрения памяти слов нет.
        Портрет ямы — суперпозиция её видов (`ThingField.portrait`), переведённая в ширину ядра
        проекцией, не срезом."""
        import numpy as _np
        k = str(key or "").strip()
        bc = self.substrate.belief_core
        if not k or bc is None:
            return False
        # слово этой публикации — от учителя, а без него — то, что шестерёнка уже знает об этой яме
        # (ребро и узел переписываются свежими фазами вместе, иначе они разъедутся)
        xi = self._thing_phases(k)
        if xi is None:
            return False
        w = str(word or "").strip() or (self.thing_word(k, xi)[0] or "")   # 42: портрет вещи считается один раз
        items = [(f"вещь:{k}", xi)]
        wph = self._word_phases(w) if w else None
        if wph is not None:
            items.append((f"слово:{w}", wph))
        bc.accrete_window(items, charge=1.0 if self._frame_memorable else 0.0)   # вещь ⊕ слово держатся вместе
        if wph is not None:
            bc.plant_edge(xi, wph, durable=(f"вещь:{k}", f"слово:{w}"))   # вещь → слово, надолго
        return True

    def _thing_phases(self, key: "str | None"):
        """Портрет ямы в фазах общего ядра — проекцией портрета (`ThingField.portrait`)."""
        import numpy as _np
        k = str(key or "").strip()
        t = self._things
        bc = self.substrate.belief_core
        if not k.startswith("t") or not k[1:].isdigit() or t is None or bc is None:
            return None
        pt = t.portrait(int(k[1:]))
        if pt is None:
            return None
        return bc._project(pt) % (2 * _np.pi)

    def _word_phases(self, word: str):
        """Фазы СЛОВА в общем ядре — от его ЗВУКА в своём голосе: код уха (`LearnedHearing.code`,
        траектория улитки в K кадров; незнакомое слово произносит рот), спроецированный в ширину ядра.
        Имя живёт у звука, а не у внешнего эмбеддера. Немое слово (рта нет) → None: узла нет, и это честно."""
        import numpy as _np
        c = self._hearing.code(word)
        if c is None:
            return None
        return self.substrate.belief_core._project(_np.asarray(c, dtype=float)) % (2 * _np.pi)

    def thing_word(self, key: "str | None", xt=None) -> "tuple[str | None, float]":
        """СЛОВО, ДО КОТОРОГО ПРОВОРАЧИВАЕТСЯ МЫШЛЕНИЕ ОТ ВЕЩИ — один направленный шаг по `W_asym`
        общего ядра от узла вещи (`predict`). Есть ребро — узел слова и проекция ≈ 1; нет — пустота:
        (None, ≈0). Порог тот же, каким `causal_completion` читает пробел (0.5 — сходимость оседания на
        ОДИН достигнутый аттрактор, не бар отзыва)."""
        bc = self.substrate.belief_core
        k = str(key or "").strip()
        if bc is None or not k:
            return None, 0.0
        if xt is None:
            xt = bc._nodes.get(f"вещь:{k}")
        if xt is None:
            xt = self._thing_phases(k)
        if xt is None:
            return None, 0.0
        keys, o = self._edge_strengths(bc, xt)          # 42: один шаг по `W_asym` ко всем узлам разом
        best, sc = None, 0.0
        if keys is not None:
            for i, nk in enumerate(keys):
                if nk.startswith("слово:") and o[i] > sc:
                    best, sc = nk[len("слово:"):], float(o[i])
        return (best if sc > 0.5 else None), float(sc)

    @staticmethod
    def _edge_strengths(bc, x_from):
        """СИЛА НАПРАВЛЕННОГО РЕБРА from → КАЖДЫЙ узел ядра разом — `Re(z_to† W_asym z_from)/n` по матрице узлов: та же
        величина, что `_edge_strength` (42: цикл по узлам считал один и тот же матвек по каждому). (имена, силы) или (None, None)."""
        import numpy as _np
        M = bc._node_matrix()
        if M is None:
            return None, None
        try:
            keys = [str(k) for k in bc._nodes]           # копией — ядро пишет другой поток (конвейер)
        except RuntimeError:
            return None, None
        if len(keys) != M.shape[0]:
            return None, None
        zf = _np.exp(1j * (_np.asarray(x_from, dtype=float)[: bc.n] % (2 * _np.pi)))
        return keys, _np.real(M.conj() @ (bc.W_asym @ zf)) / bc.n

    @staticmethod
    def _edge_strength(bc, x_from, x_to) -> float:
        """СИЛА НАПРАВЛЕННОГО РЕБРА from → to в общем ядре — проекция одного шага по `W_asym` от узла
        `from` на узел `to`, `Re(z_to† W_asym z_from)/n`: посаженное ребро даёт ≈ 1, его отсутствие ≈ 0.
        ⊙ Измерение компоненты, а не оседание: `predict` сперва оседает по `W_sym` и уезжает в узел-
          близнец (портреты вещей сцеплены), после чего направленный шаг читается от чужого узла — мерено
          09-06: все ямы отдавали одно слово. Ядро само говорит: «a MEASUREMENT reads its component cleanly»."""
        import numpy as _np
        zf = _np.exp(1j * (_np.asarray(x_from, dtype=float)[: bc.n] % (2 * _np.pi)))
        zt = _np.exp(1j * (_np.asarray(x_to, dtype=float)[: bc.n] % (2 * _np.pi)))
        return float(_np.real(_np.conj(zt) @ (bc.W_asym @ zf)) / bc.n)

    def thing_of_word(self, word: "str | None") -> "int | None":
        """ОБРАТНАЯ ШЕСТЕРЁНКА: слово учителя → яма вещи — та вещь, чьё ребро в узел слова сильнее всех.
        Слово, которого ядро не знает (узла нет), — ни к какой яме: новая вещь. Порог тот же, каким
        `causal_completion` читает пробел (0.5 — сходимость на ОДИН достигнутый аттрактор)."""
        w = str(word or "").strip()
        t = self._things
        bc = self.substrate.belief_core
        if not w or t is None or bc is None:
            return None
        xw = bc._nodes.get(f"слово:{w}")
        if xw is None:
            return None
        alive = set(t.alive().tolist())
        best, sc = None, 0.0
        # 42: сила ребра вещь → слово по всем вещам разом — Re(z_w† W_asym z_t)/n = Re(z_t† W_asym† z_w)/n
        import numpy as _np
        M = bc._node_matrix()
        try:
            keys = [str(k) for k in bc._nodes]           # копией — ядро пишет другой поток (конвейер)
        except RuntimeError:
            return None
        if M is None or len(keys) != M.shape[0]:
            return None
        zw = _np.exp(1j * (_np.asarray(xw, dtype=float)[: bc.n] % (2 * _np.pi)))
        o = _np.real(M @ _np.conj(bc.W_asym.T @ zw)) / bc.n
        for i, nk in enumerate(keys):
            if nk.startswith("вещь:t") and nk[len("вещь:t"):].isdigit() and int(nk[len("вещь:t"):]) in alive and o[i] > sc:
                best, sc = int(nk[len("вещь:t"):]), float(o[i])
        return best if sc > 0.5 else None

    def sleep_wave_organs(self) -> dict:
        """НОЧЬ ДОХОДИТ ДО МЕСТ И ВЕЩЕЙ — тем же законом, что у ядра и уха (`ThingField.night`): не пережитое
        снова уходит; ребро «место → место», ведущее в яму, которой орган больше не держит, — дорога в никуда, и
        уходит с ямой (⊗ мост через умершую яму a→b мерен и не окупился: 31% на шаг вперёд с ним и без).
        Возвращает {орган: {pruned, left}}."""
        out: dict = {}
        pf = self._places                      # ядро мест спит тем же законом, что и вещи
        if pf is not None:
            gone = pf.night()
            if gone:
                # …and the succession forgets the places the night took: a durable edge naming a
                # well the organ no longer holds is a road to nowhere — dropped with the place.
                bc = self.substrate.belief_core
                dead = {f"место:p{w}" for w in gone}
                if bc is not None:
                    for ek in [k for k in bc._durable_edges if k[0] in dead or k[1] in dead]:
                        bc._durable_edges.pop(ek, None)
                    bc._base_sym = None
                if self._place_cur in gone:
                    self._place_cur = None
            out["scene_views"] = {"pruned": len(gone), "left": pf.n_wells}
        t = self._things                      # ядро вещей спит тем же законом
        if t is not None:
            gone = t.night()
            out["things"] = {"pruned": len(gone), "left": t.n_wells}
        return out


    def _scene_map_to_dict(self) -> "dict | None":
        """Карта мест переживает перезапуск: ямы мест с файлами (`ThingField.to_dict`), дрейф одометрии на единицу пути,
        форма эпизода. Рёбра «место → место» — долговременные в общем ядре и едут с ним. None, пока места не было."""
        pf = self._places
        if pf is None:
            return None
        es = self._episode_shape
        return {"places": pf.to_dict(), "rho": float(self._place_rho),
                "episode_shape": list(es) if es is not None else None}

    def _scene_map_from_dict(self, d: "dict | None") -> None:
        if not d or not d.get("places"):
            return
        from adapters.thing_field import ThingField
        self._places = ThingField.from_dict(d["places"])
        # ⊙ ПРОСНУЛОСЬ НИГДЕ (09-15, судья памяти зрения): положение ∞, места нет — первый же кадр читает среди ВСЕХ ям,
        #   и та, где уснуло, кандидат наравне с прочими. ⊗ «Последнее место — приор» (`cur` из связки): проснувшееся тело
        #   рыло в него виды из новой одометрии до первого события (120 кадров), а место сна было исключено из кандидатов
        #   как «кончившееся». Дрейф одометрии на единицу пути — прожитое свойство тела, едет со связкой (не ноль после сна).
        self._place_cur, self._place_known, self._place_pos, self._place_prev = None, False, None, None
        self._place_unc, self._place_rho, self._place_since = float("inf"), float(d["rho"]), 0.0
        es = d.get("episode_shape")
        if es is not None:
            self._episode_shape = tuple(es)

    def _lay_episodes(self, place: "dict | None", fixations: list, event: bool = False,
                      memorable: bool = True) -> None:
        """BIND «where I am» to «what stands there» — the stage the two visual branches never had.

        Both branches already run on every frame and their answers never met: the place did not know
        what stood in it, the object did not know where it is usually seen. A landmark is neither —
        «за поворотом дом» is an OBJECT AT A DECISION POINT, so it lives on the join. Three attempts
        to build it inside one branch or the other failed while being technically correct, because
        «what» and «where» converge in neither: in humans they meet in the HIPPOCAMPUS, and the
        result of the convergence is an EPISODE.

        So nothing is built here. `phase_memory` is that organ and it already does the whole job:
        concat(place, object) makes its own merge bar demand BOTH halves agree (the place half alone
        tops out at half the mean), and merge-on-add IS «крепнет повторами» — the same pair met again
        blends and takes weight, which is exactly how a landmark selects itself over repeats.

        ⊙ The object half is projected WITHOUT the dentate. Sparsification buys orthogonality for
        the settle at the cost of gradation (`docs/vision-laws.md` §3 — three decorrelators), and a merge is a graded
        comparison — the separator belongs on recognition, not here.

        ⊙ This write is self-limiting where the ungated «seen» write is not: repetition FOLDS, so
        the store grows with the number of distinct place⊗object pairs rather than with time.

        Measured (episode_bind_probe, 4-lap CARLA route, leave-one-lap-out): asked on a lap it never
        saw, a place's strongest surviving episode recalls what stands there at 0.99 ± 0.19σ over 20
        lap×seed runs, beating a shuffled binding in 4/4 folds; and it reaches FORWARD — the view the
        succession predicts carries what the eye actually attends on arrival, 1.26 ± 0.45σ over 692
        arrivals. Corner coverage 12% → 36%, where the place-only portrait frayed worst."""
        import numpy as _np
        if not place:
            return
        view = place.get("view")
        if view is None and event and self._place_prev is not None:
            # the event ENDED a place (the boundary is edge-triggered since 09-09; the transition frame
            # has no place of its own): the episode binds the place just lived to what stood in it
            view = f"p{self._place_prev}"
        if not memorable:
            return                           # «смотришь ≠ запоминаешь» — a place-anchor is laid ONLY on a memorable frame
        ph_place = self._place_phases(view)  # 42: портрет и проекция — только когда есть что класть
        if ph_place is None:
            return
        felt = self._felt_context()          # the «состояние» third — the moment it was lived in
        # ⊗ 09-14: «погода вещей» (медленное круговое EMA всех осмотренных) снята — её читал только адрес места по
        #   углу (`_place_address`), мёртвый с 08-31 вместе с текстом эпизода (`concept`): слово вещи в эпизод не
        #   писал никто с сноса `vision_concepts`.
        for f in fixations:
            env = (f.get("features") or {}).get("envelope")
            if env is None:
                continue
            ph_obj = _np.asarray(self._place_proj()._project(env), dtype=float)
            ctx = {"source": "episode", "view": view, **felt}
            ep = _np.concatenate([ph_place, ph_obj])
            self._episode_shape = ep.shape      # so the read side can find episodes without a full scan
            self.substrate.phase_memory.add(
                ep, ts=float(self.loop.ts), context=ctx, merge=True)

    def _expectation(self) -> dict:
        """ЧТО ВПЕРЕДИ И ЧТО В УМЕ — для быстрого пути: снимок, который медленный путь конвейера выкладывает после
        каждого узнавания (`_expect_snap`, `FreeRun`), а без конвейера — прямо из ядра: писать его одновременно
        некому. ⊗ Быстрый путь не ходит по ядру, пока его пишет медленный."""
        snap = self._expect_snap
        return snap if snap is not None else self._expect_now()

    def _expect_now(self) -> dict:
        """{ahead: `what_is_ahead`, want: раскладка ожидаемого места (им целит глаз), held: вещи и места, которые
        держит ядро, с весом удержания (им целит мысль)} — одно чтение ядра на миг."""
        try:
            ahead = self.what_is_ahead(steps=1)
        except Exception:
            swallowed()
            ahead = {}
        w = self._place_index(ahead.get("view"))
        want = self._places_core().mean(w) if w is not None else None
        bc = self.substrate.belief_core
        held = [(k, float(bc._hold[k])) for k in bc.held_keys()] if bc is not None else []
        return {"ahead": ahead, "want": want, "held": held}

    def _gaze_bias(self, arr, ex: "dict | None" = None) -> "tuple | None":
        """ТЯГА ВЗГЛЯДА СВЕРХУ — (x, y долей кадра, сила) или None; прикладывает её `saccade.bias_field`.
        Целит МЕСТО (`_ahead_gaze`: ожидаемая раскладка против нынешней), нет его — МЫСЛЬ (`_held_gaze`: держимая
        вещь с живым файлом). Заметность умножается сверху, и громкая неожиданность берёт своё. Зовут двое: поток,
        выбирающий взгляд миг за мигом (`Stream._select_gaze`), и скан застывшего кадра (`feed_visual_field`).
        ⊗ 09-14: ожидание ВЕЩИ по слову (`_spatial.where(слово)`) снято — слова ожидания не писал никто с сноса
          `vision_concepts` (08-31), а карта актов ключевалась ямой, не словом; сама карта актов ушла с ним."""
        ex = ex if ex is not None else self._expectation()
        bias = self._ahead_gaze(arr, ex)         # nothing named to look for → let the PLACE aim the eye
        if bias is None:
            bias = self._held_gaze(arr, ex)      # …or let the THOUGHT aim it: a held thing with a known act
        if bias is None:
            bias = self._cortex_gaze()           # …or let the CORTEX aim it: where the eye usually stands at this thought (40)
        return bias

    def _cortex_gaze(self) -> "tuple | None":
        """МЫСЛЬ ДВИГАЕТ ЗРЕНИЕ ЧЕРЕЗ КОРУ (40): достроенные по юнитам каналы взгляда моторного слота — куда глаз привык
        стоять при том, что держит поле и чувствует тело; засчитывается, когда уверенность достройки выступает над своей
        историей. Наружу — (x, y долей кадра, сила), как у места и мысли."""
        import numpy as _np
        from adapters.phase_motor import MOTOR_CHANNELS
        cr = self.substrate.cortical_resonator
        s, e = self.CORTICAL_MOTOR_SLOTS
        ph, conf = cr.complete(s, e)
        gi, gj = MOTOR_CHANNELS.index("gaze"), MOTOR_CHANNELS.index("gaze_y")
        c = float(min(conf[gi], conf[gj]))
        if not cr.completion_bar("gaze", c):
            return None
        gx = float(ph[gi]) / _np.pi - 1.0                     # обратно из фазы акта: [0, 2π] → [−1, 1]
        gy = float(ph[gj]) / _np.pi - 1.0
        return (0.5 + 0.5 * gx, 0.5 + 0.5 * gy, c)

    def _held_gaze(self, frame, ex: "dict | None" = None) -> "tuple | None":
        """МЫШЛЕНИЕ ЦЕЛИТ ГЛАЗ (Игорь 09-09, шестерёнка обратно): вещь, которую сейчас ДЕРЖИТ общее ядро
        («что в голове» — окно веры, по весу удержания), тянет фовею туда, где её ОБЪЕКТНЫЙ ФАЙЛ стои́т
        СЕЙЧАС (направление, перевезённое ходом мира, `ThingField.where`) — и только пока файл жив
        (мир на его месте объяснён больше половины, `trace`): сменилась сцена — файл стёрт, тянуть
        некуда. Ни одного нового канала и ни одного числа: узлы вещей уже в окне (`publish_thing`),
        направление и жизнь файла — у этажа вещи. Сила тяги — вес удержания; заметность умножается
        сверху, и громкая неожиданность берёт своё.
        ⊗ Первая редакция тянула к АКТУ карты (`_spatial.where`) — где вещь видели когда-то: на новой
          карточке взгляд шёл к месту прошлой буквы (голос прибытия 64 → 52%, мерено 09-09)."""
        t = self._things
        if t is None or t.where.shape[0] == 0:
            return None
        ex = ex if ex is not None else self._expectation()
        try:
            import numpy as _np
            from core.suppression_posterior import HALF_SATURATED
            from process.saccade import gaze_frac as _gfr
            for k, _wgt in ex["held"]:
                ks = str(k)
                if not ks.startswith("вещь:t") or not ks[len("вещь:t"):].isdigit():
                    continue
                w = int(ks[len("вещь:t"):])
                if w >= t.where.shape[0] or t.trace[w] <= HALF_SATURATED or not _np.all(_np.isfinite(t.where[w])):
                    continue
                _b = _gfr(t.where[w], _np.shape(frame)[:2])
                return (float(_b[0]), float(_b[1]), float(min(1.0, max(0.0, _wgt))))
        except Exception:
            swallowed()
        return None

    def _ahead_gaze(self, frame, ex: "dict | None" = None) -> "tuple | None":
        """Let the place the road is about to become AIM THE EYE — the top half of the loop.

        The object path already had this: expect a named thing, ask the map where such things sit,
        pull the fovea there. A place cannot use that — a view has no position, it IS the whole
        field. But the layout is RETINOTOPIC, so the predicted view says where the structure that
        makes it that place should appear: compare what is expected against what is here, cell by
        cell, and the biggest expected change is where to look.

        This closes the loop the landmark work needs — expect → look → bind → predict better. Until
        it was closed the gaze was chosen bottom-up on every pass, so nothing could firm up with
        repetition and a landmark had no way to select itself (probed: object similarity at the same
        place went 0.827 → 0.814 over four laps, drifting rather than settling).

        Returns `(x, y, strength)` for `saccade(bias=…)`, or None when there is nothing to expect.
        Salience still multiplies through, so a loud surprise keeps the right of way."""
        import numpy as _np
        ex = ex if ex is not None else self._expectation()
        conf = float(ex["ahead"].get("confidence") or 0.0)
        # …the layouts exist only once a place has been seen — an eye that has not looked yet has
        # nothing to aim at, which is an answer, not an error
        want = ex["want"]
        if want is None or conf <= 0.0:
            return None
        try:
            from adapters.eye import default_eye, RINGS, SPOKES, ORIENTS
            here = self._scene_layout(frame)
            want = _np.asarray(want, dtype=float)
            nr = RINGS - 2 * RINGS // 3
            g = nr * SPOKES * ORIENTS                    # периферия глаза: кольцо × спица × ориентация
            if here.size < g or want.size < g:
                return None
            # ⊙ РАЗНИЦА ЖИВЁТ В КЛЕТКЕ, А КЛЕТКА ЕСТЬ НАПРАВЛЕНИЕ. Прежде она искалась в номере
            # ячейки равномерной сетки и переводилась в долю кадра делением; теперь у клетки есть
            # СВОЙ угол, и `_grid` переводит его в пиксели тем же телом, каким смотрит глаз.
            a = _np.abs(here[:g]).reshape(nr, SPOKES, ORIENTS).mean(2)
            b = _np.abs(want[:g]).reshape(nr, SPOKES, ORIENTS).mean(2)
            d = _np.abs(b - a)
            if not _np.any(d):
                return None
            r, sp = _np.unravel_index(int(_np.argmax(d)), d.shape)
            _hw = _np.shape(frame)[:2]
            eye = default_eye()
            cx, cy, _sg, _oi, _ec, _in, _f, _e = eye._grid(_hw, 90.0, (0.0, 0.0))
            return (float(cx[2 * RINGS // 3 + r, sp] / max(_hw[1], 1)),
                    float(cy[2 * RINGS // 3 + r, sp] / max(_hw[0], 1)), conf)
        except Exception:
            return None

    def what_is_ahead(self, steps: int = 1) -> dict:
        """ЧТО ВПЕРЕДИ — ЧИТАЕТСЯ ОБЩИМ ЯДРОМ: от узла нынешнего места один направленный шаг по `W_asym` к
        сильнейшему узлу места (та же мера ребра, что у вещь → слово), и так `steps` раз; уверенность —
        сила ребра. Наружу: место (яма), уверенность и протяжённость (путь, пройденный в нём, в единицах тела).
        ⊗ Прежде здесь ходил граф перегонов со счётчиками — второй орган последовательности рядом с
          ядром, у которого «что за чем» есть примитив. Перегон и есть место между событиями."""
        import numpy as _np
        _empty = {"stretch": None, "view": None, "confidence": 0.0, "span": None, "members": []}
        bc = self.substrate.belief_core
        cur = self._place_cur
        if bc is None or cur is None:
            return dict(_empty)
        key, conf = f"место:p{cur}", 1.0
        for _ in range(max(1, int(steps))):
            xf = bc._nodes.get(key)
            M = bc._node_matrix()
            if xf is None or M is None:
                return dict(_empty)
            # ⊙ 09-15 (42): один шаг по `W_asym` ко всем узлам разом, маска популяции мест — та же величина, что
            #   `_edge_strength` считал циклом по каждому узлу (Re(z_to† W_asym z_from)/n)
            v = bc.W_asym @ _np.exp(1j * (_np.asarray(xf, dtype=float)[: bc.n] % (2 * _np.pi)))
            try:
                keys = list(bc._nodes)               # копией: медленный путь конвейера сажает узлы, пока здесь идёт numpy
            except RuntimeError:
                return dict(_empty)
            if len(keys) != M.shape[0]:
                return dict(_empty)
            o = _np.real(M.conj() @ v) / bc.n
            mask = _np.array([str(k).startswith("место:") and k != key for k in keys])
            if not mask.any():
                return dict(_empty)
            o = _np.where(mask, o, -_np.inf)
            i = int(_np.argmax(o))
            sc = float(o[i])
            if not _np.isfinite(sc) or sc <= 0.0:
                return dict(_empty)
            key, conf = str(keys[i]), conf * min(1.0, sc)
        view = key[len("место:"):]
        w = self._place_index(view)
        pf = self._places_core()
        span = float(pf.extent[w]) if (w is not None and w < pf.extent.size) else None
        return {"stretch": view, "view": view, "confidence": round(float(conf), 3), "span": span,
                "members": [view]}

    def where_am_i(self) -> dict:
        """«Где я» — the READ side of the map, which the conversation never had.

        Navigation closed a while ago (`spatial-cognition` §9) and the map has been building itself
        every frame since, but none of it reached language: the substrate could drive through a
        corner and could not say it had been there. This is the same shape as `describe_scene` and
        the voxel's `describe` — the organ answers, the gateway only formats — and it is a pure
        READ: everything below was already computed by the eye on the frames that went past.

        ⊙ It is a SEPARATE answer from «что вижу», not a longer one. The ventral branch answers
        «что это» and the medial branch «где я»; they run on the same frame and want opposite
        things from it (`docs/vision-laws.md` §3), so folding them into one line would be merging
        two organs in the prompt after keeping them apart everywhere else.

        ⚠ Every field can be absent and NONE is invented. `known` is DEEPENED, not «is this view in the store»:
        the store-membership reading is always true, so it would be a word that cannot fail (`place_reader_probe`
        B: 79% on a first lap against 100% on later ones — it separates, which is the whole reason to say it).
        ⊗ 09-14: имя места по тому, что в нём стоит (`_place_name`), снято — текста эпизода не писал никто с 08-31."""
        pf = self._places
        cur = self._place_cur
        if pf is None or cur is None:
            return {}
        v = f"p{cur}"
        out: dict = {"view": v, "known": bool(self._place_known), "n_places": pf.n_wells}
        a = self.what_is_ahead(steps=1)
        if a["view"]:
            out["ahead_confidence"] = a["confidence"]
        return out

    # How each grain of the discomfort organ SOUNDS when the body reports it. Not emotion words —
    # a load is not a feeling about anything, and naming it «тревога» would be the categorical
    # mislabel the project avoids. Each says what the BODY is doing.
    # ⊙ Вестибулярная грань РАЗДЕЛЕНА на две (08-05): у них разные причины — одна отвечает рулю,
    # другая педали, — и разные слова. Прежде обе приходили одним `hypot` и звучали как «мотает».
    _BODY_WORDS = {
        "vest_lat": "меня ведёт вбок сильнее обычного",
        "vest_lon": "меня вдавливает в сиденье и бросает вперёд сильнее обычного",
        # ⊗ «near» снят 08-27 вместе со скаляром близости: грань, о которой некому доложить, есть
        #   слово без органа. Вернётся вместе с полем проходимости, и уже КАРТОЙ.
    }

    def how_is_my_body(self) -> list:
        """«Каково мне телом» — the tonic discomfort organ, finally audible.

        The organ was built and worked and could not be heard. Measured: with the rest-scale
        calibrated on ordinary driving, a sustained hard corner drives the load to a real excess
        and `aux[0]` from +0.06 to **−0.94** — and asked outright «как ты себя чувствуешь», the
        substrate answered «как обычно, ничего особенного». The body was screaming into a channel
        that did not exist.

        ⊙ And the only indirect path — the state's valence — carries the affect the incoming MESSAGE re-evoked,
        so on the very turn someone asks, the question's own echo overwrites the body's tone. A body needs its
        own channel.

        ⚠ What this silence COST is the second half of the finding: asked at rest, the substrate
        invented a body — «дыхание ровное, тело лёгкое» — and the invention re-entered as its own
        teacher («это озвучил мой язык»), so it came back verbatim next turn. An organ with no
        channel is not neutral: language fills the hole and then learns the filling.

        Reports the grains carrying an EXCESS, strongest first. No magnitude words and no bar —
        the vector already IS «сверх обычного для этого источника» (`_feel` judges each grain
        against its own slow rest-scale), so the presence of excess is the whole statement.

        ⊗ BREATH IS NOT A GRAIN HERE, and the reason is worth keeping because it looked like the
        obvious next one. `bio_rhythm` is real (7/min calm-deep … 18 aroused, and it sets the
        frequency of the body's own oscillator) — so «дыхание ровное» was never an invention, it
        was a GUESS that happened to land. But it reads ONLY `chem[2]` (NE) and `chem[4]` (GABA):
        it carries zero information the affect channel does not already have. Feeding it to
        `_feel` would not add a sense, it would RE-LABEL arousal as bodily load — and being
        breathless from your own excitement is not a load you did not order, which is what this
        organ means. ⊙ It becomes a real interoceptive grain only with a physical breath sensor, which
        this body does not have.
        ⊘ Nor as a RATE in the prompt: raw parameters are state narration, which this gateway
        deliberately dropped long ago (state shapes the reply through the sampling optics, never
        as text), and no body perceives its breathing as a number (Igor 2026-07-23)."""
        srcs = self.loop._disc_sources or {}
        hot = sorted(((float(v), k) for k, v in srcs.items() if float(v) > 0.0), reverse=True)
        if hot:
            return [self._BODY_WORDS[k] for _v, k in hot]
        # ⊙ QUIET IS AN ANSWER, and saying so is not the same as saying nothing. Measured: with the
        # block absent at rest, «что ты сейчас чувствуешь» drew invented sensation — «как будто в
        # носу лежит пыль», and there is no nose. Silence and «nothing to report» are different
        # messages to a language organ: the first is a hole it fills, the second is content.
        # ⚠ Only once the body has actually been felt. A substrate whose grains have no rest-scale
        # yet has no bodily sense at all, and «ровно» would be a claim it cannot make.
        return ["в теле ровно, нагрузки нет"] if self._disc_scales else []

    def where_was_i(self, ts: float) -> dict:
        """«Я был там, когда случилось X» — the place the substrate stood at a given MOMENT.

        The naive form of this is a join on `ts`, and it is wrong for a reason worth keeping:
        the substrate does not know time as a number, it RUNS it. `TimeWaves.phases_at()` is a
        pure function of the moment — «time itself is the address», nothing has to be stored —
        so «когда» is answered by phase proximity in the organ that owns it, exactly like every
        other recall here. (Igor 2026-07-23: «join по TS там разве не кодируется волнами
        времени?» — it is.)

        ⊙ And it costs nothing to stay in the organ. Measured (`place_when_probe`): over a
        157-second drive the timewave address lands on the right moment 100%, matching the raw-ts
        ceiling exactly, against 0% for a random episode. The circadian and infradian channels are
        FLAT at this scale (0.011 and 0.002 rad swept over the whole drive — the window principle),
        but the phase is computed, not perceived, so the ultradian sliver is a perfect index: a
        monotone function of the moment is an exact ordering however small the arc.
        ⊙⊙ Past roughly half the shortest period the address ALIASES — a moment at the same hour
        on another day matches. That is not a defect either: «когда» becoming «в такое же время»
        once the exact moment is out of reach is what remembering time is like.

        ⊗ The felt state signature is NOT the carrier, though it is the intuitive candidate
        («когда мне было так — всплывает»): same probe, 17% against the timewaves' 100%. It
        agrees with what closed the felt third — state follows the DRIVING, not the moment.

        Returns {} when the map cannot answer honestly: no episodes, or the moment falls outside
        the stretch they cover (asking about a time the substrate was not looking is not a
        question the map may guess at)."""
        import numpy as _np
        from core.timewaves import TimeWaves
        from core.phase_memory import phase_proximity
        shape = self._episode_shape
        if shape is None:
            return {}
        eps = [(float(s.ts), (s.context or {}).get("view"))
               for s in self.substrate.phase_memory._shape_group(shape)
               if (s.context or {}).get("source") == "episode" and (s.context or {}).get("view")]
        if len(eps) < 2:
            return {}
        eps.sort()
        stamps = _np.array([t for t, _ in eps])
        # ⊙⊙ TWO QUESTIONS, AND ONLY ONE OF THEM IS PHASE. «Which place» is phase — that is the
        # organ's own address. «Was the map even running then» must NOT be, precisely BECAUSE
        # the address aliases: a moment from another day carries almost the same phase and would
        # otherwise walk off with a place it never saw. So coverage is judged on the plain stretch
        # the episodes span, and the aliasing stays safe instead of becoming a lie.
        lo, hi = float(stamps[0]), float(stamps[-1])
        margin = (float(_np.median(_np.diff(stamps))) if len(stamps) > 2 else (hi - lo)) * 4.0
        if not (lo - margin <= float(ts) <= hi + margin):
            return {}
        q = TimeWaves.phases_at(float(ts))
        k = int(_np.argmax([phase_proximity(q, TimeWaves.phases_at(t)) for t in stamps]))
        return {"view": eps[k][1], "ts": stamps[k]}

    def _relay_attend(self, modality: str, surprise: float) -> None:
        """Repetition suppression (relay attention, chunk 3) — attention as precision on prediction error
        (Feldman-Friston). A modality carrying only ROUTINE (surprise small against its OWN loudest scale)
        adapts and its precision falls toward HALF_SATURATED (biology's ~50% repetition suppression); a
        surprise at that scale restores it to 1 — the loud/looming input, the lamppost, breaks through.
        The scale is a decaying running MAX of the modality's surprise (substrate-relative, no magic bar).
        This is what keeps a jammed field from drowning the signal (probe: overload sank it to 0.65) and
        dims the self-driven road's routine flood without a hand-coded source filter — the flood
        is simply predictable, so it adapts out."""
        from core.suppression_posterior import HALF_SATURATED
        s = max(0.0, float(surprise))
        mx = max(s, 0.99 * float(self._relay_pe_max[modality])) if modality in self._relay_pe_max else s   # decaying «loudest surprise» scale
        self._relay_pe_max[modality] = mx
        self._relay_attention[modality] = HALF_SATURATED + (1.0 - HALF_SATURATED) * min(1.0, s / (mx + 1e-6))

    def feed_image(self, image: "np.ndarray", label: "str | None" = None,
                   features: "dict | None" = None, act: "dict | None" = None,
                   gaze=(0.0, 0.0)) -> dict:
        """Vision path — the substrate SEES a frame (one look). Nothing raw reaches the cortex
        (09-09, Igor: «наверх — результат зрения, не сырые моды»): what settles — a thing's well — is
        published as a node of the common core and rides the BELIEF slot; the look's own act rides
        the motor slot; the frame's lived residue — what the standing field, transported by the
        world's motion, could NOT explain — is the surprise that moves the chemistry through the
        SAME appraisal as text/sound. Static → ~0 («мелькнуло»), a scene-cut → a jolt (NE-spike),
        the eye's own saccade → nothing: the field stands in the head frame and is only READ by a
        fixation, so own motion is subtracted by the organ, not by a switch.

        The presence mark is gated by `_saccading` (a scan's fixation is the eye moving, not a person
        at the camera); it is DISTINCT from the sleep gate, which dims the resonator DRIVE but must NOT
        block waking, so a real frame still marks presence + can jolt NE to rouse even at night.

        `label` (a teacher's «это кошка») grounds the word to the frame's SHAPE ⊕ COLOUR —
        recognition runs on the orientation envelope (magno, pose-invariant) ⊕ colour opponency
        (parvo, the category cue), no VLM. See adapters/eye + adapters/thing_field."""
        import numpy as _np
        # Saccadic efference (corollary discharge) — TRUE while the eye is NOT scanning. During a scan
        # the gaze crossing objects is ME moving, not the world, so «did the world change» (the NE jolt)
        # and «is the user here» (presence) are suppressed. Distinct from the sleep gate, which dims the
        # resonator DRIVE (_channel_precision) but must not block waking — a real frame still rouses.
        _awake_to_frame = not bool(self._saccading)
        try:
            # ⊙ ОДИН РАСЧЁТ НА КАДР: скан приносит признаки своей фиксации, одиночный взгляд считает их здесь.
            feat = features if features is not None else self._visual_features(image, gaze)
        except Exception:
            return {"seen": False}
        _env = _np.asarray((feat or {}).get("envelope", ()), dtype=float)
        if _env.size == 0 or not _np.any(_env):
            return {"seen": False}          # flat / blank frame — a silent channel
        # СОБСТВЕННЫЙ АКТ ГЛАЗА В ПОЛЕ. Кадр целиком есть взгляд ПРЯМО и ШИРОКО — тоже акт, а не
        # его отсутствие; фиксация внутри скана присылает свой (`feed_visual_field`).
        # ⊙⊙ И СВЕДЕНИЕ ТУТ ЖЕ, ПОТОМУ ЧТО ОНО НЕ НАЗНАЧАЕТСЯ, А ЗАРАБАТЫВАЕТСЯ: команду вергенции
        # выдаёт сам глаз по своему биению, значит и ПОЧУВСТВОВАТЬ её можно только ПОСЛЕ взгляда.
        # Прежде здесь стоял постоянный `verge: 0.0` — акт, который никогда не совершался.
        # ⊙ сведение объявляет сам взгляд (`_visual_features` → `verge`); одиночный кадр без взгляда (роут) сведения не делал
        self._feel_act(**(act if act else {"gaze": gaze[0], "gaze_y": gaze[1],
                                           "verge": float(feat["verge"] if "verge" in feat else 0.0)}))
        if _awake_to_frame:                      # a SEEN frame = user present, but ONLY a real
            self._mark_user_activity()           # external one: a saccade scan-fixation is the eye
        #                                          moving (not the user), and a driven car POV /
        #                                          empty-room webcam are not either. Streaming
        #                                          (the camera presence channel itself is gone).
        # ⭐ ДВИЖЕНИЕ = НЕОЖИДАННОСТЬ ШАГА МИРА (09-09). Прожитое кадра — чего стоячее поле,
        #   перенесённое ходом мира (поворот ⊕ ход вперёд; объявленный телом поворот — приором),
        #   НЕ объяснило в прямом взгляде: своё движение вычтено самим органом, остаётся ровно «что
        #   изменилось в мире». Один предиктор вместо двух (прошлый слот ⊕ погода — сняты вместе со
        #   слотом сырых мод, которым они и кормились). Кадр удивляет ОДИН раз, сколько бы фиксаций
        #   скана его ни читало; «стоит ли памяти» решается тут же, и это единственный гейт эпизода
        #   (`_lay_episodes` кладёт место ⊗ вещь только на памятный кадр).
        surprise = 0.0
        _wf = self._inner_frame
        if _wf is not None and _wf is not self._world_appraised:
            self._world_appraised = _wf
            surprise = float(((feat or {}).get("world") or {}).get("surprise") or 0.0)
            self._appraise_and_apply(surprise)
            self._emit_prediction_error("зрение", surprise, "резкая смена вида")
            # …и ЗАРЯД момента делает кадр памятным сверх события мира (`_world_step`): всплеск
            #   валентности над своей нормой — тот же примитив mean+2σ
            felt = self._felt_context()
            from collections import deque
            c_hist = self._seen_charge_hist
            if c_hist is None:
                c_hist = self._seen_charge_hist = deque(maxlen=120)
            val = abs(float(felt.get("valence") or 0.0))
            c_bar = 0.15
            if len(c_hist) >= 30:
                from core.phase_memory import adaptive_resonance_threshold
                c_bar = max(0.15, adaptive_resonance_threshold(list(c_hist), sigma_k=2.0))
            c_hist.append(val)
            if val > c_bar:
                self._frame_memorable = True
        # ⭐⭐⭐⭐⭐ ОСМОТР КОПИТСЯ, А НЕ РЕШАЕТСЯ ПОФИКСАЦИОННО. Вещь есть бассейн над НЕСКОЛЬКИМИ
        # посадками (`see_thing`), и посадка внутри скана — не осмотр, а его член: скан закрывает
        # осмотр сам (`feed_visual_field`). Одиночный взгляд — осмотр из одной посадки, и это не
        # особый случай, а свойство вещи: малая влезает в фовею за раз.
        seen_concept, _tk = None, None
        if not self._saccading:
            # ⭐⭐⭐⭐ СМОТРЕТЬ И ЗАВОДИТЬ — РАЗНЫЕ АКТЫ, И РАЗНИЦА МЕРЕНА В ВОСЕМНАДЦАТЬ ПУНКТОВ.
            # Одиночный взгляд БЕЗ учителя есть ВОПРОС, а не осмотр: он читает и следа не оставляет.
            # Когда я дал ему рыть яму на каждый вопрос, тракт упал 78.8% → 60.6% — не от «лишней
            # памяти», а потому что вопросы одного шрифта похожи ДРУГ НА ДРУГА сильнее, чем на свои
            # образцы, и следующий вопрос садился на предыдущий. ⊗ Углубление ямы вместо новой
            # (LTP) хуже вдвое — 39.4%: углублённый бассейн становится стоком и съедает всё.
            # ⊙ Заводит ОСМОТР (`feed_visual_field`, скан с непрерывностью акта) и УЧИТЕЛЬ (`label`).
            #   Это не выключатель, а тот же контракт, что был у прежнего органа и есть у `see_word`.
            if str(label or "").strip():
                _l = self.see_thing([_env], label=label)
                seen_concept, _tk = _l.get("name"), _l.get("key")
                self.publish_thing(_tk, word=label)
            else:
                _tk, seen_concept, _s = self._read_thing([_env])
                # ⊙⊙ И УЗНАННОЕ ТОЖЕ КРУТИТ ШЕСТЕРЁНКУ. Публикуется яма, в которую поле ОСЕЛО, —
                #    иначе «что это» доходило бы до мышления только когда рядом стоит учитель.
                self.publish_thing(_tk)
        return {"seen": True, "surprise": round(float(surprise), 3),
                "recognised": seen_concept, "thing": _tk,
                "world": dict((feat or {}).get("world") or {})}

    def feed_visual_field(self, frame: "np.ndarray", label: "str | None" = None,
                          n_fixations: int = 1,
                          frame_right: "np.ndarray | None" = None,
                          frame_wide: "np.ndarray | None" = None,
                          gaze: "tuple[float, float] | None" = None,
                          turn: "tuple[float, float] | None" = None,
                          body=None, extent: float = 0.0) -> dict:
        """The eye SCANS a scene — saccades the fovea across it and feeds each fixation through
        feed_image (perceive + recognise + close the loop). A whole frame drowns the object in
        background (real video: cat/dog ~68%); the fovea ON the object resolves it (~85%). The
        fixation SEQUENCE is the scene — distinct objects via inhibition-of-return, the source of
        visual co-occurrence + followed_by that a single whole-frame read never had. Reuses
        feed_image per fixation (no new recogniser); saccades only choose WHERE the fovea lands.
        The teacher's label grounds the FIRST fixation (centre-biased → the main object). See
        process/saccade + docs/eye.md.

        `turn` — собственный поворот головы за кадр (рад, рыскание ⊕ тангаж), если тело его объявило:
        эфферентная копия входит приором шага мира (`_world_step`), не выключателем.
        `body` — тело с его одометрией (`process.body.Body`): его каналы — тот же поворот, когда он не
        объявлен; шаг мира читает его ход и двигает его (`_world_step`); его положение — файл места
        (`see_place`).
        `extent` — протяжённость того, на что сел взгляд (рад), когда взгляд выбрал и посадил сам зовущий
        (поток — `Stream._select_gaze`): скан тогда не садится, и мерить её ему нечем.
        ⊙ ДВА ПУТИ ОДНОГО МИГА (09-11, конвейер): `look_moment` — быстрый (шаг мира, фиксации, вид в яму по
        непрерывности), `recognise_moment` — медленный (место, что это, ядро, эпизоды). Здесь они идут подряд,
        и поправку позы от места тело получает тут же; живой мир отдаёт медленный путь своему потоку (`FreeRun`)."""
        m = self.look_moment(frame, label=label, n_fixations=n_fixations, frame_right=frame_right,
                             frame_wide=frame_wide, gaze=gaze, turn=turn, body=body, extent=extent)
        out = self.recognise_moment(m)
        if body is not None:
            body.take_fix()
        return out

    def look_moment(self, frame, label=None, n_fixations: int = 1, frame_right=None, frame_wide=None,
                    gaze=None, turn=None, body=None, extent: float = 0.0) -> dict:
        """БЫСТРЫЙ ПУТЬ МИГА — «где»: шаг мира, фиксации, вид в яму вещи по непрерывности (объектный файл, который
        держит взгляд), акт на карте актов, раскладка места. Наружу — СНИМОК мига: всё, что нужно медленному
        пути, чтобы узнать, не заглядывая в живые органы (`recognise_moment`). Доводы — как у
        `feed_visual_field`."""
        import numpy as _np
        from process.saccade import saccade
        arr = _np.asarray(frame)
        def foveate(frame, gaze):
            """⊙⊙ ПОСАДКА НЕ УЗНАЁТ. Здесь стояло узнавание НА КАЖДОЙ ФИКСАЦИИ, и это ошибка
            уровня: один взгляд структурно ненадёжен (точно на вещь 100%, промах 1.1° — 20-40%), а
            садится саккада куда попало внутри вещи (`landing_probe`). Личность живёт на этаже
            ВЕЩИ, то есть у ОСМОТРА, и спрашивается ОДИН раз — когда скан кончился. Фиксация делает
            своё: смотрит и впитывает вид в стоячее поле. Наружу — признаки взгляда (или None)."""
            try:
                return self._visual_features(frame, gaze, frame_right, frame_wide)
            except Exception:
                swallowed()
                return None
        # ⊙ ТЯГА СВЕРХУ НУЖНА ТОЛЬКО ТОМУ, КТО ВЫБИРАЕТ: взгляд, выбранный зовущим (поток — `Stream._select_gaze`),
        #   уже притянут там, после шага мира.
        bias = self._gaze_bias(arr) if (gaze is None or int(n_fixations) > 1) else None
        # ⊙⊙⊙⊙ ОДНА ФОВЕЯ, И ОНА СТОИТ (Игорь 07-29: «почему у нас 3 фовеа, когда нужна одна» ·
        # «почему фовеа такая большая, у человека не так»). Глаз ставил ТРИ (в тракте вождения
        # ЧЕТЫРЕ) острова высокой остроты за ОДИН тик — это не глаз, а три глаза: у человека фовеа
        # одна, а саккад ~3-4 в СЕКУНДУ, то есть меньше одной за тик 180 мс. Цена измерена и она
        # не косметическая: три фиксации накрывают кадр (41% внутри фовеи, дальше двух её радиусов
        # 11%), одна — оставляет периферию (16% и 44%). ⊙ Именно это, а не физика, закрывало
        # полукруг зрения: градиенту остроты негде было действовать.
        # ⊙⊙ И держит её теперь та же физика, что держала взгляд вождения: соперничество ⊕
        # усталость ⊕ релаксация (`saccade.hold_gaze`). Здесь удержания не было ВОВСЕ — argmax
        # заново каждый кадр, — и карту кормил именно этот, бесстанционный глаз.
        _hold = self._gaze_hold
        # ⭐ ВЗГЛЯД, УЖЕ ВЫБРАННЫЙ НА ЭТОМ КАДРЕ, ПРИНИМАЕТСЯ, А НЕ ВЫБИРАЕТСЯ ЗАНОВО. Поток ставит
        # фовею до того, как позвать этот вход, и второй выбор дал бы ВТОРУЮ фовею на том же
        # кадре (мерено: `hold_gaze` 4.2 вызова за тик при двух состояниях). ⊗ Принятый взгляд писался
        # и в держатель (`_hold["gaze"]`) — для `see_object` и мозаики; их нет, и читателя у записи тоже
        # (снята 09-11).
        # ⊙ ОДИН ПРЯМОЙ ВЗГЛЯД НА КАДР, И ЕГО ЧИТАЮТ ОБА: саккадное поле берёт его энергию как свой
        # ландшафт, сведение берёт его же как ПРЕДСАККАДНУЮ ПЕРИФЕРИЮ. Прошлый взгляд держится
        # рядом — биение во времени и есть движение, второго органа для него не нужно.
        _, _fr_scan, _pre_sight = self._eye_frame(arr, frame_right, frame_wide)
        # ⊙ ШАГ МИРА — ДО СКАНА И РАЗ НА КАДР: поле переносится ходом мира и впитывает прямой взгляд;
        #   его остаток есть предсаккадный ландшафт (что изменилось и что ново), и его же прожитое
        #   судит акт (роадмап ②).
        _world = self._world_step(_fr_scan, _pre_sight, turn, body)
        fixations = saccade(arr, foveate, n_fixations=n_fixations, bias=bias, hold=_hold,
                            gaze=gaze, sight=_pre_sight,
                            # ⊙ ПОЛЕ ИДЁТ В СКАН: ландшафт есть его ОСТАТОК при каждом взгляде без
                            #   осмотренного; `foveate` читает поле и метит фиксацию осмотренной ⇒
                            #   торможение возврата есть память об акте, а не радиус.
                            field=self._inner_field(),
                            # ⊙ РАЗЛОЖЕННЫЙ КАДР В СКАН: следующий взгляд читается ОТСЮДА, значит
                            #   вид при нынешнем взгляде нужен на каждой фиксации, а взгляды по
                            #   разложенному кадру ходят даром.
                            frames_obj=_fr_scan)
        # Saccadic efference (corollary discharge) — WHILE the eye scans across fixations the gaze
        # crossing objects is ME moving, not the world. `_saccading` tells each fixation's feed_image to
        # mute its cross-fixation NE jolt + presence mark (this retired the appraise=False flag), and the
        # visual channel's DRIVE precision drops so the scan doesn't push the resonator. Two separate
        # effects of one efference — one on «did the world change», one on drive; both cleared after.
        # ⭐⭐⭐⭐⭐ САККАДНОЕ ПОДАВЛЕНИЕ ПРИВОДА СНЯТО, И ЭТО НЕ ОСЛАБЛЕНИЕ ГЕЙТА, А УСЛОВИЕ ОБЪЕКТА.
        # Здесь стояло `_channel_precision[зрительные слоты] = 0` на ВСЁ время скана. Мерено
        # перехватом записи: **0 из 9 фиксаций доезжали до резонатора** — каждая писала слот при
        # точности ровно 0.0. То есть скан считался, сводился, вынимал дальность — и НЕ ДОХОДИЛ.
        # ⊙ Выключатель завели, когда предсказания не было: прошлый слот КАК ЕСТЬ не различал «я
        # двинулся» и «мир изменился» (0.8940 в обоих случаях), и глушить приходилось всё подряд.
        # Предсказание построено и мерено (`efference_probe`: застывший мир 1.0000, живой 0.9795) —
        # остаток и есть ровно «что изменилось в мире, пока я двигал глазами». Глушить больше
        # нечего, а держать выключатель поверх работающего механизма значит гасить ОБА.
        # ⊙ `_saccading` ОСТАЁТСЯ — но только своим вторым делом: «фиксация скана не есть человек,
        # пришедший к камере». Это другой вопрос, и у него другой ответ.
        self._saccading = True
        for k, f in enumerate(fixations):
            # ⊙ ГЛАЗ ЧУВСТВУЕТ, КУДА ПОСМОТРЕЛ. Фиксация есть АКТ, и до сих пор он совершался, не
            # попадая в моторный слот: субстрат видел новое место и не знал, что сам туда перевёл
            # взгляд. Каждая ось безразмерна СВОИМ пределом — половиной кадра.
            # ⊙ И кадр идёт ЦЕЛИКОМ: вырезки больше нет, разрешение даёт сетчатка по взгляду.
            # ⚠ Доля полукадра — для МОТОРНОГО канала (у каждой оси своё полуполе), а глазу
            # угол считается ОДНИМ фокусом по обеим осям (`adapters.eye.gaze_px`). Смешение этих
            # двух нормировок давало вертикальному взгляду промах в W/H = 1.78 раза.
            _fh, _fw = arr.shape[0], arr.shape[1]
            _gz = ((f["pos"][0] - _fw * 0.5) / max(_fw * 0.5, 1.0),
                   -(f["pos"][1] - _fh * 0.5) / max(_fh * 0.5, 1.0))
            # ⊗ ЯРЛЫК СЮДА БОЛЬШЕ НЕ ИДЁТ. Он грунтовал НУЛЕВУЮ фиксацию, а она есть УНАСЛЕДОВАННЫЙ
            # взгляд: мерено, она стои́т в центре кадра у всех вещей и всех поз, и личность по ней
            # читается на уровне случайного (13% при 10%). Слово принадлежит ОСМОТРУ и цепляется
            # ниже, к тому, что осело.
            self.feed_image(arr, gaze=_gz, features=f.get("features"))   # reuse the look from foveate
        self._saccading = False
        # ⭐⭐⭐⭐⭐ ОСМОТР ЗАКРЫВАЕТСЯ ЗДЕСЬ, И ЗДЕСЬ ЖЕ РОЖДАЕТСЯ ВЕЩЬ. Яму роет ОДИН целый вид — вид ИЗ
        # ЦЕНТРА вещи (97% против 21% у посадок по штрихам), и даёт его ПРИБЫТИЕ: посадка самой
        # длинной саккады осмотра. Она приходит издалека, грубая клетка видит вещь целиком, и
        # оседание ландшафта (`saccade.settle_landing`) сажает её в центр тяжести вещи; следующие
        # саккады, уже с вещи, идут по штрихам. Саккада в нулевую фиксацию считается с прямого
        # взгляда: с удержанием (`hold`) нулевая и есть выбранная посадка кадра.
        # ⊗ Прежде яму рыла ПОСЛЕДНЯЯ посадка («лестница сошлась» — допущение скана без торможения
        #   возврата, где все посадки садились в одну точку), а нулевая выбрасывалась как
        #   унаследованный взгляд — верно лишь для скана без удержания, где она есть центр кадра.
        #   Мерено `whole_view_probe` (буква 4° на 20° от оси, 3 фиксации): последняя посадка 4.35°
        #   от центра, узнавание без слова 3% — случайное.
        _acts = [(0.0, 0.0)] + [tuple(f["act"]) for f in fixations]
        _amps = [float(_np.hypot(_acts[k + 1][0] - _acts[k][0], _acts[k + 1][1] - _acts[k][1]))
                 for k in range(len(fixations))]
        _arr = int(_np.argmax(_amps)) if fixations else 0
        # ⊙ В ЯМУ ИДУТ ВСЕ ВИДЫ ОСМОТРА — та же вещь по НЕПРЕРЫВНОСТИ, — а читается яма ГОЛОСОМ по ним.
        #   Один взгляд структурно ненадёжен, вещь есть бассейн над посадками (08-30), и мерено это на
        #   мире, каким он себя предъявляет: вещь 4…12° на фактуре (`field_carry_probe` ⓒ, 09-06) — один
        #   вид прибытия читает 23% ±12 при случайных 10%, голос по видам осмотра 73…97%.
        # ⊗ «Один вид прибытия давал 6%» (09-03) объяснялось не обликом («центроид штрихов зависит от
        #   шрифта» — чернила Arial и Times расходятся на 0.13°), а НЕДОЛЁТОМ посадки: одна поправка
        #   вместо оседания, 0.66…0.87° вдоль запуска, два захода расходились на 1.53°
        #   (`arrival_centre_probe`). С честной посадкой на карточках вид прибытия даёт 79…85% при
        #   потолке 85 — но на фактуре один вид не читает, и яму по-прежнему роют все виды.
        # ⊙ И ГОЛОСУЮТ ВЫБРАННЫЕ ФИКСАЦИИ — с ПРИБЫТИЯ (08-30: нулевая есть унаследованный взгляд, личность
        #   по ней читается на уровне случайного; с `hold` прибытие и есть нулевая). Мерено 09-06 на
        #   карточках: с унаследованным взглядом в голосе 45…52%, без него — см. `whole_view_probe`.
        _views = [(f.get("features") or {}).get("envelope") for f in fixations[_arr:]]
        _ext = 0.0
        if fixations:
            _ext = (float(extent) if (gaze is not None and _arr == 0)
                    else float(fixations[_arr].get("scale") or 0.0))
        dug = self._dig_thing([v for v in _views if v is not None], label=label,
                              at=(tuple(fixations[_arr]["act"]) if fixations else None), extent=_ext)
        # ⊙ ФИКСАЦИЯ ДОКЛАДЫВАЕТ И СВОЁ СВЕДЕНИЕ. Акт не считается совершённым, пока его не видно
        # наружу: `verge` — на сколько глаз свёлся, `depth_px` — та же величина как дальность.
        # ⊗⊗⊗⊗ ПАРА ОБЪЯВЛЯЕТСЯ ВСЛУХ, И ФАКТ БЕРЁТСЯ У ГЛАЗА, А НЕ У ТОГО, КТО ПЕРЕДАЛ КАДРЫ.
        # Правый кадр может прийти и всё равно не дать биения (иная форма, иной источник), поэтому
        # «есть ли пара» спрашивается у того, кто СВОДИЛ. Без пары умирают ровно два чтения —
        # дальность (`nan`) и сведение (ноль), — а личность, слот, заметность и цвет продолжают
        # работать: одноглазый вход не хуже, он ТИХО отключает половину органа. Теперь не тихо.
        # ⊙ СНИМОК МИГА: событие и памятность — этого кадра; `*_since` медленный путь конвейера копит сам.
        return {"layout": self._scene_layout(arr),   # раскладка периферии прямого взгляда — вид места
                "world": _world,         # прожитое КАДРА: шаг мира прямым взглядом — им судится акт (②)
                "event": bool(self._world_event), "event_since": bool(self._world_event),
                "cut_since": float(_world["surprise"]) >= 1.0, "memorable": bool(self._frame_memorable),
                "fixations": fixations, "dug": dug, "label": label,
                "paired": bool(_pre_sight.paired),
                "pose": None if body is None else (float(body.x), float(body.y), float(body.heading)),
                "body": body,
                "fix_out": [{"pos": f["pos"], "act": f["act"],
                               "scale": f.get("scale"), "launch": f.get("launch"),   # размах найденного · окно запуска, рад
                               "verge": (f.get("features") or {}).get("verge"),
                               "depth_px": (f.get("features") or {}).get("depth_px"),
                               # ⊙ прожитое этой фиксации — чем судится акт (роадмап ②)
                               "field": (f.get("features") or {}).get("field")}
                              for f in fixations]}

    def recognise_moment(self, m: dict) -> dict:
        """МЕДЛЕННЫЙ ПУТЬ МИГА — узнавание и память по СНИМКУ мига (`look_moment`), а не по живым органам: где я
        (`_place_moment` — по раскладке и позе того мига; поправку позы место кладёт телу, вносит её хозяин),
        что это (`_read_dug` — ядро вещей, каким оно было до рытья), вещь — узлом общего ядра (`publish_thing`),
        эпизод место ⊗ вещь.
        ⊙ Мозг узнаёт медленнее, чем видит: «что это» приходит к вещи, за которой глаз уже следит (Игорь 09-11:
        «медленным должно быть только узнавание, остальное до этого быстрым»). ⊗ В одном миге с глазом узнавание
        дорожало с памятью — портрет ямы, чтение ям, слияние эпизодов идут по всему прожитому: живьём шаг мира
        вырос 0.10 → 0.20 с за семь минут, путь тела упал 0.89 → 0.66 (Ⓓ 09-11)."""
        from process.body import Pose
        while self._incidents:                                   # эпизоды удара — в ядро его же потоком
            from process.chat import read_into_field
            read_into_field(self, self._incidents.pop(0), source="drive_incident", charge=1.0, tick=False)
        pose = m["pose"]
        snap = Pose(*pose) if pose is not None else None
        # WHERE AM I — read once per FRAME. A place is the whole field's layout, so it is not a per-fixation
        # question: the fovea answers «what is that», the spatial envelope answers «which place is this». Two
        # reads of one frame, and they want opposite things from the same Gabor bank — hence a separate organ.
        place = self._place_moment(m["layout"], snap, m["event"], m["event_since"], m["cut_since"])
        if snap is not None and (snap.x, snap.y, snap.heading) != tuple(pose):
            m["body"].post_fix(pose, (snap.x, snap.y, snap.heading))
        _laid = self._read_dug(m["dug"])
        # ⊙⊙⊙⊙ И ВОТ ГДЕ СЦЕПЛЯЮТСЯ ШЕСТЕРЁНКИ: осевшая вещь садится узлом в ОБЩЕЕ ядро, портрет
        # которого кора читает каждый тик через слот ВЕРЫ. Ни одного нового канала — см. `publish_thing`.
        self.publish_thing(_laid.get("key"), word=m["label"])
        # …and the two branches finally MEET: where I am ⊗ what stands here, laid as one episode —
        # then the place is asked to SAY ITSELF, while the scene that makes the ordering readable is
        # still the one in front of the eye (the spatial map is egocentric and current, §_place_name).
        self._lay_episodes(place, m["fixations"], event=m["event"], memorable=m["memorable"])
        return {"n_fixations": len(m["fixations"]),
                "paired": m["paired"],
                "world": m["world"],     # прожитое КАДРА: шаг мира прямым взглядом — им судится акт (②)
                "place": place,          # WHICH place this frame is — «я это видел», or a view just laid
                "thing": _laid.get("key"),   # яма, в которую лёг осмотр (`t{n}`) — её файл держит взгляд потока
                "fixations": m["fix_out"]}

    def _stream(self):
        """ПОТОК МИГОВ — один на дом (`process.stream.Stream`), заводится первым кадром."""
        vs = self._video_stream
        if vs is None:
            from process.stream import Stream
            vs = self._video_stream = Stream(self)
            if self._cerebellum is None:                    # орган рождается вместе с телом — одно место рождения
                from process.cerebellum import Cerebellum
                self._cerebellum = Cerebellum()
        return vs

    def feed_video_frame(self, frame, focus=None, frame_right=None, depth_law=None, crashed=False, crash_speed=0.0, crash_kinds=0,
                         # ⊗⊗⊗⊗ `g_lat`/`g_lon` СТОЯЛИ ЗДЕСЬ И УБРАНЫ 08-25. Тело приезжает СВОИМ
                         # ЗАКОНОМ (`depth_law`), тем же, каким уже приезжали живая поза глаза и
                         # живая высота, и по той же причине: это факты ЭТОГО МИГА, и разъехаться
                         # с картинкой им нельзя. Отдельными аргументами их подавали 26 мест в пяти
                         # разных формах, каждое лезло в мир само — и кольцевой путь не подавал
                         # вовсе, отчего `ω = g_lat/v` на всей живой CARLA был тождественно НОЛЬ.
                         # ⊙ 21 из 26 фильтрует по СИГНАТУРЕ (`inspect.signature`), поэтому снос
                         # параметра снимает их без единой правки.
                         offroad=False,
                         dt=0.18, parvo=False,
                         # ⊙ ПЕРИФЕРИЯ приходит своей парой (кадр ⊕ свой закон) и НЕ подменяет
                         # острый кадр: у неё другая оптика, и смешивать их одним именем значило бы
                         # завести одно число свойством двух сенсоров.
                         frame_wide=None) -> dict:
        """Streaming vision — one frame of a continuous video (webcam / clip) through the STATEFUL
        Stream: one tick of the eye over a frame
        as a riding attractor through view-changes.
        Holds the frame window + tracker + scene map ACROSS calls (unlike one-shot feed_image). Returns
        the per-frame trace."""
        vs = self._stream()
        # AGENCY BACKFILL — close the command→outcome loop: the PREVIOUS tick's motor act gets its lived
        # outcome stamped now (crash → bad, survived → mildly good) and goes to felt agency («я веду, и выходит так»).
        prev_motor = self._pending_motor_entry
        if prev_motor is not None and not parvo:    # the act↔outcome loop lives on the thin cadence —
            #                                         a parallel parvo tick neither closes nor opens acts
            # OUTCOME from the GOAL (explore without crashing — and COVER ROAD: скорость сама цель, Igor
            # 2026-07-02 «быстрее круги, чтобы пытался»), not «energy was high» — a человек едет из ЦЕЛИ.
            # Crash → bad; moved → good ∝ the substrate's OWN sense of speed (forward-zoom proprioception,
            # not world telemetry): surviving FAST out-rewards surviving slow, so the policy pulls toward
            # pace where pace survived — while the crash toll already scales with speed, so the racer's
            # trade (speed is worth it, a fast crash costs more) is built into the outcomes themselves.
            prev_thr = float(prev_motor.command[1]) if len(prev_motor.command) > 1 else 0.0
            if crashed:
                prev_motor.outcome_rpe = -(0.65 + 0.5 * float(crash_speed))   # faster crash → worse lesson
            else:
                # ⊙⊙⊙⊙ ИСХОД АКТА = ПРОДВИНУЛСЯ ЛИ Я ПО СВОЕМУ ПУТИ ⊕ ОТВЕТИЛ ЛИ МИР НА КОМАНДУ.
                # Две безразмерные величины, обе ПРОЖИТЫЕ, одна общая шкала — и ни одного гейта.
                #
                # ① ОТВЕТ МИРА читается ТЕЛОМ. Прежняя форма выводила его из зрительного ЗУМА и
                #   считала «недобор» как `thr − pace`, то есть сравнивала команду с УРОВНЕМ
                #   скорости; но команда на этой педали — УСКОРЕНИЕ, и её прямое следствие есть
                #   продольная перегрузка. Мерено 08-05, три сида: corr(газ, g_lon) = +0.75…+0.85,
                #   а corr(зум, g_lon) = −0.51…−0.56 — зрение отвечает на этот вопрос ХУЖЕ, чем
                #   тело, и с обратным знаком. Согласие команды и последствия — это произведение:
                #   попросил разгон и получил его (или попросил тормоз и получил) → плюс; попросил
                #   и не получил (нос в дерево, бордюр) → минус. Ноль команды даёт ноль исхода —
                #   и этим САМ СОБОЙ снимается ветвь «глохнет = −0.05».
                # ⊗⊗ Та ветвь была вторым замком педали: НЕ-АКТ штамповался как ПРОВАЛЕННЫЙ АКТ,
                #   а вигор (доля исходов ≥ 0) на этом падал и переставал поднимать педаль, из-за
                #   которой акт бы и случился. Мерено: «глохнет» 49-60% всех штампов.
                # ⊙ Шкала не заводится: `vest_lon` — собственная медленная шкала покоя той самой
                #   грани, которую тело уже держит для продольной нагрузки. Разделение вестибуляра
                #   (08-05) окупилось здесь же — до него величина была схлопнута с боковой.
                #
                # ② ПРОДВИНУЛСЯ — темп, и он платит ТОЛЬКО НА СВОЁМ ПУТИ (Igor 08-05: «не
                #   наказывать каждый кадр за выезд, а поощрять за возврат»). Это не награда за
                #   возврат и не штраф за съезд: цель — продвижение ПО МАРШРУТУ, а маршрут лежит
                #   на полотне, поэтому скорость по траве просто не засчитывается. Возврат
                #   возвращает оплату — то есть поощряется ровно то, что просил Игорь, но
                #   СЛЕДСТВИЕМ цели, а не отдельным членом.
                # ⚠ И это ещё не полноценная цель: маршрут как таковой (`_route_expect`) ждёт
                #   кругов, а эпистемический драйв до педали не доходит. Здесь стоит минимальная
                #   честная форма — «моё продвижение там, где я намерен ехать».
                _vs0 = self._video_stream
                # ⊙ ТЕМП одной единицей: доля проектного (`video._pace_abs`). Умолчание 0.0 честно —
                # оно означает «глаза нет», а не «стою»: без потока темп не измеряется вовсе.
                _pace = float(min(1.2, max(0.0, float(_vs0.body.pace) if _vs0 is not None else 0.0)))
                # ⊙ прожитое продольное — из закона источника, как и вся остальная поза тела. Источник без тела
                #   (настольная пара) и педаль, чья грань ещё не бывала под нагрузкой (`vest_lon` без шкалы), не
                #   отвечают вовсе — ноль, а не деление на выдуманную шкалу.
                _scales = self._disc_scales
                _answered = 0.0
                if depth_law and "g_lon" in depth_law and "vest_lon" in _scales:
                    _answered = float(min(1.0, max(-1.0, float(depth_law["g_lon"]) / max(float(_scales["vest_lon"]), 1e-6))))
                # ⊙ ответ руля — от мозжечка (невязка «ждал поворот — прожил» на лаге, к прожитой ширине): тот же вход
                #   агентности, что ответ педали; пока не прожито — руль не судится
                _turned = self._cerebellum.turn_answered() if self._cerebellum is not None else None
                prev_motor.outcome_rpe = 0.15 * (
                    (0.0 if bool(offroad) else _pace) + prev_thr * _answered
                    + (0.0 if _turned is None else abs(float(prev_motor.command[0])) * float(_turned)))
            # ⊗ A «motor prediction error» stood here — expected rpe minus lived — and it both
            # emitted a jolt and GATED the grounding of words. Measured 07-28: the expectation is
            # near-constant (−0.795) while the outcome is −1.0 on a crash and +0.1 otherwise, so
            # the error came out INVERTED (0.335 on a crash against 0.726 when it went fine) and
            # the gate stood open on ~90% of frames. It also did not predict anything (corr +0.05
            # with the lived outcome, control +0.004). A predictor of a REWARD is the wrong organ
            # for «мир перестал слушаться» anyway — that is a sensorimotor question, and the body
            # already asks it properly: `_sense_body_lag` predicts the SENSATION its command should
            # produce and measures how much of the order the world actually returned. The grounding
            # of consequence-words now hangs there, one floor down, where the break really happens.
            # STEERING is an ACT — feed felt-AGENCY the same way the verbal "respond" does (runtime.py:770),
            # so driving is LIVED («я веду, и выходит так»): a clean move lifts «я причина», a crash drops it.
            # Then it surfaces on its OWN in «currently feel» — the substrate SENSES it's driving, no «you are
            # driving» injected into the prompt (that would be role-play; this is proprioception of the act).
            self.loop._pending_felt_agency = float(prev_motor.outcome_rpe)
            self._pending_motor_entry = None
        if crashed:                          # the world bit back — a crash is PAIN, not hunger: the startle
            try:                             # (NE/ACh кас­кад, как looming) + the backfilled outcome_rpe carry
                # the whole lesson. It used to ALSO drain metabolic energy («ставка»), which pinned energy
                # to 0 for entire runs (existential floor stuck, exploration amplitude crushed) while
                # learning demonstrably proceeded WITHOUT it (lived run 2026-07-02: crashes/lap fell at
                # energy=0.00) — the stake was a vestige in this loop. Energy is metabolism again: spent
                # by effort, recovered by rest. (Igor + audit, решение «(а)».)
                self._appraise_and_apply(min(1.0, 0.6 + float(crash_speed)))   # harder hit → bigger startle
            except Exception:
                swallowed()
            # INCIDENT → EPISODE, told in words — the same ingest primitive chat turns use (text-phases +
            # felt with state_phases inside), so (а) chat recall can retell the trip and (б) the EXISTING
            # spontaneous channel surfaces it by state-resonance later — «сам вспомнил-сказал», never an
            # event→utterance hardcode. Every kind plants on its RISING edge only (see below), not per
            # crashed sample. (контуры 3+4, 2026-07-02; edge widened 2026-07-05)
            try:
                # RISING EDGE for EVERY kind, not just off-road: an incident is told once per
                # episode — scraping the same wall (or the same duel replayed across consecutive
                # crashed samples) is ONE lived event, not a story per frame. Under a crash storm
                # the per-sample retellings each cost an ingest thread (embedder HTTP + phases)
                # and strangled the free-run loop through the GIL (probe 2026-07-05).
                _k = int(crash_kinds) & ~int(self._prev_crash_kinds)
                parts = []
                if _k & 2:
                    parts.append("проехал на красный — удар")
                if _k & 4:
                    parts.append("столкнулся со встречной машиной")
                if _k & 16:
                    parts.append("сбил пешехода")
                # ⊗ «Вылетел с дороги» ЖИЛ ЗДЕСЬ и ушёл отсюда (08-05): съезд перестал быть ударом,
                # а этот блок стоит внутри `if crashed:` — то есть рассказ о съезде выходил только
                # тогда, когда рядом случался НАСТОЯЩИЙ удар. Переход живёт ниже, у уровня.
                if parts:
                    if float(crash_speed) > 0.8:
                        parts.append("на скорости")
                    # ⊙ 09-15: эпизод удара читается в ядро ПОТОКОМ ЯДРА (медленный путь), а не отсюда: чтение с тонкого
                    #   потока рвало `accrete_window` узнавания («dictionary changed size») — у ядра один писатель
                    self._incidents.append("за рулём: " + ", ".join(parts))
            except Exception:
                swallowed()
        if not parvo:                        # crash channel (pain + episodes + edge state) is thin-owned
            self._crashed_now = bool(crashed)
            self._prev_crash_kinds = int(crash_kinds) if crashed else 0
            # ⊙ тело — из закона источника, не из рук зовущего; источник без тела (настольная пара глаз без
            #   отолитов и каналов) тела не даёт — и тогда нагрузка не чувствуется, а не «нагрузка ноль»
            if depth_law and "g_lat" in depth_law:
                self._feel_load(float(depth_law["g_lat"]), float(depth_law["g_lon"]))
                self._cerebellum.feel_lateral(float(depth_law["g_lat"]), bool(crashed))
                if "steer" in depth_law and self._video_stream is not None:    # пара «применённый руль → поворот»
                    self._cerebellum.learn_turn(float(depth_law["steer"]), float(self._video_stream.body.v),
                                                float(depth_law["yaw_rate"]), float(dt), bool(crashed))
                self._feel_gravity(pitch=float(depth_law["seat_pitch"]), roll=float(depth_law["roll"]),
                                   g_lon=float(depth_law["g_lon"]), g_lat=float(depth_law["g_lat"]),
                                   yaw_rate=float(depth_law["yaw_rate"]), fov_deg=float(depth_law["fov_deg"]))
            # ⊙⊙ ПОЛОТНО ПОД КОЛЁСАМИ — УРОВЕНЬ, и живёт он тут, а не в маске ударов. Съезд и возврат
            # суть ДВА ПЕРЕХОДА одного уровня; наказание за состояние их не различает вовсе — оно
            # бьёт одинаково и на первом кадре в траве, и на трёхсотом, и потому не говорит, какое
            # действие помогает. Переход же есть следствие АКТА, и его можно прожить.
            _off = bool(offroad)
            self._offroad_entered = _off and not bool(self._offroad)
            self._offroad = _off
            if self._offroad_entered:        # тот же примитив эпизода, что у ударов — но по переходу; в ядро — его потоком
                self._incidents.append("за рулём: вылетел с дороги")
        if focus is not None:                # a click = a SACCADE: hold the gaze there ~8 frames, then the
            try:                             # saliency map resumes choosing the most interesting point
                vs._focus_point = (float(focus[0]), float(focus[1])) if focus else None
                vs._focus_age = 8 if focus else 0
            except Exception:
                swallowed()
        # ⊙ ТЕЛО ЕДЕТ В ТРАКТ СВОИМ ЗАКОНОМ: перегрузка и рыскание лежат в `depth_law` рядом с
        # позой глаза, потому что все они суть факты ЭТОГО МИГА. Второго имени у них не заводится.
        trace = vs.feed_frame(frame, frame_right=frame_right,
                              depth_law=depth_law, dt=dt, parvo=parvo,
                              frame_wide=frame_wide)
        if trace.get("thin"):             # тонкий ход: показа нет (иерархия, маски, мозаика —
            self._applied_act = ((float(depth_law["steer"]), float(depth_law["throttle"]))
                                 if depth_law and "steer" in depth_law else None)   # чем вели этот тик (закон источника)
            self._motor_emit(trace, dt)   # виды толстого), сразу к рулю и наружу. ⊙ Толстый ли
            return trace                  # тик, знает ТРАКТ, а не зовущий — он и говорит в следе.
        if parvo:                         # parvo publishes HELD perception state and leaves: no UI
            return trace                  # payload (that feeds the browser-camera HTTP path; FreeRun
            #                               drops the trace) and no motor — the wheel is thin's organ
        # ⊗ 42: `object_fovea`/`object_bbox` в следе — писались каждый кадр, читателя не было (фовею живой читатель берёт
        #   у потока, `_last_fovea`).
        self._motor_emit(trace, dt)
        return trace

    def _pursuit(self, body) -> "tuple[float, float] | None":
        """ТЕЛО ДОГОНЯЕТ ПОЛЕ (роадмап 7 · 6 · 9; Игорь 09-15: «поле уходит вперёд, что позволяет мыслить наперёд, и тело
        подтягивается к мыслям»). Поле помнит путь — файлы мест: позы тела при видах (клетки места), — и тело едет по
        ЗНАКОМОМУ ПУТИ ВПЕРЕДИ: среди поз всех ям в пределах досягаемости перед собой берёт точку пути в упреждении
        (три высоты глаза ⊕ секунда своего хода). Руль — угол на неё в единице тела (полный руль — поворот радиусом в
        высоту глаза); педаль — кривизна пути впереди против прожитого без удара бокового броска. «Когда» поворачивать
        даёт карта, не зрение. Без знакомого пути впереди (карты ещё нет, тело перед своим же следом) руля нет —
        блуждание, разведка.
        ⊗ 09-15, третий живой прогон: цель бралась у «что впереди» (шаг по `W_asym` от нынешнего места) — живьём оно
          называет следующее место верно раз из четырёх (⑦ 25% · 10%), и путь чужого места лежал позади или в стороне:
          свой руль — behind 3497 · ok 87 тиков из 4000. Ряд мест — чтение ожидания и ⑦, а руль ведёт геометрия пути."""
        import numpy as _np
        vs = self._video_stream
        self._pursuit_why = "no_body" if body is None or vs is None or vs._depth_law is None or self._cerebellum is None else ""   # путь впереди знаком и между местами
        if self._pursuit_why:
            return None
        pf = self._places_core()
        P = pf.pose
        P = P[_np.isfinite(P).all(axis=1)] if P.shape[0] else P
        if P.shape[0] == 0:
            self._pursuit_why = "no_path"
            return None
        eye_h = float(vs._depth_law["eye_h"])
        c, s = _np.cos(float(body.heading)), _np.sin(float(body.heading))
        dx, dy = P[:, 0] - float(body.x), P[:, 1] - float(body.y)
        along = dx * c + dy * s                       # вперёд по курсу тела
        across = -dx * s + dy * c                     # вправо по курсу (мир левосторонний: правый поворот — across > 0, руль > 0)
        d = _np.hypot(dx, dy)
        reach = 3.0 * eye_h + max(0.0, float(body.v)) * 1.0      # упреждение: три высоты глаза ⊕ секунда своего хода
        cand = _np.flatnonzero((along > 0.0) & (d <= 3.0 * reach))
        if cand.size == 0:
            self._pursuit_why = "behind"
            return None                               # знакомого пути впереди нет — разведка
        i = int(cand[_np.argmin(_np.abs(d[cand] - reach))])
        beta = float(_np.arctan2(across[i], along[i]))
        kappa_near = 2.0 * _np.sin(beta) / max(float(d[i]), eye_h)                 # кривизна к точке упреждения
        # ⊙ руль — через усиление мозжечка (κ/g, выучено на своих актах и на руках водителя); пока усиления нет —
        #   геометрическая единица тела: полный руль — радиус в высоту глаза
        steer = self._cerebellum.steer_for(kappa_near,
                                           float(_np.clip(2.0 * eye_h * _np.sin(beta) / max(float(d[i]), eye_h), -1.0, 1.0)))
        # ⊙ ПЕДАЛЬ — КРИВИЗНА ПУТИ ВПЕРЕДИ ПРОТИВ ПРОЖИТОГО БОКОВОГО БРОСКА (второй живой прогон: полный ход в поворот
        #   при мягком руле — 20 ударов в минуту, как у блуждания). Дальняя точка пути (2.5 упреждения) даёт кривизну
        #   κ = 2·sin β / d; скорость, при которой бросок κ·v² не превысит прожитого без удара, — предел тела; пока тело
        #   ничего не прожило — полхода. Единицы — закон источника (`v_design`, м/с; `g_lat`, м/с²).
        j = int(cand[_np.argmin(_np.abs(d[cand] - 2.5 * reach))])
        kappa = max(abs(2.0 * _np.sin(beta) / max(float(d[i]), eye_h)),
                    abs(2.0 * _np.sin(float(_np.arctan2(across[j], along[j]))) / max(float(d[j]), eye_h)))
        v_design = float(vs._depth_law["v_design"])
        lat = self._cerebellum.lateral_limit()
        v_max = float(_np.sqrt(lat / max(kappa, 1e-6))) if lat is not None else 0.5 * v_design
        target_v = min(v_design, v_max)
        throttle = float(_np.clip(2.0 * target_v / v_design - 1.0, -1.0, 1.0))
        self._pursuit_why = "ok"
        self._pursuit_geo = (round(float(d[i]), 2), round(float(_np.degrees(beta)), 1), round(float(kappa), 4),
                             round(float(body.v), 2), round(float(v_max), 2))       # прибор судьи: что видел руль
        return steer, throttle

    def _habit(self) -> "tuple[float, float] | None":
        """ПРИВЫЧКА РУЛЯ ИЗ КОРЫ (40 · 6; Игорь 09-15: «автопилотом обучить субстрат — он будет видеть, как рулить»): кора
        сцепляет слот веры (место ⊕ что держится) ⊕ вестибуляр ⊕ тело с ПРИМЕНЁННЫМ актом (руки водителя под автопилотом,
        своя команда при своём руле); достройка моторного слота по присутствующим слотам — «здесь крутили так». Засчитывается,
        когда уверенность достройки выступает над своей историей; зажим `Z` её глушит (4-й критерий)."""
        import numpy as _np
        from adapters.phase_motor import MOTOR_CHANNELS
        cr = self.substrate.cortical_resonator
        s, e = self.CORTICAL_MOTOR_SLOTS
        ph, conf = cr.complete(s, e)
        si, ti = MOTOR_CHANNELS.index("steer"), MOTOR_CHANNELS.index("throttle")
        if not cr.completion_bar("motor", float(min(conf[si], conf[ti]))):
            return None
        return float(_np.clip(float(ph[si]) / _np.pi - 1.0, -1.0, 1.0)), float(_np.clip(float(ph[ti]) / _np.pi - 1.0, -1.0, 1.0))

    def _motor_emit(self, trace, dt) -> None:
        """РУЛЬ — ТЕЛО ДОГОНЯЕТ ПОЛЕ (`_pursuit`: знакомый путь впереди), без пути — ПРИВЫЧКА КОРЫ (`_habit`: как здесь
        крутили), без привычки — блуждание Орнштейна-Уленбека (разведка), энергия правит лишь его размахом. В моторный слот
        коры ложится ПРИМЕНЁННЫЙ акт (`_applied_act`, чем вели машину этот тик — под автопилотом это руки водителя, и
        кора учится у него), а не выданная команда; своя команда ждёт исхода (`_pending_motor_entry` → felt agency)."""
        import numpy as _np
        vs = self._video_stream
        act = self._pursuit(vs.body if vs is not None else None)
        if act is None:
            act = self._habit()
            if act is not None:
                self._pursuit_why = "habit"
        if act is not None:
            steer, throttle = act
            self._motor_steer, self._motor_throttle = steer, throttle     # блуждание продолжится с места, где руль отпустили
        else:
            energy = float(self.substrate.energy)
            _rel = float(_np.clip((float(dt) if dt else 0.18) / 0.18, 0.25, 8.0))
            amp = 0.45 * max(0.3, energy)                   # foray wide enough to actually TRY the wheel (±0.6
            _a, _b = 0.40 ** _rel, 0.85 ** _rel
            self._motor_steer = self._motor_steer * _a + _np.random.normal(0.0, 0.024 * _np.sqrt(_rel))
            self._motor_throttle = self._motor_throttle * _b + _np.random.normal(0.0, amp * _np.sqrt(_rel))
            steer = self._motor_steer = float(_np.clip(self._motor_steer, -1.0, 1.0))
            throttle = self._motor_throttle = float(_np.clip(self._motor_throttle, -1.0, 1.0))
        felt = self._applied_act if self._applied_act is not None else (steer, throttle)
        self._feel_act(steer=felt[0], throttle=felt[1])
        trace["motor"] = {"steer": round(steer, 3), "throttle": round(throttle, 3), "pursuit": act is not None,
                          "why": self._pursuit_why, "geo": self._pursuit_geo if self._pursuit_why == "ok" else None}
        self._pending_motor_entry = _MotorAct(self.loop.ts, [steer, throttle])

    def _mark_speaking(self, duration_s: float) -> None:
        """baddle started speaking — Piper playback of ~duration_s. Gate the mic for
        that long plus a reverb tail so it never hears its own voice (echo)."""
        import time
        self._speaking_until = time.time() + max(0.0, float(duration_s)) + 0.6

    def _is_speaking(self) -> bool:
        """Is baddle's own voice currently sounding (so mic input would be echo)?"""
        import time
        return time.time() < float(self._speaking_until)

    def _is_own_voice(self, wf) -> bool:
        """Is this baddle's OWN voice — so it shouldn't REACT as if a person spoke
        («это я»)? Efference copy — it knows when IT is speaking (it triggered Piper,
        plus a reverb tail) — is the reliable real-time signal. The learned voice
        portrait (`_own_voice_sig`, built from Piper output) is the backstop for an echo
        that lingers past the tail. Biological: the brain hears its own voice but knows
        it's self — it doesn't mute the ear, it just doesn't answer itself."""
        if self._is_speaking():                  # efference: I'm speaking right now
            return True
        own = self._own_voice_sig
        if own is not None and float(self._own_voice_n) > 5:
            import numpy as _np
            try:
                from core.voice_identity import is_voiced, voice_features, voice_proximity
                w = _np.asarray(wf, dtype=float)
                if is_voiced(w) and voice_proximity(
                        own, voice_features(self._cortical_audio_adapter, w)) > 0.94:
                    return True                  # near-identical to my own voice = echo
            except Exception:
                swallowed()
        return False

    def _note_own_voice(self, wf) -> None:
        """Build baddle's portrait of its OWN voice — accumulate the LTAS of its Piper
        output so it can recognise itself («строишь свой портрет голоса и игнорируешь
        его»). Same signature the identity channel uses, kept separately."""
        import numpy as _np
        try:
            from core.voice_identity import is_voiced, update_signature, voice_features
            wf = _np.asarray(wf, dtype=float)
            if not is_voiced(wf):
                return
            feat = voice_features(self._cortical_audio_adapter, wf)
            sig, n = update_signature(
                self._own_voice_sig if self._own_voice_sig is not None else _np.array([]),
                float(self._own_voice_n), feat)
            self._own_voice_sig, self._own_voice_n = sig, n
        except Exception:
            swallowed()

    @property
    def hearing(self):
        """Ухо (`process/hearing`): слова своим резонансом, vosk — учитель, который отмирает. Есть с рождения
        (`Runtime.__init__`): текст читается им, рот учит его."""
        return self._hearing

    def _hear_voice(self, wf) -> None:
        """Speaker identity from a heard VOICE — «whose voice is this?», the heard twin
        of the typing-hand channel (core/voice_identity). Voice rides the SAME identity
        profiles as the hand: a profile = a person (hand ⊕ voice). A heard voice
        accumulates that person's LTAS signature and reads proximity — mirroring the
        text channel: a recognised voice (свой) warms the mood like a familiar sound, a
        stranger (чужой) raises form-surprise/unease. Gated to actual voiced speech
        (a whistle/noise is a sound_memory episode, not a person). Silent on
        non-voice / failure — the tick chain must not break."""
        import numpy as _np
        try:
            from core.voice_identity import (
                is_voiced, update_signature, voice_features, voice_proximity,
            )
            wf = _np.asarray(wf, dtype=float)
            if not is_voiced(wf):
                return
            feat = voice_features(self._cortical_audio_adapter, wf)
            profs = self._identity_profiles
            # (Own voice never reaches here: feed_audio only calls _hear_voice for a
            # real OTHER — `react=not is_self` — so a self-echo is recognised as «это я»
            # upstream, not stored as a person.)
            # Whose voice: the nearest KNOWN voice, else the active hand, else the first
            # voice births a person (cold-start — nothing to recognise yet).
            known = [(i, p) for i, p in enumerate(profs) if p["voice_n"] > 0]
            if known:
                idx = max(known, key=lambda ip: voice_proximity(ip[1]["voice_sig"], feat))[0]
            elif self._active_profile is not None and self._active_profile < len(profs):
                idx = self._active_profile
            elif profs:
                idx = 0
            else:
                profs.append({"voice_sig": feat.copy(), "voice_n": 1.0})
                self._active_profile = 0
                self._last_voice_identity = {       # first voice — nothing to recognise yet
                    "familiar": False, "stranger": False, "proximity": 0.0,
                    "profile": 0, "n": 1, "cold": True}
                return                              # no event — cold birth isn't news
            p = profs[idx]
            had = p["voice_n"] > 0
            prox = voice_proximity(p["voice_sig"], feat)   # read before write
            sig, n = update_signature(p["voice_sig"], p["voice_n"], feat)
            p["voice_sig"], p["voice_n"] = sig, n
            # Mirror the text identity: EMA of voice-surprise (1−proximity). Below the
            # familiar bar = свой, above the stranger bar = чужой; needs a little
            # exposure first (voice_n) so a cold profile isn't judged on one clip.
            vs = max(0.0, 1.0 - prox)
            ua = self._identity_unfam_alpha
            self._voice_unfamiliarity = (
                ua * self._voice_unfamiliarity + (1.0 - ua) * vs) if had else vs
            mature = p["voice_n"] > 3
            familiar = bool(mature and self._voice_unfamiliarity < self._voice_familiar_threshold)
            stranger = bool(mature and self._voice_unfamiliarity > self._voice_stranger_threshold)
            # Felt, gentle: свой → warmth (recognition, like a fond familiar sound);
            # чужой → mild NE arousal (unease), the same currency the text stranger uses.
            if familiar:
                self.loop._pending_felt_valence = float(
                    self.loop._pending_felt_valence or 0.0) + 0.12 * prox
            elif stranger:
                from core.appraisal import arousal_offsets
                ne, _ach = arousal_offsets(0.3)
                stA = self.loop.state
                stA.chem[2] = float(_np.clip(stA.chem[2] + ne, 0.05, 1.45))
            self._active_profile = idx
            self._last_voice_identity = {
                "familiar": familiar, "stranger": stranger,
                "proximity": round(float(prox), 3),
                "profile": int(idx), "n": int(p["voice_n"]),
            }
            # Only a recognition (свой) or a stranger (чужой) is news — the warm-up /
            # uncertain stream stays out of the event log (the telemetry-churn lesson).
            if familiar or stranger:
                self._emit_event("voice_identity", dict(self._last_voice_identity))
        except Exception:
            swallowed()

    # ── Perception of committed input — cortical slots, tone coupling,
    # form fluency, precision-weighted surprise, directional appraisal
    # (moved verbatim from the Runtime god-object, mechanical) ──

    def _set_cortical_input_slot(
        self, start: int, end: int, phases: "np.ndarray",
        gain: "np.ndarray | None" = None,
    ) -> None:
        """Write phases (length end-start) к cortical channel slots [start, end).

        Out-of-range slots clipped; wrong-length input zero-padded или truncated.
        Adapters call this between ticks to drive cortical resonator inputs.

        `gain` — optional per-channel drive strength (the r of the θ⊕r input: the
        sensory ENVELOPE |c|, e.g. vision/chroma saturation). Written to the parallel
        _cortical_gain slot so a near-dead channel drives the resonator weakly (see
        CorticalResonator.step). None → the slot's gain is left as-is (a pure phase
        channel keeps its ones default — no zero-clobber, exactly like the phases).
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
        if gain is not None:
            garr = _np.asarray(gain, dtype=float).flatten()
            gn = min(garr.shape[0], slot_len)
            self._cortical_gain[start:start + gn] = garr[:gn]   # r rides beside θ; unset tail persists

    def _feel_gravity(self, pitch: float = 0.0, roll: float = 0.0, g_lon: float = 0.0, g_lat: float = 0.0,
                      yaw_rate: float = 0.0, fov_deg: float = 90.0) -> None:
        """ВЕСТИБУЛЯРНЫЙ ВХОД В ПОЛЕ — из того же закона тела, каким уже приезжает поза глаза.

        ⊗⊗⊗⊗ ВЕЛИЧИНА БЫЛА, СЛОТА НЕ БЫЛО. `g_lat`/`g_lon`/`yaw_rate` — живой гироскоп и
        акселерометр — доходили до `_feel_load`, то есть до ТОНУСА (грани дискомфорта) и до репера
        маршрута; тангаж с креном не доходили никуда, кроме сдвига горизонта. Субстрат чувствовал
        перегрузку как НАГРУЗКУ и не имел её как НАПРАВЛЕНИЕ — а «пол» есть отношение между
        направлением тяги и тем, куда смотрят клетки. Отношения без обоих концов не бывает.

        ⊙ Подъём взгляда берётся из СОБСТВЕННОГО акта (`gaze_y`), а не из картинки: вектор кладётся
        в координаты сетчатки, и его меридиан становится сравним с меридианом спиц (`adapters/eye`).
        Оттого «низ» и «клетки, смотрящие вниз» оказываются в одном алфавите."""
        from adapters.vestibular import encode as _vest
        _half = 0.5 * float(fov_deg) * 3.14159265 / 180.0
        _elev = float(self._motor_acts["gaze_y"]) * _half
        ph, gn = _vest(pitch=float(pitch), roll=float(roll), elev=_elev,
                       accel_fwd=float(g_lon), accel_lat=float(g_lat), turn=float(yaw_rate))
        self._set_cortical_input_slot(*self.CORTICAL_VESTIBULAR_SLOTS, ph, gain=gn)

    def _feel_act(self, **acts) -> None:
        """СОБСТВЕННЫЙ АКТ В ПОЛЕ — по ИМЕНИ степени свободы, а не по месту в списке.

        Моторный слот пишется из ОДНОГО вектора состояния, а органы обновляют в нём каждый свою
        часть: руль и педаль — этаж вождения, взгляд · сведение · аккомодация — глаз. Пока вектор
        собирался позиционно, всякая новая степень свободы требовала правки каждого вызова, и акт,
        который СОВЕРШАЛСЯ, но не попадал в свою позицию, субстратом не чувствовался — тот же класс,
        что мёртвый провод, только со стороны выхода (`MOTOR_CHANNELS` — единственный источник
        истины о степенях свободы, и теперь адресация идёт по нему же).
        """
        import numpy as _np
        from adapters.phase_motor import MOTOR_CHANNELS
        st = self._motor_acts
        for k, v in acts.items():
            if k in st:
                st[k] = float(_np.clip(float(v), -1.0, 1.0))
        self._set_cortical_input_slot(
            *self.CORTICAL_MOTOR_SLOTS,
            self._cortical_motor_adapter.encode([st[c] for c in MOTOR_CHANNELS]))

        # …and READ it, word by word. The turn above is judged whole — one number for the message —
        # but a sentence is met by a reader running ahead of it, and an odd word planted mid-sentence
        # should jolt EXACTLY THERE, even when the message is otherwise on a familiar subject. This
        # reads the substrate's own word-order model forward (which nothing did) and reports the
        # stumble; the arousal is the substrate's own, so a familiar sentence costs it nothing.

    def ingest_book(self, text: str, source: str = "book", max_sentences: int = 500) -> int:
        """Книга входит тем же путём, что реплика: слово — узел, порядок — ребро, точка — разрыв
        (`process.chat.read_into_field`). Возвращает число прочитанных предложений."""
        from process.chat import read_into_field
        return int(read_into_field(self, text, source=source, max_sentences=max_sentences)["sentences"])

    def _appraise_and_apply(
        self, surprise: float, novelty: float = 0.0, novelty_optimum: float = 1.0,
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
        # PLASTICITY-GATE (Igor 2026-07-22, три-фактор: след = неудобство × пластичность). A TONIC
        # discomfort load, on its own, leaves no scar — it lifts when the force lifts (chunk 1). But a
        # load bound to a SURPRISING outcome (a hard corner that ended in a crash, not one merely
        # driven through) leaves a STAMP: the surprise IS the plasticity modulator, so the felt-
        # evidence deepens by surprise × load. An equally hard corner with no surprise (s≈0) writes
        # nothing extra — that difference is «всплеск, который ПРИВЁЛ к чему-то». One gate for every
        # grain (vestibular, pressure, …), not per-grain; the tonic vector already carries the load.
        _disc = self.loop._disc_sources
        if _disc and s > 1e-3:
            self.loop._pending_felt_valence = float(self.loop._pending_felt_valence or 0.0) - s * max(_disc.values())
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
        return {
            "arousal": round(float(ne), 4),
            "novelty": round(float(novelty), 4),
            "info_gain": round(float(gain), 4),
            "da_novelty": round(float(da), 4),
            "delta_f": round(float(f1 - f0), 4),
            "valence": round(float(valence), 4),
        }

    # Discomfort organ — one TONIC vector, many grains (Igor 2026-07-22). Each source keeps its own
    # SLOW gomeostatic rest-scale: units differ (G in world-u, pressure ∈[0,1], nearness in depth-
    # spreads), so «избыток» is judged per-source against the body's typical load there — not
    # absolutely, and not against a fast window that would habituate a sustained load away in seconds.
    _DISC_ADAPT = 0.003      # per-source rest-scale adaptation per loaded frame — minutes, not seconds

    def _feel(self, source: str, raw: float) -> None:
        """One grain of bodily load → the shared tonic discomfort vector. Its contribution is the
        excess of `raw` over this source's own slow rest-scale; main_loop takes the MAX across grains
        as the current load and biases aux[0] (the felt tone) down by it — held while the force acts,
        relaxed when it lifts. Rest / an ordinary ride sits at or under the scale → 0. This is the
        organ; the grains (vestibular…) just hand it a raw magnitude."""
        raw = float(raw)
        scales = self._disc_scales
        scale = scales.get(source)
        if scale is None:
            scale = max(raw, 1e-6)                            # первая проба этой грани — её и берём шкалой
        if raw > 0.3 * scale:                                # adapt only while LOADED — rest doesn't count
            scale = scale + (raw - scale) * self._DISC_ADAPT
        scales[source] = scale
        self.loop._disc_sources[source] = float(min(1.0, max(0.0, (raw - scale) / scale)))   # excess over the typical ride ∈ [0,1]

    def _feel_load(self, g_lat: float, g_lon: float) -> None:
        """VESTIBULAR grains (Igor 2026-07-21) — the specific force the eye can't see, and there are
        TWO of them because they are consequences of DIFFERENT acts: lateral (a corner's sideways
        throw, yaw_rate·speed) answers the WHEEL, longitudinal (Δspeed/dt) answers the PEDAL.
        CARLA feeds them from its IMU; a record from its poses.

        ⊗⊗⊗⊗ THEY USED TO ARRIVE AS ONE NUMBER — `hypot(g_lat, g_lon)` — so «thrown sideways in a
        bend» and «pressed into the seat under power» were literally indistinguishable to the
        substrate, and every consequence of steering was summed with every consequence of the pedal
        before anything could read either. Igor 08-05: «моторный слот нажатия на педаль и руление —
        это непрямое действие с обратной связью». The feedback was arriving and was destroyed in the
        first line that touched it. Nothing needed building: the discomfort organ is grain-wise BY
        DESIGN — each source carries its own slow rest-scale precisely because units and typical
        loads differ — so splitting is using the organ as written, not adding a mechanism.
        ⊙ Measured the same day: `corr(throttle, g_lon) = +0.708` while the visual zoom the outcome
        is currently inferred from gives −0.301. The body knows the world's answer to the pedal, and
        knows it better than sight.
        ⊙ The magnitude is NOT lost: the organ takes the MAX across grains, so a load on either axis
        raises the tone exactly as before — what changes is that they can now be told apart."""
        self._feel("vest_lat", abs(float(g_lat)))    # the WHEEL's answer — cornering load
        self._feel("vest_lon", abs(float(g_lon)))    # the PEDAL's answer — surge and shove


def _engine_tone(speed_frac: float, dur: float = 0.25, sr: int = 22050) -> "np.ndarray":
    """Звук своего мотора: гудение, чья высота (90→150 Гц) и тембр (резонанс 350→1600 Гц) растут со
    скоростью, — один спектральный пик едет по каналам улитки монотонно, так скорость слышна как
    ПОРЯДОК (мерено 07-12 на формантном рендере: Спирмен +0.98 скорость↔расстояние в улитке). Нагрузка
    нарочно не кодируется — она в моторном слоте; звук несёт скорость."""
    import numpy as _np
    s = float(_np.clip(speed_frac, 0.0, 1.0))
    f0 = 90.0 + 60.0 * s
    f1 = 350.0 + 1250.0 * s
    n = max(4, int(dur * sr))
    t = _np.arange(n) / float(sr)
    wave = _np.zeros(n)
    k = 1
    while k * f0 < sr / 2.0 and k <= 60:
        f = k * f0
        a = (1.0 / k) / (1.0 + ((f - f1) / (0.5 * f1)) ** 2)      # гармоники под одним резонансом
        wave += a * _np.sin(2 * _np.pi * f * t)
        k += 1
    edge = max(1, int(0.03 * sr))                                  # мягкие фронты — нота, не щелчок
    env = _np.ones(n)
    env[:edge] = _np.linspace(0.0, 1.0, edge)
    env[-edge:] = _np.linspace(1.0, 0.0, edge)
    wave *= env
    peak = float(_np.max(_np.abs(wave))) or 1.0
    return (0.5 * wave / peak).astype(_np.float32)
