"""Sensor input adapters (live text, heard audio, HRV) + book ingestion -
input-family methods extracted from the Runtime god-object (SensorsMixin)."""
from __future__ import annotations
from utils.swallow import swallowed

# BODY-LAG prior (s) — the actuator's command→turn dead time before the substrate has LIVED
# enough to measure its own (see _sense_body_lag): read-advance = half the cascade's group
# delay (a command re-issued every tick acts over its dead time, not its full settle). The
# sandbox body: wheel 1/3.3 + yaw 1/4.5 ≈ 0.52s group delay → 0.26. A different body (CARLA)
# measures its own and this prior retires.
_TAU_ACT_PRIOR = 0.26

# VIGOR — the window over which the substrate reads its own take. Not a tuning constant but the
# organ's PLACE ON THE TEMPO LADDER (docs/principles.md): a regulator cannot judge «how it is
# going» faster than outcomes accumulate, and a tone that follows every act is not a tone. WINDOW
# ≈ 400 acts ≈ 35 s ≈ a lap and a half — «how it has been going for me here»; the sharp reaction
# to a particular hazard is not its job (the field's licence does that, within one frame).
# MIN is just enough acts to have an opinion at all — below it the pedal is left to the field.
_VIGOR_MIN = 25
_VIGOR_SLOW = 400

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


class SensorsMixin:
    def feed_live_text(self, buffer: str) -> dict:
        """Live-typing presence signal — flag + activity mark only.

        In the phonemic-channel layout the cortical input is written ONLY on
        commit (Enter): substrate hears the message as a single audio-like
        event, the way ears do, not letter-by-letter. Live typing still
        registers PRESENCE — typing cadence flows separately into body[2] via
        the typing_phase adapter (POST /api/sensor/keystroke). Backspace / edits
        don't have to self-correct anymore because nothing is being written
        к cortical slots from the buffer.
        """
        text = (buffer or "").strip()
        if not text:
            self._live_typing_active = False
            return {"ok": True, "cleared": True}
        self._live_typing_active = True   # a real sound/typing owns the ear (engine sound defers)
        self._mark_user_activity()        # typing = presence (gates DMN + tone)
        return {"ok": True}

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
        - store_memory=True — a whole CLIP is one event; remember it (/api/sensor/audio).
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
        feed = getattr(self, "_radio_feed", None)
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
        tbl = getattr(self, "_engine_phase_table", None)
        if tbl is not None:
            return tbl
        from core.phoneme_synthesizer import engine_tone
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
        if audio_recent or getattr(self, "_live_typing_active", False):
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
        if getattr(self, "_engine_hum_on", False):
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
        _memo = getattr(self, "_eye_frame_memo", None)
        if (_memo is not None and _memo[0] is image and (right is None or _memo[3] is right)
                and (wide is None or _memo[5] is wide)):
            return _memo[1], _memo[2], _memo[4]
        # ⭐⭐⭐⭐⭐ ГЛАЗ ЧИТАЕТ ИСТОЧНИК, А НЕ ОПОРНУЮ СЕТКУ СТАРОЙ СЕТЧАТКИ. Здесь стоял
        # `phase_visual.field` — прореживание кадра до `RETINA_REF_W = 256`, под которое откалиброван
        # ПИКСЕЛЬНЫЙ фронт-энд Ψ. Новому глазу оно не нужно: его сетка размечена в УГЛАХ, а не в
        # пикселях. Ценой было вот что: в ездовом тике `set_retina(1024)` даёт `scale = 4`, и глаз
        # получал **256×144** вместо 1024×576 — вчетверо грубее того мира, на котором его судили ВСЕ
        # гейты (карточки букв прореживание не трогало: оно срабатывает лишь на кадрах шире
        # 0.75·retina_w). Судья и подсудимый жили в разных мирах.
        # ⊙ Мерено на живом скане, дальность фиксации против истины:
        #       полный 1024   периферия 0.514 / 0.45 px   СВЕДЁННОЕ 0.541 / **0.40 px** / 82.2%
        #       четверть 256  периферия 0.306 / 0.84 px   СВЕДЁННОЕ 0.293 / **2.08 px** / 25.6%
        #   — на прореженном источнике сведение не просто слабее, оно ХУЖЕ своей же периферии.
        # ⊙ ШИРОКАЯ КАМЕРА ТЕЛА ДОХОДИТ ДО ГЛАЗА. Поле сетчатки 150° (`FIELD_HALF_DEG`), острая
        # камера даёт 90° — внешние клетки в ней вне кадра и молчали, хотя широкий кадр СУЩЕСТВОВАЛ
        # и ездил мимо в Ψ. Второй сетчатки не заводится: та же сетка, другой источник.
        arr = _np.asarray(image)
        fr = default_eye().frames(arr, None if right is None else _np.asarray(right),
                                  wide=None if wide is None else _np.asarray(wide))
        pre = default_eye().look(fr)
        self._eye_frame_memo = (image, arr, fr, right, pre, wide)
        return arr, fr, pre

    def _visual_features(self, image, gaze=(0.0, 0.0), right=None, wide=None) -> dict:
        """Gabor bank ⊕ chroma computed ONCE → {phases (cortical-slot input), envelope (recognition)}.
        foveate + feed_image share a crop but each recomputed the Gabor pass (≈3× per fixation) — the eye's
        dominant cost; sharing these features cuts it to 1×. Ventral (opt-in): envelope from DINOv2, phases
        still from the magno Gabor. Identical results, no behaviour change — pure de-duplication."""
        import numpy as _np
        # ⊙⊙ ВЫХОД ЗДЕСЬ ФИКСИРОВАН ПО РАЗМЕРУ (огибающая ⊕ фазы слота), значит плотность источника
        # в него не входит: сетчатка размечена в УГЛАХ. Источник подробнее — те же клетки мерят
        # точнее; грубее — те же клетки зажимаются в `_SIGMA_MIN`, и `indep` сам снимает им вес.
        from adapters.eye import default_eye, gaze_px
        # ⊙ КАДР РАСКЛАДЫВАЕТСЯ ПО РАЗУ, ВЗГЛЯДЫ ХОДЯТ ПО НЕМУ ДАРОМ. Скан из трёх фиксаций
        # спрашивает ОДИН кадр трижды, и пирамида от взгляда не зависит — от него зависит только
        # сетка. Мерено: разложение 17.4 мс, каждый следующий взгляд 2.7.
        # ⭐⭐⭐⭐⭐ И ВТОРОЙ ГЛАЗ НАКОНЕЦ ДОХОДИТ ДО ОРГАНА. `Eye.frames` во всём проде звался РОВНО
        # ОДИН РАЗ и ВСЕГДА без правого кадра: биение было `None` по построению, диспаритет —
        # сплошной `nan`, а вергенции нечего было сводить. Пара уходила мимо глаза в Ψ
        # (`_earn_depth` → `video._earned_disparity`), и там же и оставалась. Одиннадцать чтений
        # глубины у нового органа были ненаблюдаемы не потому, что слабы, а потому, что провод
        # отрезан — тот же класс, что ловили 08-24 на σ канала.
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
        # ⭐⭐⭐⭐⭐ В КОРУ ИДЁТ СТОЯЧЕЕ ПОЛЕ, А НЕ ОДИН ВЗГЛЯД. `Sight` считался заново на каждом
        # кадре и не помнил ничего: узнавание выводилось заново, дальность не копилась, места как
        # состояния не было. `adapters/inner_eye` держит моды МЕЖДУ кадрами и переносит их на угол
        # Δ — собственная саккада и ход мира входят одним каналом, потому что СЕТЧАТКЕ ОНИ
        # НЕРАЗЛИЧИМЫ («может не быть собственного акта, ты просто едешь в поезде», Игорь 08-29).
        # ⊙ Δ здесь ОБЪЯВЛЕН: между фиксациями глаз повернулся сам, и это эфферентная копия. Не
        #   объявлен — поле читает сдвиг из биения во времени само.
        # ⊙ Мерено судьёй дома (`drive_born_probe`, 300 кадров записи): вид со стоячего поля
        #   R² **0.8405** против **0.8351** у одного взгляда — тем же `slot_phases` той же ширины.
        _inner = getattr(self, "_inner_eye", None)
        if _inner is None:
            from adapters.inner_eye import InnerEye
            _inner = self._inner_eye = InnerEye()
        _prev_g = getattr(self, "_inner_gaze", None)
        _now_g = (float(sight.gaze[0]), float(sight.gaze[1]))
        _inner.step(sight, d_gaze=(None if _prev_g is None
                                   else (_now_g[0] - _prev_g[0], _now_g[1] - _prev_g[1])))
        self._inner_gaze = _now_g
        phases, vis_gain = _inner.slot()   # r of θ⊕r: |c|/max — a near-dead orientation → ~0
        chroma_ph, chroma_gain = sight.chroma_slot

        def _u(v):
            n = float(_np.linalg.norm(v))
            return v / n if n > 1e-9 else v
        # ⭐⭐⭐ ЭФФЕРЕНТНАЯ КОПИЯ КАК ПРЕДСКАЗАНИЕ, А НЕ КАК ПОДАВЛЕНИЕ. Чтобы знать следствие
        # своей саккады, надо посмотреть на ПРОШЛЫЙ кадр НОВЫМ взглядом: для неподвижного мира это
        # предсказание ТОЧНО и не требует ни модели, ни обучения — только своей же геометрии.
        # Остаток против настоящего кадра есть ровно то, чем стои́т удивляться: «что изменилось в
        # мире, пока я двигал глазами».
        # ⊙ Мерено (180 саккад на живых кадрах, близость слота): застывший мир **1.0000 ±0.000**,
        # живой 0.9795 ⇒ остаток 0.0205. Прежний предиктор — прошлый слот КАК ЕСТЬ — даёт 0.8940 в
        # ОБОИХ случаях, то есть не различает «я двинулся» и «мир изменился» ВОВСЕ. Оттого и
        # понадобился выключатель `_saccading`, глушивший канал на время скана.
        _prev = getattr(self, "_eye_prev_look", None)
        expect = None
        if _prev is not None and _prev[0] is not _fr:
            expect = default_eye().look(_prev[0], gaze=gaze_px(
                gaze[0] * arr.shape[1] * 0.5, gaze[1] * arr.shape[0] * 0.5, arr.shape)).slot[0]
        self._eye_prev_look = (_fr, tuple(gaze))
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
        _sc = _np.nan
        if sight.beat is not None:
            _dall = _np.asarray(sight.disparity, dtype=float)
            _ok = _np.isfinite(_dall) & (_dall >= 1.0)
            if _ok.any():
                _sc = float(_np.median(_dall[_ok]))
        # ⊙ И СОБСТВЕННЫЙ МАСШТАБ ФОВЕАЛЬНОЙ ПОЛОСЫ — σ её клетки в пикселях ЭТОГО источника.
        #   Это единственная величина, которой орган ограничивает свой же диспаритет: однозначность
        #   биения ровно ±σ КЛЕТКИ. Всё, что надо зажать в (0,1), зажимается ЕЮ, а не числом.
        _sg = float(sight.sigma_px[max(0, _BE[1] - 1)]) if _np.size(sight.sigma_px) else 0.0
        out = {"phases": phases, "vis_gain": vis_gain, "expect": expect,
               "chroma": chroma_ph, "chroma_gain": chroma_gain, "gaze": tuple(gaze),
               "verge": sight.verge_norm,
               "depth_px": (None if not _np.isfinite(_fov) else float(_fov)),
               "depth_scene_px": (None if not _np.isfinite(_sc) else float(_sc)),
               "depth_sigma_px": (_sg if _sg > 0.0 else None)}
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
        # ⊙ Слот при этом идёт СО СТОЯЧЕГО и остаётся: «что где вокруг меня» есть ретинотопная
        #   величина, и её уровень — ровно этот.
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

    def see_place(self, image) -> dict:
        """One frame of the view-stream → the place memory. Three things had to be right and each is
        already built (scene_chunk_probe · carla_view_stream_probe):

        · the LAYOUT feature, because a place is its geometry (`_scene_layout`);
        · a window whose aged tail can EXCEED `chunk_min` — the accretion defaults sit exactly on the
          boundary where a one-frame-at-a-time trickle never abstracts anything at all (held saturates
          at 10, capacity 7 leaves a tail of exactly 3 = chunk_min, and a 3-tail cannot cluster);
        · `fray` from the view's OWN rate of change — event segmentation (Zacks): a spike of prediction
          error at a boundary flushes working memory, so held stops carrying frames across a scene cut
          and the chunk formed there stops being a hybrid of two places.

        On a scripted route driven twice this lays 31 views over 341 m and a recognition locates the
        car to a median 1.2 m, 100% within 10 m, against a 69.7 m chance null.
        Returns {view, known, n_views} — `known` is True when this frame deepened a view already laid."""
        import numpy as _np
        from core.belief_core import BeliefCore
        # ⊗ ЗДЕСЬ СТОЯЛ `set_retina(...)` — объявление ширины источника СТАРОМУ БАНКУ. Место читается
        #   `_scene_layout` → `_eye_frame`, то есть ГЛАЗОМ, и банка на этом пути нет ни одного вызова:
        #   объявление было мёртвым с тех пор, как чтение места переехало на глаз.
        bc = getattr(self, "_scene_views", None)
        if bc is None:
            bc = self._scene_views = BeliefCore(n_units=_SCENE_UNITS, seed=_SCENE_SEED)   # its own organ, its own place on the ladder
            self._scene_prev = None
            self._scene_change: list = []
            self._scene_step = 0
            self._scene_last = None                    # the view being held — the walk starts here
            # The RAW layout each view was built from, kept beside the phases because they answer
            # different questions: phases recognise (which place is this), the layout AIMS (where in
            # the field is the thing that makes it that place). `_project` is a random projection —
            # it destroys retinotopy, so «where» cannot be read back out of the phases at all.
            self._scene_look: dict = {}                # view → running-mean layout
        f = self._scene_layout(image)
        if f.size == 0 or not _np.any(f):
            return {"view": None, "known": False, "n_views": len(bc._durable_chunks)}
        # ⊙⊙⊙ A PLACE IS WHAT STANDS OUT, NOT WHAT IS THERE (Igor 07-25: «объекты человек распознаёт в
        # отрыве от остального — оно в фокусе, остальное подавлено»). Adding similar waves REINFORCES
        # what they share and cancels what tells them apart, so a code that is «the whole view» is
        # dominated by the road every view has in common: measured, «I am here again» resonates 0.954
        # and «this is the next stretch» 0.857 — everything alike at the third decimal, and the merge
        # bar (0.957) sat ABOVE a genuine revisit. Suppressing the habitual surround leaves the same
        # WINNER (the revisit ranks first on 81% of stretches either way) but TRIPLES the margin it
        # wins by: 0.751 against 0.447. Only then can «same or new» be decided at all.
        # ⊙ The surround is the stream's own running average — the same «weather a corner stands out
        # against» the object half already keeps (`_obj_weather`), at the same rate, on the place half.
        # ⊘ NOT a phase shift: subtracting a constant from both sides leaves cos(θi−θj) untouched —
        # measured as a no-op. Suppression has to happen in the FEATURE, before the projection.
        # ⊙⊙ HOW LONG THE SURROUND REMEMBERS IS A REAL TRADE, and it was measured both ways. A memory
        # of ~50 looks (this rate) subtracts the stretch just behind, so the code says «what is
        # different HERE AND NOW» — the most predictive thing the map has (one step ahead: 55%), and
        # it is DIRECTIONAL: the same route driven backwards lays 13 new places. Slowed to about one
        # traverse of the world (~200 looks) the reverse drive lays only 7, but prediction collapses
        # to 19%: the residual stops being about here.
        # ⊙ Kept fast, and the direction-dependence is not treated as the defect it looks like — on a
        # LINEAR TRACK a rodent's place fields are directional too (they fire one way along it and
        # become non-directional only in open space). A road is a track. What a place must not depend
        # on is WHICH LOOKS happened to be in the window, and that is what the event boundary fixes.
        w = getattr(self, "_scene_weather", None)
        self._scene_weather = f.copy() if w is None else 0.98 * w + 0.02 * f
        f_focus = f - self._scene_weather
        # ⊙ …и наружу: ЭТО И ЕСТЬ НОСИТЕЛЬ «ГДЕ Я». Код сцены-картинки (PPA-природа: «место есть его
        # геометрия»), остаток против привычного окружения. Мерено — он один локализует ЛУЧШЕ, чем
        # вместе с профилями вещей (0.4 м против 0.8) — обе те опоры снесены 08-31.
        self._scene_focus = f_focus
        # how UNUSUAL this jump is against the stream's own spread — substrate-relative, no threshold
        d = 0.0
        if self._scene_prev is not None:
            a = self._scene_prev / (_np.linalg.norm(self._scene_prev) + 1e-9)
            b = f / (_np.linalg.norm(f) + 1e-9)
            d = 1.0 - float(a @ b)
        self._scene_prev = f
        fray = 1.0
        if len(self._scene_change) >= 5:
            m, s = float(_np.mean(self._scene_change)), float(_np.std(self._scene_change)) or 1e-9
            fray = 1.0 + max(0.0, (d - m) / s)
        self._scene_change.append(d)
        if len(self._scene_change) > 200:
            self._scene_change.pop(0)
        # …and the same change accrues toward the STRETCH boundary — every look, not only the ones
        # that happened to change the place, or the road turns over four times slower than it does.
        self._stretch_accum = float(getattr(self, "_stretch_accum", 0.0)) + d
        before = {k: v[1] for k, v in bc._durable_chunks.items()}
        self._scene_step += 1
        bc.accrete_window([(f"v{self._scene_step}", bc._project(f_focus))], fray=fray,
                          capacity=5, chunk_min=3)
        if fray > 2.0:                       # …the world moved on — this place is over, fold it whole
            bc.accrete_window([], fray=1.0, capacity=0, chunk_min=3)
        deepened = [k for k, v in bc._durable_chunks.items()
                    if k in before and v[1] > before[k] + 1e-9]
        fresh = [k for k in bc._durable_chunks if k not in before]
        view = (deepened or fresh or [None])[0]
        # «знакомо» is DEEPENED, never «is it in the store» — every view `_scene_last` can hold is in
        # the store by construction, so the second reading is a word that can never be wrong.
        self._scene_known = bool(deepened)
        # ⊘ THE VIEW-TO-VIEW SUCCESSION IS GONE, one rung up instead. It was «the whole carrier for
        # what is around the corner» and it was carrying the wrong grain: views are near-duplicates of
        # their neighbours by construction (recognised again 79%, confused with the next at 0.86), so
        # the prediction had to be right about something barely distinct. Stretches are recognised
        # 94-100% and stand apart (+0.016 against +0.849), and the next STRETCH is named 100% against
        # 17% by chance where the next view was 55%. Two maps collapse into one.
        if view is not None:
            prev = self._scene_look.get(view)
            self._scene_look[view] = f if prev is None else 0.9 * prev + 0.1 * f
        if view is not None and view != self._scene_last:
            self._scene_last = view
            self._lay_stretch(view, bc)          # …and the rung that carries it: places → STRETCH
        return {"view": view, "known": bool(deepened), "n_views": len(bc._durable_chunks),
                "stretch": getattr(self, "_stretch_last", None)}


    def _lay_stretch(self, view: str, bc) -> None:
        """A STRETCH — the road between one decision and the next, and the rung above a place.

        Igor 07-25: «маршрут это едешь 10 минут, там светофор с заправкой, за ним направо — сукцессия
        остаётся, но это член, растянутый во времени. А всё, что ты увидел внутри чанка, можно
        стереть». Measured before building, on the driven route and in the substrate's own terms (the
        same stretch on another lap, no metres, no ground truth): a VIEW is recognised again 79% of
        the time and is confused with its NEIGHBOUR at 0.45-0.86 — near-duplicates by construction. A
        STRETCH is recognised 94-100% and is nearly ORTHOGONAL to the other stretches (+0.016 against
        +0.849 for its own return). The chain the route needs is not made of views.

        ⊙ Nothing new is built for it: this is the same ladder the text floor already climbs — letters
        fold into a word, words into a sentence; views fold into a place, places into a stretch. Its
        own core, like `_sentence_views`, because a rung is not its own floor's neighbour.

        ⊙⊙ THE BOUNDARY IS HOW MUCH WORLD HAS CHANGED, not a turn angle and not a count. The substrate
        already measures the change between looks (`_scene_change`); a stretch ends when what has
        accumulated since the last boundary stands out against what accumulations usually are — its
        own distribution, no declared angle. That is what makes it work for a walk, a corridor or a
        passenger's window, and not only for a wheel the substrate is holding itself."""
        import numpy as _np
        from core.belief_core import BeliefCore
        segs = getattr(self, "_stretch_views", None)
        if segs is None:
            segs = self._stretch_views = BeliefCore(n_units=_SCENE_UNITS, seed=_SCENE_SEED + 3)
            self._stretch_edges: dict = {}
            self._stretch_last = None
            self._stretch_accum = 0.0
            self._stretch_spans: list = []       # how much change each stretch took — its own extent
        ph = bc._durable_chunks.get(view)
        if ph is None:
            return
        spans = self._stretch_spans
        # …substrate-relative: «enough has changed» is enough against MY OWN stretches, with a prior
        # until a few have been lived (a first stretch cannot be judged against nothing).
        bar = (float(_np.median(spans) + 1.4826 * _np.median(_np.abs(_np.asarray(spans)
                                                                     - _np.median(spans))))
               if len(spans) >= 4 else 0.5)
        segs.accrete_window([(view, _np.asarray(ph[0], dtype=float))],
                            fray=1.0, capacity=64, chunk_min=2)
        if self._stretch_accum >= bar:           # the road turned over — this stretch is done
            before = {k: v[1] for k, v in segs._durable_chunks.items()}
            segs.accrete_window([], fray=1.0, capacity=0, chunk_min=2)
            spans.append(self._stretch_accum)
            if len(spans) > 64:
                spans.pop(0)
            self._stretch_accum = 0.0
            # WHICH stretch this was — deepened if the road came round to one it knows, fresh if it
            # is new. Read the same way a place reads itself; anything else picks an arbitrary
            # durable and the succession fills with edges that were never driven (7 → 17655).
            deep = [k for k, v in segs._durable_chunks.items()
                    if k in before and v[1] > before[k] + 1e-9]
            new = [k for k in segs._durable_chunks if k not in before]
            cur = (deep or new or [None])[0]
            if cur is not None and cur != self._stretch_last:
                if self._stretch_last is not None:
                    e = self._stretch_edges.setdefault(self._stretch_last, {})
                    e[cur] = e.get(cur, 0.0) + 1.0
                self._stretch_last = cur
                # …and WHAT COMES AFTER IT — the strongest lived succession, held so the act can ask
                # «что впереди» without walking the graph every tick. This is the rung the route
                # actually predicts on: named right 100% of the time at one and two steps on the
                # recorded route against 16% random, where the place graph answers 0.000.
                _nx = self._stretch_edges.get(cur) or {}
                self._stretch_expect = max(_nx, key=_nx.get) if _nx else None
                # …and HOW RELIABLY it followed — the same count/total the graph-free read uses. It is
                # what top-down readiness runs on: «жду знакомое → канал не дремлет».
                self._stretch_expect_conf = (max(_nx.values()) / sum(_nx.values())) if _nx else 0.0


            # ⊗ Не пере-пробовать (мерено 07-29): граница перегона пятью правилами · медленный этаж
            # как ещё один уровень чанков (район жил 3 кадра, не медленнее места) · посадка чанка
            # остатком (город схлопнулся до 6 мест) · веса давности В ЭТУ суперпозицию (запас 1.19×
            # → 1.10×: взвешенное сравнивалось с чанками из невзвешенного).

    # ── ЭТАЖ ВЕЩИ ────────────────────────────────────────────────────────────────────────────
    def _thing_core(self):
        """ЯДРО ВЕЩЕЙ — своё, как у места и у слова, и это биология, а не наша случайность.

        Периринальная кора берёт вход от областей, опознающих НЕПРОСТРАНСТВЕННУЮ личность, и ведёт в
        латеральную энторинальную; парагиппокампальная берёт пространственное и ведёт в медиальную.
        Сходятся они только дальше — в энторинальной коре и гиппокампе. Оттого «что это» и «где я»
        суть два ядра, а не два чтения одного (`planning/fields.md` §2).
        ⚠ ЧЕГО ЗДЕСЬ НЕТ И БЫТЬ НЕ ДОЛЖНО — СЛОВ. Зрение отдаёт наверх ПОРТРЕТ; слово выдаёт другая
        шестерёнка и цепляется к УЖЕ ОСЕВШЕМУ (`chunk_name`), а не хранится здесь."""
        bc = getattr(self, "_thing_views", None)
        if bc is None:
            from core.belief_core import BeliefCore
            bc = self._thing_views = BeliefCore(n_units=_SCENE_UNITS, seed=_SCENE_SEED + 7)
            self._thing_step = 0
            self._thing_names: dict = {}      # яма → слово, если его дали. ЧИТАЕМАЯ приписка
            self._thing_of: dict = {}         # яма → первая яма СВОЕГО осмотра: одна вещь
        return bc

    def _thing_codes(self, views):
        """ПОСАДКИ → ФАЗЫ. Ровно одна операция: единичная норма и проекция в фазы ядра вещей.

        ⊗⊗⊗ ЗДЕСЬ СТОЯЛО ВЫЧИТАНИЕ ПОГОДЫ, И ОНО СНЯТО ЗАМЕРОМ, А НЕ ВКУСОМ. Довод за него —
        «вещь есть то, что ТОРЧИТ» — взят у `object_chunk_probe` (+0.635 остатком против +0.084
        сырым видом), но там это СРЕДНЕЕ ПО ПАРТИИ на фактурных сценах и чтение БЛИЖАЙШИМ, а здесь
        поток осмотров и чтение ОСЕДАНИЕМ. Свойство, безвредное у одной операции, оказалось вредным
        у другой. Мерено тем же гейтом, парно, на его же материале:

            без погоды                     83.3%
            бегущее среднее α=0.02         74.2%
            накопленное среднее всего      72.7%

        ⇒ у ПЕРЕНОСА (`_scene_weather`) закон остаётся — там окно скользит по потоку и привычное
        окружение действительно есть. У вещи «на фоне чего она торчит» — вопрос ОТКРЫТЫЙ, и
        подставлять сюда чужую форму значит покупать себе минус девять пунктов."""
        import numpy as _np
        bc = self._thing_core()
        out = []
        for v in views:
            f = _np.asarray(v, dtype=float).ravel()
            if f.size == 0 or not _np.any(f):
                continue
            n = float(_np.linalg.norm(f))
            out.append(bc._project(f / n if n > 1e-9 else f))
        return out

    def see_thing(self, views, label: "str | None" = None, fray: float = 1.0) -> dict:
        """ВЕЩЬ ЕСТЬ ЯМА НА КАЖДЫЙ ОБЛИК, А БАССЕЙН НАД НИМИ СОБИРАЕТ ОСЕДАНИЕ.

        ⭐⭐⭐⭐⭐ ПОЧЕМУ ОСМОТР, А НЕ ФИКСАЦИЯ. Саккада НАХОДИТ вещи превосходно и НЕ УЗНАЁТ их:
        63.5% фиксаций ложатся внутрь вещи, занимающей 0.4% кадра (×141.6), — а садятся КУДА ПОПАЛО
        внутри неё, разброс не у́же случайной точки (`landing_probe`). Значит один взгляд структурно
        ненадёжен (точно на вещь 100%, промах 1.1° — 20-40%), и случайность посадки не дефект, а
        ВЫБОРКА, которая бассейну и нужна. Число посадок при этом НЕ ПАРАМЕТР — малая вещь влезает
        в фовею за раз, большую надо обойти.

        ⭐ И СУММИРОВАТЬ ПОСАДКИ НЕЛЬЗЯ: они суть ОТВЕТЫ, а не средства (`vision-laws` §12). Виды
        врозь дают 70…80%, всякая их сумма — 10…30%. Поэтому каждая посадка роет СВОЮ яму, а
        сводит их ОСЕДАНИЕ: близкие ямы сливаются в один бассейн сами, и «та же вещь» есть ЧТЕНИЕ,
        а не хранимая приписка.

        ⊗⊗⊗⊗ И ЧАНКЕР СЮДА Я ПРИВОЛОК САМ — ОН ЗДЕСЬ НЕ РАБОТАЕТ, И ЭТО МЕРЕНО. `accrete_window`
        с `capacity=0, chunk_min=1` уходит в рекурсию чанк-над-чанком (58 ям на 33 буквы), ярлык
        садится на чужой чанк, и тракт падает 86.4% → 9.1%. Убран: ямой на облик ⊕ оседанием то же
        место берёт **87.9% при 33 ямах на 33 буквы**. Чанкование остаётся там, где ему есть что
        складывать — у МЕСТА (окно скользит) и у СЛОВА (буквы приходят очередью); у вещи же осмотр
        есть замкнутое событие, и складывать в нём нечего.

        `label` — учитель назвал. Слово ЦЕПЛЯЕТСЯ к ямам этого осмотра и здесь не «хранится в
        зрении»: оно есть ЧИТАЕМАЯ приписка к бассейну, и безымянная вещь живёт безымянной.
        Отдаёт {key, keys, name, known, n_things}."""
        bc = self._thing_core()
        codes = self._thing_codes(views or [])
        if not codes:
            return {"key": None, "keys": [], "names": [], "name": None,
                    "known": False, "n_things": len(bc._nodes)}
        # ⊙ ПЕРЕД ТЕМ КАК КОПАТЬ — СПРОСИТЬ. Иначе яма этого же осмотра оказывается ближайшей к
        #   собственному вопросу: судья поехал бы на командах подсудимого.
        known_name, _share, _seen_at = self._settle_thing(codes)
        keys = []
        for c in codes:
            self._thing_step += 1
            k = f"t{self._thing_step}"
            bc.plant_node(k, c, weight=1.0)
            keys.append(k)
        w = str(label or "").strip()
        # ⊙⊙ ПОСАДКИ ОДНОГО ОСМОТРА СУТЬ ОДНА ВЕЩЬ — по НЕПРЕРЫВНОСТИ АКТА, а не по похожести:
        #    скан шёл по ней, значит все его фиксации её. Имя цепляется ко всем сразу.
        for k in keys:
            self._thing_of[k] = keys[0]
            if w:
                self._thing_names[k] = w
        # ⊗⊗ ИМЯ НЕ НАСЛЕДУЕТСЯ ОТ ТОГО, ВО ЧТО ОСЕЛО, И ЭТО МЕРЕНО ДВАЖДЫ. Точности оно не даёт
        #    (78.8% и с ним, и без), а БЕЗЫМЯННОЕ УБИВАЕТ: осмотр без слова тут же получал слово
        #    ближайшего бассейна, и «вещь, увиденная и не названная» снова переставала существовать —
        #    ровно тот дефект, ради которого этот этаж и строится.
        self._thing_last = keys[0]
        return {"key": keys[0], "keys": keys,
                "names": ([w] if w else ([known_name] if known_name else [])),
                "name": (w or known_name), "known": bool(known_name),
                "n_things": len(bc._nodes)}

    def _settle_thing(self, codes) -> "tuple[str | None, float, str | None]":
        """ОСЕДАНИЕ ПОСАДОК В УЖЕ ВЫРЫТЫЕ ЯМЫ — и голос большинства посадок.

        ⊙ Это ДИНАМИКА, а не замер: 80 шагов Хопфилда-в-фазе по полю, где каждый облик вырыт своей
        ямой (`wave-operations` §3). Ближайший по косинусу и оседание — разные операции, и разница
        мерена на живом пути: 87.9% у ближайшего, **90.9% у оседания**.
        ⊙ Наружу идёт СРАВНЕНИЕ, а не вердикт (`vision-laws` §7): доля посадок, отдавших голос
        победителю. Бара здесь нет — кому нужен порог, тот ставит его сам."""
        bc = self._thing_core()
        if not bc._nodes:
            return None, 0.0, None
        votes, where = [], {}
        for q in codes:
            got, _ = bc.recognize(q)
            if got is None:
                continue
            nm = self._thing_names.get(got) or self._thing_of.get(got) or got
            votes.append(nm)
            where.setdefault(nm, got)
        if not votes:
            return None, 0.0, None
        win = max(set(votes), key=votes.count)
        return win, float(votes.count(win)) / len(votes), where.get(win)

    def recognise_thing(self, views) -> "tuple[str | None, float]":
        """КАКАЯ ЭТО ВЕЩЬ — ЧТЕНИЕ, а не запись: посадки оседают в уже вырытые ямы и голосуют.

        ⊙⊙ ДВА ВОПРОСА, И ПУТАТЬ ИХ НЕЛЬЗЯ. Этот — «какая из заведённых»; ⊘ второй, «а это ВООБЩЕ
        другая вещь?», без учителя не решён и решаться баром не должен (роадмап ③): у поля бара
        нет, а `vision-laws` §7 запрещает его прямо. Здесь честно отдаётся сравнение."""
        nm, share, _at = self._settle_thing(self._thing_codes(views or []))
        return nm, share


    def publish_thing(self, key: "str | None") -> bool:
        """ОСЕВШАЯ ВЕЩЬ САДИТСЯ УЗЛОМ В ОБЩЕЕ ЯДРО — и это ЕДИНСТВЕННЫЙ обрыв, который тут чинится.

        ⭐⭐⭐⭐⭐ ШЕСТЕРЁНКИ, А НЕ ПЕРЕВОДЧИК (Игорь 08-31): «мышление при подаче определённого
        портрета должно выдать слово, а не хранить в зрении слова ещё. Это как механизм шестерёнок:
        если зрение крутанулось вот так, шестерёнка слов выдала вот это.» До сего дня зрение
        узнавало СЛОВО, прогоняло его через ТЕКСТОВЫЙ кодировщик и клало эмбеддинг в слот СМЫСЛА —
        то есть коре называли ответ словами, и она не поворачивалась ОТ ЗРЕНИЯ вовсе.

        ⊙⊙ СЦЕПЛЕНИЕ УЖЕ ПОСТРОЕНО, ЕГО НАДО БЫЛО ТОЛЬКО КОРМИТЬ. Каждый тик
        `substrate.belief_core.held_portrait()` уезжает в кору через `CORTICAL_BELIEF_SLOTS` —
        64 канала, 34% всего входа. Писала туда только текстовая сторона (два места во всём доме,
        оба про эмбеддинги речи), оттого «в мышление от зрения входят 27 каналов „что где вокруг
        меня“ и ни одного „что это“». Здесь вещь входит в ТО ЖЕ ядро и на общих правах — ни одного
        нового канала, и ширину слота расширять не надо (она НЕ дефект).

        ⊙ Со-активация делает остальное сама: `W_sym += z z†` связывает вещь с тем, что держится в
        поле рядом, — со словом в том числе, — а `_chunk_aged` может сложить их в один бассейн.
        Имя после этого ЧИТАЕТСЯ (`chunk_name`), а не хранится в зрении.
        ⚠ Фазы берутся у бассейна ВЕЩИ и проецируются в ширину общего ядра: у двух ядер разные `n`,
        и молча срезать одно под другое значило бы сравнивать несравнимое."""
        import numpy as _np
        k = str(key or "").strip()
        if not k:
            return False
        tv = getattr(self, "_thing_views", None)
        bc = getattr(getattr(self, "substrate", None), "belief_core", None)
        if tv is None or bc is None:
            return False
        xi0 = tv._nodes.get(k)
        if xi0 is None:
            return False
        try:
            xi = _np.asarray(xi0, dtype=float)
            if xi.size != bc.n:
                # ⊙ ПЕРЕВОД МЕЖДУ ЭТАЖАМИ ЕСТЬ ПРОЕКЦИЯ, А НЕ СРЕЗ: срез по номерам выбросил бы
                #   ровно ту структуру, ради которой фазы и заводились.
                xi = bc._project(_np.cos(xi))
            bc.accrete_window([(f"вещь:{self._thing_names.get(k) or self._thing_of.get(k) or k}",
                                xi % (2 * _np.pi))])
            return True
        except Exception:
            swallowed()
            return False

    def _letter_phases(self, ch: str):
        """ФАЗЫ БУКВЫ — у ТОГО ЖЕ ЭТАЖА ВЕЩИ, где живёт всякая увиденная вещь.

        ⊗ Здесь стоял `_letter_organ`: отдельный распознаватель букв, «одна из нескольких копий
        органа». Копий больше нет — буква есть вещь, названная своим словом, и её бассейн лежит в
        `_thing_views` под этим именем. Слово над буквами (`see_word`) строится над ним же.
        ⊙ Отдаёт фазы бассейна или None, если такой буквы глаз ещё не видел: несуществующая буква
        не должна тихо превращаться в ноль."""
        bc = getattr(self, "_thing_views", None)
        if bc is None:
            return None
        w = str(ch)
        for k, nm in (getattr(self, "_thing_names", None) or {}).items():
            if nm == w and k in bc._nodes:
                return bc._nodes[k]
        return None

    def see_word(self, letters: "list[str]", fray: float = 1.0) -> dict:
        """A WORD IS A CHUNK OVER LETTERS — the same spiral one floor up, not a segmentation engine
        (Igor 07-23: «не сегментация, а тот же орган на уровень выше»). A letter settled out of
        strokes; a word settles out of letters, and then a familiar one is recognised WHOLE while a
        strange one unfolds back into its letters — the two ends of «чанк = адрес + разворот».

        ⊙⊙ THE MEMBER IS A LETTER-IN-A-PLACE, and that is measured, not stylistic. Superposition is
        commutative and the chunk key is a sorted join, so plain letter members make «кот» and «ток»
        the SAME address — cos +1.0000 exactly, and the same key `chunk:к|о|т`. Binding each letter
        to its slot separates them (+0.36) while keeping true neighbours near (молоко/молоки +0.71,
        кот/коту +0.76) — role-filler binding, the field's own `bind`, on the one job it is right
        for. (⊘ It is wrong for the EPISODE — there a phase SUM lets two halves' errors cancel, so
        that stayed a conjunction; `docs/vision-laws.md` §4. Same primitive, opposite verdicts, because
        the questions differ: an episode asks «did BOTH agree», a word asks «what sat WHERE».)

        ⊙ The name needs no S2 and no teacher — it is READ OFF the members in slot order («м,о,л,о,
        к,о» → «молоко»). Every other rung of the spiral had to ask a human or the LLM for a word;
        this one is the first that names itself, because its members are already words.

        Returns {word, known, n_words} — `known` is True when this reading deepened a word already laid."""
        import numpy as _np
        from core.belief_core import BeliefCore
        bc = getattr(self, "_word_views", None)
        if bc is None:
            bc = self._word_views = BeliefCore(n_units=_SCENE_UNITS, seed=_SCENE_SEED + 2,
                                              merge_by="identity")   # a VOCABULARY: same word = same members
            self._word_slots: dict = {}                   # position → its own phase pattern (the ROLE)
        seq = [str(c) for c in (letters or []) if str(c).strip()]
        if not seq:
            return {"word": None, "known": False, "n_words": len(bc._durable_chunks)}
        items = []
        for i, ch in enumerate(seq):
            base = self._letter_phases(ch)                # the letter's OWN basin — no second recogniser
            if base is None:
                continue                                  # a letter the eye has not learned carries nothing
            slot = self._word_slots.get(i)
            if slot is None:                              # slots are seed-fixed, so a word reads the same
                slot = self._word_slots[i] = (_np.random.default_rng(_SCENE_SEED + 100 + i)
                                              .random(bc.n) * 2 * _np.pi)
            items.append((f"{ch}@{i}", (_np.asarray(base, dtype=float) + slot) % (2 * _np.pi)))
        if not items:
            return {"word": None, "known": False, "n_words": len(bc._durable_chunks)}
        # ⊙⊙ THE OTHER READING OF THE FIELD (Igor 07-25). The slot binding above is `W_sym` — it makes
        # the word an ADDRESS that can be recognised whole, and it is the same fix that saved hearing
        # («усреднение по длительности не хранит порядок» → вернуть время в представление). But a
        # reader also runs AHEAD of the text, and that is `W_asym`: к→о→т, «что за чем». The reverse
        # drive measured exactly this split — places were recognised unchanged while succession fell
        # 79% → 9%, because succession is the one that carries direction. Hebbian COUNTS, graph-free,
        # the same form `vision_concepts._edges` and hearing's `_assoc` already use.
        ed = getattr(self, "_word_edges", None)
        if ed is None:
            ed = self._word_edges = {}
        for (ka, _pa), (kb, _pb) in zip(items, items[1:]):
            a, b = ka.split("@")[0], kb.split("@")[0]
            ed[(a, b)] = ed.get((a, b), 0.0) + 1.0
        before = {k: v[1] for k, v in bc._durable_chunks.items()}
        # ONE LETTER AT A TIME — the eye reads by fixations, and the window needs the early letters to
        # AGE before their cluster can fold. Handing the whole word at once gives every letter hold=1,
        # so nothing is aged, nothing folds, and the word only chunks later — mixed with the NEXT word.
        # ⊙ The word BOUNDARY is an event (a space), so it frays hard: this is what `fray` is for —
        # «what decides where one view ends». Without it the tail carried letters across words and the
        # chunks came out as «к@0|т@2|л@2|м@0» — a hybrid of three words, the same failure `see_place`
        # would have on a scene cut.
        # ⊙⊙ THE WORD FOLDS AT ITS BOUNDARY, AS ONE CLUSTER. Letters go in one at a time (the eye
        # reads by fixations, and the early ones must AGE), but with room to spare — folding DURING
        # the word is what broke it: at capacity=1 a pair is ripe by the third letter, so «кот» came
        # out as nested twos (`chunk:л@0|н@3`, two units of four), addresses stayed partial and
        # neighbours bled into each other. The space between words is the event that folds: one
        # accretion with no room at all takes the whole held cluster into a SINGLE chunk.
        # ⊙⊙ A WORD IS ONE EVENT, so nothing inside it decays. It was fed as a STREAM — each unit
        # aged the ones before it — and members fell below the drop threshold BEFORE the word ended:
        # 0.85^n < 0.2 past ten units, so a chunk never held more than NINE members no matter how
        # long the word (measured: 14→9, 13→9, 11→9, 10→9). The address of a long word was therefore
        # always partial, which is why neither ranking nor an exact match could find it. Decay
        # belongs BETWEEN events — the boundary already frays hard — not inside one.
        for j, it in enumerate(items):
            bc.accrete_window([it], fray=(float(fray) if j else 8.0),
                              decay=(1.0 if j else 0.85),
                              capacity=max(8, len(items) + 1), chunk_min=2)
        # ⊙ a ONE-UNIT word («и», «в», «а») has nothing to pair with, so chunk_min=2 left it with no
        # address at all — 9 of 40 words on a real page. A word of one unit IS that unit; the fold
        # only has to be allowed to take it. (Its ROLE — a function word joins everything, the star
        # topology `role_servword` reads — is a separate question from having an address.)
        bc.accrete_window([], fray=1.0, capacity=0,
                          chunk_min=(1 if len(items) == 1 else 2))   # ← the word ends: fold it whole
        deepened = [k for k, v in bc._durable_chunks.items() if k in before and v[1] > before[k] + 1e-9]
        fresh = [k for k in bc._durable_chunks if k not in before]
        key = (deepened or fresh or [None])[0]
        if key:
            self._word_last_key = key                     # what teach_word() would name
        if key and not bc.chunk_name(key):
            # THE NAME IS THE MEMBERS, IN ORDER — «к@0|о@1|т@2» → «кот». Unfolded RECURSIVELY, because
            # a word arrives as a chunk-of-chunks («ко» ⊕ «т»); one level would name it «т». The gate
            # that gaurds an S2-proposed name is not needed where the name is not proposed but READ.
            try:
                word = self._word_from_keys(bc._chunk_concrete_keys(key))
                if word:
                    bc._chunk_names[str(key)] = word
            except Exception:
                swallowed()
        return {"word": bc.chunk_name(key) if key else None, "key": key,
                "known": bool(deepened), "n_words": len(bc._durable_chunks)}

    def see_sentence(self, words: "list[str]", fray: float = 1.0) -> dict:
        """A SENTENCE IS A CHUNK OVER WORDS-IN-PLACE — the next floor, and the same operation again
        (Igor 07-25: «буквы складываются в чанки написания, буквы в чанки слов, слова в предложения»).

        Nothing here is new, which is the point: members bind to their slot exactly as letters do
        (superposition is commutative, so «кот ест мышь» and «мышь ест кота» would otherwise be one
        address), the fold happens at the BOUNDARY (the full stop is the event, as the space is for a
        word), and the name is READ off the members in order — a sentence, like a word, is made of
        things that already have names, so no teacher and no S2 are needed at any point.

        Its members are the WORD addresses (`_word_views`), so the floors compose: unfold a sentence
        and you get words; unfold a word and you get letters-in-place. One spiral, three rungs."""
        import numpy as _np
        from core.belief_core import BeliefCore
        bc = getattr(self, "_sentence_views", None)
        if bc is None:
            bc = self._sentence_views = BeliefCore(n_units=_SCENE_UNITS, seed=_SCENE_SEED + 3,
                                                  merge_by="identity")
            self._sentence_slots: dict = {}
        wv = getattr(self, "_word_views", None)
        seq = [str(w) for w in (words or []) if str(w).strip()]
        if not seq or wv is None:
            return {"sentence": None, "known": False, "n_sentences": len(bc._durable_chunks)}
        # a word's ADDRESS is its durable chunk (by name where it has one) — the floor below's output
        by_name = {(wv.chunk_name(k) or k): _np.asarray(v[0], dtype=float)
                   for k, v in wv._durable_chunks.items()}
        items = []
        for i, w in enumerate(seq):
            base = by_name.get(w)
            if base is None:
                continue                                  # a word never settled carries no address yet
            slot = self._sentence_slots.get(i)
            if slot is None:
                slot = self._sentence_slots[i] = (_np.random.default_rng(_SCENE_SEED + 200 + i)
                                                  .random(bc.n) * 2 * _np.pi)
            items.append((f"{w}@{i}", (base + slot) % (2 * _np.pi)))
        if not items:
            return {"sentence": None, "known": False, "n_sentences": len(bc._durable_chunks)}
        before = {k: v[1] for k, v in bc._durable_chunks.items()}
        # ⊙⊙ A WORD IS ONE EVENT, so nothing inside it decays. It was fed as a STREAM — each unit
        # aged the ones before it — and members fell below the drop threshold BEFORE the word ended:
        # 0.85^n < 0.2 past ten units, so a chunk never held more than NINE members no matter how
        # long the word (measured: 14→9, 13→9, 11→9, 10→9). The address of a long word was therefore
        # always partial, which is why neither ranking nor an exact match could find it. Decay
        # belongs BETWEEN events — the boundary already frays hard — not inside one.
        for j, it in enumerate(items):
            bc.accrete_window([it], fray=(float(fray) if j else 8.0),
                              decay=(1.0 if j else 0.85),
                              capacity=max(8, len(items) + 1), chunk_min=2)
        bc.accrete_window([], fray=1.0, capacity=0, chunk_min=2)      # the sentence ends: fold it whole
        # ⊙ the chunk that settled THIS time — deepened or fresh. Taking «the last key in the dict»
        # returned whatever was registered most recently overall, so reading a second line handed
        # back the first line's sentence twice.
        deepened = [k for k, v in bc._durable_chunks.items() if k in before and v[1] > before[k] + 1e-9]
        fresh = [k for k in bc._durable_chunks if k not in before]
        key = (fresh or deepened or [None])[0]
        if key and not bc.chunk_name(key):
            parts = []
            for mk in bc._chunk_concrete_keys(key):
                w, _, slot = str(mk).rpartition("@")
                if w and slot.isdigit():
                    parts.append((int(slot), w))
            if parts:
                bc._chunk_names[str(key)] = " ".join(w for _i, w in sorted(parts))
        return {"sentence": bc.chunk_name(key) if key else None, "key": key,
                "known": bool(deepened), "n_sentences": len(bc._durable_chunks)}


    def sleep_wave_organs(self) -> dict:
        """THE NIGHT REACHES EVERY WAVE ORGAN — the map, the objects, the words, the sentences.

        Only the self's own `belief_core` used to sleep. The other four are the SAME organ on other
        members, and nothing about them ever weakened: no downscale, no atrophy, so their one bound
        was a hard quota of two dozen abstractions apiece — a ceiling on a lifetime, sitting where a
        rhythm belongs. Day DIVERGES (lay whatever the world offers), night CONVERGES (what was not
        re-lived weakens and goes): `docs/cone.md` names it as the brain's own breathing, and this is
        that breath where it was missing.

        ⊘ THE ROAD IS NOT BRIDGED, and that is measured rather than assumed. A succession points at
        view ids, so a night that deletes views looks like it must leave the route in pieces, and I
        built the repair (a→dead→b becomes a→b). It bought NOTHING — 31% one step ahead with it and
        without, metres better without (3.0 against 4.7) — so it is not here. What the map does owe
        is honesty: an edge naming a place the organ no longer holds is a road to nowhere, and it is
        dropped with the place. ⊘ Nor do the dead return: 0% of what a night took came back under its
        own key on a later lap, so «content-addressed memory heals itself» is not the reason either.
        The reason the night is safe is duller and it is the one the numbers support — what survives
        is what was RE-LIVED, and a map of re-lived places predicts better than a map truncated by a
        quota.

        Returns {organ: {pruned, left}} — what the night took from each."""
        out: dict = {}
        for name in ("_scene_views", "_word_views", "_sentence_views"):
            bc = getattr(self, name, None)
            if bc is None:
                continue
            try:
                gone = bc.rem_downscale()
            except Exception:
                continue
            if name == "_scene_views" and gone:
                # …and the STRETCHES that named a forgotten place lose that member: an edge or a
                # membership naming a well the organ no longer holds is a road to nowhere (measured
                # 31% → 40% when the view level still carried the succession).
                dead = set(gone)
                se = getattr(self, "_stretch_views", None)
                if se is not None:
                    for ck, entry in list(se._durable_chunks.items()):
                        if any(str(mk) in dead for mk, _ in (entry[2] or [])):
                            del se._durable_chunks[ck]
                            se._base_sym = None
                            (getattr(self, "_stretch_edges", None) or {}).pop(ck, None)
                            for succ in (getattr(self, "_stretch_edges", None) or {}).values():
                                succ.pop(ck, None)
            out[name.strip("_")] = {"pruned": len(gone), "left": len(bc._durable_chunks)}
        return out



    def think_about_reading(self, doc: dict) -> dict:
        """WHAT WAS READ BECOMES THOUGHT — the end of the tract (Igor: «возникновение мыслей в
        результате чтения»).

        Reading that only returns a string is an OCR. Here what the eye actually recognised goes into
        the substrate through the SAME door a book does (`ingest_book`): a graph node with its
        embedding, text phases, `_evoked_affect` (charged content re-fires its charge, neutral stays
        flat), a tick so the substrate RESPONDS to it, and a felt-bound snapshot. From there it is
        indistinguishable from anything else lived — recall surfaces it, causality runs on it, and it
        can come back on its own later.

        ⊙ Only the part it actually READ is ingested — «?» words are not fed as text. What the
        substrate did not recognise does not become something it read; that is the same honesty the
        rest of the floor keeps.

        Returns {ingested, evoked_valence, evoked_intensity, resonance} — what reading DID to it."""
        import numpy as _np
        pieces = [p for p in (doc.get("paragraphs") or [doc.get("text", "")]) if p]
        text = "\n".join(pieces).replace("?", " ").strip()
        words = [w for w in text.split() if w]
        if len(words) < 2:
            return {"ingested": 0, "evoked_valence": 0.0, "evoked_intensity": 0.0, "resonance": None}
        # what it FEELS about what it read — before ingesting, so the reading is lived, not narrated
        ev_v, ev_i = 0.0, 0.0
        try:
            ph = self._expectation_phases(text)
            ev_v, ev_i = self._evoked_affect(_np.asarray(ph, dtype=float))
        except Exception:
            swallowed()
        n = 0
        try:
            n = len(self.ingest_book(text, source="read_page", node_type="book_text") or [])
        except Exception:
            swallowed()
        resonance = None
        try:                                              # …and what it now brings to mind
            bc = getattr(self.substrate, "belief_core", None)
            if bc is not None and bc._nodes:
                got = bc.related(words[0], top=3) if hasattr(bc, "related") else None
                resonance = [g[0] if isinstance(g, (list, tuple)) else g for g in (got or [])][:3]
        except Exception:
            swallowed()
        return {"ingested": n, "evoked_valence": round(float(ev_v), 3),
                "evoked_intensity": round(float(ev_i), 3), "resonance": resonance}


    def teach_word(self, name: str) -> "str | None":
        """Name the word that just settled — the teacher on the WORD floor.

        ⊙⊙ A mature reader sees the WORD, not its letters (Igor 07-25), and the reading scan agrees:
        it over-samples, so its fixation count rarely equals the letter count (`teach_reading` has
        always mapped fixations to letters proportionally rather than one-to-one). So the members of
        a word are what the eye actually holds — stable visual units, not necessarily correct
        letters. «кот» reads as т,л,м,н and «ток» as м,о,м,т: wrong as letters, but STABLE and
        DIFFERENT, which is all an address needs. The word is recognised whole by that address; the
        WORD it spells is a name laid on top, exactly as an object's name sits on its self-learned
        identity. Where the members happen to be real letters, the name is read off them instead and no
        teacher is needed at all (`see_word`)."""
        bc = getattr(self, "_word_views", None)
        key = getattr(self, "_word_last_key", None)
        nm = str(name or "").strip()
        if bc is None or not key or not nm:
            return None
        bc._chunk_names[str(key)] = nm
        return key

    def expect_letter(self, after: str) -> "tuple[str | None, float]":
        """What letter usually FOLLOWS this one — the reader running ahead of the text («что за чем»,
        `W_asym`). The strongest Hebbian count, weighted by how consistently it followed; None when
        nothing has followed it yet, so an unread letter predicts honestly nothing rather than the
        commonest letter. Same read as `vision_concepts.next_after` and hearing's succession — the
        counts are exact where a wave settle drifts to a neighbour among similar attractors."""
        ed = getattr(self, "_word_edges", None) or {}
        outs = {b: w for (a, b), w in ed.items() if a == str(after)}
        if not outs:
            return None, 0.0
        total = sum(outs.values())
        nxt = max(outs, key=outs.get)
        return nxt, (float(outs[nxt]) / total if total else 0.0)

    @staticmethod
    def _word_from_keys(keys) -> str:
        """«к@0», «о@1», «т@2» → «кот» — the letters put back in slot order. This is the whole of
        word-naming: at this rung the members are already words, so the name is READ, not proposed."""
        parts = []
        for mk in keys:
            ch, _, slot = str(mk).rpartition("@")
            if ch and slot.isdigit():
                parts.append((int(slot), ch))
        return "".join(c for _i, c in sorted(parts))



    def expect_word(self, after: str) -> "tuple[str | None, float]":
        """What word usually FOLLOWS this one — the reader running ahead of the text at the WORD
        floor, the same Hebbian count `expect_letter` keeps one floor down. None when nothing has
        followed it yet, so an unread neighbourhood predicts honestly nothing."""
        ed = getattr(self, "_word_succ", None) or {}
        outs = {b: w for (a, b), w in ed.items() if a == str(after)}
        if not outs:
            return None, 0.0
        total = sum(outs.values())
        nxt = max(outs, key=outs.get)
        return nxt, (float(outs[nxt]) / total if total else 0.0)


    def read_word(self, letters: "list[str]", after: "str | None" = None) -> "tuple[str | None, float]":
        """Recognise a word WHOLE — the fast path of a mature reader (the word-superiority effect).
        The letters-in-place project to an address and the strongest durable word answers, but only
        if it stands out from the OTHER words (substrate-relative, no constant). None → the word is
        strange, and the caller falls back on the letters themselves, which is the slow path and the
        SAME chunk read from its other end (`chunk_members`)."""
        import numpy as _np
        bc = getattr(self, "_word_views", None)
        if bc is None or not bc._durable_chunks:
            return None, 0.0
        seq = [str(c) for c in (letters or []) if str(c).strip()]
        if not seq:
            return None, 0.0
        z = _np.zeros(bc.n, dtype=complex)
        n = 0
        for i, ch in enumerate(seq):
            base = self._letter_phases(ch)
            slot = self._word_slots.get(i)
            if base is None or slot is None:
                continue
            z += _np.exp(1j * ((_np.asarray(base, dtype=float) + slot) % (2 * _np.pi)))
            n += 1
        if not n:
            return None, 0.0
        obs = {}                                          # what was actually seen, per slot
        for i, ch in enumerate(seq):
            base = vc._bc._nodes.get(ch)
            slot = self._word_slots.get(i)
            if base is not None and slot is not None:
                obs[i] = (_np.asarray(base, dtype=float) + slot) % (2 * _np.pi)
        keys = list(bc._durable_chunks)
        # ⊙⊙ NOT bottom-up accumulation — INFERENCE (Igor 07-25: «человек не видит напрямую, мозг
        # строит картинку через active inference»). Each known word is a HYPOTHESIS, and it is scored
        # by how well IT explains the fixations actually seen: for every member the hypothesis has in
        # a slot, how close the observation in that slot lies. A word whose address settled only in
        # PIECES still explains its slots, so a partial chunk stops being a dead end — which is
        # exactly where the accumulate-then-match read failed (1/4).
        # ⊙ Judged on the MEMBERS, never on the superposition: «усреднение фаз → муть», sharp
        # matching lives on the unfold — the same rule `name_gate` follows.
        sims = []
        for k in keys:
            ev, m = 0.0, 0
            for mk, mph in (bc._chunk_src.get(k) or [(k, bc._durable_chunks[k][0])]):
                _ch, _, slot = str(mk).rpartition("@")
                if not slot.isdigit():
                    continue
                o = obs.get(int(slot))
                if o is None:
                    continue
                ev += float(_np.cos(o - _np.asarray(mph, dtype=float)).mean())
                m += 1
            if m:
                # ⊙ the unexplained REST is charged in full, not softened by a square root. With the
                # soft form a hypothesis that covered part of what is held still won — «кот» claimed
                # a window of 8 units as readily as a window of 4, because nothing was owed for the
                # other four. That is a metric that punishes nothing (the house rule: ask what yours
                # punishes). Charging it fully is also what lets the boundary be SEMANTIC: a word is
                # read when it explains ALL that is held, so recognition itself says where it ends.
                sims.append(ev / m * (m / max(len(obs), 1)))
            else:                                         # no slot overlap → fall back on the address
                sims.append(float(_np.cos((_np.angle(z) % (2 * _np.pi))
                                          - _np.asarray(bc._durable_chunks[k][0], dtype=float)).mean()))
        sims = _np.asarray(sims, dtype=float)
        # ⊙⊙ ACTIVE INFERENCE ON THE PAGE (Igor 07-25): a reader does not weigh every word it knows —
        # it EXPECTS, because it is already running ahead of the text. What followed this word before
        # gets a top-down lift, precision-weighted by how consistently it followed, so a sure
        # expectation pulls hard and a vague one barely tilts. It never overrides: the bottom-up
        # evidence still ranks, exactly as `recognize(expect=, mu=)` does for a seen shape — «знание
        # СЛУЖИТ взгляду, не рулит им». This is the answer to the page-scale wall: the field does not
        # have to separate a hundred addresses in a vacuum, only among what may plausibly come next.
        if after and sims.size >= 2:
            nxt, conf = self.expect_word(after)
            if nxt is not None and conf > 0.0:
                # PRECISION-WEIGHTED, or it would override the eye. A first pass multiplied the
                # expected word by (1+conf) and that DID overturn a clear percept: «дом», read
                # correctly on its own, came back as «дам» (1.48) merely because «дам» usually
                # follows «вода». Expectation may only tip what is AMBIGUOUS — the margin between
                # the best and second-best evidence sets how much say it gets, so a sharp read keeps
                # its answer and a murky one leans on what tends to come next. «Знание СЛУЖИТ
                # взгляду, не рулит им» — a sharp read keeps its answer, only an ambiguous one leans;
                # follows for a seen shape.
                srt = _np.sort(sims)[::-1]
                margin = float(srt[0] - srt[1]) / (abs(float(srt[0])) + 1e-9)
                lift = conf * max(0.0, 1.0 - margin * 4.0)   # sharp percept (wide margin) → no say
                if lift > 0.0:
                    for i, k in enumerate(keys):
                        if (bc.chunk_name(k) or "") == nxt:
                            sims[i] = float(sims[i]) * (1.0 + lift)
        bi = int(sims.argmax())
        # ⊙⊙ «ЗНАЮ ЛИ Я ЭТО СЛОВО» IS NOT A BAR — IT IS WHETHER THE WAVE SETTLES (Igor 07-25). We
        # have attractors and a field, so the honest question is «куда не осело»: let the observation
        # settle and see whether it LOCKS onto a basin or stays scattered. A known word is already
        # inside its basin, so settling barely moves it; a stranger is DRAGGED across the field into
        # someone else's well — and that drag is the tell, not the final resemblance. Comparing to
        # rival hypotheses could never catch this: every rival was weak, so the loser still won.
        # This is `cycle_completion`'s question (a cycle that closes vs one that frays) asked of one
        # perception, and it needs no constant — the two quantities are compared to each other.
        obs_ph = _np.angle(z) % (2 * _np.pi)
        try:
            settled = bc._settle(obs_ph.copy(), 80)
            keep = float(_np.cos(obs_ph - settled).mean())          # did it stay ITSELF while settling
            _k, lock = bc._nearest(settled)                          # did it LAND in a basin
        except Exception:
            keep, lock = 1.0, 1.0
        # ⊙⊙⊙ NO BAR AT ALL — the two quantities judge each other. A word the field KNOWS is already
        # sitting in its own well: settling barely moves it AND it lands on that well, so lock ≈ keep
        # (measured: 0.965/0.965, 0.963/0.963). A stranger keeps its shape too — nothing pulls it —
        # but lands nowhere: lock falls far below keep (0.80/0.49, 0.81/0.34, 0.67/0.61). «Осело или
        # не осело», exactly `cycle_completion`'s question asked of one perception. This is why the
        # comparison against rival hypotheses could never work: every rival was weak, so the nearest
        # weak one still won. The field's own dynamics answer «не знаю» without a constant to tune.
        if lock < keep - 1e-3:
            return None, float(sims[bi])
        # ⊙ A LONE basin catches everything — with one or two words known there is nowhere else for a
        # wave to land, so «did it settle» stops discriminating (measured: with only «кот» learned,
        # «лом» settled onto it at 0.237). The same guard VisionConcepts carries as `_LONE_BAR`, and
        # for the same reason: no distribution yet → recognise only on a strong resonance. It lapses
        # by itself as soon as the field has rivals to be an outlier among.
        if len(keys) < 3 and sims[bi] < 0.5:
            return None, float(sims[bi])
        # the name is READ off the members whenever it is asked for — it was never a stored label,
        # so a chunk that grew after it was first named still answers with what it now holds
        return (bc.chunk_name(keys[bi]) or self._word_from_keys(bc._chunk_concrete_keys(keys[bi]))
                or keys[bi]), float(sims[bi])













    def _scene_map_to_dict(self) -> "dict | None":
        """Serialise the place/scene organ so the driven MAP outlives a restart (Igor 07-23). The
        organ is a BeliefCore (its durable chunks now persist) PLUS the state that makes those
        chunks a map: the STRETCHES the places fold into with their succession (what follows what —
        «что за поворотом», one rung above a view since 07-26), the retinotopic layouts `_scene_look`
        (where to LOOK for a place), the fray history, and the object weather a corner stands out
        against. Episodes (place⊗object) already ride in
        phase_memory (the soul), so «что стоит в месте» survives with the store — this carries the
        PLACE side that had no home. None until the substrate has actually seen a place."""
        import numpy as _np
        bc = getattr(self, "_scene_views", None)
        if bc is None:
            return None
        es = getattr(self, "_episode_shape", None)
        ow = getattr(self, "_obj_weather", None)
        return {
            "views": bc.to_dict(),
            "step": int(getattr(self, "_scene_step", 0)),
            "last": getattr(self, "_scene_last", None),
            "known": bool(getattr(self, "_scene_known", False)),
            "stretches": (self._stretch_views.to_dict()
                          if getattr(self, "_stretch_views", None) is not None else None),
            "stretch_edges": {v: {k: float(c) for k, c in nx.items()}
                              for v, nx in (getattr(self, "_stretch_edges", None) or {}).items()},
            "stretch_last": getattr(self, "_stretch_last", None),
            "stretch_spans": [float(x) for x in (getattr(self, "_stretch_spans", None) or [])],
            "look": {v: _np.asarray(f, dtype=float).tolist()
                     for v, f in getattr(self, "_scene_look", {}).items()},
            "change": [float(x) for x in getattr(self, "_scene_change", [])],
            "episode_shape": list(es) if es is not None else None,
            "obj_weather": _np.asarray(ow, dtype=float).tolist() if ow is not None else None,
            # …and the surround the ADDRESSES themselves are read against. A place code is `f −
            # weather` («what stands out», 07-25), so a map restored beside a weather starting from
            # zero is a map read in a different frame: the first ~50 looks after a reload would be
            # addressed against nothing, and the organ would lay new places for a road it knows.
            "scene_weather": (_np.asarray(sw, dtype=float).tolist()
                              if (sw := getattr(self, "_scene_weather", None)) is not None else None),
        }

    def _scene_map_from_dict(self, d: "dict | None") -> None:
        """Rebuild the place/scene organ from a bundle. Sets EVERY sibling `see_place` would
        otherwise init lazily — with `_scene_views` restored, see_place skips its init block, so a
        missing sibling would AttributeError on the next frame."""
        import numpy as _np
        from core.belief_core import BeliefCore
        if not d:
            return
        self._scene_views = BeliefCore.from_dict(d["views"])
        self._scene_prev = None
        self._scene_change = [float(x) for x in d.get("change", [])]
        self._scene_step = int(d.get("step", 0))
        self._scene_last = d.get("last")
        self._scene_known = bool(d.get("known", False))
        st = d.get("stretches")
        self._stretch_views = BeliefCore.from_dict(st) if st else None
        self._stretch_edges = {v: {k: float(c) for k, c in nx.items()}
                               for v, nx in (d.get("stretch_edges") or {}).items()}
        self._stretch_last = d.get("stretch_last")
        self._stretch_accum = 0.0
        self._stretch_spans = [float(x) for x in (d.get("stretch_spans") or [])]
        self._scene_look = {v: _np.asarray(f, dtype=float) for v, f in d.get("look", {}).items()}
        es = d.get("episode_shape")
        if es is not None:
            self._episode_shape = tuple(es)
        ow = d.get("obj_weather")
        if ow is not None:
            self._obj_weather = _np.asarray(ow, dtype=float)
        sw = d.get("scene_weather")
        if sw is not None:
            self._scene_weather = _np.asarray(sw, dtype=float)

    # ⊗ И ПЕРСИСТЕНС ОБЪЕКТНОГО ОРГАНА УШЁЛ С НИМ: он сохранял и восстанавливал
    # `_object_addr_proto`/`_object_conf_proto`, которые писал только снесённый `_object_remember_step`.
    # Хранить состояние, которого никто больше не производит, значит носить пустой сосуд между
    # сеансами и читать его как «орган был».
    def _lay_episodes(self, place: "dict | None", attended: list) -> None:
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
        blends and takes weight, which is exactly how a landmark selects itself over repeats. The
        text rule that already governs merging does the rest for free: a recognised object carries
        its word, so two different things at one place stay two episodes, while unnamed roadside
        structure folds by resemblance.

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
        bc = getattr(self, "_scene_views", None)
        if not view or bc is None or view not in bc._durable_chunks:
            return
        ph_place = _np.asarray(bc._durable_chunks[view][0], dtype=float)
        felt = self._felt_context()          # the «состояние» third — the moment it was lived in
        # «смотришь ≠ запоминаешь» — a place-anchor is laid ONLY on a memorable frame (feed_image's
        # own «из ряда вон» gate). But the WEATHER habituates to EVERY frame regardless: «как мир
        # обычно выглядит» has to include the routine road, or the corner stops standing out against
        # it. So the weather update is unconditional, the laying is gated. Default True keeps bare-eye
        # probes (no feed_image gate) laying as before.
        memorable = getattr(self, "_frame_memorable", True)
        for f, concept in attended:
            env = (f.get("features") or {}).get("envelope")
            if env is None:
                continue
            try:
                ph_obj = _np.asarray(self._thing_core()._project(env), dtype=float)
            except Exception:
                continue
            # a slow circular EMA of every attended object — the weather the corner stands out against.
            _zc = _np.exp(1j * ph_obj)
            _w0 = getattr(self, "_obj_weather", None)
            self._obj_weather = (ph_obj.copy() if _w0 is None
                                 else _np.angle(0.98 * _np.exp(1j * _w0) + 0.02 * _zc) % (2 * _np.pi))
            if not memorable:
                continue                     # looked, did not encode — the routine road lays no place
            ctx = {"source": "episode", "view": view, **felt}
            if concept:
                ctx["text"] = concept
            ep = _np.concatenate([ph_place, ph_obj])
            self._episode_shape = ep.shape      # so the read side can find episodes without a full scan
            self.substrate.phase_memory.add(
                ep, ts=float(self.loop.ts), context=ctx, merge=True)

    def _place_concepts(self, view: "str | None") -> list:
        """What the hippocampus says STANDS at `view` — the named things bound there, strongest
        first, one entry per concept. The single scan behind both «what do I expect here» and the
        place's NAME.

        ⚠ Reads the EPISODE group, not the store. This runs every single frame, so a full scan here
        is a per-frame O(store) cost on the eye's hot path — it measured +13 ms/frame at 20k
        snapshots, and it is invisible until you look for it, because the store is small until it
        isn't."""
        shape = getattr(self, "_episode_shape", None)
        if not view or shape is None:
            return []
        best: dict = {}
        try:
            for snap in self.substrate.phase_memory._shape_group(shape):
                c = snap.context or {}
                if c.get("view") != view or c.get("source") != "episode":
                    continue
                t = str(c.get("text") or "").strip()
                if not t:
                    continue
                w = float(snap.weight)
                if w > best.get(t, 0.0):
                    best[t] = w
        except Exception:
            return []
        return sorted(best.items(), key=lambda kv: -kv[1])

    def _place_address(self, view: "str | None") -> "np.ndarray | None":
        """A place's ADDRESS in the shared phase space — the superpose of what durably stands in it.

        The other end of the operation `_place_name` already implements. `wave-operations`: **чанк =
        суперпозиция когерентного кластера → одна метаяма**, and **«чанк — АДРЕС, не сжатие»** — the
        members survive for unfolding. Storage bounded (one pattern for a whole place), matching
        sharp (unfold to the members) — not a contradiction, two ends of one thing. Until now only
        the unfold existed, so a place had contents but no handle.

        ⊙⊙ It needs NO TEACHER, which is what makes it usable today: an episode's object half is a
        phase pattern in the SAME 256-d space concepts live in, so a place is addressable before
        anything standing in it has a name.

        ⊙⊙ ADDRESSED BY ITS CORNER, not by the average of the scene (Igor 07-21: a place is «синее
        здание», the distinctive thing that stands out — not a view laid every 10 m). Each member is
        weighted by durability × novelty² — «distinctive AND reliable» — where novelty is its distance
        from the object weather. The plain durability mean overlapped +0.71 between DIFFERENT places,
        because every place shares the road/sky background; anchoring on the corner drops that to 0.53,
        and the corner is a STABLE landmark (the distinctive object recurs at a place at +1.41σ). A
        generic place with no standout falls back to the durability mean.

        ⊘ NOT `bind`. A phase SUM lets the two halves' errors cancel — measured, +1.000 for a pair
        that should be a stranger — which is why the EPISODE stays a conjunction. Superpose is the
        address; conjunction is identity. Different jobs, different operations (`docs/vision-laws.md` §4).

        ⚠ The address is still blurrier than its raw members — «усреднение фаз → муть» is a property
        of superposition — which is exactly why sharp judgement lives on the unfold, never here."""
        import numpy as _np
        shape = getattr(self, "_episode_shape", None)
        if not view or shape is None:
            return None
        weather = getattr(self, "_obj_weather", None)
        z_corner = z_dur = None                # corner-weighted, and a durability-only fallback
        try:
            for snap in self.substrate.phase_memory._shape_group(shape):
                c = snap.context or {}
                if c.get("view") != view or c.get("source") != "episode":
                    continue
                obj = _np.asarray(snap.phases[_SCENE_UNITS:], dtype=float)
                zc = _np.exp(1j * obj)
                dur = float(snap.weight)
                z_dur = dur * zc if z_dur is None else z_dur + dur * zc
                # weight toward the CORNER — the distinctive member, novelty against the weather.
                # durability × novelty² = «distinctive AND reliable» = the crystallised corner, the
                # anchor that recurs. Measured (place_corner_probe, driven capture): this drops the
                # overlap between DIFFERENT places from 0.71 (the plain mean) to 0.53, because the
                # generic road/sky background — what every place shares — stops dominating the sum.
                if weather is not None:
                    nov = max(0.0, 1.0 - float(_np.cos(obj - weather).mean()))
                    wc = dur * nov * nov
                    z_corner = wc * zc if z_corner is None else z_corner + wc * zc
        except Exception:
            return None
        # a generic place (no member stood out) leaves the corner sum degenerate — fall back to the
        # durability mean rather than address it by noise
        z = z_corner if (z_corner is not None and float(_np.abs(z_corner).mean()) > 1e-6) else z_dur
        return None if z is None else (_np.angle(z) % (2 * _np.pi))

    def _place_expects(self, view: "str | None") -> "tuple[str | None, float]":
        """What stands at `view`, as ONE WORD — `feed_visual_field(expect=…)` drives
        `vision_concepts.recognize(expect=)`, which needs a concept, not a phrase."""
        got = self._place_concepts(view)
        return (got[0][0], got[0][1]) if got else (None, 0.0)

    def _place_name(self, view: "str | None", top: int = 3) -> "str | None":
        """A place NAMED BY WHAT STANDS IN IT — «заправка · дом», read left to right.

        Igor's framing, and the way into the last hole of the pipeline: a place does not need an
        invented atom, it needs to be named by its contents. That makes the name out of concepts
        living in the SHARED field, so a place finally becomes something the substrate can think
        WITH — the «bridge by the view's name», rather than dragging correlated views into the
        concept field and drowning it (the disease the dentate exists to prevent).

        ⊙⊙ The relation is carried by WORD ORDER, not by a preposition, and that is a measurement
        rather than a style choice. `place_name_probe`: the lateral relation keeps its sign across
        visits 92% of the time against a 56% ± 17% null, while vertical and depth are underpowered
        (n≈10-13, null sd 23-30%) and depth is confounded besides — driving toward a thing changes
        what is nearer. So the one axis that survives a revisit is left-to-right, and left-to-right
        is exactly what an ordering encodes. It also sidesteps Russian case entirely: «дом справа от
        заправки» needs declension this code has no business inventing, an ordering needs none.

        ⊙ Composed from the SET the place reliably holds, never from tracking one thing between
        visits: matched one-to-one the constituents read a weak +0.44σ, while «the landmark is AMONG
        the fixations» reads 0.96σ. The set is what is stable.

        ⚠ Composed ONLY WHILE STANDING HERE. `SpatialMap` is a global EGOCENTRIC map of the CURRENT
        scene — `shift` slides the whole field with egomotion — so the ordering can be read now and
        can never be reconstructed later by querying the map. Concepts the current scene cannot
        place keep their strength order instead of inventing a position for them."""
        got = self._place_concepts(view)
        if not got:
            return None
        names = [t for t, _ in got[:max(1, int(top))]]
        if len(names) == 1:
            return names[0]
        placed, unplaced = [], []
        for t in names:
            try:
                w = self._spatial.where(t)
            except Exception:
                w = None
            (placed if w is not None else unplaced).append((t, w[0] if w else 0.0))
        placed.sort(key=lambda tw: tw[1])              # left → right, the axis that survives a revisit
        return " · ".join([t for t, _ in placed] + [t for t, _ in unplaced])

    def _ahead_gaze(self, frame) -> "tuple | None":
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
        try:
            ahead = self.what_is_ahead(steps=1)
        except Exception:
            return None
        conf = float(ahead.get("confidence") or 0.0)
        # …the layouts exist only once a place has been seen — an eye that has not looked yet has
        # nothing to aim at, which is an answer, not an error
        want = (getattr(self, "_scene_look", None) or {}).get(ahead.get("view"))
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
        """What the road holds ahead — CONTENT, not a risk scalar, and a STRETCH ahead, not a view.

        Walk the succession from where the road is now and return where it lands, plus the predicted
        thing's MEMBERS: a chunk expands to what it was built from, so «what is there» comes back as
        the thing itself rather than a number about it. Nothing new had to be built to hold it — it
        is the same chunk-of-chunks the map is made of.

        ⊙⊙⊙ THE STEP IS A STRETCH OF ROAD (Igor 07-25: «маршрут это едешь десять минут, там светофор
        с заправкой, за ним направо»). It used to be a VIEW, and views are the wrong grain for a
        succession: measured on the driven route in the substrate's own terms, a view is recognised
        again 79% of the time and confuses with its NEIGHBOUR, while a stretch is recognised 94-100%
        and is nearly orthogonal to the others (+0.016 against +0.849 for its own return). The next
        STRETCH is predicted 80% where the next view was 55% — and one stretch-step covers the ten
        minutes rather than the next thirteen metres.
        ⊙ This is also why the horizon needs no walking rule: it was measured and it is ONE step
        («не знаю, где я» → «не могу подумать, что дальше» — a fresh place has no edges at all, so
        the organ is already honest). A horizon gets longer by the STEP getting bigger, not by
        walking further, and that is exactly what this change is.

        Returns {stretch, confidence, members, expect, place_name} — `members` are the stretch's own
        places, `expect` is the OBJECT the hippocampus has bound inside it (§4), so the prediction is
        «за поворотом дом» rather than an id, ready to ride into `feed_visual_field(expect=…)` as a
        top-down prior. `view` is kept as the strongest place INSIDE the predicted stretch, because
        the recogniser's prior and the act's foresight both want one place, not a span."""
        import numpy as _np
        segs = getattr(self, "_stretch_views", None)
        cur = getattr(self, "_stretch_last", None)
        _empty = {"stretch": None, "view": None, "confidence": 0.0, "span": None,
                  "members": [], "expect": None, "place_name": None}
        if segs is None or cur is None:
            return dict(_empty)
        conf = 1.0
        edges = getattr(self, "_stretch_edges", None) or {}
        for _ in range(max(1, int(steps))):
            nxt = edges.get(cur)
            if not nxt:
                return dict(_empty)
            total = sum(nxt.values())
            best = max(nxt, key=nxt.get)
            conf *= float(nxt[best]) / total if total else 0.0
            cur = best
        # …and WHAT IS IN IT — read off the stretch's own places, which is where the episodes hang.
        mem_views = [str(mk) for mk, _ in (segs._chunk_src.get(cur) or [])]
        expect, best_w, place, name = None, 0.0, None, None
        for mv in mem_views:
            got = self._place_concepts(mv)
            if got and got[0][1] > best_w:
                expect, best_w, place = got[0][0], float(got[0][1]), mv
                name = self._place_name(mv)
        # …and HOW LONG it is. «Едешь десять минут, потом направо» needs the member to have an
        # EXTENT, and the substrate's currency for that is its own change, not metres it cannot
        # measure: a stretch is how much world went by before the road turned over. Typical span,
        # because this stretch is the one that has not happened yet.
        spans = getattr(self, "_stretch_spans", None) or []
        return {"stretch": cur, "view": place or (mem_views[-1] if mem_views else None),
                "confidence": round(conf, 3),
                "span": round(float(_np.median(spans)), 3) if spans else None,
                "members": [p for _, p in (segs._chunk_src.get(cur) or [])],
                "expect": expect, "place_name": name}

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

        ⚠ Every field can be absent and NONE is invented. `name` needs things standing here to have
        been named, which on a road no one has taught is simply nothing — «знакомо» without a name
        is the honest answer and it is the one a place gives most of the time. `known` is DEEPENED,
        not «is this view in the store»: the store-membership reading is always true, so it would
        be a word that cannot fail (`place_reader_probe` B: 79% on a first lap against 100% on
        later ones — it separates, which is the whole reason to say it)."""
        bc = getattr(self, "_scene_views", None)
        v = getattr(self, "_scene_last", None)
        if bc is None or not v:
            return {}
        out: dict = {"view": v, "known": bool(getattr(self, "_scene_known", False)),
                     "n_places": len(bc._durable_chunks)}
        nm = self._place_name(v)
        if nm:
            out["name"] = nm
        try:
            a = self.what_is_ahead(steps=1)
            if a.get("view"):
                out["ahead_name"] = a.get("place_name")
                out["ahead_confidence"] = a.get("confidence")
        except Exception:
            swallowed()
        return out

    # How each grain of the discomfort organ SOUNDS when the body reports it. Not emotion words —
    # a load is not a feeling about anything, and naming it «тревога» would be the categorical
    # mislabel the project avoids. Each says what the BODY is doing.
    # ⊙ Вестибулярная грань РАЗДЕЛЕНА на две (08-05): у них разные причины — одна отвечает рулю,
    # другая педали, — и разные слова. Прежде обе приходили одним `hypot` и звучали как «мотает».
    _BODY_WORDS = {
        "vest_lat": "меня ведёт вбок сильнее обычного",
        "vest_lon": "меня вдавливает в сиденье и бросает вперёд сильнее обычного",
        "pressure": "вокруг теснее обычного, среда давит",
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

        ⊙ And the ONE indirect path is occupied by construction: `felt_cue` reads
        `_pending_felt_valence` — the affect the incoming MESSAGE re-evoked — in preference to
        `aux[0]`, so on the very turn someone asks, the question's own echo overwrites the body's
        tone. Nothing was going to leak through; a body needs its own channel.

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
        organ means. ⊙ It becomes a real interoceptive grain the moment a physical HRV sensor
        exists: `main_loop` already lets `breath_phase_from_rr` override the endogenous rhythm,
        and THEN breath carries its own information instead of echoing chem.
        ⊘ Nor as a RATE in the prompt: raw parameters are state narration, which this gateway
        deliberately dropped long ago (state shapes the reply through the sampling optics, never
        as text), and no body perceives its breathing as a number (Igor 2026-07-23)."""
        srcs = getattr(self.loop, "_disc_sources", None) or {}
        hot = sorted(((float(v), k) for k, v in srcs.items() if float(v) > 0.0), reverse=True)
        if hot:
            return [self._BODY_WORDS.get(k, k) for _v, k in hot]
        # ⊙ QUIET IS AN ANSWER, and saying so is not the same as saying nothing. Measured: with the
        # block absent at rest, «что ты сейчас чувствуешь» drew invented sensation — «как будто в
        # носу лежит пыль», and there is no nose. Silence and «nothing to report» are different
        # messages to a language organ: the first is a hole it fills, the second is content.
        # ⚠ Only once the body has actually been felt. A substrate whose grains have no rest-scale
        # yet has no bodily sense at all, and «ровно» would be a claim it cannot make.
        return (["в теле ровно, нагрузки нет"]
                if (getattr(self, "_disc_scales", None) or {}) else [])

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
        shape = getattr(self, "_episode_shape", None)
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
        view = eps[k][1]
        out: dict = {"view": view, "ts": stamps[k]}
        nm = self._place_name(view)
        if nm:
            out["name"] = nm
        return out

    def _relay_attend(self, modality: str, surprise: float) -> None:
        """Repetition suppression (relay attention, chunk 3) — attention as precision on prediction error
        (Feldman-Friston). A modality carrying only ROUTINE (surprise small against its OWN loudest scale)
        adapts and its precision falls toward HALF_SATURATED (biology's ~50% repetition suppression); a
        surprise at that scale restores it to 1 — the loud/looming input, the lamppost, breaks through.
        The scale is a decaying running MAX of the modality's surprise (substrate-relative, no magic bar).
        This is what keeps a jammed field from drowning the signal (probe: overload sank it to 0.65) and
        dims the self-driven road's routine flood WITHOUT a hand-coded exclude_sources filter — the flood
        is simply predictable, so it adapts out."""
        from core.suppression_posterior import HALF_SATURATED
        s = max(0.0, float(surprise))
        mx = max(s, 0.99 * float(self._relay_pe_max.get(modality, s)))   # decaying «loudest surprise» scale
        self._relay_pe_max[modality] = mx
        self._relay_attention[modality] = HALF_SATURATED + (1.0 - HALF_SATURATED) * min(1.0, s / (mx + 1e-6))

    def feed_image(self, image: "np.ndarray", label: "str | None" = None,
                   features: "dict | None" = None, act: "dict | None" = None,
                   gaze=(0.0, 0.0), right: "np.ndarray | None" = None) -> dict:
        """Vision path — the substrate SEES a frame. The Gabor retina writes the visual
        cortical slot (it binds with meaning via cross-time STDP, same machinery as
        text/audio); the DIFFERENCE from the previous frame is movement = a prediction-error
        surprise that moves the chemistry through the SAME appraisal as text/sound (no new
        engine). A single frame is near-meaningless — the substrate reacts to MOTION: static
        → ~0 surprise («мелькнуло»), a scene-cut → a jolt (NE-spike).

        The SURPRISE and the presence mark are gated by the RELAY's visual precision
        (`_channel_precision` on the visual slots): a fixation inside a saccade scan drops it to
        ~0 (the eye's own efference — «gazing across objects is me moving, not the world»), so the
        cross-fixation jolt neither startles NE nor marks the user present. This is `_saccading`
        (corollary discharge — the eye's own efference), which retired the old `appraise=False` flag.
        It is DISTINCT from the sleep gate: sleep dims the resonator DRIVE (via _channel_precision) but
        must NOT block waking, so a real frame still marks presence + can jolt NE to rouse even at night.

        `label` (a teacher's «это кошка») grounds the word to the frame's SHAPE ⊕ COLOUR —
        recognition runs on the orientation envelope (magno, pose-invariant) ⊕ colour opponency
        (parvo, the category cue), no VLM. See adapters/eye + vision_concepts."""
        import numpy as _np
        # Saccadic efference (corollary discharge) — TRUE while the eye is NOT scanning. During a scan
        # the gaze crossing objects is ME moving, not the world, so «did the world change» (the NE jolt)
        # and «is the user here» (presence) are suppressed. Distinct from the sleep gate, which dims the
        # resonator DRIVE (_channel_precision) but must not block waking — a real frame still rouses.
        _awake_to_frame = not bool(getattr(self, "_saccading", False))
        try:
            # ⊙ ОДИН РАСЧЁТ НА КАДР. Прежде признаки считались здесь для слота и ВТОРОЙ РАЗ ниже
            # ради огибающей (`_visual_features(image)` на холодном пути) — та же величина тем же
            # кодом дважды.
            feat = features if features is not None else self._visual_features(image, gaze, right)
            phases = _np.asarray(feat["phases"], dtype=float)
            vis_gain = _np.asarray(feat.get("vis_gain", _np.ones(phases.size)), dtype=float)
        except Exception:
            return {"seen": False}
        # СОБСТВЕННЫЙ АКТ ГЛАЗА В ПОЛЕ. Кадр целиком есть взгляд ПРЯМО и ШИРОКО — тоже акт, а не
        # его отсутствие; фиксация внутри скана присылает свой (`feed_visual_field`).
        # ⊙⊙ И СВЕДЕНИЕ ТУТ ЖЕ, ПОТОМУ ЧТО ОНО НЕ НАЗНАЧАЕТСЯ, А ЗАРАБАТЫВАЕТСЯ: команду вергенции
        # выдаёт сам глаз по своему биению, значит и ПОЧУВСТВОВАТЬ её можно только ПОСЛЕ взгляда.
        # Прежде здесь стоял постоянный `verge: 0.0` — акт, который никогда не совершался.
        self._feel_act(**(act if act else {"gaze": gaze[0], "gaze_y": gaze[1],
                                           "verge": float(feat.get("verge", 0.0) or 0.0)}))
        if phases.size == 0 or not _np.any(phases):
            return {"seen": False}          # flat / blank frame — a silent channel
        # Perceive — write the visual cortical slot (θ) + its envelope (r); binding in resonator.step().
        self._set_cortical_input_slot(*self.CORTICAL_VISUAL_SLOTS, phases, gain=vis_gain)
        # Parvo colour stream → its own slot; cross-time STDP binds colour with meaning + felt
        # exactly like the magno edges (silent on a greyscale frame). The «what is it» pathway —
        # real video shows category (cat vs dog) lives in colour, not in the achromatic edges.
        # …с ТОЙ ЖЕ сетчатки и по тем же полосам, что и форма: у кого две сетки, у того две правды.
        self._set_cortical_input_slot(*self.CORTICAL_CHROMATIC_SLOTS,
                                      _np.asarray(feat.get("chroma", _np.zeros(3)), dtype=float),
                                      gain=_np.asarray(feat.get("chroma_gain", _np.zeros(3)), dtype=float))
        if _awake_to_frame:                      # a SEEN frame = user present, but ONLY a real
            self._mark_user_activity()           # external one: a saccade scan-fixation is the eye
        #                                          moving (not the user), and a driven car POV /
        #                                          empty-room webcam are not either. Streaming
        #                                          (the camera presence channel itself is gone).
        # Movement = surprise: the frame-to-frame phase change, read under the substrate's
        # precision, drives NE/ACh via the existing appraisal (active inference — the
        # DIFFERENCE between frames is the signal). No FramePredictor: the previous frame IS
        # the prediction. Static → ~0; a cut → a jolt.
        # ⊙ БЫСТРЫЙ ПРЕДИКТОР — ЭТО ПРЕДСКАЗАНИЕ ИЗ СВОЕГО АКТА, если глаз двигался, и прошлый
        # кадр, если нет. «Прошлый кадр как есть» остаётся честным ровно тогда, когда акта не было.
        prev = feat.get("expect") if isinstance(feat, dict) else None
        if prev is None:
            prev = self._visual_expectation
        surprise = 0.0
        if prev is not None and getattr(prev, "shape", None) == phases.shape:
            from core.phase_memory import phase_proximity
            from core.projections import q_factor
            from core.appraisal import precision_weighted_surprise
            # TWO predictors, as the ear and the dialogue have — because with only one, precision has
            # nothing to weigh. This used to pass the SAME proximity in both slots
            # (`precision_weighted_surprise(prox, prox, focus)`), and the algebra collapses:
            # f·p + (1−f)·p = p. The Q-factor was computed, handed in, and could not possibly matter —
            # «precision-weighted» was decoration on a plain frame-difference.
            #   · fast   — the previous frame: the scene I am IN (sharp, local).
            #   · slow   — the visual «weather»: what the world has generally looked like (broad).
            # A focused substrate trusts the sharp local predictor, so a cut in the scene rattles it; a
            # diffuse one falls back on the weather and is hard to startle. Same shape as the dialogue's
            # thread-vs-weather blend, and now precision actually decides between them.
            prox_fast = float(phase_proximity(phases, prev))
            weather = getattr(self, "_visual_weather", None)
            prox_slow = (float(phase_proximity(phases, weather))
                         if weather is not None
                         and getattr(weather, "shape", None) == phases.shape else prox_fast)
            try:
                focus = float(q_factor(self.substrate.posteriors,
                                       body_phases=self.loop.state.body))
            except Exception:
                focus = 0.0
            surprise = precision_weighted_surprise(prox_slow, prox_fast, focus)
            # ⊗ ЗДЕСЬ СТОЯЛ ВЫКЛЮЧАТЕЛЬ: во время скана удивление ГЛУШИЛОСЬ целиком, потому что
            # прошлый слот не умел отличить движение глаза от движения мира. Теперь отличает
            # предсказание, и глушить нечего: собственный скачок УЖЕ вычтен, а остаётся ровно
            # остаток мира. Присутствие пользователя `_awake_to_frame` гейтит по-прежнему — это
            # другой вопрос («кто здесь»), и он к удивлению отношения не имеет.
            self._appraise_and_apply(surprise)
            self._emit_prediction_error("зрение", surprise, "резкая смена вида")
            self._relay_attend("visual", surprise)
        # Lived-vs-seen (§11), READ before WRITE (no self-match, like sound recognition):
        # the frame resonates with felt-bound VISUAL memories and re-awakens THEIR affect —
        # a sight echoing a charged moment colours the mood; one resonant with nothing
        # charged stays flat. Same _evoked_affect as text (shape-filtered → visual only).
        evoked_v = 0.0
        ev_val, ev_int = self._evoked_affect(phases)
        if ev_int > 0.0:
            evoked_v = float(ev_val)
            self.loop._pending_felt_valence = (
                float(self.loop._pending_felt_valence or 0.0) + ev_val)
        # Remember — a SEEN frame is a hippocampal episode (a visual signature bound to «how
        # I felt when I saw it»), but only when it's worth a memory: visually NEW (motion /
        # scene-change surprise) OR a CHARGED moment, else a neutral static frame isn't
        # re-stored every tick — density follows novelty + charge (§11 subjective time).
        # merge=False appends distinct: circular_similarity on visual phases would falsely
        # fold near frames AND overwrite the felt stamp (the cochlear path's reason too).
        # Recognise FIRST — a named view («дорога») carries its WORD into the memory's text so recall can
        # SAY it; an unlabelled cold view records the honest PERCEPT (movement) instead — never a bare «увиденное».
        seen_concept = None
        # ⊗ ЗАПАСНОЙ ПУТЬ БЫЛ ВТОРОЙ КОПИЕЙ ОГИБАЮЩЕЙ (08-11). `_visual_envelope` считал ту же
        # величину той же формулой — померено cos РОВНО 1.0000 на пяти входах, и не дешевле
        # (2.4 мс против 2.2). ⊙ Оба докстринга при этом заявляли себя ЕДИНОЙ точкой: один
        # «pure de-duplication», другой «train ⊕ test use ONE feature» — два решения одной
        # задачи, каждое считало себя единственным.
        _env = feat["envelope"]
        # ⭐⭐⭐⭐⭐ ОСМОТР КОПИТСЯ, А НЕ РЕШАЕТСЯ ПОФИКСАЦИОННО. Вещь есть бассейн над НЕСКОЛЬКИМИ
        # посадками (`see_thing`), и посадка внутри скана — не осмотр, а его член: скан закрывает
        # осмотр сам (`feed_visual_field`). Одиночный взгляд — осмотр из одной посадки, и это не
        # особый случай, а свойство вещи: малая влезает в фовею за раз.
        seen_concept = None
        if not getattr(self, "_saccading", False):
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
                seen_concept = _l.get("name")
                self.publish_thing(_l.get("key"))
            else:
                _c = self._thing_codes([_env])
                seen_concept, _s, _at = self._settle_thing(_c)
                # ⊙⊙ И УЗНАННОЕ ТОЖЕ КРУТИТ ШЕСТЕРЁНКУ. Публикуется яма, в которую поле ОСЕЛО, —
                #    иначе «что это» доходило бы до мышления только когда рядом стоит учитель.
                self.publish_thing(_at)
        felt = self._felt_context()
        # «стоит ли памяти» — SUBSTRATE-RELATIVE on a stream: the fixed bars (surprise 0.1,
        # |valence| 0.15) were tuned for occasional stills, but a live road keeps motion-surprise
        # above the one AND a post-crash mood above the other on EVERY saccade — 600 sim-s of
        # driving planted 13.3k «seen» episodes, «помнил каждый взгляд» (Igor: я не помню все
        # светофоры — только из ряда вон). Both bars now ride their OWN recent distributions
        # (mean+2σ, the house primitive): an episode takes an OUTLIER — a surprise beyond the
        # flow's norm or a charge SPIKE beyond the current mood (sustained gloom is a baseline,
        # not a per-glance memory). Sparse stills (few samples) keep the old fixed bars.
        from collections import deque
        s_hist = getattr(self, "_seen_surprise_hist", None)
        if s_hist is None:
            s_hist = self._seen_surprise_hist = deque(maxlen=120)
            self._seen_charge_hist = deque(maxlen=120)
        c_hist = self._seen_charge_hist
        val = abs(float(felt.get("valence") or 0.0))
        s_bar, c_bar = 0.1, 0.15
        if len(s_hist) >= 30:
            from core.phase_memory import adaptive_resonance_threshold
            s_bar = max(0.1, adaptive_resonance_threshold(list(s_hist), sigma_k=2.0))
            c_bar = max(0.15, adaptive_resonance_threshold(list(c_hist), sigma_k=2.0))
        s_hist.append(float(surprise)); c_hist.append(val)
        charged = val > c_bar
        memorable = surprise > s_bar or charged        # «из ряда вон» — the same gate, exposed
        if memorable:
            # a place-anchor is laid only on a memorable frame — «смотришь ≠ запоминаешь» (Igor
            # 07-21): novelty draws the eye, a consequence encodes. This is the SAME outlier gate
            # that keeps «seen» rare, so places ride the substrate's own significance signal
            # rather than a second one; the cold-start clause below is NOT memorable (a first
            # frame is not a landmark). Measured: gating drops place-anchors ~25× and the
            # survivors recur and separate far better than a random same-count set.
            self._frame_memorable = True
        if memorable or self._visual_expectation is None:
            self.substrate.phase_memory.add(
                phases, ts=float(self.loop.ts), merge=False,
                context={"source": "visual", "kind": "seen",
                         "text": (seen_concept or ("\U0001F441 что-то движется" if surprise > 0.35
                                                   else "\U0001F441 в поле зрения")), **felt})
        # Concept grounding (no VLM) — recognise the SHAPE by its orientation envelope (the
        # pose-invariant carrier the grounding probe found; raw phase drifts with pose). A
        # `label` from a teacher («это кошка») grounds the word to the shape attractor; with
        # repetition the teacher fades and vision-only names it. Recognition is predictive —
        # the envelope lands on the concept whose drawn shape it matches (substrate-relative).
        # (seen_concept was recognised above, before the memory write, so its word can enter recall)
        # ⊗⊗⊗⊗ ЗДЕСЬ СИДЕЛ ПЕРЕВОДЧИК МЕЖДУ ШЕСТЕРЁНКАМИ, И ОН СНЯТ 08-31. Зрение узнавало СЛОВО,
        # прогоняло его через ТЕКСТОВЫЙ кодировщик и клало эмбеддинг в слот СМЫСЛА — то есть кора
        # не поворачивалась от зрения, ей называли ответ словами (Игорь: «мышление при подаче
        # определённого портрета должно выдать слово, а не хранить в зрении слова ещё; это как
        # механизм шестерёнок — если зрение крутанулось вот так, шестерёнка слов выдала вот это»).
        # ⊙ Сцепление вместо перевода: ОСЕВШАЯ ВЕЩЬ становится узлом ОБЩЕГО ядра, а его портрет
        #   кора читает каждый тик через слот ВЕРЫ (`held_portrait` → `CORTICAL_BELIEF_SLOTS`,
        #   64 канала, 34% входа). Ни одного нового канала заводить не надо — см. `publish_thing`.
        # Causal followed_by between views is TEMPORAL (between FRAMES in a stream), NOT the saccade
        # order WITHIN one frame — that order is spatial co-occ (feeds the grid), not time-causality.
        # So feed_image does NOT plant followed_by here; the stream driver (process/stream.Stream)
        # plants the cross-frame transition and reads the generative prediction error, keeping
        # time-causality clean of gaze order (otherwise a cut never surprises — the saccades already
        # «saw» both concepts in one frame).
        self._visual_expectation = phases.copy()
        # …and the slow «weather» habituates behind it — a circular EMA of everything the eye has seen,
        # so «what the world usually looks like» is LEARNED rather than assumed. Same habituation the
        # dialogue's weather uses; a familiar room stops being news.
        import numpy as _np_w
        _w = getattr(self, "_visual_weather", None)
        if _w is None or getattr(_w, "shape", None) != phases.shape:
            self._visual_weather = phases.copy()
        else:
            _a = self._visual_weather_alpha
            _c = _a * _np_w.cos(_w) + (1.0 - _a) * _np_w.cos(phases)
            _s = _a * _np_w.sin(_w) + (1.0 - _a) * _np_w.sin(phases)
            self._visual_weather = _np_w.arctan2(_s, _c) % (2 * _np_w.pi)
        s0, s1 = self.CORTICAL_VISUAL_SLOTS
        return {"seen": True, "surprise": round(float(surprise), 3),
                "evoked_valence": round(evoked_v, 3),
                "recognised": seen_concept,
                "slot_start": s0, "slot_end": s1}

    def feed_visual_field(self, frame: "np.ndarray", label: "str | None" = None,
                          n_fixations: int = 1,
                          expect: "str | None" = None, mu: float = 0.0,
                          frame_right: "np.ndarray | None" = None,
                          frame_wide: "np.ndarray | None" = None,
                          law: "dict | None" = None,
                          gaze: "tuple[float, float] | None" = None) -> dict:
        """The eye SCANS a scene — saccades the fovea across it and feeds each fixation through
        feed_image (perceive + recognise + close the loop). A whole frame drowns the object in
        background (real video: cat/dog ~68%); the fovea ON the object resolves it (~85%). The
        fixation SEQUENCE is the scene — distinct objects via inhibition-of-return, the source of
        visual co-occurrence + followed_by that a single whole-frame read never had. Reuses
        feed_image per fixation (no new recogniser); saccades only choose WHERE the fovea lands.
        The teacher's label grounds the FIRST fixation (centre-biased → the main object). See
        process/saccade + docs/eye.md.

        `expect`/`mu` — the STANDING expectation the caller held BEFORE this frame arrived (Stream
        predicts the next view from the previous tick's awareness). It rides into each fixation as a
        top-down prior, PRECISION-WEIGHTED exactly as `recognise_form`: bottom-up reads first, a sharp
        percept is never overridden, and only an AMBIGUOUS one is tipped toward the expectation. So the
        eye now perceives what it expects to see — while «честно не знаю» survives (an unknown thing
        stays unknown, it does not become the expectation)."""
        import numpy as _np
        from process.saccade import saccade
        arr = _np.asarray(frame)
        # ⭐⭐⭐⭐⭐ ГЛУБИНА БОЛЬШЕ НЕ ПРИХОДИТ СБОКУ — ЕЁ ДАЁТ СВЕДЕНИЕ. Здесь стоял второй путь
        # к дальности: карта, заработанная Ψ (`_earn_depth` → `video._earned_disparity`), которую
        # надо было ещё и прочитать в пикселе фиксации. У пары глаз «на сколько я свёлся» и «как
        # далеко это» — ОДНО ЧИСЛО, и оно уже вынуто фиксацией (`Eye.fixate`).
        # ⊗ И путь этот НЕ ИСПОЛНЯЛСЯ ВОВСЕ: ездовой тик звал `_recognise_step(frame, None, …)`,
        # то есть `earned=None`, а `frame_right` сюда не передавал — значит `depth` был `None`
        # всегда, `d_at` был `None` всегда, и ось z карты мест не кормил НИКТО. Мёртвый провод в
        # три этажа, из которых снесён теперь весь.
        # ⊙ КАСКАД: ширина ИСТОЧНИКА объявляется здесь, из самого кадра — дальше каждый орган берёт
        # свою плотность (банк на опорном шаге пикселя, глубина и грани на полной). Руками масштаб не
        # задаётся: объявление, разъехавшееся с данными, и есть молчаливый стык.
        exp = (expect or "").strip() or None
        mu = max(0.0, float(mu))
        # ⊘ «Deep thought steals the fovea» стояло здесь РУЧНЫМ правилом: при фокусе «по кругу» /
        # «прошлое» число фиксаций делилось пополам. Правило описывало верную феноменологию («задумался,
        # фовеа пропадает»), но списком состояний и по своей шкале. С 07-26 то же делает ФИЗИКА: то, что
        # держит мысль, соперничает с восприятием в одном поле (`belief_core` §8) — и не для двух
        # названных состояний, а для любого удержания, ровно в меру его силы. Удалено; замена мерена
        # ниже по тракту, а не заявлена.

        def foveate(frame, gaze):
            """⊙⊙ ПОСАДКА НЕ УЗНАЁТ. Здесь стояло узнавание НА КАЖДОЙ ФИКСАЦИИ, и это ошибка
            уровня: один взгляд структурно ненадёжен (точно на вещь 100%, промах 1.1° — 20-40%), а
            садится саккада куда попало внутри вещи (`landing_probe`). Личность живёт на этаже
            ВЕЩИ, то есть у ОСМОТРА, и спрашивается ОДИН раз — когда скан кончился. Фиксация делает
            своё: смотрит и впитывает вид в стоячее поле."""
            try:
                return None, 0.0, self._visual_features(frame, gaze, frame_right, frame_wide)
            except Exception:
                return None, 0.0, None
        # The expectation AIMS THE GAZE: if the thing I expect to see next has a place on the map,
        # the fovea is pulled there before the frame is even scanned («жду машину → смотрю, где машины
        # бывают» — contextual guidance). Salience still multiplies through, so a loud surprise wins.
        bias = None
        if exp is not None and mu > 0.0:
            try:
                w = self._spatial.where(exp)
                if w is not None:
                    bias = (w[0], w[1], mu)
            except Exception:
                bias = None
        if bias is None:
            bias = self._ahead_gaze(arr)     # nothing named to look for → let the PLACE aim the eye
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
        _hold = getattr(self, "_gaze_hold", None)
        if _hold is None:
            _hold = self._gaze_hold = {}
        # ⭐ ВЗГЛЯД, УЖЕ ВЫБРАННЫЙ НА ЭТОМ КАДРЕ, ПРИНИМАЕТСЯ, А НЕ ВЫБИРАЕТСЯ ЗАНОВО. Ездовой тик
        # ставит фовею до того, как позвать этот вход, и второй выбор дал бы ВТОРУЮ фовею на том же
        # кадре (мерено: `hold_gaze` 4.2 вызова за тик при двух состояниях). Держатель теперь один
        # и общий, поэтому принятый взгляд в него же и записывается — иначе `see_object` и мозаика
        # прочитали бы прошлое положение глаза.
        if gaze is not None:
            _hold["gaze"] = (float(gaze[0]), float(gaze[1]))
        # ⊙ ОДИН ПРЯМОЙ ВЗГЛЯД НА КАДР, И ЕГО ЧИТАЮТ ОБА: саккадное поле берёт его энергию как свой
        # ландшафт, сведение берёт его же как ПРЕДСАККАДНУЮ ПЕРИФЕРИЮ. Прошлый взгляд держится
        # рядом — биение во времени и есть движение, второго органа для него не нужно.
        _, _fr_scan, _pre_sight = self._eye_frame(arr, frame_right, frame_wide)
        fixations = saccade(arr, foveate, n_fixations=n_fixations,
                            prev=getattr(self, "_visual_field_prev", None), bias=bias, hold=_hold,
                            gaze=gaze, sight=_pre_sight,
                            # ⊙ ПОЛЕ ИДЁТ В СКАН: ландшафт есть его ОСТАТОК, и оно же впитывает
                            #   каждую фиксацию через `foveate` ⇒ возвратное торможение выходит
                            #   само, писать его рукой больше не нужно.
                            field=getattr(self, "_inner_eye", None),
                            # ⊙ РАЗЛОЖЕННЫЙ КАДР В СКАН: следующий взгляд читается ОТСЮДА, значит
                            #   вид при нынешнем взгляде нужен на каждой фиксации, а взгляды по
                            #   разложенному кадру ходят даром.
                            frames_obj=_fr_scan)
        self._visual_field_prev = _pre_sight
        aH, aW = arr.shape[:2]                       # hold the scan's fixations (norm pos + foveal crop) so the
        self._last_fixations = [((f["pos"][0] / aW, f["pos"][1] / aH), f["foveal"])   # recall can MOSAIC them —
                                for f in fixations]   # «the picture of the whole built from saccades», not one fovea
        # Saccadic efference (corollary discharge) — WHILE the eye scans across fixations the gaze
        # crossing objects is ME moving, not the world. `_saccading` tells each fixation's feed_image to
        # mute its cross-fixation NE jolt + presence mark (this retired the appraise=False flag), and the
        # visual channel's DRIVE precision drops so the scan doesn't push the resonator. Two separate
        # effects of one efference — one on «did the world change», one on drive; both cleared after.
        # WHERE AM I — read once per FRAME, before the fovea starts picking things out of it. A place is
        # the whole field's layout, so it is not a per-fixation question: the fovea answers «what is
        # that», the spatial envelope answers «which place is this». Two reads of one frame, and they
        # want opposite things from the same Gabor bank (§2quinquies) — hence a separate organ.
        place = self.see_place(arr)
        # ⊗⊗⊗⊗ ЗДЕСЬ ЗВАЛСЯ ОБЪЕКТНЫЙ ЭТАЖ, И ОН СНЕСЁН 08-27. Он резал маски из карты дальности и
        # описывал вырезанное гранями — сегментация-первой, которой в целевой нет вовсе: у честного
        # глаза масок нет, есть моды при взгляде и собственный акт. И он НИЧЕГО НЕ ПРОИЗВОДИЛ:
        # его собственная проба записала «масок на кадр медиана 0, найдено 0 из 1023 вещей», а
        # прогон 08-27 дал 0 объектов на 12 ездовых кадрах и 0 на карточке с буквой.
        # ⊘ Замена названа и не построена: объект есть ЧАНК НАД ФИКСАЦИЯМИ, а границу вещи режет
        # ВЕРГЕНЦИЯ (`docs/eye.md` §4). До неё объектной личности у восприятия нет — и это честнее,
        # чем 900 строк, отдающих пустой список.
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
        self._frame_memorable = False    # set by feed_image's «из ряда вон» gate; consumed by _lay_episodes
        scene = []
        attended = []            # (fixation, concept-or-None) — the object half of each episode below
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
            self.feed_image(arr, gaze=_gz, features=f.get("features"))   # reuse the look from foveate;
            #     surprise/presence are muted by the dropped visual precision above
            attended.append((f, None))
        self._saccading = False
        # ⭐⭐⭐⭐⭐ ОСМОТР ЗАКРЫВАЕТСЯ ЗДЕСЬ, И ЗДЕСЬ ЖЕ РОЖДАЕТСЯ ВЕЩЬ. Скан отдал посадки; вещь есть
        # БАССЕЙН НАД НИМИ, а не свойство одной из них — один взгляд структурно ненадёжен, а садится
        # саккада куда попало внутри вещи (`landing_probe`). Нулевая посадка выброшена как
        # унаследованный взгляд; если их всего одна, осмотр состоит из неё, и это не особый случай.
        _views = [(f.get("features") or {}).get("envelope") for f in (fixations[1:] or fixations)]
        _views = [v for v in _views if v is not None]
        _laid = self.see_thing(_views, label=label)
        for _n in (_laid.get("names") or []):
            if _n and _n not in scene:
                scene.append(_n)
        # ⊙⊙⊙⊙ И ВОТ ГДЕ СЦЕПЛЯЮТСЯ ШЕСТЕРЁНКИ: осевшая вещь садится узлом в ОБЩЕЕ ядро, портрет
        # которого кора читает каждый тик через слот ВЕРЫ. Ни одного нового канала — см. `publish_thing`.
        self.publish_thing(_laid.get("key"))
        # ⊙ КАРТА МЕСТ ПИШЕТСЯ ОСМОТРОМ, А НЕ ПОСАДКОЙ, и ключом ей теперь служит сама вещь, а не
        # слово о ней: «место есть акт» (роадмап ④) начинается с того, что адресуемое перестаёт
        # быть строкой из словаря зрения.
        # ⊙ ОСЬ Z — СОБСТВЕННОЕ СВЕДЕНИЕ ФИКСАЦИИ. Не карта дальности, прочитанная в пикселе, а
        # угол, на который глаз свёлся, чтобы эту вещь увидеть: у пары глаз это одно число.
        # ⊗⊗ ЗДЕСЬ СТОЯЛО `float(_dpx) / 24.0` — предельный диспаритет, ЗАШИТЫЙ ЧИСЛОМ, которого у
        # органа нет: его предел есть σ КЛЕТКИ, и она разная у каждого кольца. ⊗ Замена отношением
        # к медиане сцены опровергнута замером (`place_z_probe`: 0.3738 против 0.4470) — медиана
        # гуляет от кадра к кадру и входит в число шумом. ⇒ зажим берётся у ОРГАНА: σ фовеальной
        # полосы в пикселях ЭТОГО источника (0.4401 — вровень с прежним), и ни одного своего числа.
        if _laid.get("key") and fixations:
            try:
                _f0 = fixations[1] if len(fixations) > 1 else fixations[0]
                _ft = _f0.get("features") or {}
                _dpx, _dsg = _ft.get("depth_px"), _ft.get("depth_sigma_px")
                d_at = (None if _dpx is None or _dsg is None or (_dpx + _dsg) <= 0.0
                        else float(_dpx) / float(_dpx + _dsg))
                self._spatial.place(_laid["key"], _f0["pos"], arr.shape, depth=d_at)
            except Exception:
                swallowed()
        # …and the two branches finally MEET: where I am ⊗ what stands here, laid as one episode —
        # then the place is asked to SAY ITSELF, while the scene that makes the ordering readable is
        # still the one in front of the eye (the spatial map is egocentric and current, §_place_name).
        self._lay_episodes(place, attended)
        if place is not None:
            place["name"] = self._place_name(place.get("view"))
        # READ the spatial map back — «X справа/ниже/ближе Y» from the phase field (the map was only
        # WRITTEN before; relation() had no caller). So a scene of ≥2 recognised objects carries their
        # layout, not just their names — «что где», the read side of position-as-phase.
        spatial = []
        for _i, _a in enumerate(scene):
            for _b in scene[_i + 1:]:
                rel = self._spatial.relation(_a, _b)   # _b with respect to _a
                if rel and (rel["horiz"] != "—" or rel["vert"] != "—" or rel["depth"] != "—"):
                    spatial.append({"a": _a, "b": _b, "horiz": rel["horiz"],
                                    "vert": rel["vert"], "depth": rel["depth"]})
        # ⊙ ФИКСАЦИЯ ДОКЛАДЫВАЕТ И СВОЁ СВЕДЕНИЕ. Акт не считается совершённым, пока его не видно
        # наружу: `verge` — на сколько глаз свёлся, `depth_px` — та же величина как дальность.
        # ⊗⊗⊗⊗ ПАРА ОБЪЯВЛЯЕТСЯ ВСЛУХ, И ФАКТ БЕРЁТСЯ У ГЛАЗА, А НЕ У ТОГО, КТО ПЕРЕДАЛ КАДРЫ.
        # Правый кадр может прийти и всё равно не дать биения (иная форма, иной источник), поэтому
        # «есть ли пара» спрашивается у того, кто СВОДИЛ. Без пары умирают ровно два чтения —
        # дальность (`nan`) и сведение (ноль), — а личность, слот, заметность и цвет продолжают
        # работать: одноглазый вход не хуже, он ТИХО отключает половину органа. Теперь не тихо.
        return {"scene": scene, "n_fixations": len(fixations),
                "spatial": spatial,
                "paired": bool(getattr(_pre_sight, "paired", False)),
                "place": place,          # WHICH place this frame is — «я это видел», or a view just laid
                "fixations": [{"pos": f["pos"], "concept": f["concept"],
                               "score": round(f["score"], 3),
                               "verge": (f.get("features") or {}).get("verge"),
                               "depth_px": (f.get("features") or {}).get("depth_px")}
                              for f in fixations]}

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
                         ui: bool = False, objects: bool = True,
                         # ⊙ ПЕРИФЕРИЯ приходит своей парой (кадр ⊕ свой закон) и НЕ подменяет
                         # острый кадр: у неё другая оптика, и смешивать их одним именем значило бы
                         # завести одно число свойством двух сенсоров.
                         frame_wide=None, wide_law=None) -> dict:
        """Streaming vision — one frame of a continuous video (webcam / clip) through the STATEFUL
        Stream: one tick of the eye over a frame
        as a riding attractor through view-changes.
        Holds the frame window + tracker + scene map ACROSS calls (unlike one-shot feed_image). Returns
        the per-frame trace. ⊙ ВИДЫ для UI идут только при `ui=True`, а РАЗБОР внутри них — только при
        `objects=True` (галочка зрителя): первое про вызывающего, второе про его выбор — см. ниже."""
        vs = getattr(self, "_video_stream", None)
        if vs is None:
            from process.stream import Stream
            vs = self._video_stream = Stream(self)
        import time as _time
        self._last_stream_wall = _time.time()   # live sensorimotor stream = NOT rest (autonomic reads this:
        #                                         консолидация ждёт тишины — вождение не покой, 2026-07-02)
        # AGENCY BACKFILL — close the command→outcome loop: the PREVIOUS tick's motor act gets its lived
        # outcome stamped now (crash → bad, survived → mildly good). This is what teaches «that command led
        # here» — the same outcome_rpe primitive the verbal "respond" act uses, now on "drive". The
        # prospective brake then recognises the felt-config that tends to end badly and eases off ahead.
        prev_motor = getattr(self, "_pending_motor_entry", None)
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
                # ⚠ И это ещё не полноценная цель: маршрут как таковой (`_stretch_expect`) ждёт
                #   кругов, а эпистемический драйв до педали не доходит. Здесь стоит минимальная
                #   честная форма — «моё продвижение там, где я намерен ехать».
                _vs0 = getattr(self, "_video_stream", None)
                # ⊙ ТЕМП одной единицей: доля проектного (`video._pace_abs`). Умолчание 0.0 честно —
                # оно означает «глаза нет», а не «стою»: без потока темп не измеряется вовсе.
                _pace = float(min(1.2, max(0.0, float(getattr(getattr(_vs0, "body", None), "pace", 0.0) or 0.0))))
                _gs = float((getattr(self, "_disc_scales", None) or {}).get("vest_lon", 0.0)) or 1e-3
                # ⊙ прожитое продольное — из закона источника, как и вся остальная поза тела
                _answered = float(min(1.0, max(-1.0,
                                               float((depth_law or {}).get("g_lon", 0.0)) / _gs)))
                prev_motor.outcome_rpe = 0.15 * (
                    (0.0 if bool(offroad) else _pace) + prev_thr * _answered)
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
            # …and it joins the TAKE — the running record of what acting here has been paying,
            # which is what the pedal's vigor reads (the dopamine tone, one floor below the
            # per-act signal). Kept here, at the one moment an outcome becomes known.
            # ⊗⊗ …И В ОКНО ПОПАДАЮТ ТОЛЬКО АКТЫ. Вигор есть «насколько тут окупается ДЕЙСТВИЕ»,
            # поэтому кадр, в котором я не действовал, не свидетельствует о действии ВООБЩЕ —
            # ни за, ни против. Прежде он свидетельствовал ПРОТИВ (−0.05), и это была половина
            # замка педали; стоило снять штраф, как обнажилась вторая половина той же ошибки:
            # ноль-исход попадал в окно и считался окупившимся (доля ≥0 взлетела до 96%, мерено).
            # Обе беды — одна: НЕ-АКТ СУДИЛСЯ КАК АКТ. Порог тот же, что стоял в снятой ветви.
            if abs(prev_thr) > 0.1:
                _vh = getattr(self, "_vigor_hist", None)
                if _vh is None:
                    from collections import deque as _dq
                    _vh = self._vigor_hist = _dq(maxlen=_VIGOR_SLOW)
                # ⊙⊙ В окне лежит САМ АКТ, а не копия его исхода. Копия была молчаливо
                # УСТАРЕВАЮЩЕЙ: след пригодности переписывает `outcome_rpe` подъезда задним
                # числом, когда авария всё-таки случилась (за тем он и нужен), — и вигор этого
                # пересмотра не видел ВООБЩЕ, продолжая считать те акты окупившимися. Ссылка
                # делает пересмотр видимым сама, и копия исчезает вместе с расхождением.
                _vh.append(prev_motor)
            # …and this outcome colours the ROUTE — harm here (a crash, a bad scrape) raises a rolling
            # «how badly it's going» that the next reper stamps onto the place, so the world beyond the
            # turn is remembered as RISK, not geometry. A clean stretch lets it fade (max of decay, new).
            _harm = max(0.0, -float(prev_motor.outcome_rpe))
            self._route_recent_harm = max(0.9 * float(getattr(self, "_route_recent_harm", 0.0)), _harm)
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
            # CREDIT WHERE THE CAUSE WAS — eligibility trace, not «blame the last twitch»: at the thin
            # cadence the single-entry backfill pinned the whole toll on the command ~60ms before impact,
            # while the commands that CAUSED it (the fast entry 0.5-1.5s earlier) kept their «moved»
            # +0.12 — actively wrong credit, hence statistics-slow learning (Igor: люди не учат через
            # 500 аварий — словил, научился). Spread the toll back over the approach with a ~0.6s decay
            # (the physical timescale of a corner entry), never lifting an already-worse stamp.
            try:
                import math as _math
                _toll = 0.65 + 0.5 * float(crash_speed)
                # AGE from the entry's own sim-time, not entries-walked × dt: selective encoding
                # leaves gaps in the log (steady cruise isn't stored), so a hop-count age would
                # over-reach the ~0.6s decay window. The true elapsed time is honest under any
                # storage density (near a crash the danger ticks ARE all stored — distinct signatures).
                # ⊗⊗⊗⊗ ЭТОТ СЛЕД НЕ ИСПОЛНЯЛСЯ НИ РАЗУ (найдено 08-05). Он ходил по `action_log`
                # в поисках записей `action == "drive"`, а ездовой акт пишется с `store=False`
                # («It is no longer STORED») и в журнал НЕ ПОПАДАЕТ ВОВСЕ — единственная запись
                # «drive» во всём проекте именно такая. То есть механизм, чей комментарий выше
                # обещает чинить «actively wrong credit, hence statistics-slow learning», молча
                # обходил пустоту: цикл проходил чужие записи и выходил ни с чем. Классический
                # тракт, питающийся нулём, и поймал его не счётчик, а вопрос «а где эти записи».
                # ⇒ Акты держатся СВОИМ коротким следом: ссылки живы ровно столько, сколько нужно
                # окну кредита (~1.5 с), и `outcome_rpe` проставляется тем же объектам, что уходят
                # в окно вигора. Хранилище тут ни при чём — нужна ДОСЯГАЕМОСТЬ, а не персистентность.
                _now = float(self.loop.ts)
                for _e in reversed(getattr(self, "_motor_recent", ()) or ()):
                    _age = _now - float(_e.ts)
                    if _age > 1.5:
                        break
                    _stamp = -_toll * _math.exp(-_age / 0.6)
                    if _e.outcome_rpe is None or _stamp < float(_e.outcome_rpe):
                        _e.outcome_rpe = _stamp
            except Exception:
                swallowed()
            try:
                # RISING EDGE for EVERY kind, not just off-road: an incident is told once per
                # episode — scraping the same wall (or the same duel replayed across consecutive
                # crashed samples) is ONE lived event, not a story per frame. Under a crash storm
                # the per-sample retellings each cost an ingest thread (embedder HTTP + phases)
                # and strangled the free-run loop through the GIL (probe 2026-07-05).
                _k = int(crash_kinds) & ~int(getattr(self, "_prev_crash_kinds", 0))
                parts = []
                if _k & 2:
                    parts.append("проехал на красный — удар")
                if _k & 4:
                    parts.append("столкнулся со встречной машиной")
                if _k & 8:
                    parts.append("врезался в машину на перекрёстке")
                if _k & 16:
                    parts.append("сбил пешехода")
                # ⊗ «Вылетел с дороги» ЖИЛ ЗДЕСЬ и ушёл отсюда (08-05): съезд перестал быть ударом,
                # а этот блок стоит внутри `if crashed:` — то есть рассказ о съезде выходил только
                # тогда, когда рядом случался НАСТОЯЩИЙ удар. Переход живёт ниже, у уровня.
                if parts:
                    if float(crash_speed) > 0.8:
                        parts.append("на скорости")
                    from process.chat import ingest_text_to_wave
                    import threading as _th
                    # OFF the sensing thread: the cochlear encode is ~2s of CPU, and inline it
                    # froze the drive loop DEAD for seconds at every significant incident (the
                    # probe showed 0Hz windows every ~15s — the «падает до 3Гц» Igor watched).
                    # The episode settling a beat after the moment is honest — it does in a
                    # head too. Incidents are rare: one short-lived thread each.
                    _th.Thread(target=ingest_text_to_wave,
                               args=(self, "за рулём: " + ", ".join(parts)),
                               kwargs={"source": "drive_incident"}, daemon=True).start()
            except Exception:
                swallowed()
        if not parvo:                        # crash channel (pain + episodes + edge state) is thin-owned
            self._prev_crash_kinds = int(crash_kinds) if crashed else 0
            _bl = depth_law or {}            # ⊙ тело — из закона источника, не из рук зовущего
            self._feel_load(float(_bl.get("g_lat", 0.0)), float(_bl.get("g_lon", 0.0)))
            self._feel_gravity(_bl)          # …и ТОТ ЖЕ факт тела — модами в поле, а не только тонусом
            # ⊙⊙ ПОЛОТНО ПОД КОЛЁСАМИ — УРОВЕНЬ, и живёт он тут, а не в маске ударов. Съезд и возврат
            # суть ДВА ПЕРЕХОДА одного уровня; наказание за состояние их не различает вовсе — оно
            # бьёт одинаково и на первом кадре в траве, и на трёхсотом, и потому не говорит, какое
            # действие помогает. Переход же есть следствие АКТА, и его можно прожить.
            _off = bool(offroad)
            self._offroad_entered = _off and not bool(getattr(self, "_offroad", False))
            self._offroad = _off
            if self._offroad_entered:
                try:                         # тот же примитив эпизода, что у ударов — но по переходу
                    from process.chat import ingest_text_to_wave
                    import threading as _th
                    _th.Thread(target=ingest_text_to_wave, args=(self, "за рулём: вылетел с дороги"),
                               kwargs={"source": "drive_incident"}, daemon=True).start()
                except Exception:
                    swallowed()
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
                              frame_wide=frame_wide, wide_law=wide_law)
        # ⊗ `stereo` в следе стоял на `_depth_map` — карте, у которой НЕ БЫЛО ПИСАТЕЛЯ ни одного:
        #   потребитель без производителя, читавшийся как «стерео живое/мёртвое». Снят с Ψ.
        if trace.get("thin"):             # тонкий ход: показа нет (иерархия, маски, мозаика —
            self._motor_emit(trace, dt)   # виды толстого), сразу к рулю и наружу. ⊙ Толстый ли
            return trace                  # тик, знает ТРАКТ, а не зовущий — он и говорит в следе.
        if parvo:                         # parvo publishes HELD perception state and leaves: no UI
            return trace                  # payload (that feeds the browser-camera HTTP path; FreeRun
            #                               drops the trace) and no motor — the wheel is thin's organ
        # ⊙⊙⊙⊙ ПОКАЗ ОБЪЯВЛЯЕТ ВЫЗЫВАЮЩИЙ, И ПО УМОЛЧАНИЮ ЕГО НЕТ (Igor 08-01: «вырезать из UI всё,
        # что считается только для UI, и показывать только то, что и так считалось»). Ниже — ВИДЫ:
        # уменьшенные копии удержанного состояния, картинки в PNG, распознанная строка. Ни один из
        # них тику не нужен; пока никто не смотрит, они чистая трата, и платили её ВСЕ пробы.
        if not ui:
            # ⚠⚠ МОТОР — НЕ ПОКАЗ, И ОН ИДЁТ ВСЕГДА. Первая редакция этого гейта возвращалась ОТСЮДА,
            # перепрыгивая `_motor_emit` внизу, — субстрат переставал выдавать команду на ТОЛСТЫХ
            # тиках, и вождение уехало с 0.0 на 29.0 съездов. Поймал ездовой гейт; ни один счётчик
            # не помог бы — работа не падала, она просто не доходила до руля.
            self._motor_emit(trace, dt)
            return trace
        # ⊙ РАЗБОР — ВЫБОР ЗРИТЕЛЯ, а не свойство вызывающего. `ui` отвечает «есть ли кому
        # смотреть» (проба — нет, браузер — да); эта галочка отвечает «какие виды он хочет».
        # Слить их в один флаг нельзя: гейт `ui` стоит ВЫШЕ отзыва, и объектная галочка молча
        # выключала бы чужую («строить образ»).
        if objects:
            # ⊗⊗⊗⊗ ТРИ ВИДА СНЯТЫ — ИХ ИСТОЧНИКОВ НЕТ В ТИКЕ, И ОБ ЭТОМ МОЛЧАЛ ПРОГЛОЧЕННЫЙ
            #   `except`. МЕТКА вещи бралась у `_last_label`, СОГЛАСОВАННОСТЬ ДВИЖЕНИЯ — у
            #   `coherence_preview()`, ЧТЕНИЕ — у `_read_map`/`_read_scan`/`read_line()`: ни одного
            #   из этих имён у нынешнего тика нет (буквы, рисование и скан чтения снесены вместе со
            #   своим этажом). Причём порядок делал дефект двойным: `coherence_preview()` бросал
            #   `AttributeError` РАНЬШЕ блока чтения, поэтому до чтения исполнение не доходило
            #   ВООБЩЕ — мёртвое пряталось за мёртвым, и оба выглядели «просто не сработали».
            # ⊙ Осталось то, у чего источник живой: ФОВЕЯ — куда глаз смотрит сейчас.
            try:
                fov = getattr(vs, "_last_fovea", None)
                if fov is not None:
                    trace["object_fovea"] = fov              # {cx, cy, r} norm — the bright round high-acuity focus
                    trace["object_bbox"] = [round(fov["cx"] - fov["r"], 3), round(fov["cy"] - fov["r"], 3),
                                            round(2 * fov["r"], 3), round(2 * fov["r"], 3)]
            except Exception:
                swallowed()
        # ⊗⊗⊗⊗ ЗДЕСЬ СТОЯЛИ ДВА ВИДА — `memory_thumbs` (PNG ⊕ реконструкция на КАЖДЫЙ кадр) и
        # `scene_recall` (мозаика скана). Оба были ЕДИНСТВЕННЫМИ живыми потребителями СТАРОГО БАНКА:
        # прослежено по вызовам 08-28 — `encode_local` → `_last_feat` → сюда, `reconstruct_silhouette`
        # и цвет → сюда же. То есть 637 строк двух адаптеров существовали, чтобы красить браузерную
        # картинку. Игорь: «мозаику сноси, оба адаптера одним разрезом; UI я потом буду урезать
        # сильно, на него не ориентируемся». Сняты вместе с адаптерами.
        self._motor_emit(trace, dt)
        return trace

    def _motor_emit(self, trace, dt) -> None:
        """MOTOR — active inference, NOT a formula (chunk 1's steer=fovea was a hardcoded reflex, dropped).
        The substrate EXPLORES the wheel: steer is a smooth random foray (an OU walk — a hand feeling for
        the wheel, not a jerk) around the reflex prior, refined by the outcome-weighted policy pull; a
        crash is PAIN (startle + rpe), energy modulates only the foray amplitude. Runs on EVERY tick —
        thin (the fast steering layer) and thick — off the freshest HELD perception features."""
        import numpy as _np
        energy = float(getattr(self.substrate, "energy", 0.5))
        # REAL inter-frame interval in 180ms design ticks (the browser stamps dt) — the trend, the OU
        # noise and the smoothings below are per-interval processes; unscaled they'd speed up or slow
        # down with server load (the audit measured 1.5Hz against the 5.5Hz design).
        _rel = float(_np.clip((float(dt) if dt else 0.18) / 0.18, 0.25, 8.0))
        # ⊙ ПЕДАЛЬ НЕ ПРЕДСКАЗЫВАЕТ СВОЙ ИСХОД: исход есть «продвинулся ли я по своему пути», и
        # отвечает на него МИР, а не команда.
        amp = 0.45 * max(0.3, energy)                   # foray wide enough to actually TRY the wheel (±0.6
        #                     corners), OU std ≈ amp·1.9; depleted → smaller forays (caution), not a газ formula
        # reflex-led steering, smoothed — a driver doesn't SAW the wheel (Igor: «маятником влево-вправо»);
        # the foray is a SMALL dither for exploration, not a swing. Speed/gas keep the wide foray.
        # time-honest smoothing: the inertia coefficients are per-180ms-tick → exponentiate by the real
        # interval (a slow frame relaxes further), and the OU dither diffuses with √interval.
        # ⚠ The wheel's dither used to be annealed by `conf` (`0.06·(1−conf)`) and never annealed,
        # because conf never moved. It is written flat at the value that was actually in force;
        # annealing returns if a real «how much do I know this» ever exists.
        _a, _b = 0.40 ** _rel, 0.85 ** _rel
        self._motor_steer = getattr(self, "_motor_steer", 0.0) * _a + _np.random.normal(0.0, 0.024 * _np.sqrt(_rel))
        self._motor_throttle = getattr(self, "_motor_throttle", 0.3) * _b + _np.random.normal(0.0, amp * _np.sqrt(_rel))
        steer = self._motor_steer = float(_np.clip(self._motor_steer, -1.0, 1.0))
        # FULL brake range [−1, 1] — the old −0.3 floor meant the sim's target speed never dropped
        # below 0.415 (a human's ArrowDown reaches 0.1), so the substrate PHYSICALLY could not slow
        # for the hairpin no matter what it learned (audit 2026-07-02). Same actuator as the human.
        throttle = self._motor_throttle = float(_np.clip(self._motor_throttle, -1.0, 1.0))
        _vs3 = getattr(self, "_video_stream", None)
        # ⊗⊗⊗⊗ ЗДЕСЬ РУЛЬ ЧИТАЛ ПОЛЕ ПРОХОДИМОСТИ, И ЧИТАЛ ЕГО У МЕРТВЕЦА. `_last_field` имел
        # ДВАДЦАТЬ читателей и НИ ОДНОГО производителя: поле ушло из зрительного тика 08-25
        # (`54a4dd3c`, слом заказан вслух — «the plan is a floor of DRIVING and will be rebuilt on
        # questions, not ported across»), а тело читателя осталось стоять. Значит `aim` не доходил
        # до руля, `pedal` до педали, `v_open` до разведки — и ни один счётчик этого не показывал,
        # потому что формально всё было на месте, под `if ... is not None`.
        # ⊗⊗⊗⊗ И РЕШАТЕЛЯ БОЛЬШЕ НЕТ ТОЖЕ (08-28): поля вождения не существует как органа. «Куда
        # можно ехать» есть ЧТЕНИЕ образа, собранного фиксациями, а не второй движок — а значит
        # вторая сетка мира в метрах была ПЕРЕ-ЧТЕНИЕМ тех же клеток снаружи субстрата. «Где»
        # у нас уже есть в единицах глаза: азимут спицы ⊕ эксцентриситет кольца ⊕ биение клетки
        # ⊕ слот «полоса × сектор азимута» (мерено: +0.178 об акте против −0.005 у прежней формы).
        # ⊙ ВИГОР ПЕРЕЖИЛ СНОС, ПОТОМУ ЧТО ОН ВЕЛИЧИНА ТЕЛА, А НЕ ПОЛЯ. Доля окупившихся актов
        # (Niv, Shadmehr) публикуется тонусом — и теперь ВСЕГДА, а не только когда поле живо.
        _pf = 0.0
        _vh = getattr(self, "_vigor_hist", None)
        if _vh is not None and len(_vh) >= _VIGOR_MIN:
            _rp = [e.outcome_rpe for e in _vh if e.outcome_rpe is not None]
            _pf = float(_np.mean(_np.fromiter(_rp, float) >= 0.0)) if _rp else 0.0
        self._pace_floor = _pf   # ⊙окно: пол темпа; читает `drive_reference_probe`
        _look, _vms = 0.0, 0.0      # ⊙ ход не объявлен ⇒ ноль, а не «неизвестно»
        _lw3 = getattr(_vs3, "_depth_law", None)
        # ⊙⊙ ИСТОЧНИК, КОТОРЫЙ НЕ ДВИЖЕТСЯ, НЕ ОБЯЗАН ОБЪЯВЛЯТЬ ТЕМП. Проектная скорость и высота
        #    глаза суть свойства ЕДУЩЕГО ТЕЛА; у настольной стереокамеры их нет, и подставить сюда
        #    число значило бы соврать константой — прицел считается ЧЕРЕЗ скорость, то есть выдумка
        #    поехала бы прямо в угол упреждения. Спрашиваем ЯВНО, объявлен ли ход: не объявлен —
        #    хода нет, упреждения нет, и это тот же ноль, который ветка ниже и так требует.
        # ⚠ Прежде стоял жёсткий индекс, и живая камера падала `KeyError: 'v_design'` на первом же
        #    кадре — источник без темпа был невыразим по построению.
        if _lw3 and ("v_design" in _lw3) and ("eye_h" in _lw3):
            _vms = (float(getattr(getattr(_vs3, "body", None), "pace", 0.0) or 0.0)
                    * float(_lw3["v_design"]) * float(_lw3["eye_h"]))
            if _vms > 0.0:
                _fov3 = float(_lw3["fov_deg"])
                _tau3 = max(float(getattr(self, "_tau_act", 0.0) or 0.0), 1e-3)
                _om3 = float(getattr(self, "_lived_turn", 0.0) or 0.0) / _vms
                _look = float(_np.clip(_np.degrees(_om3 * _tau3), -0.5 * _fov3, 0.5 * _fov3))
        # ⊙ СОСТОЯНИЯ ПОВОРОТА ГОЛОВЫ ЗДЕСЬ НЕТ: упреждение считается заново каждый тик и на прямой
        # равно нулю само. Позу объявляет закон (`heading_frac`) — второго имени у величины не заводим.
        # ⊗ СТОЙКА ГОЛОВЫ СНЕСЕНА: её базу не читал ни один этаж, а сама она давала ту же 0.12 м,
        # что и пара глаз, только разнесённую во времени — см. `process/body`.
        _look_frac = 0.0
        if _vms > 0.0:
            _look_frac = _look / max(0.5 * float(_fov3), 1e-6)      # безразмерно полем зрения
        # ⊙ БАЗА — ЭФФЕРЕНТНАЯ КОПИЯ, а не измерение по картинке: команда известна ДО кадра и без
        # ошибки измерения. Тем же сигналом у Nawrot 2003 разрешается и ЗНАК глубины.
        # command → its cortical slot: the act sits IN the field, so the SAME cross-time STDP that
        # binds view⊕sound⊕sense now binds command⊕view⊕outcome.
        # ⊗⊗⊗⊗ И ТЕПЕРЬ ЗДЕСЬ ВСЕ ЧЕТЫРЕ АКТА, А БЫЛО ДВА. Голова была построена подвижной (взгляд
        # 08-14, стойка сегодня), но в моторный слот не попадала — то есть субстрат СОВЕРШАЛ акт и
        # не ЧУВСТВОВАЛ его, а `MOTOR_CHANNELS` объявлен единственным источником истины о степенях
        # свободы. Это тот же класс, что «орган есть, акта нет», только с другой стороны провода.
        # ⇒ вычисление актов переехало ВЫШЕ кодирования: слот обязан получать то, что уже решено,
        # а не то, что решено раньше половины актов.
        # ⊙ Каждый канал безразмерен своим ПРЕДЕЛОМ, а не подобранным масштабом: у взгляда это
        # половина поля зрения, у стойки — габарит тела. Ширина входа меняется однажды и W_in
        # пере-засевается (`from_dict`), граф и память переживают — так же было при добавлении зрения.
        self._feel_act(steer=steer, throttle=throttle, gaze=_look_frac)
        trace["motor"] = {"steer": round(steer, 3), "throttle": round(throttle, 3),
                          "look": round(_look, 3)}
        # ⊗ It is no longer STORED. Nothing reads driving out of the log any more — the one
        # remaining reader (`_check_prospective_outcome_rpe`) excludes "drive" explicitly,
        # and the policy that did read it is gone. With it goes
        # the selective-encoding JND over the nearest neighbour, and the 6-d signature: both
        # existed only to keep that recall affordable and discriminating.
        self._pending_motor_entry = self._record_action(
            "drive", command=[steer, throttle], store=False)
        # …и он же ложится в КОРОТКИЙ СЛЕД — окно кредита аварии (см. выше). Не хранилище:
        # ссылки нужны ровно на время, за которое подъезд успевает стать причиной удара.
        _mr = getattr(self, "_motor_recent", None)
        if _mr is None:
            from collections import deque as _dq2
            _mr = self._motor_recent = _dq2(maxlen=40)
        if self._pending_motor_entry is not None:
            _mr.append(self._pending_motor_entry)
        self._sense_body_lag(steer, float(dt) if dt else 0.06)
        # ⊙ Команда есть НАМЕРЕНИЕ, `g_lat` — свершившееся. Ориентир маршрута обязан стоять на
        # втором: снесло на скользком — поворот был и без команды. Бар детектора substrate-relative
        # (`mean + K·σ` своей истории), поэтому единица входа значения не имеет.
        self._detect_route_reper(float(getattr(self, "_lived_turn", 0.0)),
                                 float(dt) if dt else 0.06)
    def _predicted_ego_dx(self) -> "float | None":
        """What the world SHOULD slide, given what I told the wheel — the body's forward model.

        `g · steer(t − τ)`: the gain says how much the body turns the view, the lag says when. Both are
        LIVED (fitted from the substrate's own commands against its own image drift), never declared —
        so a different body (sim → CARLA) is felt out rather than assumed, and a body that has not yet
        been felt out predicts NOTHING. This is the piece the motor system was missing: it knew which
        command tended to pay, but not what it would SEE if it turned. A forecast of value is not a
        model of the world."""
        import numpy as _np
        if int(getattr(self, "_gain_n", 0)) < 4 or int(getattr(self, "_lag_n", 0)) < 8:
            return None                                   # not yet lived — predict nothing, err nothing
        cmd = getattr(self, "_lag_cmd", None)
        if not cmd or len(cmd) < 2:
            return None
        t_now = float(getattr(self, "_lag_clock", 0.0))
        tau = float(getattr(self, "_lag_mean", 0.0))
        tc = _np.array([c[0] for c in cmd])
        vc = _np.array([c[1] for c in cmd])
        return float(getattr(self, "_gain_mean", 0.0)) * float(_np.interp(t_now - tau, tc, vc))

    def _sense_body_lag(self, steer: float, dt: float) -> None:
        """The body's own command→turn lag, LIVED not declared (cerebellar timing): the steer
        history cross-correlated against my own image drift (ego_dx — the turn the world shows
        back). The read-advance is HALF the measured lag: a command re-issued every tick acts
        over the cascade's dead time, not its full settle (sandbox: measured ≈0.5s group delay
        → 0.26 sits in the probe's optimum plateau). Converging-mean estimator per the
        mover-track pattern (no EMA); a residual burst = a DIFFERENT body answered the same
        command (sim → CARLA) → the estimate re-seeds itself and feels out the new body."""
        import numpy as _np
        from collections import deque as _dq
        t = self._lag_clock = float(getattr(self, "_lag_clock", 0.0)) + dt
        if getattr(self, "_lag_cmd", None) is None:
            self._lag_cmd = _dq(maxlen=256)      # (t, steer) at the wheel's own cadence (~15s)
            self._lag_obs = _dq(maxlen=64)       # (t, ego_dx) one per thick publication
            self._lag_seq = 0
            self._lag_n = 0
            self._lag_mean = 0.0
            self._lag_resid = _dq(maxlen=12)
            self._tau_act = _TAU_ACT_PRIOR       # identity until lived evidence (n≥8 below)
        self._lag_cmd.append((t, float(steer)))
        pub = getattr(getattr(getattr(self, "_video_stream", None), "body", None), "pub", None)
        if pub is None or int(pub[0]) == self._lag_seq:
            return
        self._lag_seq = int(pub[0])
        # PREDICT THE SENSATION, THEN LOOK. Before this drift is used for anything, ask what the
        # forward model expected it to be: g · steer(t − τ) — «I turned the wheel that much, that long
        # ago, so the world should have slid THIS much». The residual is an honest sensory prediction
        # error — the world answered differently than my body was told to make it (a skid, ice, a
        # kerb, another hand on the wheel) — and it is a prediction of an OBSERVATION, which is what
        # the motor system never had. Silent until the model is lived (no model → no error to make).
        _pred = self._predicted_ego_dx()
        if _pred is not None:
            _err = abs(float(pub[1]) - _pred)
            self._last_body_pe = _err   # ⊙окно: сама невязка возвращается ниже через `_appraise`
            # …and the error must COME BACK. A prediction error that only lights the UI is not a
            # prediction error, it is a readout — the substrate would feel NOTHING at the moment
            # the world stopped obeying it. So it appraises: NE (orient — my grip just broke), ACh
            # (learn — the body or the road is not what I thought).
            #
            # But «unobeyed» is NOT «a rare error». A z-bar on the residual fires on measurement
            # noise, however high you set it: on an obedient body the residual is tiny and steady,
            # so its own tail is tiny too, and a 3σ blip is still a blip (measured: 3 phantom jolts
            # in 300 obedient ticks). The honest question is not «is this error unusual» but «is it
            # the size of the ORDER I gave» — the world can only be said to have disobeyed when it
            # moved by a fraction of what my command demanded. That ratio is dimensionless and needs
            # no magic scale: a skid reads ~1.0 (I turned, nothing happened), an obedient body ~0.01.
            # …and it can only be ASKED of a command worth disobeying. With the wheel near centre the
            # predicted drift is ~0, so any speck of noise divides into a huge ratio — measured, that
            # alone produced 16 phantom skids in 300 obedient ticks. Nothing was disobeyed there,
            # because nothing much was ordered. So the question is put only when the order is at least
            # as big as this body's ordinary order (its own running mean — no fixed scale).
            _pn = int(getattr(self, "_body_cmd_n", 0)) + 1
            _pm = float(getattr(self, "_body_cmd_mean", 0.0))
            self._body_cmd_n = _pn
            self._body_cmd_mean = _pm + (abs(_pred) - _pm) / _pn
            # …and it must be unlike this body's ordinary miss. A forward model is never exact, so a
            # residual always exists; without this the tail of ordinary noise still trickled through
            # (measured: 4 phantom skids in 300 obedient ticks — small, but the chemistry would live
            # in a permanent light tremor). Compared against the body's OWN mean error, no fixed scale.
            _en = int(getattr(self, "_body_err_n", 0)) + 1
            _em = float(getattr(self, "_body_err_mean", 0.0))
            self._body_err_n = _en
            self._body_err_mean = _em + (_err - _em) / _en
            _rel = _err / (abs(_pred) + 1e-3)   # ⊗ публиковался как `_last_body_rel` и не читался
            # I ordered plainly · the world moved less than half of it · and this miss is nothing
            # like how wrong I usually am.
            if abs(_pred) >= _pm and _rel >= 0.5 and _err > 3.0 * _em:
                self._emit_prediction_error(
                    "тело", _err,
                    f"повернул — ждал сдвиг {_pred:+.2f}, мир сдвинулся {float(pub[1]):+.2f}",
                    verdict="jolt")
                self._appraise_and_apply(min(1.0, _rel))
                # …AND THIS IS WHAT MAKES A THING WORTH A WORD. What I was holding in view when
                # my own act stopped moving the world is the thing that matters — not what stood
                # nearest (a bollard in a car park is close and answers nothing). The signal used
                # to be taken from a REWARD predictor, which had it backwards; the break belongs
                # here, where the command met the world and lost. `_rel` is dimensionless — the
                # fraction of my order the world refused — so it carries no scale of mine.
                self._ground_consequence(float(_rel))
        # identification only while the body ANSWERS the wheel — and answers in ONE regime:
        # parked, steering turns nothing (UE4 flicker fed the mean garbage); braking/launching,
        # the cascade's dynamics differ from cruise and every regime change fired the
        # body-change reset (city probe 2026-07-10: n stuck at 2-4, resets eating maturation).
        # CRUISE-GATE: moving AND steady — the reset goes back to meaning «a different body».
        # Speed sense = the same forward-zoom normalisation the field's pace and tunnel use;
        # the seq is consumed either way (a stale drift value must not re-enter later).
        _spd = float(getattr(getattr(getattr(self, "_video_stream", None), "body", None), "pace", 0.0) or 0.0)
        _steady = abs(_spd - float(getattr(self, "_lag_prev_spd", _spd))) < 0.15
        self._lag_prev_spd = _spd
        if _spd < 0.1 or not _steady:
            return
        self._lag_obs.append((t, float(pub[1])))
        if len(self._lag_obs) < 24 or self._lag_seq % 12:    # fit ~ every dozen thick ticks
            return
        to = _np.array([o[0] for o in self._lag_obs]); vo = _np.array([o[1] for o in self._lag_obs])
        tc = _np.array([c[0] for c in self._lag_cmd]); vc = _np.array([c[1] for c in self._lag_cmd])
        if float(vc.std()) < 1e-3 or float(vo.std()) < 1e-3:
            return                                            # straight cruise: nothing to identify
        lags = _np.arange(0.0, 0.91, 0.06)
        cors = _np.nan_to_num(_np.array(
            [abs(float(_np.corrcoef(_np.interp(to - L, tc, vc), vo)[0, 1])) for L in lags]))
        j = int(_np.argmax(cors))
        if not _np.isfinite(cors[j]) or cors[j] < float(cors.mean()) + float(cors.std()):
            return                                            # peak must stand out of the curve's own spread
        tau_i = float(lags[j])
        if 0 < j < len(lags) - 1:                             # parabolic sub-bin refine
            d = (cors[j - 1] - cors[j + 1]) / (2.0 * (cors[j - 1] - 2.0 * cors[j] + cors[j + 1]) + 1e-9)
            tau_i += float(_np.clip(d, -1.0, 1.0)) * 0.06
        if self._lag_n >= 4 and len(self._lag_resid) >= 4:
            sig = float(_np.std(self._lag_resid)) + 1e-3
            if abs(tau_i - self._lag_mean) > 2.5 * sig:       # a different body answered
                self._lag_n = 0
                self._lag_resid.clear()
        if self._lag_n:
            self._lag_resid.append(tau_i - self._lag_mean)
        self._lag_n += 1
        self._lag_mean += (tau_i - self._lag_mean) / self._lag_n
        if self._lag_n >= 8:                                  # identity until lived evidence
            self._tau_act = 0.5 * self._lag_mean
        # ⊙ THE OTHER HALF OF THE FORWARD MODEL. The lag says WHEN the body answers the wheel; this
        # says HOW MUCH — the slope of «my own image drift» against «what I told the wheel τ ago».
        # With both, the substrate can predict the SENSATION its command will produce, not merely the
        # VALUE its command tends to fetch. That was the audit's real motor gap: it remembered which
        # command survived, it could not say what it would SEE if it turned. Least-squares slope on
        # the same lived pairs the lag is already fitted from — no new data, no new sensor.
        _cmd_at = _np.interp(to - tau_i, tc, vc)              # what I commanded, τ before I saw this
        _cv = float(_cmd_at.var())
        if _cv > 1e-6:
            g_i = float(((_cmd_at - _cmd_at.mean()) * (vo - vo.mean())).sum() / (_cv * len(vo)))
            self._gain_n = int(getattr(self, "_gain_n", 0)) + 1
            self._gain_mean = float(getattr(self, "_gain_mean", 0.0))
            self._gain_mean += (g_i - self._gain_mean) / self._gain_n   # converging mean, as the lag

    # ── route memory — the lap as a SEQUENCE of my own turns (ideothetic path memory) ──────────────
    # A landmark is a turn that STANDS OUT among my own turns — the same own-distribution outlier gate the
    # field and the vision episodes already use, and with the same K. There is deliberately NO magnitude
    # here any more: the old `_ROUTE_TURN_PRIOR = 0.32` was a |held steer| tuned to a wheel that the gaze
    # drove at gain 4.2, and when the field took the wheel (07-27) the command's whole scale shrank — max
    # |accum| over 1400 frames became 0.255, so the bar could not be crossed ONCE. Worse, it was a
    # bootstrap that only relaxed after four fires, and it blocked the very fires that would have relaxed
    # it: places went 467 → 0. A bar in the units of a signal whose scale can change is a latch waiting to
    # happen; an outlier against the signal's own spread is not.
    # ⚠ Known degenerate case, left honest rather than papered over: on a road with NO turns at all the
    # spread collapses and the gate would mark the largest wobble. The window is ~2 minutes of driving, so
    # in practice it still holds recent corners; a genuinely endless straight is where this would need a
    # «the wheel is straight» floor, and that floor should come from the actuator, not from a magnitude.
    _ROUTE_TURN_K = 2.0          # выброс по СОБСТВЕННОМУ разбросу — та же форма, что у зрительных эпизодов
    _ROUTE_CUE_WARMUP = 16       # constellations to learn the cue spread over (~2 city laps), THEN freeze the
    #                              normaliser — a still-drifting mean/σ z-scores the same junction differently
    #                              each lap and spawns a fresh place; a frozen one gives a revisit the same z.

    def _detect_route_reper(self, steer: float, dt: float) -> None:
        """A ROUTE LANDMARK from my OWN wheel — a SUSTAINED turn, not the exploration dither. The steer is
        leaky-integrated (a real turn holds one sign and accrues; the dither oscillates and cancels); when
        the held turn crosses my OWN typical-turn bar it fires ONE landmark (side = sign), debounced until
        the wheel unwinds. No fixed «what is a turn» angle — the bar is a fraction of my mean released turn,
        with a prior until a few are lived. This is the only NEW sensing; everything after reuses the engine."""
        import numpy as _np
        a = 0.85 ** (float(dt) / 0.06) if dt else 0.85            # leak, time-honest (a slow frame forgets more)
        self._route_turn_accum = float(getattr(self, "_route_turn_accum", 0.0)) * a + float(steer) * (1.0 - a)
        mag = abs(self._route_turn_accum)
        seen = self._route_turn_seen
        seen.append(mag)                                         # every tick, straights included — the bar
        #                                                          judges against how I turn, not against how
        #                                                          I turned the last time I fired
        if len(seen) < 64:
            return                                               # no distribution yet — nothing to stand out from
        _s = _np.fromiter(seen, dtype=float)
        bar = float(_s.mean()) + self._ROUTE_TURN_K * float(_s.std())
        if not self._route_armed and mag >= bar:                 # entered a turn → begin a landmark
            self._route_armed = True
            self._route_pending = {"side": 1.0 if self._route_turn_accum > 0 else -1.0,
                                   "peak": mag, "csum": _np.zeros(2), "cn": 0}
        if self._route_armed and self._route_pending is not None:
            self._route_pending["peak"] = max(self._route_pending["peak"], mag)   # the turn's SHARPNESS = its peak
            cue = self._route_scene_cues()                       # AVERAGE the constellation over the whole turn —
            if cue is not None:                                  # a single edge frame jitters between laps and
                self._route_pending["csum"] += cue               # spawns places; the turn's MEAN is reproducible
                self._route_pending["cn"] += 1
        if self._route_armed and mag < bar * 0.4:                # wheel unwound → the turn is a landmark now
            self._route_armed = False
            p, self._route_pending = self._route_pending, None
            if p is not None:
                self._route_step(p["side"], p["peak"], (p["csum"] / p["cn"]) if p["cn"] else None)

    def _route_scene_cues(self) -> "np.ndarray | None":
        """The CONSTELLATION at this decision point — landmarks sensed TOGETHER (Igor: not one object,
        the combination «здание слева»). The cues are STANDING structure: how much built mass breaks the
        plain sky on the LEFT of the road and on the RIGHT (a building → high local std, empty sky → low).
        Each is weak alone (a lone side is regular — probed); the combination with the turn separates places
        that the turn alone (period-2 on a symmetric lap) cannot. Deliberately NOT the traffic light's
        COLOUR: it cycles on a timer, so the same junction looks red one lap and green the next — that is
        state, not identity, and folding it in spawned a fresh place every lap (probed). «Какой сам светофор
        не важно» (Igor). None if the eye has produced no frame yet (bare probe → turn-only, chunk 1)."""
        import numpy as _np
        arr = getattr(getattr(self, "_video_stream", None), "_last_frame_arr", None)
        if arr is None:
            return None
        # ⊙⊙ ВЫХОД ЗДЕСЬ — ДВА σ, по трети кадра каждое: величина сводит сотни тысяч отсчётов к
        # одному числу, и вернее от плотности она не становится.
        # ⊗⊗ НО БРАЛАСЬ ОНА С ПРОРЕЖЕННОЙ ВЧЕТВЕРО КОПИИ (`phase_visual.look().field` — 144×256 из
        # 576×1024, шестнадцатикратно меньше отсчётов), и это был ЖИВОЙ орган, ходивший за своим
        # входом в ПРИГОВОРЁННЫЙ банк. Довод «σ от прореживания не портится» верен, но он объясняет,
        # почему это было НЕ ВРЕДНО, а не почему так надо: источник здесь уже в руках.
        # ⇒ читается ИСТОЧНИК. ⚠ Числа сдвинутся на величину разницы двух выборок — названо, не
        # сглажено; предмет тот же, и обе σ по-прежнему безразмерны своей же картинкой.
        f = _np.asarray(arr, dtype=float)
        if f.ndim != 3 or f.shape[2] < 3:
            return None
        f = f / 255.0 if float(f.max()) > 1.5 else f
        H, W = f.shape[:2]
        top = f[: max(1, H // 2), :, :3].mean(axis=2)            # sky + buildings live up here
        w3 = max(1, W // 3)
        left = float(top[:, :w3].std())                          # built mass beside the road vs plain sky
        right = float(top[:, -w3:].std())
        return _np.array([left, right], dtype=float)

    def _describe_route_place(self, place: str) -> str:
        """REFER to a place that has no word — deictically, by what stands there (Igor: «то, за золотым
        зданием»). Built from the marks kept when it was first met: which way the turn went, and which
        side carried the built mass (relative to my OWN typical, so «застройка слева» means MORE than
        usual there, not an absolute). A pre-lexical handle on a real-but-unnamed concept, not its id."""
        m = self._route_place_meta.get(place)
        if not m:
            return place
        turn = "поворот направо" if m.get("side", 0.0) > 0 else "поворот налево"
        base, left, right = self._route_cue_mean, m.get("left"), m.get("right")
        marks = []
        if left is not None and right is not None and base is not None:
            # name a built side RELATIVE to the other, not against an absolute bar the sim's faint
            # buildings rarely clear: the more-built side, if it leads by a clear margin AND carries
            # more than the road's usual structure (so an empty verge stays unnamed).
            if left > right * 1.12 and left > float(base[0]):
                marks.append("застройка слева")
            elif right > left * 1.12 and right > float(base[1]):
                marks.append("застройка справа")
        return turn + (", " + " и ".join(marks) if marks else "")

    def _route_core(self):
        """ЯДРО ПЕРЕКРЁСТКОВ — splitter той же карты мест: те же клетки, модулированные маршрутом.
        Обзор прямо пишет, что деление на «place» и «splitter» НЕ дало различающих признаков, а
        замер добавляет: из клеток, работавших на двух маршрутах к одной цели, 95.8% кодировали
        МАРШРУТ, а не цель. Своё ядро здесь потому, что ВХОД другой (сторона поворота ⊕ резкость ⊕
        созвездие), а не потому, что механизм другой — механизм тот же."""
        bc = getattr(self, "_route_places", None)
        if bc is None:
            from core.belief_core import BeliefCore
            bc = self._route_places = BeliefCore(n_units=64, seed=29)
        if getattr(self, "_route_place_edges", None) is None:
            self._route_place_edges = {}
        return bc

    def _route_context_feature(self) -> "np.ndarray":
        """The place's identity = the last K decision points, each carrying its turn ANGLE θ(side, sharpness)
        AND the CONSTELLATION sensed there (structure left, structure right, a lamp — Igor's «комплексно»).
        Per position: (cos θ, sin θ, tanh z_left, tanh z_right, tanh z_light). θ: right (+) near 0, left (−)
        near π, so opposite sides are ~π apart (cos → −1) while sharpness slides θ within the side (continuous
        — a hard bin jitters and spawns phantom places, probed). The constellation is z-scored to its own
        running spread then tanh'd into [−1,1] so a weak-but-discriminative side/light cue weighs the same as
        the strong turn — WITHOUT it the angle drowns them and a symmetric R,L,R,L lap stays 2 places; WITH it
        all 4 corners separate (probed). Zero until the eye has sensed a few (cold → turn-only, chunk 1). Newest last."""
        import numpy as _np
        K = int(self._route_ctx.maxlen)
        v = _np.zeros(4 * K, dtype=float)
        ctx = list(self._route_ctx)
        for i, (s, m, z) in enumerate(ctx):
            pos = K - len(ctx) + i                               # right-align: newest at the end
            sign = 1.0 if s > 0 else -1.0
            theta = (0.0 if s > 0 else _np.pi) + sign * 0.7 * min(float(m), 1.4)   # side sets sector, sharpness slides
            v[4 * pos] = _np.cos(theta)
            v[4 * pos + 1] = _np.sin(theta)
            v[4 * pos + 2:4 * pos + 4] = _np.tanh(_np.asarray(z, dtype=float))     # constellation, balanced against θ
        return v

    def _route_step(self, side: float, mag: float, cue: "np.ndarray | None") -> None:
        """A turn landmark fired — advance the route: the last few decision points ARE this place; recognise
        it (been here?) or plant it (new, auto id), lay the edge FROM the place just left (the route), and read
        what the sequence predicts comes NEXT — the expectation that primes the next recognition and can lead
        the wheel (predict-first, as vision's expectation aims the gaze). The place organ is reused whole
        (`accrete_window` ⊕ `_chunk_aged` ⊕ Hebbian succession counts); this is only the wiring. `cue` = the
        constellation averaged over the turn (None if the eye was cold → turn-only, chunk 1)."""
        import numpy as _np
        # z-score the constellation against my own running spread (Welford), so a weak cue that VARIES
        # across places still weighs in. Silent (zeros) until a few are sensed — no distribution yet means
        # no z (deficit is absolute; «how unusual» needs the spread first).
        if cue is not None:
            n = self._route_cue_n = int(self._route_cue_n) + 1
            if self._route_cue_mean is None:
                self._route_cue_mean = cue.copy(); self._route_cue_m2 = _np.zeros_like(cue)
            elif n <= self._ROUTE_CUE_WARMUP:                    # learn the spread, then FREEZE it: a drifting
                d = cue - self._route_cue_mean                   # normaliser scores the SAME junction differently
                self._route_cue_mean = self._route_cue_mean + d / n   # across laps and spawns a place each time
                self._route_cue_m2 = self._route_cue_m2 + d * (cue - self._route_cue_mean)
            n_eff = min(n, self._ROUTE_CUE_WARMUP)
            zcue = ((cue - self._route_cue_mean) / (_np.sqrt(self._route_cue_m2 / n_eff) + 1e-6)
                    if n >= 8 else _np.zeros_like(cue))
        else:
            zcue = _np.zeros(2, dtype=float)
        self._route_ctx.append((float(side), float(mag), zcue))  # this decision point: turn ⊕ constellation
        # ⭐⭐⭐ ПЕРЕКРЁСТОК ОСЕДАЕТ ТЕМ ЖЕ ОРГАНОМ, ЧТО МЕСТО, СЛОВО И ВЕЩЬ. Здесь стоял
        # `VisionConcepts` — словарь прототипов со СЛОВОМ в ключе, — и вместе с ним ДВА назначенных
        # числа: бар «это то же место» 0.88 и поправка к нему по числу встреч. Оба сняты: «то же
        # самое» решает `_chunk_aged` шириной бассейна, ВЫУЧЕННОЙ ИЗ ВСТРЕЧ, и решает он ровно ту
        # задачу, ради которой поправка и вводилась («хорошо изъезженный перекрёсток — бассейн
        # глубже, и близкий промах складывается В НЕГО, а не плодит двойника»).
        # ⊙ Биологически это splitter той же карты мест: те же клетки, модулированные маршрутом.
        #   Вход остаётся СВОЙ — сторона поворота ⊕ резкость ⊕ созвездие, а не вид сцены.
        bc = self._route_core()
        feat = self._route_context_feature()
        predicted = self._route_expect
        before = {k: v[1] for k, v in bc._durable_chunks.items()}
        self._route_step_n = int(getattr(self, "_route_step_n", 0)) + 1
        # ⊙ ПЕРЕКРЁСТОК ЕСТЬ ОДНО СОБЫТИЕ: вошёл — и тут же сложился целиком, как слово на пробеле.
        bc.accrete_window([(f"r{self._route_step_n}", bc._project(_np.asarray(feat, dtype=float)))],
                          fray=8.0, capacity=1, chunk_min=1)
        bc.accrete_window([], fray=1.0, capacity=0, chunk_min=1)
        deepened = [k for k, v in bc._durable_chunks.items() if k in before and v[1] > before[k] + 1e-9]
        fresh = [k for k in bc._durable_chunks if k not in before]
        is_new = not deepened
        place = (deepened or fresh or [self._route_prev_place])[0]
        if place is None:
            return
        if is_new:                                               # окно завело новый бассейн — новое место
            self._route_place_meta[place] = {                    # its deictic marks — how to REFER to it wordlessly
                "side": float(side), "sharp": float(mag),
                "left": (float(cue[0]) if cue is not None else None),
                "right": (float(cue[1]) if cue is not None else None)}
        if self._route_prev_place and self._route_prev_place != place:
            _re = self._route_place_edges                        # the ROUTE edge — Hebbian COUNT, graph-free
            _re.setdefault(self._route_prev_place, {})
            _re[self._route_prev_place][place] = _re[self._route_prev_place].get(place, 0.0) + 1.0
        # ROUTE PREDICTION drives ATTENTION + CONFIDENCE (chunk 3) — it does NOT steer:
        #   · a NEW junction is NOVELTY (interest — the DA/Wundt channel, not alarm);
        #   · a KNOWN junction where the route expected a DIFFERENT known one is a route SURPRISE (the N400
        #     of navigation — «я думал, тут другой перекрёсток»), arousing in proportion to how SURE I was;
        #   · a hit quietly confirms. Familiarity (the running hit rate) is what lifts caution in the motor tick.
        hit = 1.0 if (not is_new and predicted is not None and place == predicted) else 0.0
        try:
            if is_new:
                self._appraise_and_apply(0.0, novelty=1.0)
            elif predicted is not None and place != predicted:
                self._appraise_and_apply(min(1.0, float(self._route_familiarity)))
        except Exception:
            swallowed()
        self._route_familiarity = 0.9 * float(self._route_familiarity) + 0.1 * hit   # running «I know this route»
        # stamp the RISK lived on the way here onto the STRETCH I am driving: a crash or a bad scrape
        # makes this piece of road dangerous, and a clean pass lets it fade. On a re-drive the
        # succession's expectation of that stretch carries its risk — memory of danger, not geometry.
        # ⊙ It used to be stamped on the PLACE, which cannot find itself again (0.422 against a bar of
        # 0.88), so the memory was written where nothing would come looking. The rung above holds.
        _cur_stretch = getattr(self, "_stretch_last", None)
        if _cur_stretch is not None:
            self._route_risk[_cur_stretch] = (0.7 * float(self._route_risk.get(_cur_stretch, 0.0))
                                              + 0.3 * float(getattr(self, "_route_recent_harm", 0.0)))
        # what the lap says comes NEXT — the strongest DURABLE succession COUNT (argmax), the same
        # graph-free read `next_after` now serves for every concept: with similar place-attractors the
        # wave settle drifts to a neighbour, but the edge COUNTS are exact. «Воображаю за поворотом».
        _outs = (self._route_place_edges.get(place) or {})
        nxt = max(_outs, key=_outs.get) if _outs else None
        conf = (float(_outs[nxt]) / sum(_outs.values())) if _outs else 0.0
        self._route_prev_place = place
        self._route_expect = nxt
        if predicted is not None:                                # I held an expectation — did the route hold?
            try:
                self._emit_event("route", {
                    "place": place, "desc": self._describe_route_place(place),   # refer to it without a word
                    "expected": predicted, "hit": bool(predicted == place),
                    "next": nxt, "next_desc": (self._describe_route_place(nxt) if nxt else None),  # «жду … впереди»
                    "conf": round(float(conf), 3), "fam": round(float(self._route_familiarity), 3),
                    "known": len(bc._durable_chunks)})
            except Exception:
                swallowed()

    def daydream_image(self) -> dict:
        """Idle visual daydream (#1) — the held образы surface and DRIFT, fading with recency. Wave-only:
        the tracker's held foveal belief-prototypes reconstructed (`reconstruct_silhouette`), one at a
        time, wandering (the idle mind doesn't fixate). Less-recently-seen → fainter (Igor: память
        расплывчата, чем дальше событие тем хуже). {recon, id, fade, n} or {} (nothing held). Shown when idle."""
        import io as _io, base64 as _b64
        import numpy as _np
        from PIL import Image as _PImg
        vs = getattr(self, "_video_stream", None)
        tk = getattr(vs, "_tracker", None) if vs else None
        retina = getattr(vs, "_retina", None) if vs else None
        if tk is None or retina is None:
            return {}
        protos = getattr(tk, "_protos", {})
        seen = getattr(tk, "_last_seen", {})
        thumbs = getattr(tk, "_thumbs", {})
        oids = sorted(o for o in protos if protos.get(o) is not None)
        if not oids:
            return {}
        self._daydream_i = (int(getattr(self, "_daydream_i", -1)) + 1) % len(oids)   # drift to the next memory
        oid = oids[self._daydream_i]
        recon = retina.reconstruct_silhouette(protos[oid])
        if recon is None:
            return {}
        chroma = getattr(tk, "_chroma", {}).get(oid)    # the held opponent colour (a/b) — wave COLOUR recall
        chad = getattr(vs, "_chroma", None)
        if chroma is not None and chad is not None:     # daydream in colour, from the WAVE (L⊕ab), not a thumb —
            rgb = chad.reconstruct_rgb(chroma, recon)   # same colour recall as the live «о чём думает»
            if rgb is not None:
                recon = rgb
        order = sorted(oids, key=lambda o: seen.get(o, 0))   # fade by recency — the older the memory, fainter
        rank = (order.index(oid) / (len(oids) - 1)) if len(oids) > 1 else 1.0
        fade = round(0.45 + 0.5 * rank, 2)               # oldest ~0.45 (faint), freshest ~0.95 (clear)
        buf = _io.BytesIO()
        _PImg.fromarray(recon).save(buf, "PNG")
        return {"recon": "data:image/png;base64," + _b64.b64encode(buf.getvalue()).decode(),
                "id": int(oid), "fade": fade, "n": len(oids)}

    def _mark_speaking(self, duration_s: float) -> None:
        """baddle started speaking — Piper playback of ~duration_s. Gate the mic for
        that long plus a reverb tail so it never hears its own voice (echo)."""
        import time
        self._speaking_until = time.time() + max(0.0, float(duration_s)) + 0.6

    def _is_speaking(self) -> bool:
        """Is baddle's own voice currently sounding (so mic input would be echo)?"""
        import time
        return time.time() < float(getattr(self, "_speaking_until", 0.0))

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
        if own is not None and float(getattr(self, "_own_voice_n", 0.0)) > 5:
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
                float(getattr(self, "_own_voice_n", 0.0)), feat)
            self._own_voice_sig, self._own_voice_n = sig, n
        except Exception:
            swallowed()

    @property
    def hearing(self):
        """The substrate's learned hearing — words by its own resonance, vosk as a teacher that
        atrophies (process/hearing). Lazy: a runtime that never listens never builds it."""
        if self._hearing is None:
            from process.hearing import LearnedHearing
            self._hearing = LearnedHearing(self)
            self._hearing.load_dict(getattr(self, "_hearing_saved", None))   # an earlier life's words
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
            known = [(i, p) for i, p in enumerate(profs) if p.get("voice_n", 0) > 0]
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
            had = p.get("voice_n", 0) > 0
            prox = voice_proximity(p.get("voice_sig", feat), feat)   # read before write
            sig, n = update_signature(
                p.get("voice_sig", _np.array([])), p.get("voice_n", 0.0), feat)
            p["voice_sig"], p["voice_n"] = sig, n
            # Mirror the text identity: EMA of voice-surprise (1−proximity). Below the
            # familiar bar = свой, above the stranger bar = чужой; needs a little
            # exposure first (voice_n) so a cold profile isn't judged on one clip.
            vs = max(0.0, 1.0 - prox)
            ua = self._identity_unfam_alpha
            self._voice_unfamiliarity = (
                ua * self._voice_unfamiliarity + (1.0 - ua) * vs) if had else vs
            mature = p.get("voice_n", 0) > 3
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
                "profile": int(idx), "n": int(p.get("voice_n", 0)),
            }
            # Only a recognition (свой) or a stranger (чужой) is news — the warm-up /
            # uncertain stream stays out of the event log (the telemetry-churn lesson);
            # /api/state still reads `_last_voice_identity` every tick.
            if familiar or stranger:
                self._emit_event("voice_identity", dict(self._last_voice_identity))
        except Exception:
            swallowed()

    def _latest_hrv(self) -> dict:
        """Most recent HRV snapshot metrics (coherence / rmssd / stress).

        HRVSimulator / Polar push `hrv_snapshot` readings к the sensor
        stream; this surfaces the latest one as a runtime observable.
        Returns {} when no HRV snapshot has arrived yet.
        """
        snapshots = self.sensor_stream.recent(kinds={"hrv_snapshot"})
        return dict(snapshots[-1].metrics) if snapshots else {}

    def _latest_rr_buffer(self) -> list:
        """Raw RR intervals (ms) — the human's heart signal for the resonance
        analyzer. Prefers a connected Polar adapter; falls back to the HRV
        simulator buffer (the H10-free test driver)."""
        adapter = getattr(self, "_polar_adapter", None)
        if adapter is not None and getattr(adapter, "is_connected", False):
            buf = adapter.rr_buffer
            if buf:
                return list(buf)
        return list(getattr(self.hrv_sim, "_rr_buffer", []))

    def _maybe_feed_hrv_surprise(self) -> None:
        """Fold a fresh HRV snapshot into the time-of-day baseline tracker.

        Fed once per snapshot (guarded by ts) — feeding every tick would
        over-weight the EMA. Failures isolated — never break the tick chain.
        """
        snapshots = self.sensor_stream.recent(kinds={"hrv_snapshot"})
        if not snapshots:
            return
        latest = snapshots[-1]
        if latest.ts <= self._last_hrv_snapshot_ts:
            return
        self._last_hrv_snapshot_ts = latest.ts
        coherence = latest.metrics.get("hrv_coherence")
        if coherence is not None:
            self.hrv_surprise_tracker.feed(
                float(coherence), self._current_hour(),
            )

    def ingest_book(
        self, text: str, source: str = "book", max_sentences: int = 500,
        ticks_per_fragment: int = 1,
        hebbian_boost_lr: float = 0.005,
        node_type: str = "book_text",
    ) -> list[int]:
        """V1-style text↔wave ingestion. Each sentence is a phase rhythm
        presented к substrate alongside the current time wave.

        Pipeline per fragment:
          1. ActionGraph node с embedding (semantic memory / neocortex)
          2. PhaseTextAdapter: embedding → text_phases (semantic signature)
          2b. LIVE it emotionally — affect RE-EVOKED by resonance with the
             substrate's felt-bound memories (`_evoked_affect`): re-evoked VALENCE
             (signed) + INTENSITY (→ NE/ACh arousal via `_appraise_and_apply`).
             Charged content re-fires its charge, neutral stays flat — the «прожитое
             vs info» gradient, by recognition, no LLM, no flag.
          3. tick(ticks_per_fragment) — substrate responds + CONSUMES the pending
             felt, so the snapshot captures the felt response to this fragment.
          4. snapshot (text_phases, ts=loop.ts) → PhaseMemory, bound к sentence text
             + the felt MOMENT (`_felt_context`) — felt-bound iff it moved the
             substrate. Wave observer recall surfaces it; provenance reads the binding.
          5. Boosted Hebbian update — visible W + K changes during ingestion.

        Fragments end up with distinct phase patterns (different text → different
        adapter output) and distinct timestamps (each tick advances time wave) —
        Top resonance + W heatmap visibly change as content streams.

        Args:
            text: long-form input.
            source: tag for snapshot context.
            max_sentences: clamp on fragment count.
            ticks_per_fragment: substrate ticks between fragments (≥0). Default 1.
            hebbian_boost_lr: extra Hebbian learning rate applied per fragment
                (on top of the normal in-tick lr). 0 disables boost.
            node_type: graph node type for the fragments. Default "book_text" (a
                KNOWN fork-source). Pass `analogy.SELF_CORPUS_NODE_TYPE` for the
                substrate's own physics corpus → excluded from `find_tuning_forks`
                (no physics→physics bridging) but still in RAG.

        Returns new graph node ids.
        """
        import numpy as _np

        from adapters.phase_text import PhaseTextAdapter, TEXT_PHASE_DIM
        from process.book_ingest import split_sentences

        self._mark_origin("autonomous")
        sentences = split_sentences(text, max_sentences=max_sentences)
        if not sentences:
            return []

        # Topological-role co-occ (the «inside-sentence star») — accumulate from BOOKS too, not only chat
        # (process.chat.ingest_text_to_wave). Without this a book's words never enter co-occ, so _centre_word
        # can't seed the causal chain from them and node 2 misfires on ingested-world words (Meori). Same call
        # as the chat path; best-effort.
        try:
            from process.role_topology import accumulate_cooc
            accumulate_cooc(self, sentences)
        except Exception:
            swallowed()

        # 8-d text encoding — wider semantic resolution than 3-d (raised от
        # body shape). 384-d → 8 phases via QR-orthonormal — Russian-Russian
        # poetry lines теперь различимы (раньше collapsed в 3-d cluster).
        adapter = PhaseTextAdapter(n_phases=TEXT_PHASE_DIM)
        new_ids: list[int] = []

        # ONE embedder call for ALL sentences — not one round-trip per sentence. The
        # per-sentence encode was the dominant ingest cost: a 280-sentence book = 280
        # APIEmbedder/ST round-trips ≈ minutes (profiled 2026-06-25, ~2s each). The graph
        # node AND the phase signature both derive from THIS batch (encode_embedding, no
        # re-encode). encode_batch raises EmbedderUnavailable if the embedder is down — the
        # same honest failure the per-sentence path raised on its first sentence.
        embs = _np.asarray(self.text_encoder.encode_batch(sentences), dtype=float)

        for idx, sentence in enumerate(sentences):
            # 1. Semantic memory node. node_type defaults to "book_text" (a KNOWN
            # fork-source); pass SELF_CORPUS_NODE_TYPE for the self-physics corpus so
            # is_known_node excludes it from the analogy forks (still RAG-retrievable).
            nid = self.graph.add_node(
                text=sentence, node_type=node_type, topic="book", confidence=0.6,
                embedding=embs[idx].tolist(),
                extras={
                    "source": source,
                    "sentence_idx": idx,
                    "char_count": len(sentence),
                },
            )
            new_ids.append(nid)
            # Link consecutive fragments by `followed_by` — the text's narrative SEQUENCE is causal-
            # temporal structure («за этим следует это» = Hume's constant conjunction in reading), so
            # belief_core can later COMPLETE cause/effect over ingested knowledge, not just resonate with
            # it. Same edge the lived chat thread builds → docs train the world-model like a conversation.
            if len(new_ids) >= 2:
                try:
                    self.graph.add_edge(new_ids[-2], nid, "followed_by")
                except Exception:
                    swallowed()

            # 2. Text → 8-d phase signature (semantic content, direct storage) — from the
            # SAME batch embedding, no second encode.
            text_phases = adapter.encode_embedding(embs[idx])
            text_phases = _np.asarray(text_phases, dtype=float) % (2 * _np.pi)

            # 2b. LIVE the fragment emotionally (Igor's «прожитое» = что тронуло).
            # Emotion is NOT computed — it is RE-EVOKED by resonance: the fragment
            # resonates with the substrate's felt-bound memories and re-awakens THEIR
            # affect (limbic association). «огонь, крик» resonant with a lived fear →
            # the fear re-fires → THIS fragment felt-binds with it; «стол, ваза»
            # resonant with nothing charged → flat. Pure wave, no LLM, no statistics.
            # The re-evoked INTENSITY drives arousal (via the appraisal's NE/ACh +
            # thaw, so the felt-sense opens to register it) + novelty drives DA, then
            # the re-evoked VALENCE overrides the appraisal's ΔF-valence — the felt
            # content IS the evoked emotion. Cold/neutral → flat, honestly.
            try:
                ev_val, ev_int = self._evoked_affect(text_phases)
                novelty = 0.0
                try:
                    _emb = self.graph.get_node(nid).embedding
                    if _emb is not None:
                        _hits = self.graph.retrieve_similar(
                            _emb, top_k=1, min_similarity=0.0, exclude_ids={nid})
                        novelty = max(0.0, min(
                            1.0, 1.0 - (float(_hits[0][1]) if _hits else 0.0)))
                        _bc = getattr(self.substrate, "belief_core", None)
                        if _bc is not None:                       # recognised by the wave → not novel
                            novelty = min(novelty, 1.0 - float(_bc.familiarity(_emb)))
                except Exception:
                    novelty = 0.0
                self._appraise_and_apply(
                    ev_int, novelty, self._novelty_mean,
                    self._form_learnability(sentence))
                self.loop._pending_felt_valence = float(ev_val)
            except Exception:
                swallowed()

            # 3. Substrate advances time (Hebbian, posteriors), NO body hijack —
            # also CONSUMES the pending felt (valence/thaw) the appraisal just set,
            # so the snap below captures the felt response to THIS fragment.
            if ticks_per_fragment > 0:
                try:
                    self.tick(ticks_per_fragment)
                except Exception:
                    swallowed()

            # 4. Store text encoding directly как snapshot signature.
            # No body+timewaves mix — body остаётся physiology (breath/hr/typing),
            # text-bound retrieval works on pure text semantic similarity.
            try:
                self.substrate.phase_memory.add(
                    text_phases, ts=float(self.loop.ts),
                    context={
                        "text": sentence[:300],
                        "source": source,
                        "fragment_idx": idx,
                        "graph_node_id": nid,
                        # felt MOMENT of reading this fragment — present iff it moved
                        # the substrate (charged → strong, dry → flat). Recall reads
                        # this to tell «прожитое/тронуло» from decontextualised info.
                        **self._felt_context(),
                    },
                )
            except Exception:
                swallowed()

            # 6. Boosted Hebbian — ingest event = stronger learning signal
            if hebbian_boost_lr > 0:
                units = self.loop.state.units
                unit_norm = float(_np.linalg.norm(units))
                if _np.isfinite(unit_norm) and unit_norm > 0:
                    self.substrate.couplings.hebbian_update(
                        units, lr=hebbian_boost_lr,
                    )
                    _np.clip(
                        self.substrate.couplings.w, -2.0, 2.0,
                        out=self.substrate.couplings.w,
                    )
                self.substrate.phase_dynamics.hebbian_update(
                    self.loop.state.body, lr=hebbian_boost_lr,
                )

        # Record the lived PROCESS — «I read «source»» — as one episodic action with
        # the felt-moment it happened in. Self-recognition is emergent: «что ты читал /
        # что ты делал» recalls the ACTION LOG (what I DID), not only graph RAG (what I
        # now know). One entry per ingest call (the reading session), so a 2000-fragment
        # doc is «я читал «paradigm»», not 2000 rows. The action channel surfaces it back
        # to chat (process/llm_gateway._recent_process_lines) — the substrate knows it
        # spent this stretch reading. node_type tells a real book from the self-physics
        # corpus so the verb reads right («читал» vs «изучал себя»).
        if new_ids:
            try:
                from process.analogy import SELF_CORPUS_NODE_TYPE
                _src = str(source).split(":", 1)[-1]  # «self:paradigm» → «paradigm»
                _verb = "изучал себя" if node_type == SELF_CORPUS_NODE_TYPE else "читал"
                self._record_action(
                    f"{_verb}: «{_src}» ({len(new_ids)} фрагментов)", subject=_src)
            except Exception:
                swallowed()
        # ⊗ КНИГА НЕ ЗВУЧАЛА (08-11): фонетический путь не выключен, а ОТЛОЖЕН В ПОКОЙ
        # (ae0e7386: синтез ~2 с/предложение, «efferent copy follows the motor act»), и свой
        # тракт книги в очередь её не ставил. Сам контракт — в `_queue_for_hearing`.
        self._queue_for_hearing(source)
        # Ingest is autonomous overall; subsequent tick() calls may have shifted
        # origin — re-mark.
        self._mark_origin("autonomous")
        return new_ids

    def _queue_for_hearing(self, source: str) -> int:
        """Уложенные фрагменты объявляются ЕЩЁ НЕ ЗВУЧАВШИМИ — контракт, по которому
        `_consolidate_pending_cochlear` отбирает кандидатов: РОВНО `kind == "sentence"` ⊕
        `cochlear_phases is None`. Возвращает, сколько фрагментов встало в очередь.

        ⊗⊗ ЭТОТ КОНТРАКТ ЖИЛ В ДВУХ КОПИЯХ И СТОИЛ ОДНОГО ДЕФЕКТА ДВАЖДЫ (08-11): книга не
        ставила пометку — «ни одно книжное предложение не получало «как оно звучит» НИКОГДА»; потом
        ровно то же нашлось у наречения, и комментарий над второй правкой так и говорил — «ВТОРОЙ
        НАРУШИТЕЛЬ ТОГО ЖЕ КОНТРАКТА». Два места — два раза найденный один дефект.
        ⊙⊙ Слито ТОЛЬКО это. Сами тракты (`ingest_book` ⊕ `imprint_identity`) похожи и мерены как
        кандидаты в дубли (Жаккар 0.67), но их слияние ЗАМЕРЕНО И ОТВЕРГНУТО 08-12: наречение
        укладывает СТРОКУ, книга — ПРЕДЛОЖЕНИЕ, и общий тракт дробил бы «Меня зовут…» на три
        фрагмента. Замер: заряженных снимков 30 → 54, а контраст «своё против нейтрального»
        УПАЛ 16× → 2.9×. Цена слияния — три параметра и смена поведения, выигрыш — семь строк.

        ⚠ Пометка ставится ПОСЛЕ укладки, а не в цикле: `not present` — неверная мера покоя, ибо
        чтение тоже АКТ. В цикле она давала консолидацию ПОСРЕДИ чтения (15 предложений 2.2 с →
        19.8 с, ×9). Материал становится слышимым ПОСЛЕ того, как прочитан.
        """
        n = 0
        for _snap in self.substrate.phase_memory._snapshots:
            _ctx = _snap.context or {}
            if _ctx.get("source") == source and "cochlear_phases" not in _ctx:
                _ctx["kind"] = "sentence"
                _ctx["cochlear_phases"] = None
                n += 1
        return n

    def imprint_identity(self, repetitions: int = 6) -> int:
        """Warm the identity INTO the wave — the substrate FEELS its name, not just reads
        it in the prompt. The first-person self-statement («Меня зовут baddle. Я — …») is
        lived as a CHARGED moment — the one a-priori-significant experience (being named,
        like a birth imprint) — and repeated so it binds STRONGLY into felt-bound
        phase_memory. After this «baddle» re-evokes the self-charge (`_evoked_affect`) and
        `_self_recall_lines` surfaces it: identity as emergent felt-recall, not (only) a
        hardcoded prompt string. Returns the number of imprint snaps laid.

        Charge is set EXPLICITLY (not re-evoked) because on a cold substrate there's nothing
        to evoke from yet — the naming IS the first charged memory (bootstrap-honest: this
        is the one deliberate a-priori imprint, like the persona seeds). Best on a cold or
        freshly-named substrate; on a warm one it just deepens the binding."""
        import numpy as _np

        from adapters.phase_text import PhaseTextAdapter, TEXT_PHASE_DIM
        from process.analogy import SELF_CORPUS_NODE_TYPE

        from core.soul import SUBSTRATE_NATURE_FACETS

        name = (getattr(self.substrate, "name", "") or "baddle").strip()
        concept = (getattr(self.substrate, "self_concept", "") or "").strip()
        # First person — «I am», not «you are»: the substrate's OWN self-knowledge. The
        # user's identity lines (name + self_concept, theirs to edit) + the paradigm
        # invariants (SUBSTRATE_NATURE_FACETS — what any instance IS; content lives in
        # core/soul.py next to the identity fields, not here).
        lines = [
            f"Меня зовут {name}. «{name}» — это про меня. Это я.",
            f"Я — {concept}." if concept else "",
            *SUBSTRATE_NATURE_FACETS,
        ]
        lines = [s for s in lines if s]
        adapter = PhaseTextAdapter(n_phases=TEXT_PHASE_DIM)
        self._mark_origin("autonomous")
        laid = 0
        for _ in range(max(1, repetitions)):
            for s in lines:
                try:
                    nid = self.text_encoder.to_graph_node(
                        self.graph, s, node_type=SELF_CORPUS_NODE_TYPE,
                        topic="identity", confidence=0.6,
                        extras={"source": f"identity:{name}"})
                    tp = _np.asarray(adapter.encode(s, self.text_encoder),
                                     dtype=float) % (2 * _np.pi)
                    # EXPLICIT positive charge — being named matters. felt-bound (valence
                    # in context) so recall reads it as LIVED self, not decontextual info.
                    self.substrate.phase_memory.add(
                        tp, ts=float(self.loop.ts), context={
                            "text": s, "source": f"identity:{name}",
                            "valence": 0.5, "graph_node_id": nid,
                            **self._felt_context()})
                    self.loop._pending_felt_valence = 0.5   # the moment feels significant
                    self.tick(1)
                    laid += 1
                except Exception:
                    swallowed()
        # ⊗ ВТОРОЙ НАРУШИТЕЛЬ ТОГО ЖЕ КОНТРАКТА (08-11): фразы о себе — текст, а `kind`/
        # `cochlear_phases` не ставились ⇒ «осознал себя» субстрат НИКОГДА не слышал. Контракт
        # теперь ОДИН на оба тракта (`_queue_for_hearing`) — иначе он найдётся третий раз.
        self._queue_for_hearing(f"identity:{name}")
        try:
            self._record_action(f"осознал себя: «{name}»", subject=name)
        except Exception:
            swallowed()
        self._mark_origin("autonomous")
        return laid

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

    def _feel_gravity(self, law: dict) -> None:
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
        _half = 0.5 * float((law or {}).get("fov_deg", 90.0)) * 3.14159265 / 180.0
        _elev = float((getattr(self, "_motor_acts", None) or {}).get("gaze_y", 0.0)) * _half
        ph, gn = _vest(pitch=float((law or {}).get("seat_pitch", 0.0)),
                       roll=float((law or {}).get("roll", 0.0)),
                       elev=_elev,
                       accel_fwd=float((law or {}).get("g_lon", 0.0)),
                       accel_lat=float((law or {}).get("g_lat", 0.0)),
                       turn=float((law or {}).get("yaw_rate", 0.0)))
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
        st = getattr(self, "_motor_acts", None)
        if st is None or len(st) != len(MOTOR_CHANNELS):
            st = self._motor_acts = {c: 0.0 for c in MOTOR_CHANNELS}
        for k, v in acts.items():
            if k in st:
                st[k] = float(_np.clip(float(v), -1.0, 1.0))
        self._set_cortical_input_slot(
            *self.CORTICAL_MOTOR_SLOTS,
            self._cortical_motor_adapter.encode([st[c] for c in MOTOR_CHANNELS]))

    def _form_learnability(self, text: str) -> float:
        """The substrate's perceptual FLUENCY with this input's FORM ∈ [0,1] — 1 = a
        shape it reads easily, → 0 = alien key-mash. Judged against its OWN running
        input-form distribution (read-only; `_absorb_input_surprise` habituates it).
        The §7 structure gate, shared by the appraisal (DA reward) and the S1→S2
        escalation bridge (Kahneman: S1 rejects noise before S2 spends on it). Cold /
        < 8 inputs → 1 (an infant accepts every shape). See
        core/appraisal.form_learnability + core/char_encoder.typicality."""
        if self.learning_mode:
            return 1.0  # «режим обучения» — engage the unfamiliar on purpose (user intent)
        try:
            if self._form_typ_mean is None or self._form_typ_n < 8:
                return 1.0
            from core.appraisal import form_learnability
            _typ = float(self.char_encoder.typicality(text))
            _var = max(0.0, self._form_typ_m2 - self._form_typ_mean ** 2)
            return float(form_learnability(_typ, self._form_typ_mean, _var ** 0.5))
        except Exception:
            return 1.0

    def _absorb_input_surprise(self, text: str) -> None:
        """User push = a FORCE on the chemistry, not the substrate's goal.

        A committed message is perceived as its phase signature; SURPRISE = a
        prediction error against the substrate's predict-input, computed under its
        current PRECISION (active inference): two expectations — a slow «weather»
        baseline + a fast «current thread» — blended by the Q-factor (focused →
        trusts the sharp local predictor, so a topic jump rattles it; cold/open →
        falls back to the broad baseline, hard to surprise). Surprise then drives
        a DIRECTIONAL appraisal (`_appraise_and_apply`: NE/ACh arousal + signed
        valence = own ΔF + Yerkes-Dodson) — the chemistry is moved «against its
        will», then resettles by its own dynamics. Both expectations habituate →
        a familiar user on a familiar thread stops rattling it. Realises the prime
        directive's `d(prediction, user_action)` on the chem side. See
        core/appraisal.py + the identity channel (core/stylometry.py)."""
        import numpy as _np
        text = (text or "").strip()
        if not text:
            return
        phases = self._expectation_phases(text)   # MEANING, not sound
        if phases is None or phases.size == 0:
            return
        # State-conditional surprise (active inference): predict the input from TWO
        # expectations — the slow «weather» baseline + the fast «current thread» —
        # and weight them by the substrate's current precision (Q-factor read BEFORE
        # the arousal bump). phase_proximity = mean(cos Δ) ∈ [-1,1] per-channel
        # CLOSENESS (NOT circular_similarity, which is shift-invariant).
        from core.phase_memory import phase_proximity
        from core.projections import q_factor
        from core.appraisal import precision_weighted_surprise
        exp = self._input_expectation
        ctx = self._context_expectation
        focus = 0.0
        prox_global = prox_context = 1.0
        verdict = None
        if exp is None or getattr(exp, "shape", None) != phases.shape:
            surprise = 0.0  # first input — nothing to be surprised against yet
        else:
            prox_global = float(phase_proximity(phases, exp))  # vs the «weather»
            prox_context = (  # vs the current thread (falls back cold)
                float(phase_proximity(phases, ctx))
                if ctx is not None and getattr(ctx, "shape", None) == phases.shape
                else prox_global)
            try:
                focus = float(q_factor(
                    self.substrate.posteriors,
                    body_phases=self.loop.state.body))
                # Attention → PRECISION (closing focus→perception, biologically honest):
                # when something holds the stage (current_focus not diffuse) perception is
                # SHARPER — attention raises the precision of the trusted local predictor
                # (Feldman & Friston: attention = precision-weighting). Diffuse → broad.
                # Bounded ×1.25; q_factor stays the emergent base. This is the literal
                # sensory-gain side of the focus axis (петля 2a).
                if self.current_focus() is not None:
                    focus = min(1.0, focus * 1.25)
            except Exception:
                focus = 0.0
            surprise = precision_weighted_surprise(prox_global, prox_context, focus)
            # Chip verdict — this surprise judged against the substrate's OWN
            # running surprise moments BEFORE the sample habituates them
            # (judge-then-absorb, the form-gate order); first 8 committed
            # messages bootstrap silently (the form-gate convention). Bars
            # live in core/appraisal.surprise_verdict — no fixed UI numbers.
            from core.appraisal import surprise_verdict
            if self._surprise_mean is not None and self._chip_n >= 8:
                _sv = max(0.0, self._surprise_m2 - self._surprise_mean ** 2)
                verdict = surprise_verdict(
                    surprise, self._surprise_mean, _sv ** 0.5)
            _ca = self._input_expectation_alpha
            if self._surprise_mean is None:
                self._surprise_mean = float(surprise)
                self._surprise_m2 = float(surprise) ** 2
            else:
                self._surprise_mean = (
                    _ca * self._surprise_mean + (1.0 - _ca) * float(surprise))
                self._surprise_m2 = (
                    _ca * self._surprise_m2 + (1.0 - _ca) * float(surprise) ** 2)
            self._chip_n += 1
        # Identity channel — «whose hand is this?» (stylometry + typing cadence;
        # char.embed is person-blind). form_surprise = distance from the habitual
        # user's running signature → feeds the appraisal (a stranger = high
        # form-surprise → extreme TOTAL → Yerkes-Dodson unease) + the chunk-3 voice.
        cad = self._pending_cadence
        self._pending_cadence = None  # consume this message's typing rhythm
        form_surprise = 0.0
        from core.stylometry import form_distance, identity_vector
        ivec = identity_vector(text, cad)
        profs = self._identity_profiles
        prev_active = self._active_profile
        spawned = False
        if not profs:
            # first hand ever — seed it (nothing to be unfamiliar against yet)
            profs.append({"sig": ivec.copy(), "n": 1})
            self._active_profile = 0
        else:
            # nearest known hand by «hand» distance = form-surprise vs the closest
            dists = [form_distance(ivec, p["sig"]) for p in profs]
            nearest = min(range(len(profs)), key=lambda i: dists[i])
            form_surprise = float(dists[nearest])
            ua = self._identity_unfam_alpha
            self._identity_unfamiliarity = (
                ua * self._identity_unfamiliarity + (1.0 - ua) * form_surprise)
            if form_surprise <= self._identity_known_threshold:
                # recognised this known hand → habituate it, make it active
                ia, p = self._identity_alpha, profs[nearest]
                p["sig"] = ia * p["sig"] + (1.0 - ia) * ivec
                p["n"] += 1
                self._active_profile = nearest
            elif (self._identity_unfamiliarity > self._identity_spawn_threshold
                  and len(profs) < self._identity_max_profiles):
                # a SUSTAINED stranger (far from all known) → a new hand is born
                profs.append({"sig": ivec.copy(), "n": 1})
                self._active_profile = len(profs) - 1
                spawned = True
            # else: far but not yet sustained → stay unfamiliar, corrupt nothing
        switched = bool(
            prev_active is not None and not spawned
            and self._active_profile != prev_active
            and form_surprise <= self._identity_known_threshold)
        self._last_identity = {
            "form_surprise": round(float(form_surprise), 3),
            "unfamiliarity": round(float(self._identity_unfamiliarity), 3),
            "familiar": bool(
                self._identity_unfamiliarity < self._identity_familiar_threshold),
            "active_profile": self._active_profile,
            "n_profiles": len(profs),
            "switched": switched,
        }
        # Directional appraisal (V3): TOTAL surprise = semantic + identity·weight
        # → NE/ACh arousal + signed valence (own ΔF + Yerkes-Dodson).
        total_surprise = max(0.0, min(
            1.0, surprise + self._identity_form_weight * form_surprise))
        # Recognition novelty — how UNfamiliar this input is vs everything stored
        # (1 − closeness to the nearest memory). Distinct from surprise (expectation
        # violation → NE): this is «have I encountered this before» → DA, the
        # dopaminergic novelty / information currency (Lisman-Grace). A cold memory
        # finds everything novel; familiarity narrows it as the substrate learns.
        # Embedder offline (EmbedderUnavailable) → 0, no false novelty.
        novelty = 0.0
        if self.text_encoder is not None:
            try:
                _emb = self.text_encoder.encode(text)
                _hits = self.graph.retrieve_similar(
                    _emb, top_k=1, min_similarity=0.0)
                _top = float(_hits[0][1]) if _hits else 0.0
                novelty = max(0.0, min(1.0, 1.0 - _top))
                # …but familiarity is «a trace in ANY memory organ», not just the symbolic store. If
                # belief_core RECOGNISES this — pattern-completes onto a crystallised concept — it is
                # NOT novel, whatever the store's nearest row says. So the substrate's own recognition
                # can only LOWER novelty; the graph carries what the wave hasn't crystallised yet, and
                # the wave's share rises as it learns (вес к S1). `familiarity` is the honest recognition
                # strength (best match over the field's baseline) — NOT `related`, which fires on strangers.
                _bc = getattr(self.substrate, "belief_core", None)
                if _bc is not None:
                    novelty = min(novelty, 1.0 - float(_bc.familiarity(_emb)))
            except Exception:
                novelty = 0.0
        # Track the substrate's typical novelty (slow «weather» EMA) — the operating
        # point the information-gain curve peaks at (cold → ≈1 bootstrap; sharpens as
        # it learns). Only the external input stream defines «typical», not scout.
        _na = self._input_expectation_alpha
        self._novelty_mean = _na * self._novelty_mean + (1.0 - _na) * novelty
        # Form-typicality — the STRUCTURE half of the appraisal (§7's noise gate):
        # «does this look like language at all», orthogonal to novelty's «have I met
        # this meaning». Judge against the substrate's PRIOR form-distribution (the
        # shared helper), THEN habituate it toward this input (like surprise).
        form_learn = self._form_learnability(text)
        _typ = float(self.char_encoder.typicality(text))
        _fa = self._input_expectation_alpha
        if self._form_typ_mean is None:
            self._form_typ_mean, self._form_typ_m2 = _typ, _typ * _typ
        else:
            self._form_typ_mean = _fa * self._form_typ_mean + (1.0 - _fa) * _typ
            self._form_typ_m2 = _fa * self._form_typ_m2 + (1.0 - _fa) * _typ * _typ
        self._form_typ_n += 1
        # ⊙ CAUSAL prediction error — the honest signal that has been sitting unused. `belief_core.
        # surprise` walks the substrate's LEARNED cause→effect edges forward from the previous thought
        # and compares where they LED to where the input actually landed: 0 = the transition followed a
        # learned edge, 1 = a causal violation. It is a different question from the surprise above —
        # that one asks «is this the subject I expected», this asks «does this FOLLOW from what came
        # before» — and the most honest prediction error in the codebase had ZERO callers, while its
        # only live consumer threw the gradient away and kept a boolean («could I complete it or not»).
        # Substrate-relative, judged against its own causal-violation history, and folded into the same
        # appraisal (a jarring non-sequitur is arousing — the N400, not the P3a).
        causal_pe = 0.0
        bc = self.substrate.belief_core
        if getattr(bc, "n_nodes", 0) >= 2:
            cur_emb = _np.asarray(self.text_encoder.encode(text), dtype=float)
            prev_emb = getattr(self, "_last_causal_emb", None)
            if prev_emb is not None and prev_emb.shape == cur_emb.shape:
                causal_pe = float(bc.surprise_embed(prev_emb, cur_emb))
                cn = int(getattr(self, "_causal_pe_n", 0))
                cm = float(getattr(self, "_causal_pe_mean", 0.0))
                cm2 = float(getattr(self, "_causal_pe_m2", 0.0))
                csd = max(1e-6, max(0.0, cm2 - cm ** 2) ** 0.5)
                cz = (causal_pe - cm) / csd if cn >= 8 else 0.0
                self._causal_pe_n = cn + 1
                self._causal_pe_mean = cm + (causal_pe - cm) / (cn + 1)
                self._causal_pe_m2 = cm2 + (causal_pe ** 2 - cm2) / (cn + 1)
                if cz >= 2.0:                 # an outlier against its OWN causal history
                    self._emit_prediction_error(
                        "причинность", causal_pe,
                        "это не следует из того, что было", verdict="jolt")
                    total_surprise = min(1.0, total_surprise + causal_pe * 0.5)
            self._last_causal_emb = cur_emb
        appraisal: dict = {}
        appraisal = self._appraise_and_apply(
            total_surprise, novelty, self._novelty_mean, form_learn)
        self._relay_attend("phonemic", total_surprise)   # relay: routine speech/sound adapts, a surprise stays sharp
        # Habituate BOTH predictors toward this input (circular-EMA = mean of unit
        # vectors): the slow «weather» baseline + the fast «current thread» the
        # precision blend leans on. Seeded together on the first input.
        a = self._input_expectation_alpha
        if exp is None or getattr(exp, "shape", None) != phases.shape:
            self._input_expectation = phases.copy()
            self._context_expectation = phases.copy()
        else:
            c = a * _np.cos(exp) + (1 - a) * _np.cos(phases)
            s = a * _np.sin(exp) + (1 - a) * _np.sin(phases)
            self._input_expectation = _np.arctan2(s, c) % (2 * _np.pi)
            ca, cx = self._context_expectation_alpha, self._context_expectation
            if cx is None or getattr(cx, "shape", None) != phases.shape:
                self._context_expectation = phases.copy()
            else:
                cc = ca * _np.cos(cx) + (1 - ca) * _np.cos(phases)
                cs = ca * _np.sin(cx) + (1 - ca) * _np.sin(phases)
                self._context_expectation = _np.arctan2(cs, cc) % (2 * _np.pi)
        self._last_input_surprise = {
            "surprise": round(float(surprise), 3),
            "focus": round(float(focus), 3),
            "verdict": verdict,
            "prox_global": round(float(prox_global), 3),
            "prox_context": round(float(prox_context), 3),
            "form_surprise": round(float(form_surprise), 3),
            "total": round(float(total_surprise), 3),
            **appraisal,
            "ts": float(self.loop.ts),
        }
        self._emit_event("input_surprise", dict(self._last_input_surprise))
        self._emit_prediction_error(                 # …and onto the unified «where surprised» timeline
            "речь", total_surprise, text, verdict=verdict, ne=appraisal.get("arousal"))
        # …and READ it, word by word. The turn above is judged whole — one number for the message —
        # but a sentence is met by a reader running ahead of it, and an odd word planted mid-sentence
        # should jolt EXACTLY THERE, even when the message is otherwise on a familiar subject. This
        # reads the substrate's own word-order model forward (which nothing did) and reports the
        # stumble; the arousal is the substrate's own, so a familiar sentence costs it nothing.
        from process.role_topology import reading_surprise
        stumble = reading_surprise(self, text)
        if stumble and stumble["z"] >= 2.0:          # an outlier against its OWN reading
            self._emit_prediction_error(
                "чтение", float(stumble["surprise"]),
                f"не ждал «{stumble['word']}» после «{stumble['after']}»", verdict="jolt")
            self._appraise_and_apply(float(stumble["surprise"]) * 0.5)

    def _expectation_phases(self, text: str):
        """The space the dialogue's expectation lives in — MEANING, not sound.

        (⊗ Здесь стоял параметр `absorb`, и докстринг сам называл его vestigial — «kept so callers
        read symmetrically with perception. Nothing is absorbed». Параметр держали РАДИ ВИДА
        ВЫЗОВА; три места передавали его в никуда. Снят: у проекта правило no-backward-compat.)

        It used to be the PHONEMIC code («как звучит»), and that quietly made the whole promise
        undeliverable: built on the whole-clip cochlea, that code is blind to content — «привет как
        дела» and «квантовая хромодинамика разрушила мой отпуск» measure as proximity 1.000, i.e.
        IDENTICAL. So the standing expectation was predicting the SOUND of the next turn, and
        `_absorb_input_surprise`'s claim that «a topic jump rattles it» was structurally impossible,
        no matter how the bars were tuned. The substrate could not be surprised by a change of
        subject, because it never expected a subject at all.

        The semantic channel separates those pairs (0.86 / 0.90 vs 1.000 for identical) and is what
        «predict-input» was always meant to be. The phonemic code keeps its real job — feeding the
        cortical slots, where «how it sounds» is exactly right.

        ⊙ NEG — DO NOT decorrelate turns against the recent mean. Meaning IS crowded here (on-topic
        0.881 vs off-topic 0.861 — a true signal under a big common axis), and subtracting a running
        mean is exactly what rescued letters (a common component of 0.84 collapsed letter-belief to
        3%) and words (raw features separated 100%, through belief only 37.5%). It fails here, and the
        reason is worth keeping: for a retina or a cochlea the common component is a SENSOR ARTEFACT
        (all ink is ink, all speech is speech). For turns it is the TOPIC — the very thing we predict.
        Measured: with a history on one subject (i.e. an ordinary conversation) the separation
        INVERTS, −0.046 — the thread gets bleached out while the off-topic line keeps its colour and
        reads as nearer. It helps only when the history is diverse enough to be an axis of «language»
        rather than of the subject (+0.030 vs +0.020 baseline) — a gain not worth a mechanism that
        breaks precisely when the user stays on one topic.

        Falls back to the phonemic code if the semantic encode fails, so a dead embedder degrades the
        expectation rather than deleting it. (`text_encoder` itself already falls back to the
        substrate's OWN grown char-encoder, so this is the last resort, not the usual path.)"""
        import numpy as _np
        try:
            return _np.asarray(
                self._cortical_semantic_adapter.encode(text, self.text_encoder),
                dtype=float) % (2 * _np.pi)
        except Exception:
            try:
                return _np.asarray(
                    self._cortical_text_adapter.encode(text), dtype=float) % (2 * _np.pi)
            except Exception:
                return None

    def _absorb_own_utterance(self, text: str) -> None:
        """I HEAR MYSELF: my own reply moves the expectation of what comes next.

        The thread's expectation used to be built from the USER's turns alone — so when the substrate
        itself changed the subject and the user simply followed, the reply came back as a «surprise»
        against a thread the substrate had already left. The dialogue loop was open at exactly the
        point where an agent's own act should re-enter its model of the world.

        Only the fast CONTEXT expectation («what this conversation is about now») absorbs my voice —
        both of us author the thread. The slow `_input_expectation` stays the model of the USER's
        weather; feeding my own words into it would let it drift into self-echo, predicting myself
        instead of them."""
        import numpy as _np
        text = (text or "").strip()
        if not text:
            return
        phases = self._expectation_phases(text)   # the SAME space the incoming turn is judged in
        if phases is None or phases.size == 0:
            return
        cx = self._context_expectation
        if cx is None or getattr(cx, "shape", None) != phases.shape:
            self._context_expectation = phases.copy()
            return
        ca = self._context_expectation_alpha
        cc = ca * _np.cos(cx) + (1 - ca) * _np.cos(phases)
        cs = ca * _np.sin(cx) + (1 - ca) * _np.sin(phases)
        self._context_expectation = _np.arctan2(cs, cc) % (2 * _np.pi)

    def _appraise_and_apply(
        self, surprise: float, novelty: float = 0.0,
        novelty_optimum: float = 1.0, form_learn: float = 1.0,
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
        _disc = getattr(self.loop, "_disc_sources", None)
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
        # STRUCTURE gate — the §7 «signal from noise» term. Novelty (distance) says
        # «new»; form_learn (char-transition typicality vs the substrate's own corpus)
        # says «new yet STRUCTURED». Their product is the REDUCIBLE info: a key-mash
        # string is maximally novel but unlearnable → no DA, no satiation.
        gain = gain * max(0.0, min(1.0, float(form_learn)))
        da = NOVELTY_DA * gain
        st.chem[0] = float(_np.clip(st.chem[0] + da, 0.05, 1.45))
        # Only REAL information recharges the satiation high-water mark — noise leaves
        # the substrate hungry, so the autonomic explore gate keeps it seeking. Decays in tick.
        self.substrate.novelty_satiation = max(
            float(self.substrate.novelty_satiation), float(gain))
        return {
            "arousal": round(float(ne), 4),
            "novelty": round(float(novelty), 4),
            "info_gain": round(float(gain), 4),
            "form_learn": round(float(form_learn), 4),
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
        organ; the grains (vestibular, pressure, nearness…) just hand it a raw magnitude."""
        raw = float(raw)
        scales = getattr(self, "_disc_scales", None)
        if scales is None:
            scales = self._disc_scales = {}
        scale = scales.get(source, 0.0)
        if scale < 1e-6:
            scale = max(raw, 1e-6)                            # bootstrap on the first sample
        if raw > 0.3 * scale:                                # adapt only while LOADED — rest doesn't count
            scale = scale + (raw - scale) * self._DISC_ADAPT
        scales[source] = scale
        srcs = getattr(self.loop, "_disc_sources", None)
        if srcs is None:
            srcs = self.loop._disc_sources = {}
        srcs[source] = float(min(1.0, max(0.0, (raw - scale) / scale)))   # excess over the typical ride ∈ [0,1]

    def _feel_load(self, g_lat: float, g_lon: float) -> None:
        """VESTIBULAR grains (Igor 2026-07-21) — the specific force the eye can't see, and there are
        TWO of them because they are consequences of DIFFERENT acts: lateral (a corner's sideways
        throw, yaw_rate·speed) answers the WHEEL, longitudinal (Δspeed/dt) answers the PEDAL.
        The sandbox feeds them from MetaDriveWorld; CARLA feeds the same from the IMU.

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
        # ⊙ ЗНАКОВЫЙ ПРОЖИТЫЙ ПОВОРОТ — грань чувства берёт МОДУЛЬ (ей важна нагрузка), а карте
        # нужна СТОРОНА: репер маршрута есть «повернуло влево/вправо». Публикуется здесь, где тело
        # эту величину и получает, а не выводится заново из команды (08-11, B9).
        self._lived_turn = float(g_lat)
        self._feel("vest_lat", abs(float(g_lat)))    # the WHEEL's answer — cornering load
        self._feel("vest_lon", abs(float(g_lon)))    # the PEDAL's answer — surge and shove

