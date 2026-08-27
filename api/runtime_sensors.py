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

    def _visual_features(self, image, gaze=(0.0, 0.0)) -> dict:
        """Gabor bank ⊕ chroma computed ONCE → {phases (cortical-slot input), envelope (recognition)}.
        foveate + feed_image share a crop but each recomputed the Gabor pass (≈3× per fixation) — the eye's
        dominant cost; sharing these features cuts it to 1×. Ventral (opt-in): envelope from DINOv2, phases
        still from the magno Gabor. Identical results, no behaviour change — pure de-duplication."""
        import numpy as _np
        # ⊙⊙ ВЫХОД ЗДЕСЬ ФИКСИРОВАН ПО РАЗМЕРУ (огибающая ⊕ фазы слота), значит плотность источника
        # в него не входит: кадр читается ПОЛЕМ. ⚠ Кропы `field` пропускает как есть — фовеальный
        # патч и буква сохраняют свой шаг пикселя, и именно этим форма входа и решает.
        from adapters.phase_visual import field as _fld
        from adapters.eye import default_eye, gaze_px
        # ⊙ КАДР РАСКЛАДЫВАЕТСЯ ПО РАЗУ, ВЗГЛЯДЫ ХОДЯТ ПО НЕМУ ДАРОМ. Скан из трёх фиксаций
        # спрашивает ОДИН кадр трижды, и пирамида от взгляда не зависит — от него зависит только
        # сетка. Мерено: разложение 17.4 мс, каждый следующий взгляд 2.7.
        _memo = getattr(self, "_eye_frame_memo", None)
        if _memo is not None and _memo[0] is image:
            arr, _fr = _memo[1], _memo[2]
        else:
            arr = _np.asarray(_fld(image))
            _fr = default_eye().frames(arr)
            self._eye_frame_memo = (image, arr, _fr)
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
        sight = default_eye().look(_fr, gaze=gaze_px(gaze[0] * arr.shape[1] * 0.5,
                                                     gaze[1] * arr.shape[0] * 0.5, arr.shape))
        phases, vis_gain = sight.slot     # r of θ⊕r: |c|/max — a near-dead orientation → ~0
        chroma_ph, chroma_gain = sight.chroma_slot

        def _u(v):
            n = float(_np.linalg.norm(v))
            return v / n if n > 1e-9 else v
        out = {"phases": phases, "vis_gain": vis_gain,
               "chroma": chroma_ph, "chroma_gain": chroma_gain, "gaze": tuple(gaze)}
        if getattr(self, "use_ventral", False):
            ventral = self._ventral_encoder.encode(arr)
            if ventral is not None:
                return {**out, "envelope": _np.asarray(ventral, dtype=float)}
        # …и признак узнавания — модули ТЕХ ЖЕ мод (`Sight.env`) ⊕ оппонентность ТЕХ ЖЕ клеток, а
        # не второй проход чужим банком по чужой сетке. Мерено против нынешнего признака на тех же
        # карточках: 0.981 / 84.8% против 0.828 / 34.3%.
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
        from adapters.eye import default_eye, RINGS
        from adapters.phase_visual import field as _fld
        s = default_eye().look(_np.asarray(_fld(image)))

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
        from adapters.phase_visual import set_retina
        _a0 = _np.asarray(image)
        if _a0.ndim >= 2:
            set_retina(_a0.shape[1])          # каскад: источник объявляет себя сам (см. phase_visual)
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
        # вместе с профилями вещей (0.4 м против 0.8), см. `_place_trace` в `see_object`.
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
            # ⊙ WHAT STANDS HERE — the view's furniture, as the set of object ADDRESSES seen while
            # looking at it. ⚠ A MEASURING TRACT, not a working one: nothing in the act reads it, and
            # `where_by_things` on top of it currently scores AT CHANCE (60% against a 62% control,
            # `where_by_things_probe`). It is kept precisely because it is measurable — the object
            # layer is the bottleneck, and when it improves this number moves first (Igor 07-28: a
            # dead tract is dangerous when it LOOKS alive, not when it is labelled and metered).
            _fur = getattr(self, "_view_furniture", None)
            if _fur is None:
                _fur = self._view_furniture = {}
            _held = getattr(self, "_object_held", None)
            if _held:
                _fur.setdefault(view, set()).update(_held)
        if view is not None and view != self._scene_last:
            self._scene_last = view
            self._lay_stretch(view, bc)          # …and the rung that carries it: places → STRETCH
        return {"view": view, "known": bool(deepened), "n_views": len(bc._durable_chunks),
                "stretch": getattr(self, "_stretch_last", None)}

    def where_by_things(self, held=None, bar: float = 0.5) -> "tuple[str | None, float]":
        """«УЗНАЛ ВЕЩИ — ЗНАЮ, ГДЕ Я» — the read the map never had, and a MEASURING one for now.

        The map reads «место → что здесь стоит» (`_place_expects`, off the episode binding). This is
        the other direction, which Igor's example needs: «увижу такой же стол — узнаю; как только
        узнал объект, определяю место сразу, попадаю в граф и вижу, что дальше». Matching is DISCRETE
        — the share of furniture that coincides — because the picture bar is the one that does not
        work (a view scores 0.242 against a bar of 0.88 on a second pass, while a matching SET of
        things separates 45 views into 21-29 places).

        A thing counts for as much as it is RARE (1/views-it-stands-in): a few objects stand almost
        everywhere (one in 24 views of 45), and unweighted overlap therefore matches anything — the
        same «a landmark is what STANDS OUT» rule the route landmarks already run on.

        ⚠ MEASURED AT CHANCE so far — 60% recognised against a 62% control with the furniture shuffled
        between views, and 59% with rarity weighting. The cause is one floor below: 33 objects over
        868 frames of city, several ubiquitous. Nothing in the act reads this; it is kept as the
        gauge that will move first when the object layer stops being thin."""
        # ⊙⊙⊙ THE COMPANY IS THE WINDOW, NOT THE FRAME. Asked with what is in SIGHT this instant, this
        # scored at chance three ways over — and no wonder: one or two things are visible at a time and
        # they match anything. The relative address is what the window has ACCUMULATED over the
        # passage (~7 things, aged and refreshed), which is the same quantity the place chunks are made
        # of. Measured: objects survive a lap well (38 of 50 seen on more than one), so the window's
        # contents are stable across passes even where the chunk BOUNDARY lands differently.
        if held is None:
            _win = getattr(getattr(self, "_place_by_things", None), "_hold", None) or {}
            held = set(_win) or (getattr(self, "_object_held", None) or set())
        cur = set(held)
        fur = getattr(self, "_view_furniture", None) or {}
        if not cur or not fur:
            return None, 0.0
        seen: dict = {}
        for things in fur.values():
            for o in things:
                seen[o] = seen.get(o, 0) + 1

        def _w(o):
            return 1.0 / float(seen.get(o, 1))
        best, score = None, 0.0
        for v, things in fur.items():
            if not things:
                continue
            j = sum(_w(o) for o in (cur & things)) / (sum(_w(o) for o in (cur | things)) or 1e-9)
            if j > score:
                best, score = v, j
        return (best, score) if score >= bar else (None, float(score))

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


    def _earn_depth(self, left, frame_right):
        """ЗАРАБОТАТЬ ГЛУБИНУ ИЗ ПАРЫ — ОДНО МЕСТО НА ВСЕ ВХОДЫ. → (близость, уверенность, шум).

        ⊗⊗⊗⊗ Иначе их стало бы два: `feed_visual_field` уже умел это, а `see_object` — нет, и
        девятнадцать проб кормили его даровой не по небрежности, а потому что другого способа не
        было. Два зарабатывающих места — это два набора допущений о шуме и уверенности, то есть
        рано или поздно две правды об одном канале.
        ⊙ Орган тот же, что у ездового входа (`_earned_disparity`), и пара та же, что едет по
        тракту: карта ⊕ её ОШИБКА, в единицах канала. Третьим членом здесь ехала `conf`, и она с
        08-20 была константой `None`, а 08-23 снята вовсе — своего бита у неё нет."""
        import numpy as _np
        if frame_right is None:
            return None, None
        from process.video import (_earned_disparity, _disparity_to_q,
                                   q_per_px, phase_noise_px)
        got = _earned_disparity(_np.asarray(left), _np.asarray(frame_right), with_conf=True,
                                gaze=getattr(self, "_vf_gaze", None))
        if got is None or got[0] is None:
            return None, None
        # ⊙ ПАРА ИДЁТ ИЗ ОДНОГО МЕСТА: карта ⊕ СВОЯ ошибка сшивки. Прежде второй величиной был
        # паспорт канала — ошибка ОДНОЙ ФАЗЫ, — и вес канала считался по чужой погрешности
        # (см. `_earned_disparity`).
        dm = got[0]
        _sg = got[1] if len(got) > 1 and got[1] is not None else phase_noise_px()
        # ⭐ ОДИН МНОЖИТЕЛЬ НЕСЁТ И КАРТУ, И ЕЁ ОШИБКУ — перевод к величине канала ЛИНЕЕН.
        from process.retina_ops import earned_q as _earned_q
        return _earned_q(dm, _sg)

    def _object_intake_step(self, depth, frame_right, image, noise, scene):
        """ПРИНЯТЬ КАДР: заработать глубину парой глаз, родить орган и спросить — сменилась ли
        картинка вообще. Отдаёт (кадр, глубина, шум, ДЕРЖИМ); последнее не None, когда кадр тот
        же: вещи тогда просто держатся, и кодировать их заново нечего."""
        import numpy as _np
        from adapters.phase_visual import set_retina
        from core.belief_core import BeliefCore
        # ⭐ ПАРА ГЛАЗ ПРИНИМАЕТСЯ И ЗДЕСЬ: у входа, которому глубину давали ГОТОВОЙ, появляется
        # способ её ЗАРАБОТАТЬ, и уверенность перестаёт быть единицей по устройству.
        if depth is None and frame_right is not None:
            depth, _en = self._earn_depth(image, frame_right)
            noise = noise if noise is not None else _en
        from process.video import (_segment_objects, _shape_signature, _mask_chroma,
                                    _object_texture, _fuse_recognition, _facet_spans)
        from adapters.phase_visual import set_retina, scale as _ph_scale
        from core.belief_core import BeliefCore
        protos = getattr(self, "_object_protos", None)
        if protos is None:
            protos = self._object_protos = {}                 # oid → riding fused phase (the durable identity)
            self._object_weight: dict = {}                    # oid → deepen weight (use-it-or-lose-it)
            self._object_feat: dict = {}                      # oid → last fused FEATURE (for teach-on-answer, active learning)
            self._object_pos: dict = {}                       # oid → last {cx,cy,bbox} in the frame — the DEICTIC pointer (where the eye looked)
            self._object_named: dict = {}                     # oid → taught name (atrophy-tracked) — born with the organ, not on first question
            self._object_step = 0
            self._object_gist = None                          # coarse frame gist — change gate (don't re-learn static)
            self._object_proj = BeliefCore(n_units=_SCENE_UNITS, seed=_SCENE_SEED + 1)
        proj = self._object_proj
        arr = _np.asarray(image, dtype=float)
        if arr.ndim >= 2:
            set_retina(arr.shape[1])          # каскад: источник объявляет себя сам (см. phase_visual)
        # CHANGE-GATE — the picture is continuous; a near-identical frame teaches nothing and only inflates
        # weight by STANDING, not by re-ENCOUNTER (Igor: «не каждый кадр»). Process only when the coarse gist
        # moved. Cheap: an 8×8 luminance thumbnail, cosine against the last processed one.
        # ⊙⊙ ВЕЛИЧИНА ЗДЕСЬ — ЭСКИЗ 8×8, то есть 64 отсчёта, и она от плотности источника не
        # выигрывает ничем. Серый ПОЭЛЕМЕНТЕН, поэтому прорежённый-и-посеревший совпадает с
        # посеревшим-и-прорежённым БИТ В БИТ — а полнокадровый проход ради 64 чисел не нужен.
        from process.video import _grey as _gr
        step = max(1, arr.shape[0] // 8), max(1, arr.shape[1] // 8)
        gist = _gr(arr[::step[0], ::step[1]]).reshape(-1)[:64]
        gist = gist / (_np.linalg.norm(gist) + 1e-9)
        prev = self._object_gist
        # ⊗⊗⊗⊗ НА ПУТИ С ЖИВОЙ СЦЕНОЙ ГЕЙТ НЕ СТОИТ — ОН ОХРАНЯЛ РАБОТУ, КОТОРАЯ УЖЕ СДЕЛАНА.
        # Мерено 08-18 счётчиком на живом тракте: `see_object` выходил здесь в **5 случаях из 5**,
        # то есть орган ЛИЧНОСТИ не исполнялся на езде НИ РАЗУ. Причина размерная: гейт сравнивает
        # эскиз 8×8 с прошлым КАДРОМ, а при 0.06 с/кадр ездовая картинка столько не меняется
        # никогда — то есть величина гейта есть СКОРОСТЬ СМЕНЫ КАДРА, а не смена сцены.
        # ⊙ Он не был лишним: сегментация дорога, и на чате/видео кадр правда бывает тот же. Но
        # когда сцена приходит ЖИВОЙ, разметка уже посчитана трактом, и экономить здесь нечего.
        # ⊙⊙ А защита от раздувания веса («вес растёт от СТОЯНИЯ, а не от встречи») переехала туда,
        # где ей и место, — на сам ВЕС: он прибавляется только тому, кого в прошлом кадре не
        # держали. Пока вещь непрерывно видна — это ОДНА встреча, сколько бы кадров она ни длилась.
        if scene is None and prev is not None and prev.shape == gist.shape \
                and float(prev @ gist) > 0.985:
            # scene unchanged — DON'T re-encode (no weight inflation from standing still), but the
            # objects are still HELD, with the nearness they were last measured at.
            lastseen = getattr(self, "_object_last_seen", [])
            self._object_held = {s["id"] for s in lastseen}
            return arr, depth, noise, {"objects": lastseen, "n_objects": len(protos),
                                             "static": True}
        self._object_gist = gist
        return arr, depth, noise, None

    def _object_shapes_step(self, arr, depth, law, masks, noise, scene):
        """ОЧЕРТАНИЯ: закон источника ⊕ сцена. Отдаёт (маски НА УГЛАХ, сцена, закон).

        ⊗⊗⊗⊗ ЗАКОН ИСТОЧНИКА ОБЯЗАТЕЛЕН С 08-13, И БЕЗ НЕГО ЭТАЖ МОЛЧА МЁРТВ. `figure` сменила
        вопрос с «что торчит над медианой» на «что не ХОДИТ как пол», а ожидаемый ход пола есть
        ГЕОМЕТРИЯ ИСТОЧНИКА (`Z = h·f/dy`) — сцена её не выводит и не подменяет выборкой. Нет закона
        ⇒ у органа НЕТ ВОПРОСА, и он честно отдаёт `[]`.
        ⚠⚠ Честно — но НЕ ЗАМЕТНО: пустой список читается как «нечего показывать», а не как «меня не
        спросили». Мерено `object_truth_probe`: масок на кадр медиана 0, найдено 0 из 1023 вещей.
        ⊙ Закон, которого нет, ВЫВОДИТСЯ из известного и объявляется ВСЛУХ (`declared: False`) —
        если он неверен, он неверен ЗАМЕТНО, а не молча даёт ноль.

        ⭐⭐⭐⭐⭐ ТРЕТИЙ ВХОД ИДЁТ ЧЕРЕЗ СЦЕНУ, КАК И ОСТАЛЬНЫЕ ДВА. Здесь стоял прямой второй путь к
        предметам, из-за которого этот вход давал НОЛЬ масок на 200 кадрах, пока поле находило
        десятки областей. Живая сцена принимается, а не строится заново: когда зовут из ездового
        тика, сцена этого кадра УЖЕ построена — на тех же углах и с полным свидетельством.
        ⭐ ГОТОВЫЕ ОЧЕРТАНИЯ ПРИНИМАЮТСЯ, А НЕ РАСТЯТСЯ ВТОРОЙ РАЗ.
        ⚠⚠ ЗДЕСЬ СТОЯЛО `masks = None`, И ОНО ЗАТИРАЛО ОДНОИМЁННЫЙ ПАРАМЕТР: готовые очертания
        приходили и тут же обнулялись — локальное имя, совпавшее с параметром, есть молчаливый стык.

        ⭐ И СЦЕНА ВЫХОДИТ НАРУЖУ ВМЕСТЕ С МАСКАМИ (08-19). Маска на углах без своих углов нема:
        по ней нельзя ни прочесть форму (радиус меряется в тангенсе), ни взять цвет с поля, ни
        сказать, где эта вещь в кадре. Отдавать её отдельно от сетки значило бы, что каждый
        потребитель объявит углы сам — ровно то, чем этаж болел до 08-16."""
        import numpy as _np
        from process.video import _scene_for, _scene_masks
        _law = law or getattr(getattr(self, "_video_stream", None), "_depth_law", None)
        # ⊗⊗⊗⊗ ЗДЕСЬ ИЗГОТАВЛИВАЛСЯ ЦЕЛЫЙ ЗАКОН ИЗ ВОЗДУХА (60° · 0.5 · 1.5 м, помеченный
        # `declared: False`). Пометка не спасает: помеченная ложь остаётся ложью, а числа шли в
        # сетчатку, в приор пола и в дальность наравне с объявленными. Источник, не объявивший
        # своей оптики, не «смотрит горизонтально с полутора метров» — он НЕ ОБЪЯВИЛ ЕЁ, и орган,
        # которому она нужна, обязан молчать. ⊙ 1.5 м вдобавок было прежней высотой глаза,
        # сменившейся 08-23 на 2.04, — умолчание молча устарело, как и положено умолчанию.
        if not _law:
            return None, None, None
        try:
            got = _scene_for(depth, _law, arr, noise, scene)
        except Exception:
            got = None
        if got is None:
            return None, None, _law
        sc, lw, _ty, _tx = got
        if masks is None:
            masks = _scene_masks(sc)
        else:
            masks = [_np.asarray(m, dtype=bool) for m in masks
                     if _np.shape(m) == _np.shape(sc.z)]
        masks = self._accrete_extents(masks, sc)
        return (masks or None), sc, lw

    def _accrete_extents(self, masks, sc):
        """ФОРМА СОБИРАЕТСЯ ПРОВЕДЕНИЕМ ВЗГЛЯДА: протяжённость вещи ДЕРЖИТСЯ и дополняется. → маски.

        ⭐⭐⭐⭐⭐ ЗАЧЕМ (V8, 08-23). Личность у дома копилась давно — фазовый слепок едет к новому виду
        встречу за встречей. А ПРОТЯЖЁННОСТЬ рождалась заново каждый тик, из связных областей ОДНОГО
        взгляда. Пока сетчатка была ровной, это молчало: один взгляд видел вещь целиком. Как только
        глаз стал АКТОМ и фовея начала разрешать КУСОК, этаж рухнул — найдено 54.0 → 29.6%,
        маска÷вещь 2.26 → **0.71**, то есть половина масок стала МЕЛЬЧЕ вещи. Зверь так не смотрит:
        он видит вещь целиком не потому, что у него один взгляд хорош, а потому, что взглядов много
        и они СКЛАДЫВАЮТСЯ (объектный файл: указатель на место ⊕ накопленные признаки).

        ⊙ Носитель — те же УГЛЫ ГОЛОВЫ, на которых живёт сцена, и перенос между тиками делает тот
        же `_regrid`, что уже носит её прошлое: сетка едет за глазом, направление стои́т.
        ⊙ СОПОСТАВЛЕНИЕ — перекрытие ⊕ СОГЛАСИЕ ДАЛЬНОСТИ: «вещь есть тело в пространстве», и одного
        перекрытия мало (иначе всё сольётся в одну вещь через касания).
        ⊙ ОТМИРАНИЕ — по СВИДЕТЕЛЬСТВУ ПРОТИВ, а не по таймеру: держимая клетка уходит там, где
        нынешний взгляд измерил вердикт и тот НЕ ОТЛИЧИМ ОТ НУЛЯ своей же ошибкой
        (`figure < σ_фиг` — та же разрешимость, которой дом судит всё)."""
        import numpy as _np
        from process.vision_core import _regrid
        _ty, _tx = getattr(sc, "th_y", None), getattr(sc, "th_x", None)
        _q = getattr(sc, "q", None)
        if _ty is None or _q is None:
            return masks
        _hold = getattr(self, "_object_extent", None)
        _shape = (len(_ty), len(_tx))
        _live = []
        if _hold:
            _oty, _otx, _items = _hold
            _same = (_np.array_equal(_oty, _ty) and _np.array_equal(_otx, _tx))
            for _m, _qz in _items:
                _mm = _m if _same else (_regrid(_m.astype(float), _oty, _otx, _ty, _tx) > 0.5)
                if _np.shape(_mm) == _shape and _mm.any():
                    _live.append([_mm, _qz])
        # ⊙ СВИДЕТЕЛЬСТВО ПРОТИВ: там, где вердикт измерен и не отличим от нуля, вещи нет.
        _fg = getattr(sc, "figure", None)
        _fs = getattr(sc, "fig_sigma", None)
        if _fg is not None and _fs is not None and _np.shape(_fg) == _shape                 and _np.shape(_fs) == _shape:
            _gone = _np.isfinite(_fg) & _np.isfinite(_fs) & (_np.abs(_fg) < _np.asarray(_fs, float))
            for _it in _live:
                _it[0] = _it[0] & ~_gone
        _live = [_it for _it in _live if _it[0].any()]
        # ⊙ СОЮЗ: свежая область прирастает к той держимой, с которой у неё И перекрытие, И согласие
        #   дальности в их собственных σ. Не нашла такой — рождается своя.
        _nz = getattr(sc, "_noise", None)
        _nz = _np.asarray(_nz, float) if _np.shape(_nz) == _shape else None
        for _fr in (masks or []):
            _fr = _np.asarray(_fr, bool)
            if _np.shape(_fr) != _shape or not _fr.any():
                continue
            _fq = float(_np.nanmedian(_np.asarray(_q, float)[_fr]))
            _best, _bn = None, 0
            for _it in _live:
                _ov = int((_it[0] & _fr).sum())
                if _ov <= _bn:
                    continue
                _sg = (float(_np.nanmedian(_nz[_fr])) if _nz is not None else 0.0)
                _sg = max(_sg, 1e-6)
                if abs(_fq - _it[1]) <= _sg * 2.0 ** 0.5 * 2.0:
                    _best, _bn = _it, _ov
            if _best is None:
                _live.append([_fr, _fq])
            else:
                _best[0] = _best[0] | _fr
                _best[1] = _fq
        self._object_extent = (_np.asarray(_ty, float), _np.asarray(_tx, float),
                               [(_it[0], _it[1]) for _it in _live])
        return sorted((_it[0] for _it in _live), key=lambda m: -int(m.sum())) or masks

    #: ⊙ УГОЛ, КОТОРЫЙ ЭТИ ОТСЧЁТЫ ЗАНИМАЛИ У ЖИВОГО МИРА (1024 px на 90° ⇒ 0.088° на отсчёт).
    #: Оба числа — переведённые пиксельные константы сборщика, а не выведенные законы: «касаются»
    #: было двумя отсчётами дилатации, «узкий зазор» — шестью. Держим их в УГЛЕ, потому что вопрос
    #: одинаков по всему полю, тогда как клетка от фовеи к краю растёт двенадцатикратно.
    #: ⊘ ДОЛГ НАЗВАН: вывести их из механизма (ширина каймы апертуры), а не из прежнего размера.
    _SRC_DEG = 90.0 / 1024.0
    _TOUCH_DEG = 2.0 * _SRC_DEG
    _GAP_DEG = 6.0 * _SRC_DEG

    # ⭐ Решило число, которого раньше не было и которому НЕ НУЖЕН ЭТАЛОН: у человека в фовее лежит
    # одна-две вещи, у нас с расщепителем — четыре (макс 10). Инвариант выведен из геометрии самого
    # глаза, и по нему пара НЕ ПРОХОДИТ: она кладёт под взгляд осколки, а не предмет.
    # ⊙ Сборщик уходит вместе с ней не «заодно»: `rejected.md` мерил его БЕЗ расщепителя и он там
    # вреден (чистота 0.778 → 0.736) — он собирает то, что раздробил расщепитель, и порознь они не
    # имеют смысла.
    # ⊗ И оба были измерены как НЕ ДВИГАЮЩИЕ находимость (41.0% при 9 и при 52 слияниях) при том,
    # что несли всю сверхлинейную цену тика (сборщик ×13.0, `_agree_parts` ×13.7).
    # ⊘ ЧТО ОСТАЁТСЯ ОТКРЫТЫМ И ЧЕМ ЛЕЧИТСЯ: без пары маска ВАРИТСЯ (÷вещь 3.93). Резать её должно
    # РАССТОЯНИЕ, а не признак на шве — `соединить(a,b) ⇔ |z_a − z_b| < σ` (`seam_space_probe`), и
    # это ждёт честной дальности на торчащем (узел B).

    def _object_facets_step(self, cells, m, th=None):
        """ГРАНИ ОДНОЙ МАСКИ: форма ⊕ цвет ⊕ фактура → сплав и уверенность каждой.
        None — граням нечего сказать, и такой маске нечем себя назвать."""
        import numpy as _np
        from process.video import (_shape_signature, _mask_chroma, _object_texture,
                                   _fuse_recognition)
        try:
            # ⊙⊙ ГРАНИ ОТДАЮТ И СВОЮ УВЕРЕННОСТЬ. У формы это доля углов, где контур РЕАЛЬНО
            # найден (прочее додумано интерполяцией); у фактуры — доля клеток сетки V2 внутри
            # силуэта (статистика по четырём клеткам и по двумстам — разная статистика); у цвета
            # уверенность и есть его длина, насыщенность; у структуры — ДЛИНА СУПЕРПОЗИЦИИ,
            # то есть насколько части сошлись на одной фазе. Все четыре голоса открыты.
            # ⊙ ФОРМА МЕРЯЕТ РАДИУС В ТАНГЕНСЕ СВОИХ УГЛОВ: у сетчатки шаг растёт от фовеи к
            # краю, и силуэт, прочитанный по номерам клеток, у края поля сжат по столбцам
            # вдвенадцатеро сильнее, чем по строкам (мерено 08-19 инвариантностью подписи).
            _sh, _c_sh = _shape_signature(m, with_conf=True, th=th)
            # ⊙ ЦВЕТ — С ПОЛЯ СЦЕНЫ: та же величина, посчитанная РАЗ ЗА ТИК; маска её ВЫБИРАЕТ.
            _vs = getattr(self, "_video_stream", None)
            _sc = getattr(_vs, "_scene", None)
            _col = _mask_chroma(cells, m, field=(
                None if _sc is None or getattr(_sc, "chroma", None) is None else
                (_sc.chroma, getattr(_vs, "_depth_law", None), (_sc.th_y, _sc.th_x))))
            _tx, _c_tx = _object_texture(cells, m, self._cortical_visual_adapter, with_conf=True,
                                         field=getattr(_vs, "_tex_field", None), th=th,
                                         law=getattr(_vs, "_depth_law", None) or {})
            _fconf = (round(float(_c_sh), 4),
                      round(float(_np.linalg.norm(_col)) if _col is not None else 0.0, 4),
                      round(float(_c_tx), 4))
            # ⊙окно ЗАМЕРА: зажать канал признаков и спросить, ЧТО ОН НЕСЁТ
            #   (`BADDLE_FEAT=colour|tex`). Ручка живёт ровно до ответа.
            import os as _os_m
            _off = _os_m.environ.get("BADDLE_FEAT", "")
            fused = _fuse_recognition(_sh,
                                      None if "colour" in _off else _col,
                                      None if "tex" in _off else _tx)
        except Exception:
            return None
        if fused is None:
            return None
        return _np.asarray(fused, dtype=float), _fconf

    def _resolved_share(self, m):
        """ДОЛЯ ВЕЩИ, КОТОРУЮ ГЛАЗ РАЗРЕШИЛ ЗДЕСЬ И СЕЙЧАС — 0…1.

        ⊙ Клетка сетчатки крупнеет от фовеи к краю по объявленному закону, и деталь, которую она
        несёт, падает как ЗЕРНО: `зерно(e) = ((1+e)/2)²` в единицах фовеальной клетки. Значит вклад
        клетки в подпись есть `1/зерно(e)` — во сколько раз она ближе к фовеальной по разрешению.
        Эксцентриситет берётся ОТ ВЗГЛЯДА, а не от центра кадра: от центра это «прямо вперёд», то
        есть самая даль, и такой счёт мерил бы дальность (08-21, трижды пойман на этом).
        ⊙ Ни одного нового числа: и закон зерна, и радиус фовеи объявлены в доме."""
        import numpy as _np
        try:
            _vs = getattr(self, "_video_stream", None)
            _sc = getattr(_vs, "_scene", None)
            if m is None or _sc is None or getattr(_sc, "th_y", None) is None or not _np.any(m):
                return 1.0
            _gz = getattr(_vs, "_gaze", None) or (0.0, 0.0)
            _thx, _thy = _np.asarray(_sc.th_x), _np.asarray(_sc.th_y)
            # Взгляд ЕСТЬ поза глаза в радианах — переводить нечего. Здесь стояла ТРЕТЬЯ копия
            # двери, со своей формулой и без аспекта, то есть уже расходившаяся с `_gaze_pose`.
            _gy, _gx = float(_gz[0]), float(_gz[1])
            _yy, _xx = _np.nonzero(_np.asarray(m, bool))
            if _yy.size == 0:
                return 1.0
            _e = _np.hypot(_thy[_np.clip(_yy, 0, len(_thy) - 1)] - _gy,
                           _thx[_np.clip(_xx, 0, len(_thx) - 1)] - _gx)
            # Здесь ПИКСЕЛЬНЫЙ радиус подавался в `radians()` — фовея выходила 39.5°, то есть
            # пиксели читались как градусы. Фовея объявлена УГЛОМ, переводить нечего.
            from process.saccade import FOVEA_DEG
            _rf = _np.radians(FOVEA_DEG)
            _grain = ((1.0 + _e / max(_rf, 1e-9)) * 0.5) ** 2
            return float(_np.clip(_np.mean(1.0 / _np.maximum(_grain, 1.0)), 0.0, 1.0))
        except Exception:
            return 1.0

    def _object_address_step(self, fused):
        """АДРЕС: сплав МИНУС привычное окружение — то, чем эта вещь отличается, а не чем похожа."""
        import numpy as _np
        proj = self._object_proj
        # ⊙⊙⊙ A THING IS WHAT STANDS OUT, NOT WHAT IS THERE — the subtraction the PLACE half got on
        # 07-25 (`see_place`: «оно в фокусе, остальное подавлено»), now on this half, because the
        # symptom is the same one: superposing alike codes REINFORCES what they share and cancels
        # what tells them apart, and everything standing out of a city street shares most of its
        # facets — measured, TEXTURE alone reads 0.974 between DIFFERENT objects (0.986 for the
        # same one a frame later), so the facet that should separate them is nearly constant.
        # The surround here is the stream's own running mean of what has been encountered, at the
        # place half's rate; the residual is what makes THIS thing itself. `_project` unit-norms,
        # so subtracting changes the direction, not a scale.
        # ⊘ The RAW feature stays raw in `_object_feat`: the eye's own recogniser and the teacher
        # ground on what the thing LOOKS like — the residual is an ADDRESS, not an appearance.
        fw = getattr(self, "_object_facet_weather", None)
        if fw is None or fw.shape != fused.shape:
            self._object_facet_weather = fused.copy()      # the first thing has no surround yet
            addr = fused
        else:
            self._object_facet_weather = 0.98 * fw + 0.02 * fused
            addr = fused - self._object_facet_weather
            # ⊗ ПРОБОВАЛ ЗАНУЛИТЬ АДРЕС ТАМ, ГДЕ ГРАНЬ ПРОМОЛЧАЛА («воздержавшийся не голосует»),
            # и это ИЗМЕРЕНО ХУЖЕ: адрес 0.972 → 0.945, причём разные вещи стали ПОХОЖЕ
            # (−0.032 → −0.003). Довод был: у молчащей грани блок — нули, вычитание среднего
            # делает из молчания `−среднее`, один и тот же вектор у всех промолчавших.
            # ⇒ Но это не паразит, а СВЕДЕНИЕ «у этой вещи такого свойства НЕТ», и оно РАЗЛИЧАЕТ:
            # вещь без частей и вещь с частями расходятся именно здесь. Молчание информативно.
            # ⊗ Не пере-пробовать; принцип согласия, если строить, живёт НЕ в занулении.
            if float(_np.linalg.norm(addr)) < 1e-9:
                addr = fused                               # nothing here but the habitual itself
        ph = proj._project(addr)
        return addr, ph

    def _object_comparable_step(self, near, m, th=None):
        """КТО С КЕМ СРАВНИМ — грубый путь и обе его величины: ОКТАВА размера и ДВИЖЕТСЯ ЛИ САМА
        маска. Ни одна не описывает вид: они говорят, чьи виды вообще стоит сличать."""
        import numpy as _np
        # ⊙⊙⊙ THE OLD PATHWAY, AND IT DOES NOT VOTE — IT DECIDES WHO IS COMPARABLE (Igor 07-28:
        # «у простейших животных работает движение относительно себя и размер; остальное — удел
        # более высших»). All four facets describe a thing's LOOK, and the silhouette is
        # scale-invariant by design, so a building and a road sign can share an address. Size was
        # tried AS A FIFTH FACET and did nothing — one channel among ~50 drowns in the cosine, and
        # weighting it up would be fitting a number. Biology does not put it in the vector either:
        # large and small objects sit in DIFFERENT cortex (Konkle & Oliva, topographic), i.e. size
        # SEPARATES representations rather than joining them. So it rides its own coarse pathway —
        # the same «two pathways from one input» the substrate already uses elsewhere — and its
        # only job is to say whose looks are worth comparing at all.
        # OCTAVES, not units: size is judged in ratios, and log2 makes «twice as big» one step, so
        # nothing here is a threshold in metres the substrate does not have. A thing measured
        # without depth gets no octave and stays comparable to everyone (silent channel).
        _oct = None
        try:
            from process.video import _mask_extent
            _mm = _np.asarray(m, dtype=bool)
            if near is not None and _mm.sum() >= 16:
                _dd = _np.asarray(near, dtype=float)
                if _dd.shape == _mm.shape:
                    _near = float(_np.median(_dd[_mm]))
                    if _near > 1e-6:
                        # ⊙ РАЗМЕР — УГЛОВОЙ, А НЕ В КЛЕТКАХ: клетка у края поля крупнее фовеальной
                        # вдвенадцатеро, и счёт клеток объявил бы боковую вещь мельче той же вещи
                        # перед курсом. Октава от этого и защищает — но только если величина одна.
                        _oct = int(round(float(_np.log2(
                            max(1e-6, float(_np.sqrt(max(_mask_extent(_mm, th), 1e-12))) / _near)))))
        except Exception:
            _oct = None
        _octs = getattr(self, "_object_octave", None)
        if _octs is None:
            _octs = self._object_octave = {}
        # ⭐⭐⭐⭐⭐ «ДВИЖЕТСЯ ЛИ ЭТА ВЕЩЬ САМА» ЗДЕСЬ НЕ СЧИТАЕТСЯ — ОНА ЧИТАЕТСЯ ТАМ, ГДЕ РОЖДАЕТСЯ.
        # ⊗ И обе вычитали НОЛЬ: `_ego_pub` на этом пути отсутствует вовсе (проверено тождеством
        # остатка при перевёрнутом знаке дрейфа) — то есть мерили «движется вообще», а при едущей
        # камере это всё, что в кадре.
        # ⭐ Ответ на этот вопрос в доме ОДИН и он работает: `_foreign_motion_step` — центр против
        # окружения, как OMS-клетки сетчатки (Ölveczky · Baccus · Meister), 20.86% в окнах машин
        # против 6.17% фона. Ему не нужны ни дальность, ни модель своего движения: когда весь кадр
        # едет вместе, орган ПОДАВЛЯЕТСЯ по построению.
        # ⊙ Бар не заведён и здесь: «эта вещь живёт своей жизнью сильнее, чем кадр вокруг неё» —
        # обе доли из одного поля, отношение безразмерно. Нет поля (проба, чат, одиночный кадр) —
        # ответа НЕТ, и он честно None, а не ноль.
        _fp = getattr(getattr(self, "_video_stream", None),
                      "_foreign_cells" if th is not None else "_foreign_px", None)
        _mask_mv = None
        if _fp is not None:
            _mm0 = _np.asarray(m, dtype=bool)
            _fpa = _np.asarray(_fp, dtype=bool)
            if _fpa.shape == _mm0.shape and _mm0.any() and (~_mm0).any():
                _mask_mv = 1.0 if float(_fpa[_mm0].mean()) > float(_fpa[~_mm0].mean()) else 0.0
        return _oct, _mask_mv

    def _object_recognise_step(self, _fconf, _mask_mv, _oct, addr, ph, mask=None):
        """УЗНАТЬ ИЛИ ПОСАДИТЬ: согласие граней порознь, бар от ОСТАЛЬНЫХ выученных, поездка к
        новому виду. None — под удержанной мыслью кадр был увиден, но не воспринят: рождать нельзя."""
        import numpy as _np
        from core.belief_core import BeliefCore
        from process.video import _facet_spans
        protos = self._object_protos
        _octs = self._object_octave
        oid, known = None, False
        if protos:
            # …and here the coarse pathway cuts the field: only things within an octave of this
            # one are candidates. An order of magnitude apart IS a different thing, whatever the
            # outline says, and no comparison of appearances is needed to know it.
            # ⊗⊗ «ОДНА ВЕЩЬ НЕ БЫВАЕТ В ДВУХ МЕСТАХ РАЗОМ» — ПОСТРОЕНО И ОТВЕРГНУТО ЗАМЕРОМ
            # (08-02). Запрет отдавать одну личность двум маскам кадра убирает совпадения
            # НАЧИСТО (6.5% → 0.0%), но удержание падает 0.533 → 0.433, различимость 0.817 →
            # 0.797. ⇒ совпадение id у двух масок — НЕ ОДИН случай, а ДВА под одним симптомом:
            # «слили разные вещи» и «узнали ФРАГМЕНТЫ одной». Здесь оно в основном второе, и
            # запрет заставлял рождать личность на каждый осколок.
            keys = [k for k in protos
                    if _oct is None or _octs.get(k) is None or abs(_octs[k] - _oct) <= 1]
            # …and the SAME pathway's other primitive: a thing that moves by itself is not the
            # thing that stands there, however alike they look (a passing car and a parked one
            # share every facet). ⚠ It has to be judged BEFORE recognition — asking «does this
            # object move» of an object not yet identified is circular — so it is read off the
            # MASK: the nearest mask of the previous frame gives this blob's own drift, and what
            # is left after subtracting my own is its motion. Both gates say WHO IS COMPARABLE.
            _mvd = getattr(self, "_object_moving", None) or {}
            if _mask_mv is not None:
                keys = [k for k in keys
                        if _mvd.get(k) is None or abs(_mvd[k] - _mask_mv) <= 0.5] or keys
            keys = keys or list(protos)
            # ⊙⊙⊙⊙ СОГЛАСИЕ ОРГАНОВ, А НЕ РОВНОЕ СРЕДНЕЕ ПО ОСЦИЛЛЯТОРАМ (Igor 08-02: «голосуют
            # все… считается именно СОГЛАСИЕ»). Прежде похожесть была `mean(cos(ph − proto))` —
            # одно число по всему спроецированному адресу, где вклад грани, которой сейчас нечего
            # сказать, ровно такой же, как у уверенной. Здесь грани сравниваются ПОРОЗНЬ и
            # складываются своими точностями, формой органа глубины: вес пары есть `√min(p₁,p₂)` —
            # решает СЛАБЕЙШИЙ из двух, потому что согласие не бывает крепче худшего свидетеля.
            # ⚠ Сравнение идёт ДО проекции: `_project` перемешивает грани, и после него их вклады
            # неразделимы. Поэтому сопоставляются хранимые АДРЕСА, а фаза остаётся запасным путём
            # (старый предмет без записанного адреса судится как раньше — бит в бит).
            _ap = getattr(self, "_object_addr_proto", None)
            _cp = getattr(self, "_object_conf_proto", None)
            _spans = _facet_spans()

            def _agree(k):
                pa = (_ap or {}).get(k)
                pc = (_cp or {}).get(k)
                if pa is None or pc is None or _np.shape(pa) != _np.shape(addr):
                    return None
                num = den = 0.0
                for j, (_nm, i0, i1) in enumerate(_spans):
                    u, v = addr[i0:i1], pa[i0:i1]
                    nu, nv = float(_np.linalg.norm(u)), float(_np.linalg.norm(v))
                    if nu < 1e-9 or nv < 1e-9:
                        continue
                    w = float(min(_fconf[j], pc[j])) ** 0.5
                    if w <= 0.0:
                        continue
                    num += w * float(u @ v / (nu * nv))
                    den += w
                return (num / den) if den > 0.0 else None

            # ⊗ ЗАПАСНОГО ПУТИ НЕТ, И ЭТО НЕ УПУЩЕНИЕ. Сравнение требует адреса С ОБЕИХ сторон;
            # личность, у которой его нет, сравнить НЕЧЕМ — она просто не кандидат и вымирает
            # сама. Держать рядом вторую похожесть (фазовую) значило бы держать вторую ЛОГИКУ
            # узнавания: два правила, расходящиеся молча, и оба надо чинить каждый раз.
            _pairs = [(a, k) for a, k in ((_agree(k), k) for k in keys) if a is not None]
            keys = [k for _a, k in _pairs]
            sims = _np.array([a for a, _k in _pairs]) if _pairs else _np.zeros(0)
            bi = int(sims.argmax()) if sims.size else -1
            rest = _np.delete(sims, bi) if sims.size else sims
            # substrate-relative: this object stands out from the OTHER learned objects (not a constant)
            bar = float(rest.mean() + rest.std()) if rest.size >= 3 else 0.45
            # …and among the rivals is what the MIND is holding. This half does not SETTLE — it
            # projects and compares (`vision-pipeline` §3: recognition settles, a place compares) —
            # so the field's «did anything win» cannot reach it; the thought enters the same bar
            # instead. Measured before this: with a thought held at full strength for 40 frames the
            # object half went on crystallising exactly as if nothing were held (16 identities).
            bar = max(bar, float(getattr(BeliefCore, "MIND_HOLD", 0.0) or 0.0))
            if sims.size and sims[bi] >= bar and sims[bi] > 0.3:
                oid, known = keys[bi], True
                # ⭐⭐⭐⭐⭐ V8: НАСКОЛЬКО ПРОТОТИП ПОЕДЕТ, РЕШАЕТ ДОЛЯ ВЕЩИ, КОТОРУЮ ГЛАЗ РАЗРЕШИЛ.
                # ⊙⊙⊙ Мерено 08-21 ДО стройки (`object_truth` ⑬, кольца ОТ ВЗГЛЯДА, бар 1.5×
                # объявлен заранее): вещь в 5-12° от взгляда находится в **0.881** случаев при IoU
                # **0.128**, а дальше 25° — в 0.516 при 0.027. Это 1.71× по находимости и 4.7× по
                # посадке. ⊕ И контроль усиливает: у взгляда вещи МЕЛЬЧЕ (5088 против 9192 px) и
                # ДАЛЬШЕ (близость 7.9 против 11.4) — выигрыш добыт ВОПРЕКИ размеру и дальности.
                # ⊙⊙ Отсюда весь узел: подпись, снятая с периферии, есть СТАТИСТИКА, а не вещь
                # (скученность: четверть сетчатки держит в следе две поверхности), и двигать ею
                # прототип наравне с фовеальной значит стирать то, что глаз уже разобрал.
                # ⊙ Ни одной новой величины: доля считается тем же законом зерна, каким этаж уже
                # меряет разрешимость, и накопление ПО ПРОХОДАМ выходит само — прототип едет
                # быстро, пока вещь под взглядом, и почти стои́т, пока она с краю.
                _rid = 0.25 * self._resolved_share(mask)
                protos[oid] = (1.0 - _rid) * protos[oid] + _rid * ph   # RIDE toward the new view
                # ⭐⭐⭐⭐ ВЕС РАСТЁТ ОТ ВСТРЕЧИ, А НЕ ОТ КАДРА. Пока вещь непрерывно видна — это
                # ОДНА встреча, сколько бы кадров она ни длилась; ушла из виду и вернулась —
                # встреча новая. Прежде прибавка шла КАЖДЫЙ обработанный кадр, и от этого
                # защищались гейтом на картинку — то есть лечили следствие там, где причина
                # была в самой прибавке (та же болезнь, что «раздувание весом СТОЯНИЯ»).
                # ⊙ Кого держали в прошлом кадре, знает сам этаж (`_object_held`) — новой
                # величины не заводится.
                if oid not in (getattr(self, "_object_held", None) or set()):
                    self._object_weight[oid] = self._object_weight.get(oid, 0.0) + 1.0
        if oid is None:
            # nothing matched — and under a held thought nothing is BORN either: the frame was
            # seen, not perceived, so it must not leave a new identity behind it.
            if float(getattr(BeliefCore, "MIND_HOLD", 0.0) or 0.0) > 0.0 and (
                    not sims.size or float(sims.max()) < bar):
                return None
            self._object_step += 1
            oid = f"obj{self._object_step}"
            protos[oid] = ph.copy()
            self._object_weight[oid] = 1.0
        return oid, known

    def _object_remember_step(self, _fconf, _mask_mv, _oct, addr, fused, m, oid, cellpx=None):
        """ЧТО ЗАПОМНЕНО О ПРЕДМЕТЕ: октава, признак, адрес и уверенность граней, ездящий слепок,
        место в кадре и движется ли он сам. Всё, что читает следующий кадр и всякая проба."""
        import numpy as _np
        _octs = self._object_octave
        if _oct is not None:                              # the coarse pathway remembers its octave —
            _prev_o = _octs.get(oid)                      # riding a known thing settles it, not jumps
            _octs[oid] = _oct if _prev_o is None else int(round(0.75 * _prev_o + 0.25 * _oct))
        self._object_feat[oid] = _np.asarray(fused, dtype=float)   # keep the feature for teach-on-answer
        # ⊙⊙ АДРЕС ТОЖЕ ХРАНИТСЯ — иначе его не может прочесть НИКТО, кроме этой строки, и гейт
        # вынужден считать свою копию (`facet_resolution_probe` так и делал: `сплав − среднее`).
        # Копия слепа к правкам в тракте по построению: воздержание молчащей грани живёт ЗДЕСЬ,
        # и проба его не увидела бы, отчитавшись «изменений нет».
        _ad = getattr(self, "_object_addr", None)
        if _ad is None:
            _ad = self._object_addr = {}
        _ad[oid] = _np.asarray(addr, dtype=float)
        # ⊙ И уверенность граней — рядом с адресом, по той же причине: пока величину нельзя
        # ПРОЧЕСТЬ, её нельзя ни судить, ни на неё опереться. Согласие органов строится следующим,
        # и строить его вслепую значит взвешивать точностями, которых никто не видел.
        _fc = getattr(self, "_object_facet_conf", None)
        if _fc is None:
            _fc = self._object_facet_conf = {}
        _fc[oid] = _fconf
        # ⊙ И ЕЗДЯЩИЙ СЛЕПОК ДЛЯ СРАВНЕНИЯ — тем же шагом 0.75/0.25, что у фазового прототипа.
        # Иначе согласие судило бы ПОСЛЕДНИЙ вид против ездящего, и разница замера читалась бы
        # как «согласие лучше/хуже», хотя менялось бы правило накопления, а не правило сравнения.
        _apr = getattr(self, "_object_addr_proto", None)
        if _apr is None:
            _apr = self._object_addr_proto = {}
        _cpr = getattr(self, "_object_conf_proto", None)
        if _cpr is None:
            _cpr = self._object_conf_proto = {}
        _pa, _pc = _apr.get(oid), _cpr.get(oid)
        _an = _np.asarray(addr, dtype=float)
        _cn = _np.asarray(_fconf, dtype=float)
        _apr[oid] = _an if (_pa is None or _np.shape(_pa) != _np.shape(_an)) else 0.75 * _pa + 0.25 * _an
        _cpr[oid] = _cn if (_pc is None or _np.shape(_pc) != _np.shape(_cn)) else 0.75 * _pc + 0.25 * _cn
        mm = _np.asarray(m)
        ys, xs = _np.where(mm)
        H, W = mm.shape[:2]
        # ⊙⊙ МЕСТО ВЕЩИ — В КАДРЕ, И ЭТО НЕ УСТУПКА ПИКСЕЛЯМ. Сюда смотрит указание пальцем
        # (`object_deixis`), показ и учитель, который вырезает этот кусок кадра, — все они живут
        # в картинке. Маска же живёт на углах, поэтому перевод берётся ЗДЕСЬ, у четырёх чисел, а
        # не подъёмом всей маски: тем же законом `x = f·tan θ`, что и всюду.
        if cellpx is not None:
            _py, _px, H, W = cellpx
            ux = _np.clip(_np.asarray(_px)[xs], 0, W - 1)
            uy = _np.clip(_np.asarray(_py)[ys], 0, H - 1)
        else:
            ux, uy = xs.astype(float), ys.astype(float)
        _cx = float(ux.mean()) / max(1, W)
        # ⊙⊙ DOES IT MOVE BY ITSELF — the second primitive of the coarse pathway (Igor 07-28:
        # «у простейших животных работает движение относительно себя и размер»). A frog strikes
        # at small-and-moving and flees from large-and-looming without knowing what either is;
        # form and colour are the later luxury. A thing that slides across the view exactly as
        # my own motion carries it is STANDING; one that slides differently is MOVING, and the
        # two are different kinds of thing whatever they look like — a parked car and a passing
        # one share every facet.
        # ⊙ Сам ответ приходит готовым (`_object_comparable_step` читает его у сетчатки); здесь он
        # только ОСЕДАЕТ на личности тем же шагом 0.75/0.25, что и прототип, — иначе одна неудачная
        # разметка кадра переворачивала бы род вещи.
        _mv = getattr(self, "_object_moving", None)
        if _mv is None:
            _mv = self._object_moving = {}
        if _mask_mv is not None:     # …и оседает на предмете, а не прыгает от кадра к кадру
            _mv[oid] = _mask_mv if oid not in _mv else 0.75 * _mv[oid] + 0.25 * _mask_mv
        self._object_pos[oid] = {"cx": _cx,
                                 "cy": float(uy.mean()) / max(1, H),
                                 "bbox": [int(ux.min()), int(uy.min()), int(ux.max()), int(uy.max())]}

    def _place_by_things_step(self, now_held):
        """МЕСТО ЕСТЬ КОМПАНИЯ ВЕЩЕЙ — и это ДРУГОЙ орган, живущий на том же кадре: окно вещей,
        след во времени, «где я», «что дальше» и второе мнение о том и другом."""
        import numpy as _np
        from core.belief_core import BeliefCore
        protos = self._object_protos
        # ⊙⊙⊙ A PLACE IS THE COMPANY, AND IT IS A RELATIVE ADDRESS — «место по вещам это не координаты,
        # а относительный адрес относительно других объектов; если строить chunk of chunks объектов,
        # при езде chunk постепенно меняется — часть объектов уходит, часть становится новой» (Igor
        # 07-28). So a place is not the set of things in THIS frame — measured, that is one or two
        # things and it addresses nothing (recognition at chance three ways over) — but the COMPOSITION
        # OF THE WINDOW as it slides.
        # Nothing is built for it: `accrete_window` IS that window, and it already chunks the way the
        # frame describes — held things decay, and when they outgrow the sharp budget the AGED coherent
        # part is compressed into ONE chunk. «Часть уходит, часть новая» is its decay-and-refresh, and
        # the chunk that falls out is the place. The same ladder text and views already climb, on the
        # rung below the one that failed: things → PLACE → stretch.
        # fray carries how much the company CHANGED: a street that keeps its furniture barely frays the
        # portrait, turning into a new one sheds it fast — which is the boundary, found by the chunker
        # rather than declared by me (five declared boundaries failed today).
        _pbt = getattr(self, "_place_by_things", None)
        if _pbt is None:
            _pbt = self._place_by_things = BeliefCore(n_units=_SCENE_UNITS, seed=_SCENE_SEED + 5)
        _prev_held = getattr(self, "_object_held", None) or set()
        _fresh = len(now_held - _prev_held) / float(len(now_held) or 1)
        _items = [(o, protos[o]) for o in sorted(now_held) if o in protos]
        if _items:
            _pbt.accrete_window(_items, fray=1.0 + float(_fresh))
            # WHICH place this is — the chunk that DEEPENED if the road came back to one it knows,
            # a fresh one otherwise. Same read `_lay_stretch` uses; anything else picks an arbitrary
            # durable and the succession fills with transitions that were never driven.
            # ⊙⊙⊙ WHERE AM I — BY RESONANCE, not by which chunk happened to deepen. Vision lives in
            # the SAME wave field as thought (superposition · attractors · abstractions = chunk of
            # chunks · the asym «what follows what»), so a place has to be recognised the way every
            # other chunk is: superpose what the window holds and let the field SETTLE.
            # This is the answer to what the lap gate exposed — objects survive a pass well (38 of
            # 50 seen on more than one lap) while places did not (3 of 13), because a chunk was
            # identified by WHERE IT WAS CUT: the window overflows at a different point on the
            # second pass, so the composition differs and a new place is born. A settle does not
            # care where the cut fell — a similar company answers on the same attractor. The same
            # disease killed five stretch-boundary rules today; this is the cure for both floors.
            # ⊙⊙⊙ …AND THE FIELD STANDS BETWEEN FRAMES (Igor 07-29: «оно каждый раз считается заново,
            # а мы во многих местах начинали считать что ИЗМЕНИЛОСЬ в волне; зрение у человека тоже
            # мониторит только изменения в кадре»). Re-deriving the place from scratch every frame
            # made two near-identical windows two independent draws: the place lived a MEDIAN OF
            # THREE FRAMES, 47% of visits ≤2, and the succession laid over that chatter carried no
            # order at all (5% of transitions repeated across laps against 4% for a shuffle of the
            # same places — while the recorded path repeats to 0.21 m). `track` keeps the field and
            # lets the percept pull it only as hard as the company CHANGED, so staying put costs
            # nothing and leaving requires the world to actually turn over.
            # ⊘ And this is what let «take whatever chunk just deepened» go. That branch existed
            # because a from-scratch settle answered with a known place only 10% of the time (985
            # asks, 101 answers — `_nearest` scans every planted node and the place core holds the
            # objects too, so a superposition of two or three held things sits nearer one of THEM
            # than the chunk over them). A standing field does not need rescuing: a chunk the
            # window just formed is planted into W by the chunker, and the field slides into that
            # basin by itself, so planting stays the chunker's job and NAMING stays the field's.
            # ⊙⊙⊙⊙ «ГДЕ Я» — НЕПРЕРЫВНЫЙ СЛЕД, А НЕ ИМЯ МЕСТА (Igor 07-29: «а что если нет никаких
            # А-Б… есть только объекты, а остальное различается ВРЕМЕНЕМ, а не порядком между ними»
            # · «чанкование — это деление непрерывного» · «время — единственная величина, что не
            # подчиняется зданиям: оно несущая конструкция, что даёт и порядок, и стабильность»).
            # Профиль кадра = суперпозиция удерживаемых вещей, ВЗВЕШЕННАЯ давностью каждой (`_hold`
            # и есть затухающий след). Он ложится в ГИППОКАМП, который сливает похожие снимки при
            # добавлении — накопление по сходству вместо нарезки, поэтому границы нет НИГДЕ.
            # Мерено на записи (учим на 3 кругах, спрашиваем на 4-м, эталон — позы):
            #   ошибка «где я» медиана 2.3 м · 80% в пределах 10 м · случайный снимок 73.6 м / 7%
            # — против 1.2 м у `see_place` с его геометрическим кодером, и это ИЗ ОДНИХ ВЕЩЕЙ И
            # ВРЕМЕНИ. Память сама села на 427 снимков за 3 круга (≈ один на 2.4 м пути): слияние
            # сделало то, чего пять правил границы не смогли.
            # ⊗ И почему ушёл именованный этаж: тот же замер даёт чанк-коду места **0.000** —
            # одна физическая точка на другом круге получает ДРУГОЕ имя чаще чем в половине случаев
            # (при том что чанки переживают круг на 95%). Всё, что чинилось над ним 07-29 — стоячее
            # поле, съём по рунгу, остаток, арифметика прайора — стояло на этом нуле.
            _hold_keys = [k for k, w in (_pbt._hold or {}).items() if w > 0.2]
            if len(_hold_keys) >= 2:
                try:
                    _trace = getattr(self, "_place_trace", None)
                    if _trace is None:
                        from core.phase_memory import PhaseMemory
                        _trace = self._place_trace = PhaseMemory()
                    # ⊙⊙⊙⊙ НОСИТЕЛЬ — ГЕОМЕТРИЯ СЦЕНЫ, А НЕ ВЕЩИ (Igor 07-29: «а что нам мешает
                    # сделать PPA или близкое? вдруг мы опять пропустили важный орган»). Орган НЕ
                    # пропущен — пропущена СВЯЗЬ: `_scene_views` и есть код сцены-картинки той же
                    # природы, что PPA («место есть его геометрия»), он держит гейт карты на 100% и
                    # различает своё от чужого 0.828/−0.067 = 0.896 — вчетверо сильнее профиля вещей
                    # (0.353). Носитель его не спрашивал ВОВСЕ: два ответа на «где я» жили рядом.
                    # ⊗⊗ И АТРИБУЦИЯ ПЕРЕВЕРНУЛА ВЫВОД. Сумма трёх голосов (быстрый след вещей ⊕
                    # медленный ⊕ геометрия) даёт 0.8 м и хвост 1%; ГЕОМЕТРИЯ ОДНА — **0.4 м, хвост
                    # 0%, 100% в пределах 10 м**, и предсказание на 40 м 89% против 84%. Следы вещей
                    # не добавляют ничего, они слегка мешают ⇒ весь объектный носитель СУБСУМИРОВАН
                    # кодом, который уже стоял. Поэтому здесь ровно один вход, а не три.
                    _geo = getattr(self, "_scene_focus", None)
                    if _geo is None or not _np.any(_geo):
                        raise ValueError("нет геометрии сцены — see_place не кормили")
                    _prof = _pbt._project(_np.asarray(_geo, dtype=float))
                    # ⊙⊙⊙⊙ …И ВТОРОЕ МНЕНИЕ — не слагаемое, а СВЕРКА (Igor 07-29: «суммирование и не
                    # должно работать, это операция не очень биологичная» · «если три дают близкое к
                    # 100 и геометрия тоже 100, вместе они дают ту самую УВЕРЕННОСТЬ, которая есть у
                    # человека»). Параллельные пространственные коды в мозге не склеиваются — они
                    # сверяются, и расхождение между ними запускает переориентировку. Ценность
                    # второго кода не в точности поверх 100%, а в том, что СОВПАДЕНИЕ двух источников,
                    # построенных из РАЗНОГО (форма сцены · какие вещи и как давно), говорит «я точно
                    # здесь», а расхождение — «я потерялся».
                    # ⊙ И это попадает в давнюю дыру: `conf` — буквально константа 0.6, а «насколько
                    # я знаю» как величина НЕ НАЙДЕНА (отвергнуты замером: разброс команд —
                    # циркулярен · разброс исходов — одинаков в обоих мирах · сходство вспомненного —
                    # вырождено 0.993 · знание маршрута — ровно 0.000). Согласие двух независимых
                    # кодов не циркулярно: ни один не участвует в построении другого.
                    _slow = getattr(self, "_place_slow", None)
                    if _slow is None:
                        _slow = self._place_slow = {}
                    for _k in list(_slow):
                        _slow[_k] *= 0.95
                        if _slow[_k] < 1e-3:
                            del _slow[_k]
                    for _k in (k for k, w in (_pbt._hold or {}).items()
                               if w > 0.9 and not str(k).startswith("chunk:")):
                        _slow[_k] = _slow.get(_k, 0.0) + 1.0
                    _fast, _ = _pbt.superpose(_hold_keys,
                                              weights=[_pbt._hold.get(k, 1.0) for k in _hold_keys])
                    _sk = list(_slow)
                    _slw, _ = (_pbt.superpose(_sk, weights=[_slow[k] for k in _sk])
                               if _sk else (_fast, None))
                    _prof_obj = _np.concatenate([_fast, _slw])
                    _trace_obj = getattr(self, "_place_trace_obj", None)
                    if _trace_obj is None:
                        from core.phase_memory import PhaseMemory as _PM
                        _trace_obj = self._place_trace_obj = _PM()
                    # СПРАШИВАЕМ ПРЕЖДЕ ЧЕМ ЗАПОМНИТЬ — иначе «был ли я тут» отвечает сам себе
                    # текущим кадром (самореференция, которой этот проект уже был бит).
                    # ⊙⊙ …И СТРОГО СТАРШЕ, ЧЕМ ПОМНИТ САМО ОКНО. След пополняется каждый кадр, так
                    # что ближайшим всегда окажется «я был тут секунду назад» — ответ верный и
                    # бесполезный. Порог не выбран, а ВЫВЕДЕН из констант окна: член живёт в нём
                    # ln(drop)/ln(decay) = ln(0.2)/ln(0.85) ≈ 10 шагов, и всё, что моложе, — это
                    # текущий проезд, а не воспоминание о прошлом.
                    _step = int(getattr(self, "_place_step", 0)) + 1
                    self._place_step = _step
                    _age = float(_np.log(0.2) / _np.log(0.85))
                    _got = _trace.retrieve(_prof, top_k=1, min_similarity=0.0, adaptive=False,
                                           min_age_seconds=_age, now=float(_step))
                    self._place_here = (float(_got[0][2].ts), float(_got[0][1])) if _got else None   # ⊙окно: читает `carla_live_probe`
                    # ⊙окно: адрес места наружу — читает `carrier_localise_probe`
                    # ⊙⊙⊙ …И «ЧТО ДАЛЬШЕ» — СЛЕДУЮЩИЙ СНИМОК ВДОЛЬ СЛЕДА. Снимки несут метку
                    # времени, значит ПОРЯДОК В НИХ УЖЕ ЕСТЬ: учить рёбра не нужно, их не
                    # существует. Предсказание = «в прошлый раз, когда я был здесь, что было
                    # следом», и шаг вперёд тоже не константа — он равен разрыву между вспомненным
                    # снимком и его преемником («на столько же, на сколько тогда»).
                    # ⊙ Igor 07-29: «время — несущая конструкция, что даёт И ПОРЯДОК, и
                    # стабильность непрерывности». Прежнее «что дальше» читалось ребром графа над
                    # именами мест, а тот этаж различает 0.000 — предсказывать было НЕЧЕМ.
                    self._place_next = None   # ⊙окно: читает `carrier_localise_probe`
                    if _got:
                        _hts = float(_got[0][2].ts)
                        _nxt = None
                        for _s in (_trace._snapshots or ()):
                            _t = float(getattr(_s, "ts", -1.0))
                            if _t > _hts and (_nxt is None or _t < _nxt[0]):
                                _nxt = (_t, _s)
                        if _nxt is not None:
                            # наружу идёт СОДЕРЖИМОЕ, а не ярлык: волну можно сравнить с тем, что
                            # придёт, и получить невязку — ярлык этого не умеет
                            self._place_next = (_nxt[0], _hts, _nxt[1].phases)   # ⊙окно: читает `carrier_localise_probe`
                            # ⊙окно: «что дальше» наружу — читает `ahead_probe`
                    # …и ВТОРОЕ МНЕНИЕ спрашивается ТЕМ ЖЕ вопросом у своего следа. Согласие = как
                    # далеко в ШАГАХ разошлись два ответа: оба указывают на момент прошлого, и если
                    # указывают на ОДИН — субстрат в этом месте уверен.
                    _got_o = _trace_obj.retrieve(_prof_obj, top_k=1, min_similarity=0.0,
                                                 adaptive=False, min_age_seconds=_age,
                                                 now=float(_step))
                    # ⚠ Наружу идут ОБА ответа, а не только их разница в шагах: одно место,
                    # посещённое на четырёх кругах, даёт снимки в сотнях шагов друг от друга, так что
                    # разница в ШАГАХ может означать «оба указали сюда же, но на разные проезды».
                    # Честно судить о согласии можно только переведя оба ответа в положение.
                    # ⊙окно: второе мнение о месте — читает `kidnap_probe`
                    self._place_here_obj = ((float(_got_o[0][2].ts), float(_got_o[0][1]))   # ⊙окно: читает `kidnap_probe`
                                            if _got_o else None)
                    # ⊙⊙⊙ СОГЛАСИЕ МЕРЯЕТСЯ СХОДСТВОМ ДВУХ ВСПОМНЕННЫХ МЕСТ, А НЕ РАЗНИЦЕЙ ШАГОВ.
                    # Шаги путают круги: одно место, посещённое четырежды, даёт снимки в сотнях шагов
                    # друг от друга, так что «разошлись на 354» может значить «оба указали СЮДА ЖЕ, на
                    # разные проезды» — на этом первая версия и попалась. Геометрия того же места на
                    # другом круге похожа, поэтому сравнение самих профилей отвечает на нужный вопрос
                    # и не требует ни поз, ни метров, которых у субстрата нет.
                    self._place_agree = None   # ⊙окно: читает `carla_live_probe`
                    if _got and _got_o:
                        _t_obj = float(_got_o[0][2].ts)
                        _sn = next((s for s in (_trace._snapshots or ())
                                    if abs(float(getattr(s, "ts", -1.0)) - _t_obj) < 0.5), None)
                        if _sn is not None:
                            self._place_agree = float(   # ⊙окно: читает `carla_live_probe`
                                _np.cos(_np.asarray(_sn.phases, dtype=float)
                                        - _np.asarray(_got[0][2].phases, dtype=float)).mean())
                    self._place_profile = _prof      # ⊙окно: тот же профиль, что лёг в след — читают пробы места
                    _trace.add(_prof, ts=float(_step))
                    _trace_obj.add(_prof_obj, ts=float(_step))
                except Exception:
                    # ⚠ Этот `except` уже проглотил один NameError на 1355 кадров подряд: шаг
                    # носителя рос, снимков в следе было НОЛЬ, и снаружи всё выглядело живым.
                    # Поэтому проба печатает и «шагов носителя», и «снимков в следе» — расхождение
                    # между ними и есть признак проглоченной ошибки.
                    self._place_here = None   # ⊙окно: читает `carla_live_probe`
            # ⊗ Не пере-пробовать (мерено 07-29): граница перегона пятью правилами · медленный этаж
            # как ещё один уровень чанков (район жил 3 кадра, не медленнее места) · посадка чанка
            # остатком (город схлопнулся до 6 мест) · веса давности В ЭТУ суперпозицию (запас 1.19×
            # → 1.10×: взвешенное сравнивалось с чанками из невзвешенного).

    def see_object(self, image, *, earned=None, noise=None, law=None,
                   frame_right=None, scene=None, masks=None) -> dict:
        """Objects as SELF-LEARNED identities — Igor's «объект = абстракция граней» made live. Each
        segmented object's FACETS (form ⊕ colour ⊕ texture ⊕ structure = `_fuse_recognition`) are the
        members; the object is the chunk-address over them, recognised by RESONANCE against a durable proto
        set, riding the matched proto (RIDE = the abstraction is stable, узнавание углубляет) or planting a
        new one. SHARP over fused facets, NOT the averaged envelope surrogate the old identity probe used —
        facet_conjunction_probe: fused facets separate objects +0.479 where the envelope got 28% < null.

        A DIFFERENT organ from the place map (`_scene_views`, layout) and the short-term `ObjectTracker`
        (frame-to-frame continuity): this is the LONG-TERM identity, the visual spiral's bottom floor — an
        object is an abstraction, the same spiral on visual members. The bar is substrate-relative (mean+σ
        of resonance with the OTHER protos), no magic constant. Returns the recognised/fresh object ids."""
        import math as _math_o
        import numpy as _np
        # ⊗ ДАРОВАЯ СЮДА БОЛЬШЕ НЕ ВХОДИТ: `earned` — карта, ЗАРАБОТАННАЯ парой этажом выше, и
        # имя параметра есть часть защиты (подать туда карту мира можно только вопреки имени).
        arr, depth, noise, held = self._object_intake_step(earned, frame_right,
                                                           image, noise, scene)
        if held is not None:
            return held                  # картинка та же — вещи ДЕРЖАТСЯ, заново не кодируются
        protos = self._object_protos
        # ⭐⭐⭐⭐ ЭТАЖ РАБОТАЕТ НА СЕТЧАТКЕ, А НЕ В КАДРЕ (08-19). Всё, чем вещь себя называет, лежит
        # на углах: вид (`sc.img`), близость, цвет, энергия V1, ответ о чужом движении. Маска здесь
        # — ВЫБОР КЛЕТОК этих полей, и никакого перевода для этого не нужно. В пиксели выходят
        # ровно двое: фовея (ей нужна густая выборка под взглядом) и место вещи в кадре, куда
        # указывают пальцем; оба берут перевод себе, у четырёх чисел или у одной маски.
        # ⊙ Цена названа числом: при удвоении входа угловая сетка растёт в 1.6 раза, а всё, что
        # считалось по пикселям, дорожало в 3.7-5.1 — это и запирало разрешение.
        masks, sc, _law = self._object_shapes_step(arr, depth, law, masks, noise, scene)
        cells = None if sc is None else sc.img
        near = None if sc is None else sc.q      # величина канала: обратная дальность
        th = None if sc is None else (sc.th_y, sc.th_x)
        cellpx = None
        if th is not None and th[0] is not None:
            from process.video import _cell_pixels
            _hw = _np.shape(arr)[:2]
            _py, _px = _cell_pixels(_law, th[0], th[1], _hw)
            cellpx = (_py, _px, int(_hw[0]), int(_hw[1]))
        if masks:
            # ⊙окно: очертания, какими их предъявляет этаж — читает `object_truth_probe`
            self._object_masks = list(masks)   # ⊙окно: читают `object_truth_probe` и `fovea_identity_probe`
        if not masks:
            return {"objects": [], "n_objects": len(protos)}
        self._object_frame = arr             # the frame these objects stand on — the patch to teach the EYE with
        self._object_grid = (th, cellpx)     # ⊙окно: на какой сетке лежат `_object_masks` — читают судьи и показ
        # ⭐⭐⭐⭐ УЗНАВАНИЕ ЕСТЬ АКТ, А НЕ ЧТЕНИЕ ПОЛЯ (08-19). Личность заводится ТОЛЬКО на вещи, на
        # которую глаз посмотрел, — как у человека: периферия не индивидуализирует предмет, она
        # сводит СТАТИСТИКУ (ансамбль: цвет, ориентация, фактура), а «core object recognition»
        # живёт в фовее, и предел ставит скучивание, чья зона растёт с эксцентриситетом
        # (`vision-channel.md`, форма из литературы — не коэффициенты).
        # ⊙ Мерено У НАС ДО ПРАВКИ (`fovea_identity_probe`, 130 кадров, 587 предъявлений): личность,
        # чья маска накрыла фовею, живёт **27 кадров против 7** — вчетверо, — а доживаемость по
        # КОРЗИНАМ эксцентриситета при этом РОВНАЯ (45·25·34·41·20%). Значит дело не в том, что
        # периферия хуже видит, а в том, БЫЛА ЛИ ВЕЩЬ ФОВЕИРОВАНА.
        # ⊙⊙ И ограничение принимается честно (Игорь 08-19): «не посмотрел — не узнал, ну и ладно».
        # Глаз не ходит к неопознанному по нужде этажа — значит часть вещей не будет узнана никогда,
        # и это свойство ГЛАЗА, а не дыра в этаже.
        # ⊗ Что при этом УХОДИТ: разбор граней, адрес, узнавание и память для всех непосмотренных
        # масок — то есть весь покасочный флот, на котором сидела вся сверхлинейная цена.
        _fv = getattr(_vs_o, "_last_fovea", None) if (_vs_o := getattr(self, "_video_stream", None)) else None
        _gz = None
        if _fv is not None and th is not None and th[0] is not None:
            from process.retina_ops import focal_px as _fpx_o
            _f_o = _fpx_o(_law, _np.shape(arr)[1])
            _gz = (_math_o.atan((float(_fv["cy"]) - float(_law["horizon_frac"]))
                                * _np.shape(arr)[0] / _f_o),
                   _math_o.atan((float(_fv["cx"]) - float(_law["heading_frac"]))
                                * _np.shape(arr)[1] / _f_o))
        _look, _skip = masks, 0
        if th is not None and th[0] is not None:
            from process.video import _fovea_cells
            _fc = _fovea_cells(th, _gz)
            _look = [m for m in masks if _np.shape(m) == _np.shape(_fc)
                     and bool((_np.asarray(m, dtype=bool) & _fc).any())]
            _skip = len(masks) - len(_look)
        # ⊙окно: сколько вещей глаз НЕ посмотрел — читает `object_vitals_probe`. Это и есть
        # открытая половина V8: подпись копится ПРОВЕДЕНИЕМ ВЗГЛЯДА, а значит «доходит ли взгляд
        # до вещей» обязано быть ЧИСЛОМ у того же судьи, а не обещанием в комментарии.
        self._object_unlooked = int(_skip)   # ⊙окно: читает `object_vitals_probe`
        seen = []
        for m in sorted(_look, key=lambda mm: -int(_np.asarray(mm).sum()))[:5]:
            facets = self._object_facets_step(cells, m, th)
            if facets is None:
                continue                 # граням нечего сказать
            fused, _fconf = facets
            addr, ph = self._object_address_step(fused)
            _oct, _mask_mv = self._object_comparable_step(near, m, th)
            got = self._object_recognise_step(_fconf, _mask_mv, _oct, addr, ph, mask=m)
            if got is None:
                continue                 # под удержанной мыслью ничего не рождается
            oid, known = got
            self._object_remember_step(_fconf, _mask_mv, _oct, addr, fused, m, oid, cellpx)
            seen.append({"id": oid, "known": known})
        # ⊘ DWELL is gone. It counted consecutive frames an object stayed in view, to stand in for «I am
        # near enough to learn about this» — but a distant façade can hold the field for a whole street
        # while the thing in the road passes in three frames. Nearness answers the question dwell was
        # asked (`_within_reach`), so the counter has no reader left.
        now_held = {s["id"] for s in seen}
        self._place_by_things_step(now_held)
        self._object_held = now_held
        self._object_last_seen = seen
        # «не ответил — пропустили»: the question is tied to the SHARED view; if the object left the field,
        # drop it (ephemeral, no lingering «what was that thing 40 s ago»).
        ask = getattr(self, "_object_asking", None)
        if ask is not None and ask not in now_held:
            self._object_asking = None
        cask = getattr(self, "_consequence_asking", None)
        if cask is not None and cask not in now_held:
            self._consequence_asking = None                   # consequence question also ephemeral
        return {"objects": seen, "n_objects": len(protos)}

    def _letter_organ(self):
        """WHERE THE LETTERS LIVE. Reading has its own recogniser (`VideoStream._letter_concepts`) —
        one of the seven instances of the organ, not a call into the general one (vision-channel
        §2septies). A word must be built over THAT, or it would fold phases of things the eye never
        read as letters. Falls back to the general concepts when there is no reading stream yet."""
        vs = getattr(self, "_video_stream", None)
        lc = getattr(vs, "_letter_concepts", None) if vs is not None else None
        if lc is not None and getattr(lc, "_bc", None) is not None and lc._bc._nodes:
            return lc
        return getattr(self, "vision_concepts", None)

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
        that stayed a conjunction; vision-pipeline §7. Same primitive, opposite verdicts, because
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
        vc = self._letter_organ()
        seq = [str(c) for c in (letters or []) if str(c).strip()]
        if not seq or vc is None:
            return {"word": None, "known": False, "n_words": len(bc._durable_chunks)}
        items = []
        for i, ch in enumerate(seq):
            base = vc._bc._nodes.get(ch)                  # the letter's OWN attractor — no second encoder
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

    def read_document(self, image, settle: bool = True) -> dict:
        """READ A PAGE — words left→right, lines top→bottom, and the line as a SENTENCE.

        Every floor of the spiral does its own job here and none of them is new: the scan gives the
        reading order, each word is recognised WHOLE by its own address (`read_word`), and the line's
        recognised words fold into a sentence (`see_sentence`) — which then names itself from them,
        because at that rung the members are already words.

        A word the field cannot land is left as None rather than guessed, so a page reads back with
        HOLES where it genuinely does not know — that is what the substrate then asks about. Returns
        {lines: [[{word|None, units}]], text, sentences}."""
        vs = getattr(self, "_video_stream", None)
        if vs is None:
            from process.video import VideoStream
            vs = self._video_stream = VideoStream(self)
        got = vs.see_page_words(image)
        lines: dict = {}
        prev_word = None                                   # what the reader just read — its expectation
        for item in got:
            word, score = self.read_word(item["units"], after=prev_word)
            parts = None
            # ⊙⊙ A STUMBLE IS NOT ONLY «I DON'T KNOW IT». The louder failure is the CONFIDENT one: a
            # blob that swallowed its neighbour still settles — onto the bigger word — and the reader
            # never notices, because what it found does explain what it looked at. The tell is that it
            # explains only PART: the address it landed on has fewer members than the blob has units.
            # «Я держу больше, чем прочёл» is the same coverage the hypothesis score already charges,
            # asked out loud, and it is what sends the gaze back.
            if word is not None and len(item["units"]) > self._word_span(word) + 1:
                word = None
            if word is None:
                # ⊙⊙⊙ WHEN IT DOES NOT SETTLE, LOOK AGAIN — CLOSER (Igor 07-25: «как обычно люди
                # делают, остановившись и медленнее»). The eye's boundary is a PRIOR, not a verdict.
                # A reader who stumbles does not re-parse what it already holds; it goes BACK and
                # fixates that place on its own — and that is not a second mechanism, it is the SAME
                # eye with a smaller field of view. The parafoveal scale is read off whatever is being
                # looked at, so ink that fused at page scale can come apart when the page is not
                # there: «рабочийв» is one blob in a line and two words under a returning gaze.
                # ⊙ It costs only where the eye already failed, which is the honest place to spend.
                prev = prev_word
                for sub in self._look_again(image, item):
                    w, _s = self.read_word(sub["units"], after=prev)
                    if w:
                        prev = w
                    parts = (parts or []) + [(w, sub["units"])]
            for w, units in (parts or [(word, item["units"])]):
                if w:
                    if prev_word:
                        self.learn_word_succession(prev_word, w)
                    prev_word = w
                if settle:
                    self.see_word(units)                  # looking at it is meeting it
                lines.setdefault(item["row"], []).append(
                    {"word": w, "score": round(float(score), 3), "units": units,
                     "gap": float(item.get("gap", 0.0)), "lead": float(item.get("lead", 0.0))})
        out, sentences = [], []
        # A SENTENCE IS AN ORDER, so it may only be folded once the order is KNOWN. Where the text
        # runs is learned from a teacher's hand (`learn_reading_direction`); with no such experience
        # the eye still sweeps — a saccade policy is not a reading rule — but the words it collects
        # are a SET, not a line, and folding them into a sentence would claim the very thing that has
        # not been learned yet. So the page still reads word by word, and stays silent one floor up.
        knows_order = getattr(self, "_read_dir", None) is not None
        for row in sorted(lines):
            row_words = lines[row]
            out.append(row_words)
            known = [w["word"] for w in row_words if w["word"]]
            if knows_order and len(known) >= 2:
                s = self.see_sentence(known)              # the line, one floor up
                if s.get("sentence"):
                    sentences.append(s["sentence"])
        text = "\n".join(" ".join(w["word"] or "?" for w in row) for row in out)
        # ⊘ NO BAR ON GEOMETRY. Splitting the page by how wide a gap or how tall a line step is was
        # tried and is wrong twice over (Igor: «баров нет там; это не визуальное, а семантическое
        # разделение»). Measured, both ways: word gaps on a photographed page run median 0.56 with
        # max 1.00 — a full stop adds no space, because it sits inside the word's own component; and
        # line steps are so uniform (median 0.94) that a median+kMAD bar lands ON the median and cuts
        # 12 «paragraphs» out of 17 lines. A ratio-to-median bar «works» only because it is tuned.
        # ⊙⊙ …but that verdict is about the page's DIVISIONS, and it does not carry to the WORD, which
        # was the standing assumption here («the boundary is not in the ink — see read_flow»). Measured
        # against the printed page with an aligned metric (`reading_boundary_probe`), the settle-as-
        # boundary reader loses on the same fixations: 92% recall / 71% precision for the ink component
        # against 62% / 54%, and worse still on a small vocabulary, where nearly any window resonates
        # with something. Print PUTS the boundary in the ink — a word's letters touch and the space
        # between words does not — and reading it there is not a declared rule but the cue the modality
        # actually carries. A modality without gaps (a voice, a joined hand) will need another cue, and
        # that is a different floor's problem. `read_flow` is gone rather than kept as a fallback.
        return {"lines": out, "text": text, "sentences": sentences}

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
        # …и СЛЕД МЕСТА ночует вместе со всеми. Он не BeliefCore, а снимковый store, но утверждение
        # то же: переживает ПЕРЕ-ВСТРЕЧЕННОЕ. Без этой строки след рос линейно во времени — вытеснение
        # по весу в нём есть с самого начала и не срабатывало НИ РАЗУ (бюджет 3.2M значений против
        # 134k у следа). Мерено: половина следа — снимки, встреченные единожды, и их уход стоит 2
        # пунктов локализации.
        _tr = getattr(self, "_place_trace", None)
        if _tr is not None:
            try:
                out["_place_trace"] = {"pruned": _tr.rem_downscale(),
                                       "left": len(getattr(_tr, "_snapshots", []) or [])}
            except Exception:
                swallowed()
        for name in ("_scene_views", "_object_proj", "_word_views", "_sentence_views"):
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

    def _word_span(self, name: str) -> int:
        """How many units this word's own address is made of — «сколько я на самом деле прочёл».
        Read off the vocabulary's stored members, so it costs a dict lookup and no field work."""
        bc = getattr(self, "_word_views", None)
        if bc is None:
            return 10 ** 6                                 # no vocabulary → nothing to doubt
        for k, nm in (bc._chunk_names or {}).items():
            if nm == name:
                return len(bc._chunk_concrete_keys(k) or bc._chunk_src.get(k) or [])
        return 10 ** 6

    def _look_again(self, image, item) -> list:
        """A REGRESSIVE FIXATION — go back to the place that would not settle and look at it alone.

        Human reading does this constantly (a regression on ~15% of words) and it is not a repair
        pass bolted on: it is the same scan run on a smaller field. Everything the reading eye
        measures — where the rows are, how coarse the parafovea is, where a word ends — is read off
        WHAT IS BEING LOOKED AT. Handed one blob instead of a page, the same organ re-derives all of
        it locally, which is exactly why a stumble is worth a second look: what fused at the scale of
        a line can separate at the scale of a word.

        Returns the sub-items the closer look found (≥2), or [] when it saw the same one thing —
        pure perception: what it MEANS is the caller's question, and there are two callers with two
        different reasons to doubt (a reader that could not settle, and a teacher whose text says
        there are more words here than the eye brought back)."""
        import numpy as _np
        box, r = item.get("box"), float(item.get("r") or 8.0)
        if not box:
            return []
        arr = _np.asarray(image, dtype=float)
        y, pad = float(item.get("y", 0.0)), 1.5 * r
        y0, y1 = int(max(0, y - pad)), int(min(arr.shape[0], y + pad))
        x0, x1 = int(max(0, box[0] - r)), int(min(arr.shape[1], box[1] + r))
        if y1 - y0 < 4 or x1 - x0 < 4:
            return []
        vs = getattr(self, "_video_stream", None)
        try:
            # foveated now, not glimpsed past: the acuity fall-off that fused these letters is gone
            again = vs.see_page_words(arr[y0:y1, x0:x1], coarse=1.0)
        except Exception:
            return []
        if len(again) < 2:                                 # the second look saw the same one thing
            return []
        for sub in again:                                  # …in the page's own coordinates
            sub["row"], sub["y"] = item.get("row"), item.get("y", 0.0)
            sub["box"] = [x0 + sub["box"][0], x0 + sub["box"][1]]
            sub["x"] = x0 + sub.get("x", 0.0)
        return again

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

    def teach_document(self, image, text: str, passes: int = 16) -> dict:
        """CORRECT the reading — «здесь написано вот это». Names every word the eye picked out of the
        page, in order, from the line you give.

        ⊙ It fixes BOTH ways of being wrong, because they are the same repair. Misread a word → its
        address gets the right name. Cut the page into the wrong number of words (two glued, one
        split) → the words are matched to the given text PROPORTIONALLY, exactly as `teach_reading`
        maps fixations onto letters, «because the fixation count rarely equals the letter count». The
        substrate is not told where the boundaries are; it is told what stands there, and the naming
        lands on whatever it actually held. Repeated showings average the mismatch out.

        ⊙ 16 showings by default, not a handful: a LONG word needs more meetings than a short one to
        survive the window together (measured on rendered pages, and again on a photographed line —
        «и» settles at once, «архитектуры» takes a dozen).

        Returns {taught: [(what it held → name)], n_words, n_names}."""
        vs = getattr(self, "_video_stream", None)
        if vs is None:
            from process.video import VideoStream
            vs = self._video_stream = VideoStream(self)
        raw = str(text or "")
        names = [w for w in raw.split() if w]
        got = vs.see_page_words(image)
        if not got or not names:
            return {"taught": [], "n_words": len(got), "n_names": len(names)}
        # ⊙⊙ MATCH LINE TO LINE when the text has lines. Stretching one proportional map across a
        # whole page fails as soon as the counts differ — a hyphenated word is TWO components and one
        # name, so every later word takes its neighbour's name and the page reads back as fluent
        # nonsense (measured: 133 components against 111 names → 0% correct, «многочисленных» sitting
        # where the title should be). Per line the drift cannot accumulate: it is reset at every row.
        text_lines = [ln.split() for ln in raw.splitlines() if ln.strip()]
        taught = []
        M = len(names)
        for _ in range(max(1, int(passes))):
            got = vs.see_page_words(image)
            self.learn_reading_direction(got)          # …and WHICH WAY the text ran, from the same showing
            rows: dict = {}
            for item in got:
                rows.setdefault(item["row"], []).append(item)
            row_keys = sorted(rows)
            for ri, rk in enumerate(row_keys):
                line = rows[rk]
                # ⊙⊙⊙ THE TEACHER'S COUNT IS AN ERROR SIGNAL, AND THE ANSWER IS TO LOOK AGAIN. If the
                # text says five words and the eye brought back four, the eye merged somewhere —
                # and naming five names onto four blobs proportionally is what made a page read back
                # as fluent nonsense (measured: the title's blob «и программные» took the name «и»,
                # so a 12-unit address answered to a one-letter word and every later word took its
                # neighbour's). So the widest blob gets a REGRESSIVE FIXATION (`_look_again`, the same
                # move a stumbling reader makes) until the counts agree or a closer look finds nothing
                # more. The teacher does not say WHERE the boundary is — it says how many there are,
                # and the eye goes back and finds them. Proportional mapping stays for what is left.
                _names_here = (text_lines[min(len(text_lines) - 1,
                                              int(ri / max(1, len(row_keys)) * len(text_lines)))]
                               if text_lines else names)
                _tried = set()
                while len(line) < len(_names_here):
                    _cands = [it for it in line if id(it) not in _tried]
                    if not _cands:
                        break
                    _wide = max(_cands, key=lambda it: (it.get("box") or [0, 0])[1]
                                - (it.get("box") or [0, 0])[0])
                    _tried.add(id(_wide))
                    _sub = self._look_again(image, _wide)
                    # keep the closer look only if it brings the count NEARER to what was said —
                    # a foveated glance can also shatter a word, and then the first look was right
                    if not _sub or abs(len(line) - 1 + len(_sub) - len(_names_here)) >= abs(
                            len(line) - len(_names_here)):
                        continue
                    line = sorted(line[:line.index(_wide)] + _sub + line[line.index(_wide) + 1:],
                                  key=lambda it: (it.get("box") or [0, 0])[0])
                    rows[rk] = line
                # this row's names: its own line when the text has as many lines, else the page share
                if text_lines:
                    # rows map to LINES proportionally — the counts need not be equal (the eye may
                    # split a line in two, or miss a short one), but the drift is reset every row
                    # instead of accumulating across the page
                    ln_names = text_lines[min(len(text_lines) - 1,
                                              int(ri / max(1, len(row_keys)) * len(text_lines)))] or names
                else:
                    a = int(ri / max(1, len(row_keys)) * M)
                    b = int((ri + 1) / max(1, len(row_keys)) * M)
                    ln_names = names[a:b] or names
                L = len(ln_names)
                prev = None
                for k, item in enumerate(line):
                    name = ln_names[min(L - 1, int(k / max(1, len(line)) * L))]
                    self.see_word(item["units"])
                    self.teach_word(name)
                    if prev and prev != name:
                        self.learn_word_succession(prev, name)   # «что за чем» — the reader's prior
                    prev = name
        for k, item in enumerate(vs.see_page_words(image)):
            name = names[min(M - 1, int(k / max(1, len(got)) * M))]
            taught.append({"units": item["units"], "name": name,
                           "reads_back": self.read_word(item["units"])[0]})
        try:
            vs.teach_words(names)                          # …and they join the reading prior
        except Exception:
            swallowed()
        return {"taught": taught, "n_words": len(got), "n_names": M}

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

    def teach_pointing(self, image, points) -> dict:
        """A TEACHER LEADS THE EYE — «показывают и учат читать построчно, по слогам» (Igor 07-25).

        The teacher touches a spot and says what is there; the eye takes whatever it holds AT that
        spot and binds the name to it. Two things are learned from one act, and neither is declared:

          · the WORD — the unit under the finger gets its name, exactly as an object does when a
            human answers «что это?»;
          · the DIRECTION — the finger's own path is the order. This is what could not be learned
            from the page itself: the scan hands its points back in the order IT chose, so learning
            from them only echoed the rule (measured: naming the same ink left-to-right and then
            right-to-left gave one identical direction). A teacher's hand is independent of the
            scan, so «слева направо» — or the other way, for another script — arrives as evidence.

        `points` = [{x, y, name}] in the order the teacher touched them, in image pixels. Pointing at
        PART of a word teaches that part — the syllable a child is led through is the same act on a
        smaller unit, and needs nothing extra here.

        Returns {taught, direction} — what was bound, and the direction now believed."""
        import numpy as _np
        vs = getattr(self, "_video_stream", None)
        if vs is None:
            from process.video import VideoStream
            vs = self._video_stream = VideoStream(self)
        pts = [p for p in (points or []) if p and p.get("name")]
        if not pts:
            return {"taught": 0, "direction": getattr(self, "_read_dir", None)}
        got = vs.see_page_words(image)
        if not got:
            return {"taught": 0, "direction": getattr(self, "_read_dir", None)}
        taught = 0
        touched = []
        for p in pts:
            px, py = float(p.get("x", 0.0)), float(p.get("y", 0.0))
            # what the eye holds under the finger — nearest by where the units actually sit
            near = min(got, key=lambda w: (float(w.get("x", 0.0)) - px) ** 2
                       + (float(w.get("y", 0.0)) - py) ** 2)
            for _ in range(8):                            # a word settles over several meetings
                self.see_word(near["units"])
            if self.teach_word(str(p["name"])):
                taught += 1
            touched.append({"x": px, "y": py})
            try:
                vs.teach_words([str(p["name"])])
            except Exception:
                swallowed()
        # …and the FINGER'S OWN PATH is the direction — evidence the page could not give
        prev = None
        for p in pts:
            if prev is not None:
                self.learn_word_succession(str(prev["name"]), str(p["name"]))
            prev = p
        self.learn_reading_direction(touched)
        return {"taught": taught, "direction": tuple(round(float(v), 3)
                                                     for v in (getattr(self, "_read_dir", None) or (0.0, 0.0)))}

    def learn_reading_direction(self, words) -> None:
        """WHICH WAY TEXT RUNS — learned from being read TO, never declared (Igor 07-25: «мозг
        выучивает, что слово пишется слева направо… а у арабов наоборот»).

        Whenever a teacher names a line, the substrate sees both the ORDER of the names and WHERE
        each word lies. The step from one word to the next is therefore observable, and its running
        mean IS the direction: for Russian it settles pointing right (and, at a line break, left and
        down); for Arabic the same counts would settle pointing left. Nothing here knows which — it
        is the same Hebbian «что за чем» the rest of the substrate uses, measured in SPACE.

        ⊙ Line breaks are not special-cased: a back-jump is a step like any other and simply pulls
        the mean a little the other way, which is why the mean stays dominated by the within-line
        direction (many small forward steps against one big return).

        ⚠ AS WIRED TODAY THIS ONLY CONFIRMS THE SCAN, and the test says so plainly: taught the same
        ink with the names given left-to-right and then right-to-left, it learns the SAME direction
        (+0.46, +0.00) both times — because the points arrive in the order `reading_scan` produced,
        which is left→right by construction. To be learned rather than echoed, the direction has to
        come from where ALREADY-RECOGNISED words lie against the order the teacher says them — which
        needs a few words known first. So direction and the hook are one problem, not two."""
        import numpy as _np
        pts = [(float(w.get("x", 0.0)), float(w.get("y", 0.0))) for w in (words or [])]
        if len(pts) < 2:
            return
        steps = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:])]
        # ⊙ each step counts ONCE, whatever its length: the mean of raw steps is dominated by the
        # rare LINE RETURN (one long jump outweighed several short ones and tilted the direction to
        # (0.88, 0.475), which then read the page as «ест мак кот»). Unit steps make it a vote on
        # DIRECTION — the many small moves along the line carry it, the return leans it slightly,
        # which is what «преобладающее направление» means.
        fwd = []
        for sx, sy in steps:
            n = (sx * sx + sy * sy) ** 0.5
            if n > 1e-6:
                fwd.append((sx / n, sy / n))
        if not fwd:
            return
        v = _np.asarray(fwd, dtype=float).mean(axis=0)
        # …and the LINE RETURN is a step AGAINST the prevailing one, so it names itself: take the
        # vote, then re-take it among the steps that agree with it. The return drops out as an
        # outlier the same way a place's corner stands out against its weather — no rule about
        # «end of line», and it works whichever way the script runs.
        agree = [f for f in fwd if float(f[0] * v[0] + f[1] * v[1]) > 0.0]
        if len(agree) >= 2:
            v = _np.asarray(agree, dtype=float).mean(axis=0)
        n = float(_np.hypot(v[0], v[1]))
        if n < 1e-6:
            return
        v = v / n
        old = getattr(self, "_read_dir", None)
        self._read_dir = tuple(v) if old is None else tuple(0.9 * _np.asarray(old) + 0.1 * v)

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

    def learn_word_succession(self, prev: str, cur: str) -> None:
        """«что за чем» between WORDS — a Hebbian count, graph-free, exactly as vision_concepts does
        between views and hearing does between heard words."""
        a, b = str(prev or "").strip(), str(cur or "").strip()
        if not a or not b:
            return
        ed = getattr(self, "_word_succ", None)
        if ed is None:
            ed = self._word_succ = {}
        ed[(a, b)] = ed.get((a, b), 0.0) + 1.0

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
        vc = self._letter_organ()
        if not seq or vc is None:
            return None, 0.0
        z = _np.zeros(bc.n, dtype=complex)
        n = 0
        for i, ch in enumerate(seq):
            base = vc._bc._nodes.get(ch)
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
                # взгляду, не рулит им» (vision-pipeline §5), the same rule recognise(expect=, mu=)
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

    def object_deixis(self, oid: str) -> str:
        """A POINTER to a known-but-nameless object — deixis is reference WITHOUT a name (the roadmap's
        «wordless refer» seed). Joint attention needs a shared referent, so the pointer is SPATIAL: where
        the eye looked (`_object_pos` centroid) → «слева / справа / передо мной», so the human, seeing the
        SAME frame (bbox rides in the emit), knows WHICH object. Words alone are ambiguous and would need
        facet-words the nameless object lacks; the position is the finger. A weak recogniser half-match is
        offered as a hedge («похоже на …»), never as a name."""
        where = ""
        pos = getattr(self, "_object_pos", {}).get(oid)
        if pos:
            cx, cy = float(pos.get("cx", 0.5)), float(pos.get("cy", 0.5))
            horiz = "слева" if cx < 0.38 else "справа" if cx > 0.62 else "прямо передо мной"
            near = " ближе ко мне" if cy > 0.6 else " вдали" if cy < 0.4 else ""
            where = f", {horiz}{near}"
        hint = ""
        try:
            feat = getattr(self, "_object_feat", {}).get(oid)
            vc = getattr(self, "vision_concepts", None)
            if feat is not None and vc is not None and getattr(vc, "concepts", lambda: [])():
                w, s = vc.recognize(feat)
                if w and 0.3 < float(s) < 0.6:                # a weak resemblance — a hedge, not a name
                    hint = f", похоже на {w}"
        except Exception:
            swallowed()
        return f"вот это{where}{hint} — узнаю по виду, но не помню названия"

    def _worth_asking(self, oid: str) -> bool:
        """Did the world stop answering my act while THIS thing was in front of me?

        Igor 2026-07-25, correcting the geometric answer: what earns a question is not what is NEAR
        («а то станем бояться и столбов на парковке» — a bollard is close and costs nothing) and not
        what is stared at longest. It is the thing that was there when my own command stopped predicting
        the outcome: I give it gas and the tree holds me, I roll into the crossing and the traffic
        that flows across it does not let me through. That break is the substrate's own motor
        prediction error, and it already computes it («ждал +0.20, вышло −0.10»).

        ⊙ So this is the SAME quantity as `consequence_grounding` — the lived break accumulated at an
        object — read for a different purpose. Curiosity and grounding are one signal: the thing my
        model of the world failed on is both what I want a NAME for and what makes its word mean
        something. Nothing to keep in sync, because there is only one thing kept.

        Rarity comes for free: breaks are rare on a drive that is going well, so questions are rare —
        the property dwell was invented to provide and could not (a façade out-dwells the thing in the
        road for a whole street)."""
        return float((getattr(self, "_object_grounded", None) or {}).get(str(oid), 0.0)) > 0.0

    def _curious_about_object(self):
        """ACTIVE LEARNING — the substrate ASKS about an object it KNOWS but cannot NAME (Igor: «субстрат
        спрашивает человека»). see_object gives a durable self-learned identity (an address), but with no
        word it is «крутится на языке» — held, recognised, nameless. So the substrate does the epistemic act
        (active inference): it asks «что это?» with a DEICTIC pointer (object_deixis), and the answer teaches
        the name (`teach_object_name`), which then ATROPHIES — the address carries recognition, the word only
        scaffolds. Rooted in «рождение вопроса» (wave-operations): a missing side of a relation IS a question;
        here the missing side is the NAME of a known object. Fires from the voice thread, gated on the object
        being DURABLE (asked-about only what recurs) and NEW (not already asked), through the one mouth."""
        self._ask_missing_side("object")

    def _curious_about_consequence(self):
        """ACTIVE LEARNING of the CONSEQUENCE (Igor 07-24) — the substrate knows WHAT an object is but not
        what to DO about it, so it asks «что с этим делать?». The next rung of «рождение вопроса»: the object
        has a NAME (self-learned + taught) but no W_asym edge forward — the missing side is the CONSEQUENCE.
        Same gates as the name question: one mouth, held + WITHIN REACH (you ask about what you are about
        to meet, not what you stare at), ephemeral (object leaves → dropped). The answer teaches
        `learn_object_consequence`, and that word is hearsay until the outcome is LIVED
        (`_ground_consequence`) — which is what finally settles it, no teacher decay needed."""
        self._ask_missing_side("consequence")

    #: ⊙⊙⊙⊙ ВОПРОС ЕСТЬ НЕДОСТАЮЩАЯ СТОРОНА ОТНОШЕНИЯ, и сторон РОВНО ДВЕ. Так сказано в самих
    #: докстрингах выше («a missing side of a relation IS a question»), а в коде это стояло ДВУМЯ
    #: телами, совпадавшими шаг в шаг: гейт рта → один вопрос за раз → кандидаты по цене поломки
    #: среди удержанного → максимум → промпт → рот → пометить спрошенное → событие с bbox → S1.
    #: Различались ТРИ вещи, и они здесь параметры: чего не хватает · как спросить · куда записать.
    _MISSING_SIDE = {
        # side: (имя множества спрошенных, имя ожидания ответа, вид события)
        "object": ("_object_asked", "_object_asking", "object_question"),
        "consequence": ("_consequence_asked", "_consequence_asking", "consequence_question"),
    }

    def _ask_missing_side(self, side: str) -> None:
        """Спросить человека о недостающей стороне отношения — имя или следствие.

        ⚠ ОДНА ПРАВКА ПОВЕДЕНИЯ, СКАЗАННАЯ ВСЛУХ: «один вопрос за раз» теперь считает ОБА
        ожидания для ОБЕИХ сторон. Прежде вопрос об ИМЕНИ смотрел только на своё ожидание и мог
        уйти, пока висел вопрос о СЛЕДСТВИИ — два рта на один акт. Версия следствия так и
        объявляла намерение («one question at a time (name OR consequence)»), исполняла его одна.
        """
        asked_attr, asking_attr, event = self._MISSING_SIDE[side]
        protos = getattr(self, "_object_protos", None)
        if not protos or not (self._llm_active() and not self._llm_busy()):
            return
        if any(getattr(self, a, None) is not None
               for _s, (_, a, _e) in self._MISSING_SIDE.items()):
            return
        held = getattr(self, "_object_held", None) or {}
        broke = getattr(self, "_object_grounded", None) or {}
        named = getattr(self, "_object_named", {}) or {}
        asked = getattr(self, asked_attr, None)
        if asked is None:
            asked = set()
            setattr(self, asked_attr, asked)
        # ⊙ ГЕЙТ ОДИН НА ОБЕ СТОРОНЫ, и он не таймер и не геометрия: спрашивают о том, обо что
        # СПОТКНУЛСЯ АКТ (`_worth_asking`). Различается только КАКОЙ стороны нет — имени или
        # следствия, — и порядок один: дороже поломка, нужнее слово.
        if side == "object":
            def _missing(oid):
                return oid not in named
        else:
            def _missing(oid):
                return oid in named and self.object_consequence(oid) is None
        cands = [(broke.get(oid, 0.0), oid) for oid in held
                 if oid not in asked and _missing(oid) and self._worth_asking(oid)]
        if not cands:
            return
        _, oid = max(cands)
        if side == "object":
            desc = self.object_deixis(oid)
            extra = {"deixis": desc}
            prompt = (f"Ты ВИДИШЬ предмет ({desc}) — узнаёшь его по виду, но НЕ знаешь, как он называется. "
                      "Спроси у человека ОДНОЙ короткой живой фразой от первого лица, что это за предмет. "
                      "Только вопрос, без кавычек и пояснений.")
        else:
            nm = named[oid]
            extra = {"name": nm}
            prompt = (f"Ты ВИДИШЬ знакомый предмет — «{nm}» — узнаёшь его, но не знаешь, ЧТО с ним ДЕЛАТЬ или что "
                      "он предвещает. Спроси у человека ОДНОЙ короткой живой фразой от первого лица, что делать, "
                      "когда видишь такое. Только вопрос, без кавычек и пояснений.")
        try:
            text = self.llm_gateway.chat(prompt, self.substrate, self.loop.state,
                                         graph=None, text_encoder=None, rag_top_k=0, runtime=self).strip()
        except Exception:
            return
        if not text:
            return
        asked.add(oid)
        setattr(self, asking_attr, oid)          # ответ на СЛЕДУЮЩУЮ реплику учит этот предмет
        # bbox едет рядом, чтобы UI подсветил предмет на общем кадре — совместное внимание:
        # субстрат показывает, а человек видит КАКУЮ вещь, а не только слышит описание
        pos = getattr(self, "_object_pos", {}).get(oid) or {}
        self._emit_event(event, {"object": oid, "text": text[:300], **extra,
                                 "bbox": pos.get("bbox"), "cx": pos.get("cx"), "cy": pos.get("cy")})
        self._record_s1(event)

    def teach_object_consequence(self, consequence: str) -> "str | None":
        """The human ANSWERED «что с этим делать?» — bind the consequence to the object the substrate asked
        about (`learn_object_consequence` → a W_asym edge object → action). Active learning, substrate-
        initiated; distinct from the NAME answer (`teach_object_name`). Returns the object id, or None."""
        oid = getattr(self, "_consequence_asking", None)
        if not oid or not str(consequence).strip():
            return None
        got = self.learn_object_consequence(oid, str(consequence).strip())
        self._consequence_asking = None
        return oid if got else None

    def teach_object_name(self, name: str) -> "str | None":
        """The human ANSWERED the substrate's «что это?» — bind the word to the object it just asked about.
        The address was self-learned (see_object); the name scaffolds on top and the recogniser (VisionConcepts)
        learns it too, so next time the object is NAMED, not «obj5». Atrophy is the existing pattern: once the
        object recurs named, the taught word is redundant. Returns the object id taught, or None."""
        oid = getattr(self, "_object_asking", None)
        feat = getattr(self, "_object_feat", {}).get(oid) if oid else None
        if not oid or feat is None or not str(name).strip():
            return None
        nm = str(name).strip()
        self._object_named[oid] = nm
        tw = getattr(self, "_object_teacher", None)
        if tw is None:
            tw = self._object_teacher = {}
        tw[oid] = 1.0                                         # teacher scaffold — full now, atrophies over sleep
        # …and the recogniser learns the word IN THE SPACE IT IS ASKED IN. It used to be handed the
        # FUSED facet vector the object's identity is built from (90-d), while every recognition the
        # eye makes runs on a fixation's ENVELOPE (32-d) — so the word was planted where the eye never
        # looks and «next time the object is NAMED» could not happen. Measured: taught from the facets,
        # the word is recognisable only from facets; the two live in mutually random subspaces because
        # the projection is rebuilt per input width. The object already knows WHERE it was
        # (`_object_pos[oid]["bbox"]`), so the word is grounded on the patch the eye would foveate.
        # ⊙ Cost lands on the ANSWER, not the frame: the crop's Gabor pass runs once, when taught.
        try:
            import numpy as _np
            fr = getattr(self, "_object_frame", None)
            bb = ((getattr(self, "_object_pos", None) or {}).get(oid) or {}).get("bbox")
            crop = None
            # …only while the thing is STILL IN VIEW: the stored box belongs to the frame it was last
            # seen on, so cropping a later frame with it would teach the word onto whatever moved into
            # that rectangle. The live question is ephemeral for the same reason («не ответил —
            # пропустили»), so in the path this actually runs in, the object is there.
            if fr is not None and bb and oid in (getattr(self, "_object_held", None) or ()):
                x0, y0, x1, y1 = (int(v) for v in bb)
                crop = _np.asarray(fr)[max(0, y0):y1 + 1, max(0, x0):x1 + 1]
            self.vision_concepts.learn(
                self._visual_features(crop)["envelope"] if crop is not None and crop.size else feat, nm)
        except Exception:
            swallowed()
        self._object_asking = None
        self._emit_event("object_taught", {"object": oid, "name": nm})
        return oid

    def _atrophy_object_teachers(self, factor: float = 0.75, floor: float = 0.2) -> int:
        """Учитель ОТМИРАЕТ (our standing rule). A taught object name is a SCAFFOLD — recognition rests on
        the SELF-LEARNED address (see_object), the human's answer only put a word on it. So the teacher-hold
        decays each sleep (Tononi SHY, the shape belief.rem_downscale already uses), and once it drops below
        floor the word is SELF-carried: the substrate knows the object as its own, named, the human's role
        forgotten (`_object_selfnamed`). What kept being SEEN since teaching earned its address; the rest
        just fades as an unused scaffold. Returns how many teachers fully atrophied. Called from REM."""
        gone = 0
        tw = getattr(self, "_object_teacher", None)
        for oid in list(tw or {}):
            tw[oid] *= float(factor)
            if tw[oid] < float(floor):
                del tw[oid]
                sn = getattr(self, "_object_selfnamed", None)
                if sn is None:
                    sn = self._object_selfnamed = set()
                sn.add(oid)                                   # name now rests on the self-learned address
                gone += 1
        # ⊘ The CONSEQUENCE teacher used to decay here on the same sleep factor. It no longer exists:
        # «что делать» is not settled by sleeping on it but by LIVING the outcome, so its scaffold is
        # 1 − `consequence_grounding` and needs no decay of its own (Igor 07-24: атрофия от заземления,
        # не от сна). A NAME is different and stays here — it is settled by the object recurring and
        # being recognised, which is exactly what sleep consolidates.
        return gone

    def learn_object_consequence(self, oid: str, consequence: str) -> "str | None":
        """An object carries not only a NAME («что это») but a CONSEQUENCE («что делать / что будет») — красный
        светофор → СТОП, яма → объехать (Igor 07-24). This is W_asym («что за чем»), the SAME directed causality
        that runs on text concepts (`_predicted_next`), now on the object address: plant a directed edge
        object → consequence in the object organ's field. Taught like a name (actively / by teacher, atrophies).
        ⊙ It GENERALISES because the edge lives in the shared phase space, not a lookup: a NEW object near a
        taught one projects the similar consequence. Returns the consequence bound, or None."""
        import numpy as _np
        proj = getattr(self, "_object_proj", None)
        obj_ph = getattr(self, "_object_protos", {}).get(oid)
        if proj is None or obj_ph is None or not str(consequence).strip():
            return None
        cons = str(consequence).strip()[:40]
        try:
            cons_ph = proj._project(_np.asarray(self.text_encoder.encode(cons), dtype=float))
        except Exception:
            return None
        op = _np.asarray(obj_ph, dtype=float)
        proj.plant_node(str(oid), op)                         # the object as a node in the field
        proj.plant_node(f"cons:{cons}", cons_ph)              # the consequence concept
        proj.plant_edge(op, cons_ph)                          # object → consequence (W_asym, directed «что за чем»)
        cn = getattr(self, "_object_cons", None)
        if cn is None:
            cn = self._object_cons = {}
        cn.setdefault(str(oid), set()).add(cons)
        # ⊙ NO teacher scaffold to decay here. A consequence-word is held up by the human's telling
        # exactly until the outcome is LIVED, and that is not a second bookkeeping value — it is
        # 1 − `consequence_grounding`. The scaffold and the grounding were the same quantity read
        # from two ends, so only the one that means something is kept.
        self._emit_event("object_consequence_learned", {"object": oid, "consequence": cons})
        return cons

    def _ground_consequence(self, excess: float) -> None:
        """СИМВОЛ ПУСТ, ПОКА НЕ ПЕРЕЖИТ (Igor 07-24). «Стоп», told about a red light, is a label; the
        same word, after driving through one and being stopped by the world, STANDS ON something.

        ⊙⊙ What grounds it is the break between my OWN ACT and its outcome — «газую, а дерево держит»,
        «еду на красный, и поток поперёк не пускает» (Igor 07-25) — not affect at large. That
        distinction is the whole of it: a fright while looking at scenery would ground a bystander
        object, and being close to something harmless (a bollard in a car park) would ground everything
        in a car park. The motor prediction error is exactly «мир перестал слушаться», and the
        substrate already computes it (feed_visual_field: ждал X, вышло Y).

        ⊘ NOT resonance, and that is measured rather than assumed (`consequence_grounding_probe`): the
        object ADDRESS lives in `_object_proj`, the felt episode in the visual/text spaces, so
        `_evoked_affect` of an object address matches nothing and returns (0,0) in silence — «пережитое
        при этом предмете» is not readable that way. What IS available is that the thing was held when
        the act broke: co-activity, the physics everything else here binds by.

        ⊙ No threshold of its own — `excess` is the substrate's own prediction error on its own act."""
        held = getattr(self, "_object_held", None)
        if not held or excess <= 0:
            return
        g = getattr(self, "_object_grounded", None)
        if g is None:
            g = self._object_grounded = {}                    # oid → lived charge its consequence rests on
        for oid in held:
            g[str(oid)] = g.get(str(oid), 0.0) + float(excess)

    def consequence_grounding(self, oid: str) -> float:
        """How far this object's consequence rests on a LIVED outcome ∈ [0,1] — 0 = pure hearsay (told,
        never lived), 1 = the most grounded thing the substrate knows. Substrate-relative (against its
        own most-grounded object), so there is no absolute scale of «сколько боли достаточно»."""
        g = getattr(self, "_object_grounded", None)
        if not g:
            return 0.0
        top = max(g.values())
        return float(g.get(str(oid), 0.0) / top) if top > 0 else 0.0

    def object_consequence(self, oid: str) -> "str | None":
        """What FOLLOWS this object — «увидел красный → стоп». Read by RESONANCE with the objects that carry
        a consequence: the strongest match, but only if it STANDS OUT (substrate-relative, mean+σ of the
        rest), so it GENERALISES to a similar object (красный сигнал ≈ красный светофор) yet stays HONEST for
        one near nothing taught (стол → None). ⊙ Not `_predicted_next` here: a settle drifts and gave a
        nameless object a near-miss consequence; the direct resonance-to-source is cleaner and IS the W_asym
        read (object → the object it resembles → that one's consequence). Returns the word or None."""
        import numpy as _np
        obj_ph = getattr(self, "_object_protos", {}).get(oid)
        cons = getattr(self, "_object_cons", None)
        protos = getattr(self, "_object_protos", {})
        if obj_ph is None or not cons:
            return None
        op = _np.asarray(obj_ph, dtype=float)
        srcs = [k for k in cons if k in protos]
        if not srcs:
            return None
        sims = _np.array([float(_np.cos(op - _np.asarray(protos[k], dtype=float)).mean()) for k in srcs])
        bi = int(sims.argmax())
        rest = _np.delete(sims, bi)
        # STANDS OUT — resonates with one consequence-carrying object above how it resonates with the rest
        bar = float(rest.mean() + rest.std()) if rest.size >= 2 else 0.45
        if sims[bi] < bar or sims[bi] < 0.3:
            return None                                       # near nothing taught — honest «не знаю»
        return sorted(cons[srcs[bi]])[0]                      # the consequence of the object it resembles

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

    def _object_organ_to_dict(self) -> "dict | None":
        """The object half — what it learned by itself, and everything a human taught ON it.

        «Где я» has outlived a restart since 07-23 and the chunks since 07-24, but «что это» and «что
        с этим делать» were still thrown away every launch: a substrate could be told «красный →
        тормозить», drive on it all evening, and wake up unable to say what a red thing is for. Since
        importance here is TAUGHT (`object_consequence` is the object half's only wire into the act),
        a reset of this table is a reset of everything the world told it MATTERS.

        ⚠ The facet WEATHER travels with the protos and that is not housekeeping. Since 07-26 an
        address is a RESIDUAL against that running mean («a thing is what stands out»), so protos
        restored beside a weather that starts from zero would be read in a different frame — the
        addresses would be intact and no longer comparable to what the eye computes next. Same reason
        the place half's own `_scene_weather` now rides in the map above.

        ⊘ NOT carried: `_object_feat` / `_object_pos` / `_object_held` — the raw look and where it was
        on the screen belong to the frame in view, and the next frame writes them anyway."""
        import numpy as _np
        protos = getattr(self, "_object_protos", None)
        if not protos:
            return None
        fw = getattr(self, "_object_facet_weather", None)
        return {
            "protos": {k: _np.asarray(v, dtype=float).tolist() for k, v in protos.items()},
            # ⊙ АДРЕС И ЕГО УВЕРЕННОСТЬ ПЕРЕНОСЯТСЯ ВМЕСТЕ С ЛИЧНОСТЬЮ. Узнавание решается
            # согласием граней по АДРЕСАМ, и личность без адреса сравнить нечем — она бы
            # молча выпала из кандидатов после тёплого старта. Носить одно и забывать другое
            # — это и есть молчаливый стык: код не падает, поведение меняется.
            "addr_proto": {k: [float(x) for x in _np.asarray(v).ravel()]
                           for k, v in (getattr(self, "_object_addr_proto", None) or {}).items()},
            "conf_proto": {k: [float(x) for x in _np.asarray(v).ravel()]
                           for k, v in (getattr(self, "_object_conf_proto", None) or {}).items()},
            "weight": {k: float(v) for k, v in (getattr(self, "_object_weight", None) or {}).items()},
            "named": dict(getattr(self, "_object_named", None) or {}),
            "selfnamed": sorted(getattr(self, "_object_selfnamed", None) or []),
            "cons": {k: sorted(v) for k, v in (getattr(self, "_object_cons", None) or {}).items()},
            "grounded": {k: float(v) for k, v in (getattr(self, "_object_grounded", None) or {}).items()},
            "teacher": {k: float(v) for k, v in (getattr(self, "_object_teacher", None) or {}).items()},
            "step": int(getattr(self, "_object_step", 0)),
            "facet_weather": _np.asarray(fw, dtype=float).tolist() if fw is not None else None,
            # …and the FIELD itself, because a consequence is not a lookup: `learn_object_consequence`
            # plants object → consequence as a directed edge in here (the same W_asym that carries
            # causality on text), and the table above is only its bookkeeping.
            "proj": (self._object_proj.to_dict()
                     if getattr(self, "_object_proj", None) is not None else None),
        }

    def _object_organ_from_dict(self, d: "dict | None") -> None:
        """Rebuild the object half from a bundle. Sets EVERY sibling `see_object` inits lazily — with
        `_object_protos` restored it skips that block, so a missing one would fail on the next frame."""
        import numpy as _np
        from core.belief_core import BeliefCore
        if not d:
            return
        pj = d.get("proj")
        self._object_proj = (BeliefCore.from_dict(pj) if pj
                             else BeliefCore(n_units=_SCENE_UNITS, seed=_SCENE_SEED + 1))
        self._object_protos = {k: _np.asarray(v, dtype=float) for k, v in (d.get("protos") or {}).items()}
        self._object_addr_proto = {k: _np.asarray(v, dtype=float)
                                   for k, v in (d.get("addr_proto") or {}).items()}
        self._object_conf_proto = {k: _np.asarray(v, dtype=float)
                                   for k, v in (d.get("conf_proto") or {}).items()}
        self._object_weight = {k: float(v) for k, v in (d.get("weight") or {}).items()}
        self._object_feat = {}
        self._object_pos = {}
        self._object_named = dict(d.get("named") or {})
        self._object_selfnamed = set(d.get("selfnamed") or [])
        self._object_cons = {k: set(v) for k, v in (d.get("cons") or {}).items()}
        self._object_grounded = {k: float(v) for k, v in (d.get("grounded") or {}).items()}
        self._object_teacher = {k: float(v) for k, v in (d.get("teacher") or {}).items()}
        self._object_step = int(d.get("step", 0))
        self._object_gist = None
        fw = d.get("facet_weather")
        self._object_facet_weather = _np.asarray(fw, dtype=float) if fw is not None else None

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
        the settle at the cost of gradation (vision-channel §2septies), and a merge is a graded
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
                ph_obj = _np.asarray(self.vision_concepts._bc._project(env), dtype=float)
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
        address; conjunction is identity. Different jobs, different operations (`vision-pipeline` §6).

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
            cx, cy, _sg, _oi, _ec, _in = eye._grid(_hw, 90.0, (0.0, 0.0))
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
        things from it (`vision-pipeline` §0/§3), so folding them into one line would be merging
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
        "near": "что-то подошло ко мне слишком близко",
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
                   gaze=(0.0, 0.0)) -> dict:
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
        (parvo, the category cue), no VLM. See phase_visual + phase_chromatic + vision_concepts."""
        import numpy as _np
        # Saccadic efference (corollary discharge) — TRUE while the eye is NOT scanning. During a scan
        # the gaze crossing objects is ME moving, not the world, so «did the world change» (the NE jolt)
        # and «is the user here» (presence) are suppressed. Distinct from the sleep gate, which dims the
        # resonator DRIVE (_channel_precision) but must not block waking — a real frame still rouses.
        _awake_to_frame = not bool(getattr(self, "_saccading", False))
        # СОБСТВЕННЫЙ АКТ ГЛАЗА В ПОЛЕ. Кадр целиком есть взгляд ПРЯМО и ШИРОКО — тоже акт, а не
        # его отсутствие; фиксация внутри скана присылает свой (`feed_visual_field`).
        self._feel_act(**(act if act else {"gaze": gaze[0], "gaze_y": gaze[1], "verge": 0.0}))
        try:
            # ⊙ ОДИН РАСЧЁТ НА КАДР. Прежде признаки считались здесь для слота и ВТОРОЙ РАЗ ниже
            # ради огибающей (`_visual_features(image)` на холодном пути) — та же величина тем же
            # кодом дважды.
            feat = features if features is not None else self._visual_features(image, gaze)
            phases = _np.asarray(feat["phases"], dtype=float)
            vis_gain = _np.asarray(feat.get("vis_gain", _np.ones(phases.size)), dtype=float)
        except Exception:
            return {"seen": False}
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
        #                                          presence is PERSON-gated in _sense_camera_presence.
        # Movement = surprise: the frame-to-frame phase change, read under the substrate's
        # precision, drives NE/ACh via the existing appraisal (active inference — the
        # DIFFERENCE between frames is the signal). No FramePredictor: the previous frame IS
        # the prediction. Static → ~0; a cut → a jolt.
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
            if _awake_to_frame:                  # is the EYE moving, not the WORLD, so the scan's own
                self._appraise_and_apply(surprise)   # efference mutes the cross-fixation jolt — the brain
                self._emit_prediction_error("зрение", surprise, "резкая смена вида")   # blanks the cortex
                self._relay_attend("visual", surprise)   # feed the relay: routine vision adapts, a jolt keeps it sharp
            #                                          mid-saccade. Real visual surprise is cross-FRAME.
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
        if label:
            self.vision_concepts.learn(_env, label)
        seen_concept, _ = self.vision_concepts.recognize(_env)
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
        # Close the loop — a recognised object LIGHTS its concept in the semantic field, so vision
        # pulls meaning + felt + recall through the SAME path text does (seeing a cat → «кошка» in
        # mind → its associations rise). The raw visual phase DRIFTS with pose, so STDP can't bind
        # it stably (probe: emergent visual→semantic FAILS on drifting poses); the pose-invariant
        # ENVELOPE recognition is the honest bridge — recognition activates the concept, not the
        # drifting frame. Only when vision recognises something (no concept → no semantic write,
        # leaving a live text turn's meaning untouched).
        if seen_concept:
            try:
                sem = _np.asarray(
                    self._cortical_semantic_adapter.encode(seen_concept, self.text_encoder),
                    dtype=float) % (2 * _np.pi)
                if sem.size and _np.any(sem):
                    self._set_cortical_input_slot(*self.CORTICAL_SEMANTIC_SLOTS, sem)
            except Exception:
                swallowed()
        # Causal followed_by between views is TEMPORAL (between FRAMES in a stream), NOT the saccade
        # order WITHIN one frame — that order is spatial co-occ (feeds the grid), not time-causality.
        # So feed_image does NOT plant followed_by here; the stream driver (process/video.VideoStream)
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
                          n_fixations: int = 1, earned=None,
                          expect: "str | None" = None, mu: float = 0.0,
                          frame_right: "np.ndarray | None" = None,
                          law: "dict | None" = None,
                          gaze: "tuple[float, float] | None" = None,
                          world_scene=None, masks=None) -> dict:
        """The eye SCANS a scene — saccades the fovea across it and feeds each fixation through
        feed_image (perceive + recognise + close the loop). A whole frame drowns the object in
        background (real video: cat/dog ~68%); the fovea ON the object resolves it (~85%). The
        fixation SEQUENCE is the scene — distinct objects via inhibition-of-return, the source of
        visual co-occurrence + followed_by that a single whole-frame read never had. Reuses
        feed_image per fixation (no new recogniser); saccades only choose WHERE the fovea lands.
        The teacher's label grounds the FIRST fixation (centre-biased → the main object). See
        process/saccade + docs/vision-channel.

        `expect`/`mu` — the STANDING expectation the caller held BEFORE this frame arrived (VideoStream
        predicts the next view from the previous tick's awareness). It rides into each fixation as a
        top-down prior, PRECISION-WEIGHTED exactly as `recognise_form`: bottom-up reads first, a sharp
        percept is never overridden, and only an AMBIGUOUS one is tipped toward the expectation. So the
        eye now perceives what it expects to see — while «честно не знаю» survives (an unknown thing
        stays unknown, it does not become the expectation)."""
        import numpy as _np
        from process.saccade import saccade
        from adapters.phase_visual import set_retina
        arr = _np.asarray(frame)
        # ⭐⭐⭐⭐⭐ У ВТОРОГО ВХОДА ПОЯВЛЯЕТСЯ ПАРА ГЛАЗ, И ЭТО НЕ УДОБСТВО, А УСТРАНЕНИЕ ПОДМЕНЫ.
        # ⊗⊗⊗⊗ Глаз ВОСПРИЯТИЯ не умел ЗАРАБАТЫВАТЬ глубину вовсе: она приходила ГОТОВОЙ снаружи,
        # то есть даровой, и потому уверенность канала у него вырождалась в ЕДИНИЦУ, а
        # `figure × conf` — в тождество. Мерено 08-17 на одной трассе: даровая даёт уверенность
        # 0.983 против 0.757 у пары и «найдено» 51.0% против 21.8% — то есть делает орган ВДВОЕ
        # успешнее, чем он есть. Девятнадцать проб кормили его так не по небрежности: у входа
        # просто не было другого способа (`gift_depth_probe`).
        # ⊙ Зарабатывает ТОТ ЖЕ орган, что и у ездового входа (`_earned_disparity`), и отдаёт ТУ ЖЕ
        # тройку — карту, уверенность и шум. Второй реализации не заводится: у кого две, у того
        # рано или поздно две правды.
        # ⊗ ДАРОВОЙ КАРТЫ У ВХОДА НЕТ. `earned` — то, что ездовой тик УЖЕ заработал парой на этом
        # же кадре (второй раз считать нечего); нет её и есть второй глаз — зарабатываем здесь.
        depth = earned
        if depth is None and frame_right is not None:
            depth, self._vf_noise = self._earn_depth(arr, frame_right)
        # ⊙ КАСКАД: ширина ИСТОЧНИКА объявляется здесь, из самого кадра — дальше каждый орган берёт
        # свою плотность (банк на опорном шаге пикселя, глубина и грани на полной). Руками масштаб не
        # задаётся: объявление, разъехавшееся с данными, и есть молчаливый стык.
        if arr.ndim >= 2:
            set_retina(arr.shape[1])
        exp = (expect or "").strip() or None
        mu = max(0.0, float(mu))
        # ⊘ «Deep thought steals the fovea» стояло здесь РУЧНЫМ правилом: при фокусе «по кругу» /
        # «прошлое» число фиксаций делилось пополам. Правило описывало верную феноменологию («задумался,
        # фовеа пропадает»), но списком состояний и по своей шкале. С 07-26 то же делает ФИЗИКА: то, что
        # держит мысль, соперничает с восприятием в одном поле (`belief_core` §8) — и не для двух
        # названных состояний, а для любого удержания, ровно в меру его силы. Удалено; замена мерена
        # ниже по тракту, а не заявлена.

        def foveate(frame, gaze):
            try:
                feats = self._visual_features(frame, gaze)   # ОДИН взгляд — его же берёт feed_image
                c, s = self.vision_concepts.recognize(feats["envelope"])   # bottom-up first
                if c is None and exp is not None and mu > 0.0:   # ambiguous → the standing expectation tips it
                    c1, s1 = self.vision_concepts.recognize(feats["envelope"], expect=exp, mu=mu)
                    if c1 is not None:
                        c, s = c1, s1
                return c, s, feats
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
        fixations = saccade(arr, foveate, n_fixations=n_fixations,
                            prev=getattr(self, "_visual_field_prev", None), bias=bias, hold=_hold,
                            gaze=gaze)
        self._visual_field_prev = arr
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
        place = None
        place = self.see_place(arr)
        objects = None
        if depth is not None:                        # objects self-learn their identity alongside the place map
            # …и его ответ идёт НАРУЖУ: объектный этаж стоит на локальном ко взгляду пороге
            # (полукруг), поэтому судить его можно только отсюда — прямой вызов `see_object`
            # глаза не двигает. Раньше пробам приходилось лезть за `_object_last_seen`.
            objects = self.see_object(arr, earned=depth,
                                      noise=getattr(self, '_vf_noise', None), law=law,
                                      scene=world_scene, masks=masks)
        _sv0, _sc1 = self.CORTICAL_VISUAL_SLOTS[0], self.CORTICAL_CHROMATIC_SLOTS[1]
        _pi_saved = self._channel_precision[_sv0:_sc1].copy()
        self._channel_precision[_sv0:_sc1] = 0.0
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
            res = self.feed_image(arr, label=(label if k == 0 else None), gaze=_gz,
                                  features=f.get("features"))   # reuse the look from foveate; surprise/
            #                                       presence are muted by the dropped visual precision above
            concept = res.get("recognised")
            attended.append((f, concept))
            if concept:
                scene.append(concept)
                # vision BUILDS the spatial map — the recognised object goes to its fixation
                # position in the grid (position as phase), so «X справа от Y» reads from the field.
                try:
                    d_at = None                          # the object's stereo depth at this fixation → z axis
                    if depth is not None:
                        fx, fy = int(f["pos"][0]), int(f["pos"][1])
                        if 0 <= fy < depth.shape[0] and 0 <= fx < depth.shape[1]:
                            d_at = float(depth[fy, fx]) / 24.0   # normalise disparity (0..max_disp) → [0,1]
                    self._spatial.place(concept, f["pos"], arr.shape, depth=d_at)
                except Exception:
                    swallowed()
        self._channel_precision[_sv0:_sc1] = _pi_saved   # scan over — the eyes are trusted again
        self._saccading = False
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
        return {"scene": scene, "n_fixations": len(fixations),
                "spatial": spatial,
                "objects": objects,      # что сделал объектный этаж на ЭТОМ кадре (см. выше)
                "place": place,          # WHICH place this frame is — «я это видел», or a view just laid
                "fixations": [{"pos": f["pos"], "concept": f["concept"],
                               "score": round(f["score"], 3)} for f in fixations]}

    def _scene_mosaic(self, out_hw: "tuple[int, int]" = (108, 192)) -> "str | None":
        """«Where the gaze has BEEN» — the held scene as a MOSAIC of fixation recons placed at their gaze
        positions (the brain builds the picture of the whole from saccades, not one fovea). Each fixation's
        L (magno silhouette) ⊕ ab (parvo colour) is wave-reconstructed and feathered in at its position.
        Blurry + patchy — honest (wave recall = coverage, not a photo). PNG data-URL, or None until a scan."""
        import numpy as _np
        import io as _io, base64 as _b64
        from PIL import Image as _PImg
        fix = getattr(self, "_last_fixations", None)
        if not fix:
            return None
        H, W = out_hw
        # recall colour at the finer grid-6 chroma (VideoStream._chroma) — grid-2 parvo upsamples to monochrome
        cad = getattr(getattr(self, "_video_stream", None), "_chroma", None) or self._cortical_chromatic_adapter
        canvas = _np.zeros((H, W, 3)); wsum = _np.zeros((H, W, 1)) + 1e-6
        yy, xx = _np.mgrid[0:H, 0:W]
        fh, fw = int(H * 0.42), int(W * 0.42)
        for (gx, gy), crop in fix:
            crop = _np.asarray(crop, dtype=float)
            if crop.size == 0:
                continue
            gray = crop.mean(2) if crop.ndim == 3 else crop
            c = self._cortical_visual_adapter.encode_local(gray, grid=16)
            L = self._cortical_visual_adapter.reconstruct_silhouette(
                _np.concatenate([c.real, c.imag]), out_hw=(fh, fw))
            if L is None:
                continue
            patch = None
            if crop.ndim == 3:                       # colour each fixation from its own opponent chroma (wave)
                patch = cad.reconstruct_rgb(cad.encode_complex(crop), L)
            if patch is None:
                patch = _np.stack([L] * 3, axis=-1).astype("uint8")
            px, py = gx * W, gy * H                  # gaze position in mosaic coords
            y0 = int(_np.clip(py - fh // 2, 0, H - fh)); x0 = int(_np.clip(px - fw // 2, 0, W - fw))
            full = _np.zeros((H, W, 3)); full[y0:y0 + fh, x0:x0 + fw] = patch
            # TIGHT feather → tiles with SOFT seams (one image, the overlap is a soft border, not stacked exposures)
            feather = _np.exp(-(((yy - py) / (0.20 * H)) ** 2 + ((xx - px) / (0.20 * W)) ** 2))[..., None]
            canvas += full * feather; wsum += feather
        mosaic = _np.clip(canvas / wsum, 0, 255).astype("uint8")
        buf = _io.BytesIO()
        _PImg.fromarray(mosaic).save(buf, "PNG")
        return "data:image/png;base64," + _b64.b64encode(buf.getvalue()).decode()

    # ⊗ `semantic` и `nav` СНЯТЫ (08-27): их единственным потребителем был `_world_step` —
    #   учитель меток и подсказка навигатора кормили поле доступности, — а его больше нет. Это
    #   входы ЭТАЖЕЙ (распознавания и вождения), и вернутся они туда, где их спрашивают.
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
                         skip_recall=False, dt=0.18, parvo=False,
                         ui: bool = False, objects: bool = True,
                         # ⊙ ПЕРИФЕРИЯ приходит своей парой (кадр ⊕ свой закон) и НЕ подменяет
                         # острый кадр: у неё другая оптика, и смешивать их одним именем значило бы
                         # завести одно число свойством двух сенсоров.
                         frame_wide=None, wide_law=None) -> dict:
        """Streaming vision — one frame of a continuous video (webcam / clip) through the STATEFUL
        VideoStream: segment the moving object by temporal-activity (egomotion-compensated), track it
        as a riding attractor through view-changes.
        Holds the frame window + tracker + scene map ACROSS calls (unlike one-shot feed_image). Returns
        the per-frame trace. ⊙ ВИДЫ для UI идут только при `ui=True`, а РАЗБОР внутри них — только при
        `objects=True` (галочка зрителя): первое про вызывающего, второе про его выбор — см. ниже."""
        vs = getattr(self, "_video_stream", None)
        if vs is None:
            from process.video import VideoStream
            vs = self._video_stream = VideoStream(self)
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
        trace["stereo"] = getattr(vs, "_depth_map", None) is not None   # depth is live (ground-truth channel
        #                                                                 or a right-eye frame's disparity)
        trace["nearness"] = getattr(vs, "_last_nearness", 0.0)           # gaze depth vs scene — «близко впереди»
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
        # ⊙ Образец был рядом: `memory_thumbs` уже гейтились, потому что аудит нашёл, что они жгут
        # бюджет даже при выключенном отзыве. Здесь то же правило, распространённое на остальное.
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
            try:
                trace["describe"] = vs.describe_object()   # «какое оно» — the foveal object's spoken facets (что·цвет·поверхность)
                # ⊙ МЕТКА остаётся, ДЕРЕВО ушло: подпись на фовее — это единственное, что UI брал из
                # `hierarchy`, и берётся она у того же узнавателя напрямую, без разбора на части.
                trace["object_label"] = getattr(vs, "_last_label", None)   # ЧИТАЕТ, не считает
            except Exception:
                swallowed()
            try:                              # FOVEA (round, the focus) ⊕ peripheral movers (SEEN, drawn dim)
                import numpy as _np
                from PIL import Image as _PImg2
                fov = getattr(vs, "_last_fovea", None)
                if fov is not None:
                    trace["object_fovea"] = fov              # {cx, cy, r} norm — the bright round high-acuity focus
                    trace["object_bbox"] = [round(fov["cx"] - fov["r"], 3), round(fov["cy"] - fov["r"], 3),
                                            round(2 * fov["r"], 3), round(2 * fov["r"], 3)]   # label sits on the fovea
                masks = getattr(vs, "_last_masks", None) or []
                _msc = getattr(vs, "_scene", None)
                if masks:                                    # peripheral movement — a labeled map, all drawn dim
                    mw, mh = 48, 27
                    lblmap = _np.zeros((mh, mw), int)
                    # ⊙ ПОКАЗУ НУЖЕН СВОЙ РАЗМЕР, А НЕ ПОЛНЫЙ КАДР. Очертания живут на углах, и
                    # перевести их можно СРАЗУ в 48×27 тем же законом — вместо подъёма в 576×1024
                    # ради того, чтобы тут же ужать обратно.
                    from process.video import _mask_to_pixels as _m2p
                    _lwm = getattr(vs, "_depth_law", None) or {}
                    for i, m in enumerate(masks):
                        if _msc is not None and getattr(_msc, "th_y", None) is not None                                 and _np.shape(m) != (mh, mw):
                            small = _m2p(m, _lwm, _msc.th_y, _msc.th_x, (mh, mw))
                        else:
                            small = _np.asarray(_PImg2.fromarray((m * 255).astype("uint8")).resize((mw, mh), _PImg2.NEAREST)) > 127
                        lblmap[small] = i + 1
                    trace["object_mask"] = {"w": mw, "h": mh, "cells": lblmap.flatten().tolist(), "n": len(masks)}
                dm = getattr(vs, "_depth_map", None)          # DEPTH heatmap for the UI (stereo): near = hot, far = cool
                if dm is not None:
                    dw, dh = 48, 27
                    mx = float(dm.max()) or 1.0
                    dsmall = _np.asarray(_PImg2.fromarray((_np.clip(dm / mx, 0, 1) * 255).astype("uint8")).resize((dw, dh), _PImg2.BILINEAR))
                    trace["depth"] = {"w": dw, "h": dh, "cells": dsmall.flatten().tolist()}
                cohmap = vs.coherence_preview()               # MT motion-COHERENCE layer — bright on a motion-defined
                if cohmap is not None:                        # form (text-in-flicker) energy can't see; the reading view
                    cw, ch = 80, 45
                    csmall = _np.asarray(_PImg2.fromarray(cohmap).resize((cw, ch), _PImg2.BILINEAR))
                    summ = vs._coherence_summary()
                    trace["motion_coherence"] = {"w": cw, "h": ch, "cells": csmall.flatten().tolist(),
                                                 "present": bool(summ.get("present", False))}
                # READING — the directional read-map (letters bright) + the left-to-right saccade path over it.
                # Only present while a motion-defined TEXT is being read; the UI paints the letters and the fovea
                # sweeping them in reading order (rows top→bottom, columns left→right).
                rmap = getattr(vs, "_read_map", None)
                scan = getattr(vs, "_read_scan", None)
                if rmap is not None and scan:
                    rh0, rw0 = rmap.shape
                    rw, rh = 128, 72
                    rsmall = _np.asarray(_PImg2.fromarray((_np.clip(rmap, 0, 1) * 255).astype("uint8")).resize((rw, rh), _PImg2.BILINEAR))
                    path = [{"x": round(f["x"] / rw0, 3), "y": round(f["y"] / rh0, 3),
                             "r": round(f["r"] / rw0, 3), "row": int(f["row"])} for f in scan]
                    trace["reading"] = {"w": rw, "h": rh, "cells": rsmall.flatten().tolist(), "scan": path,
                                        "line": vs.read_line(),                    # recognised glyphs, «□» where unsure
                                        "teacher_w": round(float(getattr(vs, "_read_teacher_w", 1.0)), 2)}
            except Exception:
                swallowed()
        if skip_recall:                       # «строить образ» off — the thumbs/recon are a UI view too (a
            trace["memory_thumbs"] = []       # PNG + a reconstruct EVERY frame); the audit found they kept
        else:                                 # burning per-frame budget even with recall switched off.
            try:                              # VISUAL MEMORY — what the substrate holds of an object: the LIVE
                import io as _io, base64 as _b64                           # crisp view (in-view = real percept,
                from PIL import Image as _PImg                             # sharp & honest) ⊕ the WAVE RECALL it
                tk = getattr(vs, "_tracker", None)                         # actually carries (recon from the
                cur = getattr(vs, "_last_object_id", None)                 # belief feature — blurry, as memory
                retina = getattr(vs, "_retina", None)                      # is; #5). UI overlays crisp as a hack.

                def _png(arr):
                    buf = _io.BytesIO()
                    _PImg.fromarray(arr).save(buf, "PNG")
                    return "data:image/png;base64," + _b64.b64encode(buf.getvalue()).decode()

                thumbs = []
                if tk is not None:
                    protos = getattr(tk, "_protos", {})
                    for oid, th in list(getattr(tk, "_thumbs", {}).items())[-6:]:
                        entry = {"id": int(oid), "in_view": bool(oid == cur), "img": _png(th)}
                        feat_now = getattr(vs, "_last_feat", None) if oid == cur else None
                        src = feat_now if feat_now is not None else protos.get(oid)   # CURRENT foveal wave (sharp)
                        if retina is not None and src is not None and oid == cur:   # recon the SHOWN one only
                            recon = retina.reconstruct_silhouette(src)     # L — the magno silhouette (wave FORM), THIS
                            #                                                view not the riding-averaged proto (mush)
                            chroma = getattr(vs, "_last_chroma", None)     # a/b — the held opponent colour (wave)
                            chad = getattr(vs, "_chroma", None)
                            if recon is not None:                          # held образ = L⊕ab, BOTH from the wave —
                                rgb = (chad.reconstruct_rgb(chroma, recon)  # colour recalled from MEMORY, not a thumb
                                       if chad is not None and chroma is not None else None)
                                entry["recon"] = _png(rgb if rgb is not None else recon)
                            # INTERNAL EYE (top-down) — reconstruct from the HELD model (the riding
                            # prototype, an EMA over views), NOT this frame: it COMPLETES what the retina
                            # lacks (occlusion, periphery), so the substrate «sees» its held FORM, not the
                            # raw input (probe 2026-07-06: fills an occluded region 1.00 vs bottom-up 0.24).
                            # Cold (proto ≈ one view) → internal ≈ retina; warm → it DIVERGES, more complete
                            # — «вижу не сетчатку, а переделанную мозгом картину» (falsifiable maturation).
                            held = protos.get(oid)
                            if held is not None:
                                irec = retina.reconstruct_silhouette(held)
                                if irec is not None:
                                    irgb = (chad.reconstruct_rgb(chroma, irec)
                                            if chad is not None and chroma is not None else None)
                                    entry["internal"] = _png(irgb if irgb is not None else irec)
                        thumbs.append(entry)
                trace["memory_thumbs"] = thumbs
            except Exception:
                swallowed()
        if not skip_recall:               # «о чём думает» — the whole SCENE built from saccades (a mosaic of
            try:                          # fixation recons). Costly (grid-16 encode_local + reconstruct); a UI
                self._scene_mosaic_i = getattr(self, "_scene_mosaic_i", 0) + 1   # view, not perception — the user
                if self._scene_mosaic_i % 5 == 0 or not getattr(self, "_scene_mosaic_cache", None):   # can switch
                    self._scene_mosaic_cache = self._scene_mosaic()              # it off entirely for speed.
                trace["scene_recall"] = self._scene_mosaic_cache
            except Exception:
                swallowed()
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
        _fld3 = getattr(_vs3, "_last_field", None)
        # ⊗⊗⊗⊗ ГЕЙТ СТОЯЛ НА `phi`, КОТОРОЙ БОЛЬШЕ НЕТ, И МОЛЧА ВЫКЛЮЧАЛ ВЕСЬ ОРГАН. Носитель поля
        # стал комплексным (`psi`) 08-16, а эта строка продолжала спрашивать снесённую величину —
        # значит руль не получал `aim`, педаль не получала `pedal`, а `v_open` не доходил до
        # разведки. Мерено: сиды эталона совпали ЗНАК В ЗНАК до и после правки команды, потому что
        # команда до руля не доходила вовсе. Класс тот же, что ловили весь день: ПОТРЕБИТЕЛЬ
        # ПРОВЕРЯЕТ ВЕЛИЧИНУ, КОТОРОЙ НЕТ, и выключается без единого счётчика.
        if _fld3 is not None and getattr(_fld3, "psi", None) is not None:
            _vopen = float(getattr(_fld3, "v_open", 0.0) or 0.0)
            # ⊙⊙⊙ ВИГОР ОСТАЁТСЯ ТОНУСОМ, НО ПЕРЕСТАЁТ БЫТЬ ПОДПОРКОЙ. Доля окупившихся актов
            # (Niv, Shadmehr: движения энергичны там, где среда платит) — величина честная и
            # мерена (07-28: город −0.022 против кольца +0.045, падает ПЕРЕД аварией). Но
            # полом педали она стояла лишь потому, что «насколько быстро» не говорил больше
            # никто; теперь говорит физика прибытия, и вигор снят с газа. Публикуется как
            # тонус — его читают приборы и он ждёт своего настоящего потребителя.
            _pf = 0.0
            _vh = getattr(self, "_vigor_hist", None)
            if _vh is not None and len(_vh) >= _VIGOR_MIN:
                _rp = [e.outcome_rpe for e in _vh if e.outcome_rpe is not None]
                _pf = float(_np.mean(_np.fromiter(_rp, float) >= 0.0)) if _rp else 0.0
            # ⊗ ТА ЖЕ величина публиковалась ДВАЖДЫ: `_motor_vigor` не читал никто,
            # `_pace_floor` читают пробы. Два имени одного числа — способ разойтись молча.
            self._pace_floor = _pf   # ⊙окно: пол темпа; читает `drive_reference_probe`
            # ⊙⊙ АКТ = НАМЕРЕНИЕ ⊕ РАЗВЕДКА ВОКРУГ НЕГО, и открытость разведки — это `v_open`
            # (Игорь 08-05: «v_open может управлять тем, насколько открыто действие в моторном
            # слоте»). Гибсоновски это и есть аффорданс: среда не диктует команду, она задаёт,
            # НАСКОЛЬКО ВОЛЕН акт. Тесно — щупать нечем и незачем; просторно — форай широкий.
            # Разведка остаётся собственным блужданием тела (`_motor_throttle`), но теперь она
            # ходит ВОКРУГ намерения, а не вместо него.
            # ⚠ Форма ровно та же, что у РУЛЯ строкой ниже (`steer + 0.55·escape_dir`):
            # собственное блуждание тела ⊕ то, что говорит поле. Прежде педаль была
            # исключением — у неё поле стояло не слагаемым, а ПОТОЛКОМ.
            _want = float(getattr(_fld3, "pedal", 0.0) or 0.0)
            _open = float(_np.clip(_vopen, 0.0, 1.0))
            throttle = float(_np.clip(_want + _open * throttle, -1.0, 1.0))
            # ⊙⊙⊙⊙ И РУЛЬ ТЕПЕРЬ ТОЙ ЖЕ ФОРМЫ — НАМЕРЕНИЕ ⊕ РАЗВЕДКА ВОКРУГ НЕГО. До 08-13 он был
            # ЧИСТЫМ БЛУЖДАНИЕМ (`steer·0.40 + N(0, 0.024)`), без единого входа: субстрат не рулил
            # вовсе, а в полосе держался тем, что колесо у мира само выпрямляется, и на 1 м/с снос
            # не успевал накопиться. Стоило снять ограничитель скорости — и он уехал с дороги.
            # ⊙ Читается КАРТА, а не готовый снос: `aim` есть тангенс курса на центр свободного
            # пролёта — свойство ПРОХОДИМОСТИ. Прежний вход (`escape_dir`) был боковым сносом
            # СПУСКА, дрожал сильнее своего уровня и потому оборван замером; это ровно та замена,
            # которую тот же комментарий и заказывал.
            # ⚠ Ни одного подобранного коэффициента: `aim` безразмерен и физичен, разведка входит
            # с той же открытостью `v_open`, что и у педали. Появится подгонка — значит форма не та.
            steer = float(_np.clip(float(getattr(_fld3, "aim", 0.0) or 0.0) + _open * steer,
                                   -1.0, 1.0))
            # ⊙ ПОЛЕ НЕ РУЛИТ. Оно строится и даёт КАРТУ МЕСТНОСТИ; чем течь по карте — работа
            # другого органа. Прямой вход поля в руль был ПРИЧИНОЙ ударов (зажим: удары 5.3 → 0.0,
            # скорость ×2) и снят. ⚠ Долг назван, а не закрыт: полосу поле держало ЛУЧШЕ
            # (|car_x| 0.125 против 0.208), и орган, читающий карту, ещё не построен.
        _look = 0.0
        _lw3 = getattr(_vs3, "_depth_law", None)
        if _lw3:
            _vms = (float(getattr(getattr(_vs3, "body", None), "pace", 0.0) or 0.0)
                    * float(_lw3["v_design"]) * float(_lw3["eye_h"]))
            if _vms > 0.0:
                _fov3 = float(_lw3["fov_deg"])
                _tau3 = max(float(getattr(self, "_tau_act", 0.0) or 0.0), 1e-3)
                _om3 = float(getattr(self, "_lived_turn", 0.0) or 0.0) / _vms
                _look = float(_np.clip(_np.degrees(_om3 * _tau3), -0.5 * _fov3, 0.5 * _fov3))
        # ⊙ СОСТОЯНИЯ ПОВОРОТА ГОЛОВЫ ЗДЕСЬ НЕТ: упреждение считается заново каждый тик и на прямой
        # равно нулю само. Позу объявляет закон (`heading_frac`) — второго имени у величины не заводим.
        from process.body import BODY_HALF_M as _BH4
        _sway = _sway_frac = _look_frac = 0.0
        if _lw3 and _vms > 0.0:
            from process.body import sway_amplitude as _swamp
            _amp4 = _swamp(_vms)             # размах = база глаз, мерено развёрткой
            if self._head_flip:              # опора параллакса сменилась — голова идёт на другую сторону
                self._head_side = -int(self._head_side or 1)
                self._head_flip = False
            _sway = float(_amp4 * self._head_side)
            _sway_frac = _sway / _BH4                    # безразмерно СВОИМ пределом — габаритом
            _look_frac = _look / max(0.5 * float(_fov3), 1e-6)      # …и половиной поля зрения
        # ⊙ БАЗА — ЭФФЕРЕНТНАЯ КОПИЯ, а не измерение по картинке: команда известна ДО кадра и без
        # ошибки измерения. Тем же сигналом у Nawrot 2003 разрешается и ЗНАК глубины.
        self._head_sway = _sway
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
        self._feel_act(steer=steer, throttle=throttle, gaze=_look_frac, sway=_sway_frac)
        trace["motor"] = {"steer": round(steer, 3), "throttle": round(throttle, 3),
                          "look": round(_look, 3), "sway": round(_sway, 4)}
        # ⊗ It is no longer STORED. Nothing reads driving out of the log any more — the two
        # remaining readers (`_check_prospective_outcome_rpe`, `_ahead_outcome_bias`) both
        # exclude "drive" explicitly, and the policy that did read it is gone. With it goes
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
    _ROUTE_TURN_K = 2.0          # _GATE_K — «same shape the vision episodes use» (affordance_field)
    _ROUTE_SAME_BAR = 0.88       # «been here» = a NEAR-EXACT turn-context, not merely the closest one. The
    #                              organ's own recognise bar (_LONE_BAR 0.5 / MAD) is too loose for a place:
    #                              a context differing by ONE turn's SIDE still scores ~0.33 here (well below),
    #                              but the same context under steer noise stays ~0.97 — so this bar keeps a
    #                              revisit recognised while a genuinely different turn-sequence plants anew.
    #                              (Too loose → «first word ate the world»; too tight → a place per lap.)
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
        # ⊙⊙ ВЫХОД ЗДЕСЬ — ДВА σ, по трети кадра каждое. Разброс яркости в трети верхней половины
        # не становится вернее от шестнадцатикратной выборки: величина сводит СОТНИ ТЫСЯЧ отсчётов
        # к одному числу. ⇒ читается ПОЛЕ. (Плотность источника сюда доходила только ценой.)
        from adapters.phase_visual import look as _lookp
        from process.video import _grey as _gr2
        _lk = _lookp(arr)
        f = _np.asarray(_lk.field, dtype=float)
        if f.ndim != 3 or f.shape[2] < 3:
            return None
        f = f / 255.0 if float(f.max()) > 1.5 else f
        H, W = f.shape[:2]
        top = _gr2(f[: max(1, H // 2)])                          # sky + buildings live up here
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
        the wheel (predict-first, as vision's expectation aims the gaze). The whole VisionConcepts engine is
        reused (attractor · followed_by · route · persistence); this is only the wiring. `cue` = the
        constellation averaged over the turn (None if the eye was cold → turn-only, chunk 1)."""
        import numpy as _np
        from core.vision_concepts import VisionConcepts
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
        if self._route_places is None:
            self._route_places = VisionConcepts(n_units=64, seed=29)
        feat = self._route_context_feature()
        place, score = self._route_places.recognize(feat)        # been here? (phase resonance, substrate-relative)
        predicted = self._route_expect
        # EXPOSURE-adaptive bar — a well-travelled junction is a DEEPER attractor, so a near miss folds
        # back INTO it instead of spawning a phantom duplicate (constellation noise otherwise splits one
        # junction into several, and the phantoms muddy the prediction). A strong place loosens its bar
        # toward the chunk-2 floor; an unknown one keeps the strict near-exact bar. No pruning pass — the
        # graph cleans itself as it is re-driven, the way a rehearsed memory stops fragmenting.
        bar = self._ROUTE_SAME_BAR
        if place is not None:
            bar -= min(0.15, 0.015 * int(self._route_places.concepts().get(place, 0)))
        is_new = place is None or float(score) < bar
        if is_new:                                               # not a near-exact context → a NEW place
            place = f"route#{len(self._route_places.concepts())}"
            self._route_place_meta[place] = {                    # its deictic marks — how to REFER to it wordlessly
                "side": float(side), "sharp": float(mag),
                "left": (float(cue[0]) if cue is not None else None),
                "right": (float(cue[1]) if cue is not None else None)}
        self._route_places.learn(feat, place)                    # plant / sharpen the place attractor
        if self._route_prev_place and self._route_prev_place != place:
            self._route_places.learn_transition(self._route_prev_place, place)   # the ROUTE edge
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
        nxt, conf = self._route_places.next_after(place)
        self._route_prev_place = place
        self._route_expect = nxt
        if predicted is not None:                                # I held an expectation — did the route hold?
            try:
                self._emit_event("route", {
                    "place": place, "desc": self._describe_route_place(place),   # refer to it without a word
                    "expected": predicted, "hit": bool(predicted == place),
                    "next": nxt, "next_desc": (self._describe_route_place(nxt) if nxt else None),  # «жду … впереди»
                    "conf": round(float(conf), 3), "fam": round(float(self._route_familiarity), 3),
                    "known": len(self._route_places.concepts())})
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

