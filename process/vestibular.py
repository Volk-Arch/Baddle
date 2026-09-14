"""СВОЁ ТЕЛО — НАГРУЗКА, ПОЛ И ГУЛ СВОЕГО МОТОРА.

⊙ Перенесено из `api/runtime_sensors` как есть. Орган держит СВОЁ: медленные шкалы покоя граней
дискомфорта (у каждой грани своя — единицы разные) и заранее посчитанную карту «скорость → фазы
своего гула». Наружу отдаёт три вещи: тонус (`_feel`, `_feel_load`), направление тяги в поле
(`_feel_gravity` → вестибулярный слот коры) и слышимую скорость (`hear_self_motion`).
"""
from __future__ import annotations

# ENGINE-SOUND (auditory speed proprioception) — the car's own engine heard faintly into the
# phonemic slot. The cochlear response to a STEADY tone is a fixed transfer of its frequency
# content, so the whole speed→phases map is precomputed ONCE over these bins and looked up — no
# per-tick synth+FFT on the drive's hot thick tick.
_ENGINE_BINS = 16
_ENGINE_GAIN = 0.12   # how faintly the hum drives the phonemic slot — an engine you stop
#                       noticing. Low r = weak resonator drive AND weak Hebbian imprint (§step),
#                       so a steady note never dominates the cortical field nor spikes it into
#                       deliberate thought; speed still binds, just slowly (habituated ambient).


class Vestibular:
    """Тело, каким его чувствует сам субстрат: перегрузка гранями, пол направлением, скорость звуком."""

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

    # Discomfort organ — one TONIC vector, many grains (Igor 2026-07-22). Each source keeps its own
    # SLOW gomeostatic rest-scale: units differ (G in world-u, pressure ∈[0,1], nearness in depth-
    # spreads), so «избыток» is judged per-source against the body's typical load there — not
    # absolutely, and not against a fast window that would habituate a sustained load away in seconds.
    _DISC_ADAPT = 0.003      # per-source rest-scale adaptation per loaded frame — minutes, not seconds

    def __init__(self, rt):
        self.rt = rt
        self._disc_scales: dict = {}     # шкалы покоя граней дискомфорта — первая проба грани и есть её шкала
        self._engine_phase_table = None  # гул мотора по скорости (`_engine_table`)
        self._engine_fracs = None
        self._engine_hum_on = False      # гул мотора сейчас в фонемном слоте (`hear_self_motion`)

    # ── auditory speed proprioception — the engine the car hears itself make ──
    def _engine_table(self) -> "np.ndarray":
        """speed_frac → the phonemic cochlear phases of my engine at that pace, precomputed once
        (16 bins). Built lazily on the first drive tick so an idle server pays nothing."""
        import numpy as _np
        tbl = self._engine_phase_table
        if tbl is not None:
            return tbl
        engine_tone = _engine_tone
        ad = self.rt._cortical_audio_adapter
        start, end = self.rt.CORTICAL_PHONEMIC_SLOTS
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
        start, end = self.rt.CORTICAL_PHONEMIC_SLOTS
        try:
            audio_recent = (self.rt.loop.ts - self.rt._last_audio_ts) < self.rt._audio_active_window_s
        except Exception:
            audio_recent = False
        if audio_recent:
            self.release_self_motion()                 # a real sound owns the ear — hand it back
            return
        tbl = self._engine_table()
        i = int(_np.argmin(_np.abs(self._engine_fracs - float(_np.clip(speed_frac, 0.05, 1.0)))))
        self.rt._set_cortical_input_slot(start, end, phases=tbl[i],
                                         gain=_np.full(end - start, _ENGINE_GAIN))
        self._engine_hum_on = True

    def release_self_motion(self) -> None:
        """Drive over (or a voice took the ear) — restore the phonemic slot to full gain so a
        later voice isn't left faint by the hum's lingering low drive. Idempotent."""
        if self._engine_hum_on:
            start, end = self.rt.CORTICAL_PHONEMIC_SLOTS
            self.rt._cortical_gain[start:end] = 1.0
            self._engine_hum_on = False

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
        _elev = float(self.rt._motor_acts["gaze_y"]) * _half
        ph, gn = _vest(pitch=float(pitch), roll=float(roll), elev=_elev,
                       accel_fwd=float(g_lon), accel_lat=float(g_lat), turn=float(yaw_rate))
        self.rt._set_cortical_input_slot(*self.rt.CORTICAL_VESTIBULAR_SLOTS, ph, gain=gn)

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
        self.rt.loop._disc_sources[source] = float(min(1.0, max(0.0, (raw - scale) / scale)))   # excess over the typical ride ∈ [0,1]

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
        srcs = self.rt.loop._disc_sources or {}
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
