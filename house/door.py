"""Дверь чувств: рождение органов, поток кадров, единственный вход пикселей, аппрайзал входа — один на речь, звук
и кадр."""
from __future__ import annotations


class SensorsMixin:
    # органы — по экземпляру на дом; ухо рождается в `Runtime.__init__`, остальные — в `_birth_organs`
    ear = None
    vision = None
    place = None
    thing = None
    gaze = None
    wheel = None
    vestibular = None
    acts = None
    mouth = None
    # умолчания только None и False — изменяемое делили бы все экземпляры
    _video_stream = None
    _cerebellum = None
    _parvo_owns_scan = False         # взгляд и шаг мира у парво-потока, тонкий тик — тело и руль
    _core = None

    def _birth_organs(self) -> None:
        """`_core` — один RLock ядра и гиппокампа (их пишут несколько потоков); сессия записи держит его целиком, рот и
        учитель уха зовутся вне его."""
        import threading
        self._core = threading.RLock()
        from body.acts import Acts
        from vision.gaze import Gaze
        from memory.places import PlaceFloor
        from memory.things import ThingFloor
        from body.vestibular import Vestibular
        from vision.look import Vision
        from body.reflexes import Wheel
        self.vision = Vision(self)
        self.place = PlaceFloor(self)
        self.thing = ThingFloor(self)
        self.gaze = Gaze(self)
        self.wheel = Wheel(self)
        self.vestibular = Vestibular(self)
        self.acts = Acts(self)
        from speech.mouth import Release
        self.mouth = Release()

    def _stream(self):
        vs = self._video_stream
        if vs is None:
            from house.frame import Stream
            vs = self._video_stream = Stream(self)
            if self._cerebellum is None:
                from body.cerebellum import Cerebellum
                self._cerebellum = Cerebellum()
        return vs

    def feed_video_frame(self, frame, frame_right=None, depth_law=None, crashed=False, crash_speed=0.0,
                         dt=0.18, parvo=False, label=None, below=False) -> dict:
        """One frame → per-frame trace; the wheel lives the frame first and, unless `parvo`, acts on the trace.
        `label` — слово учителя; `below` — боль снизу (колёса о край земли), не удар о тело.
        `scripts/_tracts.py` passes only the keywords named here: a renamed parameter silently drops out."""
        vs = self._stream()
        self.wheel.live_frame(crashed, crash_speed, depth_law, dt, parvo, below)
        trace = vs.feed_frame(frame, frame_right=frame_right,
                              depth_law=depth_law, dt=dt, parvo=parvo, label=label)
        if not parvo:
            self.wheel._motor_emit(trace, depth_law)
        return trace

    # ── Appraisal of input ──

    def _appraise_and_apply(self, surprise: float, novelty: float = 0.0, novelty_optimum: float = 1.0) -> dict:
        """Appraisal under the core lock (chem/appraisal.py), `surprise` clamped to [0, 1]: surprise → NE ⊕ ACh;
        novelty → DA by information gain, not raw novelty. → components."""
        with self._core:
            return self._appraise(surprise, novelty, novelty_optimum)

    def _appraise(self, surprise: float, novelty: float, novelty_optimum: float) -> dict:
        from chem.appraisal import AROUSAL_NE, NOVELTY_DA, arouse, information_gain
        from chem.state import CHEM_AXES, nudge
        st = self.loop.state
        post = self.substrate.posteriors
        s = max(0.0, min(1.0, float(surprise)))
        # из ряда вон над прожитым (одна ось речи, кадра, звука): залп NE и впитывание постериорами — их единственный
        #   учитель; тоническое возбуждение ниже — на всякий вход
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

    # ── что делает сам дом ── (пробросов в органы нет: органы зовут по имени — `rt.vision`, `rt.place`, …)

    def sleep_wave_organs(self) -> dict:
        """Ночь мест и вещей → {орган: {pruned, left}}."""
        out = self.place.sleep_places()
        out.update(self.thing.sleep_things())
        return out
