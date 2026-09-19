"""Дверь чувств одного дома (`SensorsMixin`): рождение органов, поток кадров и единственный вход пикселей
(`feed_video_frame`), аппрайзал входа — один на речь, звук и кадр. Зрение — орган `process/vision` (`rt.vision`),
остальные органы — `process/` (ухо · место · вещь · взгляд · руль · эпизоды · вестибуляр)."""
from __future__ import annotations

# реэкспорт: пробы, собирающие глаз без рантайма, берут ширину и сид поля гиппокампа отсюда
from process.place_floor import _SCENE_SEED, _SCENE_UNITS  # noqa: F401


class SensorsMixin:
    # органы — по экземпляру на дом; ухо рождается в `Runtime.__init__`, остальные — в `_birth_organs`
    ear = None                       # слух, голос, книга (`process.ear.Ear`)
    vision = None                    # зрение: кадр, стоячее поле, шаг мира, два пути мига (`process.vision.Vision`)
    place = None                     # этаж места (`process.place_floor.PlaceFloor`)
    thing = None                     # этаж вещи (`process.thing_floor.ThingFloor`)
    gaze = None                      # ожидание и тяга взгляда (`process.gaze.Gaze`)
    wheel = None                     # тело за рулём (`process.wheel.Wheel`)
    episodes = None                  # место ⊗ вещь в гиппокамп (`process.episodes.Episodes`)
    vestibular = None                # своё тело: нагрузка гранями (`process.vestibular.Vestibular`)
    # следы, рождающиеся первым кадром. Умолчания класса, а не конструктора: методы зовут и пробы на голом стубе
    # (`_Eye`). Только None и False — изменяемое умолчание класса делили бы все экземпляры
    _video_stream = None             # живой поток кадров — рождается первым кадром (`_stream`)
    _cerebellum = None               # ожидаемое чувство своего акта против прожитого (`process.cerebellum`); рождается с потоком
    road = None                      # дорога как вид: прожитая раскладка поверхностей ⊕ чувство курса (`process.road_view`); рождается с потоком
    _crashed_now = False             # удар на этом тонком тике
    _parvo_owns_scan = False         # живой мир: взгляд и шаг мира у парво-потока, тонкий тик — тело и руль (`FreeRun`)
    _core = None                     # замок общего ядра и гиппокампа — рождается с органами (`_birth_organs`)

    def _birth_organs(self) -> None:
        """Органы зрения и тела — по одному на дом; зовут `Runtime.__init__` и пробы на стубе `_Eye`.
        `_core` — один замок (RLock) общего ядра и гиппокампа: их пишут миг мысли, узнавание, чтение речи, голос и
        ухо из своих потоков. Сессия записи держит замок целиком; рот и учитель уха зовутся вне его."""
        import threading
        self._core = threading.RLock()
        from process.episodes import Episodes
        from process.gaze import Gaze
        from process.place_floor import PlaceFloor
        from process.thing_floor import ThingFloor
        from process.vestibular import Vestibular
        from process.vision import Vision
        from process.wheel import Wheel
        self.vision = Vision(self)
        self.place = PlaceFloor(self)
        self.thing = ThingFloor(self)
        self.gaze = Gaze(self)
        self.wheel = Wheel(self)
        self.episodes = Episodes(self)
        self.vestibular = Vestibular(self)

    def _stream(self):
        """Поток мигов — один на дом (`process.stream.Stream`), заводится первым кадром."""
        vs = self._video_stream
        if vs is None:
            from process.stream import Stream
            vs = self._video_stream = Stream(self)
            if self._cerebellum is None:                    # орган рождается вместе с телом — одно место рождения
                from process.cerebellum import Cerebellum
                self._cerebellum = Cerebellum()
            if self.road is None:
                from process.road_view import RoadView
                self.road = RoadView()
        return vs

    def feed_video_frame(self, frame, frame_right=None, depth_law=None, crashed=False, crash_speed=0.0,
                         dt=0.18, parvo=False, label=None,
                         # периферия — своя пара (кадр ⊕ свой закон), не подменяет острый кадр: у неё другая оптика
                         frame_wide=None) -> dict:
        """Streaming vision — one frame of a continuous video through the stateful `Stream` (the only way pixels
        enter). The wheel lives the frame first and, unless parvo, acts on the trace. `label` — слово учителя об
        этом миге («это кошка»): оно цепляется к тому, что осело, и дальше идёт одним путём.
        Returns the per-frame trace. `scripts/_tracts.py` passes only the keywords this signature names
        (`inspect.signature`): a renamed parameter silently drops out of its calls."""
        vs = self._stream()
        # чем кадр прожит телом за рулём — у руля (`Wheel.live_frame`): исход прошлого акта, удар, нагрузка,
        # пара «руль → поворот» мозжечку
        self.wheel.live_frame(crashed, crash_speed, depth_law, dt, parvo)
        # тело едет в `depth_law` рядом с позой глаза (перегрузка, рыскание): это факты этого мига, отдельных
        # доводов у них нет
        trace = vs.feed_frame(frame, frame_right=frame_right,
                              depth_law=depth_law, dt=dt, parvo=parvo,
                              frame_wide=frame_wide, label=label)
        if trace["thin"]:                 # тонкий ход: без показа — сразу к рулю и наружу;
            self.wheel._motor_emit(trace)       # толстый ли тик, знает тракт, а не зовущий, —
            return trace                  # он и говорит в следе
        if parvo:                         # parvo publishes held perception and leaves: no UI payload
            return trace                  # (FreeRun drops the trace), no motor — the wheel is thin's organ
        self.wheel._motor_emit(trace)
        return trace

    # ── Appraisal of input ──

    def _appraise_and_apply(self, surprise: float, novelty: float = 0.0, novelty_optimum: float = 1.0) -> dict:
        """Directional appraisal of an input, applied to chem under the core lock; `surprise` is clamped to [0, 1].

        Arousal: surprise → NE + ACh (Yu-Dayan). Information gain: novelty weighted by reducible uncertainty (Wundt
        curve, peak at `novelty_optimum`) → DA; noise and the alien don't pay. Returns the components. See
        core/appraisal.py."""
        with self._core:                           # химию и постериоры пишет и миг мысли
            return self._appraise(surprise, novelty, novelty_optimum)

    def _appraise(self, surprise: float, novelty: float, novelty_optimum: float) -> dict:
        from core.appraisal import AROUSAL_NE, NOVELTY_DA, arouse, information_gain
        from core.state_vector import CHEM_AXES, nudge
        st = self.loop.state
        post = self.substrate.posteriors
        s = max(0.0, min(1.0, float(surprise)))
        # из ряда вон над прожитой неожиданностью входов (одна ось для речи, кадра и звука): фазический залп NE и
        # впитывание постериорами химии промаха — единственный учитель банков ядер. Тоническое возбуждение ниже — на
        # всякий вход, в меру удивления
        if self._surprise_lived.out_of_ordinary(s):
            nudge(st.chem, 2, AROUSAL_NE * s)
            for i, axis in enumerate(CHEM_AXES):
                post[axis].absorb(float(st.chem[i]))
        self._n_inputs += 1
        self._surprise_lived.add(s, self._n_inputs)       # единица прожитого входов — сами входы
        ne, _ach = arouse(st.chem, s)
        # DA ← information gain, not raw novelty
        gain = information_gain(novelty, novelty_optimum)
        da = NOVELTY_DA * gain
        nudge(st.chem, 0, da)
        return {
            "arousal": round(float(ne), 4),
            "novelty": round(float(novelty), 4),
            "info_gain": round(float(gain), 4),
            "da_novelty": round(float(da), 4),
        }

    # ── ЧТО ДЕЛАЕТ САМ ДОМ ───────────────────────────────────────────────────────────────────
    # Пробросов в органы здесь нет: у каждого органа своё имя, и зовут его по имени (`rt.vision`, `rt.place`,
    # `rt.thing`, `rt.gaze`, `rt.ear`, `rt.episodes`, `rt.vestibular`). Дому остаётся то, что принадлежит дому.

    def sleep_wave_organs(self) -> dict:
        """Ночь для мест и вещей — каждый орган спит своим законом (`PlaceFloor.sleep_places`,
        `ThingFloor.sleep_things`); ответ один: {орган: {pruned, left}}."""
        out = self.place.sleep_places()
        out.update(self.thing.sleep_things())
        return out

    # ── единица пути тела, которой мерит место ──
    def _source_eye_h(self) -> float:
        """Высота глаза источника — единица пути тела (закон источника, приезжает с кадром); ею этаж места мерит
        свой файл и рождение ямы. Спрашивается у принимающего кадры, а не читается из чужого потока."""
        return float(self._video_stream._depth_law["eye_h"])
