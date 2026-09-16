"""Вход глаза и два пути мига (`SensorsMixin`): кадр раскладывается один раз, стоячее поле шагает ходом мира,
быстрый путь смотрит (`look_moment`), медленный узнаёт (`recognise_moment`). Органы живут в `process/` (ухо · место ·
вещь · взгляд · руль · эпизоды · вестибуляр); здесь их фасады и аппрайзал входа."""
from __future__ import annotations
from utils.swallow import swallowed

# реэкспорт: пробы, собирающие глаз без рантайма, берут ширину и сид поля гиппокампа отсюда
from process.place_floor import _SCENE_SEED, _SCENE_UNITS  # noqa: F401


class SensorsMixin:
    # органы — по экземпляру на дом; ухо рождается в `Runtime.__init__`, остальные — в `_birth_organs`
    ear = None                       # слух, голос, книга (`process.ear.Ear`)
    place = None                     # этаж места (`process.place_floor.PlaceFloor`)
    thing = None                     # этаж вещи (`process.thing_floor.ThingFloor`)
    gaze = None                      # ожидание и тяга взгляда (`process.gaze.Gaze`)
    wheel = None                     # тело за рулём (`process.wheel.Wheel`)
    episodes = None                  # место ⊗ вещь в гиппокамп (`process.episodes.Episodes`)
    vestibular = None                # своё тело: нагрузка гранями (`process.vestibular.Vestibular`)
    # следы, рождающиеся первым кадром. Умолчания класса, а не конструктора: методы зовут и пробы на голом стубе
    # (`_Eye`). Только None и False — изменяемое умолчание класса делили бы все экземпляры
    _inner_eye = None                # стоячее поле (`_inner_field`)
    _video_stream = None             # живой поток кадров — рождается первым кадром (`_stream`)
    _cerebellum = None                 # ожидаемое чувство своего акта против прожитого (`process.cerebellum`); рождается с потоком
    _crashed_now = False               # удар на этом тонком тике
    _inner_frame = None
    _inner_world = None              # прожитое последнего шага мира: shift · surprise · explained · act_residual · advance · free
    _world_event = False             # событие мира на последнем шаге — неожиданность из ряда вон над своей историей
    _world_appraised = None
    _seen_surprise_hist = None
    _seen_charge_hist = None
    _eye_frame_memo = None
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
        from process.wheel import Wheel
        self.place = PlaceFloor(self)
        self.thing = ThingFloor(self)
        self.gaze = Gaze(self)
        self.wheel = Wheel(self)
        self.episodes = Episodes(self)
        self.vestibular = Vestibular(self)

    def _eye_frame(self, image, right=None, wide=None):
        """Кадр раскладывается и прямой взгляд снимается один раз на кадр → (arr, frames, взгляд); память — по
        тождеству кадров. Прямой взгляд — предсаккадная периферия: ландшафт саккадного поля и грубая ступень сведения."""
        import numpy as _np
        from adapters.eye import default_eye
        # спрошенный без пары берёт снятый с парой: моды левого глаза от пары не зависят, только биение;
        # обратное неверно — без пары биения взять негде
        _memo = self._eye_frame_memo
        if (_memo is not None and _memo[0] is image and (right is None or _memo[3] is right)
                and (wide is None or _memo[5] is wide)):
            return _memo[1], _memo[2], _memo[4]
        # глаз читает источник как есть: сетка размечена в углах (`docs/eye.md` §4), широкий кадр — та же сетка
        arr = _np.asarray(image)
        fr = default_eye().frames(arr, None if right is None else _np.asarray(right),
                                  wide=None if wide is None else _np.asarray(wide))
        pre = default_eye().look(fr)
        self._eye_frame_memo = (image, arr, fr, right, pre, wide)
        return arr, fr, pre

    def _inner_field(self):
        """Стоячее поле — одно на дом, в системе головы (`adapters/inner_eye`)."""
        _inner = self._inner_eye
        if _inner is None:
            from adapters.inner_eye import InnerEye
            _inner = self._inner_eye = InnerEye()
        return _inner

    def _world_step(self, fr, pre, body=None, at=None) -> dict:
        """Шаг мира — раз на кадр (узнаётся по разложению `fr`): стоячее поле переносится ходом мира и впитывает
        прямой взгляд. `body` (`process.body.Body`): его каналы (`Body.take`: поворот ⊕ тангаж) — поворот головы
        за кадр (рад), приор чтения хода: от своего поворота поле не пугается; охват тела за кадр (`V_REACH_MS`, разносы глаз) — диапазон ландшафта хода;
        прочитанный ход судит мозжечок, и тело делает шаг пути — здесь и больше нигде (спидометра и компаса у тела
        нет). `at` — время мира кадра: на нём тело отдаёт интегралы (одни часы с глазом); None — всё накопленное
        (запись, камера). Наружу — прожитое кадра: shift · surprise · explained · act_residual · advance · free
        (м, nan без тела)."""
        if self._inner_frame is fr:
            return self._inner_world
        reach = took = lane = turn = None
        if body is not None:
            # одно чтение интегралов тела на шаг, на кадре глаза: поворот — приор поля, время — масштаб хода и шаг
            # пути; доложенное каналами, пока шаг идёт, достанется следующему
            body.take_fix()                    # поправки позы от узнанного места — хозяин тела вносит их здесь
            took = body.take(at)
            turn = took[:2]
            if float(body.baseline) > 0.0:
                from process.body import V_REACH_MS
                reach = V_REACH_MS * took[2] / float(body.baseline)   # сколько тело способно пройти за этот шаг
                lane = self._source_eye_h() / float(body.baseline)    # полоса тела — его же единица пути, разносов глаз
        w = self._inner_field().step(pre, turn=turn, reach=reach, lane=lane)
        self._inner_frame = fr
        # свободная дальность — наружу в метрах: разносы глаз переводит тело (`baseline`), как и ход
        free = float(w["free"])
        self._inner_world = {"shift": (float(w["shift"][0]), float(w["shift"][1])),
                             "surprise": float(w["surprise"]), "explained": float(w["explained"]),
                             "act_residual": w["act_residual"], "advance": w["advance"],
                             "free": (free * float(body.baseline) if body is not None and free == free else float("nan"))}
        if body is not None:
            adv = w.get("advance")
            if body.v == body.v and (float(w["surprise"]) >= 1.0 or self._crashed_now):
                body.v = 0.0                       # разрыв мира и удар гасят известную скорость; неизвестную (nan: рождение,
                #                                    сон) не обнуляют — ноль заставил бы мозжечок отвергать глаз
            elif adv is not None and adv == adv and took[2] > 0.0 and float(body.baseline) > 0.0:
                # мозжечок (`process.cerebellum`): скорость по отолитам — ожидание, ход глаза (м/с) — притязание;
                # невязка шире прожитой — ложь глаза, и скорость остаётся за отолитами; глаз, отвергаемый подряд,
                # всё же задаёт её (векция)
                body.v = self._cerebellum.speed(float(body.v), float(adv) * float(body.baseline) / took[2], self._crashed_now)
            body.advance(took[0], took[2])
        # событие кадра — неожиданность шага мира «из ряда вон» над нормой своего потока (`Lived`, бар не ниже 0.1);
        # смотреть ≠ запоминать
        from core.primitives import Lived
        hist = self._seen_surprise_hist
        if hist is None:
            hist = self._seen_surprise_hist = Lived(120, 30, 2.0 * 1.4826, robust=True)
        # норма робастна (медиана ⊕ 2·1.4826·MAD): кадр-разрыв в окне иначе поднимает бар и глушит события на всё окно
        bar = max(0.1, hist.width()) if hist.lived else 0.1
        sp = float(self._inner_world["surprise"])
        norm = hist.lived                           # пока нормы нет, «из ряда вон» сказать не о чем
        hist.add(sp)
        # два вопроса — два имени: событие мира кончает место; памятный кадр (событие ⊕ заряд разбора,
        # `_appraise_frame`) кладёт эпизод — место не кончается от того, что тело взволновалось
        self._world_event = bool(norm and sp > bar)
        self._frame_memorable = self._world_event
        t = self.thing._things                # объектные файлы едут с миром и гаснут его остатком
        if t is not None:
            # …кроме того, за которым следил взгляд потока (`Stream._select_gaze` держит его яму)
            t.step(self._inner_field().shift_at, self._inner_field().unexplained_at,
                   attended=self._gaze_hold["well"])
        return self._inner_world

    def _visual_features(self, image, gaze=(0.0, 0.0), right=None, wide=None) -> dict:
        """One fixation at `gaze` (fractions of the half-frame) → {verge, sight, world, envelope}."""
        import numpy as _np
        # размер выхода не зависит от плотности источника: сетчатка размечена в углах; на грубом источнике клетки
        # зажимаются в `_SIGMA_MIN`, и `indep` сам снимает им вес
        from adapters.eye import default_eye, gaze_px
        # кадр раскладывается один раз, от взгляда зависит только сетка
        arr, _fr, _pre = self._eye_frame(image, right, wide)
        # фовеация — взгляд, а не вырезка (кроп менял бы угловой размер вещи): `gaze` в долях полукадра, разрешение
        # туда даёт сама сетчатка. Фиксация — один акт: глаз поворачивается и сводится разом из предсаккадной
        # периферии (`Eye.fixate`); без сведения фаза фовеи заворачивается вблизи
        sight = default_eye().fixate(_fr, gaze=gaze_px(gaze[0] * arr.shape[1] * 0.5,
                                                       gaze[1] * arr.shape[0] * 0.5, arr.shape),
                                     prior=_pre)
        # стоячее поле (в системе головы) шагает прямым взглядом раз на кадр (`_world_step`), а не фиксацией —
        # перенос актом саккады его разрушает; фиксация поле только читает и метит своё направление осмотренным,
        # а тонкое содержимое уходит на этаж вещи целым видом
        _inner = self._inner_field()
        self._world_step(_fr, _pre)
        _inner.inspect(sight.gaze)

        def _u(v):
            n = float(_np.linalg.norm(v))
            return v / n if n > 1e-9 else v
        # сведение — акт и оно же дальность фиксируемой вещи; дальность пробы спрашивают у взгляда (`sight`)
        out = {"verge": sight.verge_norm, "sight": sight,
               "world": dict(self._inner_world)}
        # признак узнавания — модули тех же мод ⊕ оппонентность тех же клеток. Личность читается у взгляда, а не у
        # стоячего поля: поле ретинотопно, и после саккады вещь лежит в нём на грубой периферии
        return {**out, "envelope": _np.concatenate([_u(sight.env), _u(sight.colour)])}

    def _appraise_frame(self, feat: "dict | None") -> None:
        """Кадр разбирается один раз — остатком шага мира: своё движение вычло само поле, остаётся «что изменилось
        в мире», и оно двигает химию тем же разбором, что текст и звук. Здесь же решается, памятен ли кадр. Пустой
        (плоский) кадр — молчащий канал, разбирать в нём нечего."""
        import numpy as _np
        _env = _np.asarray((feat or {}).get("envelope", ()), dtype=float)
        if _env.size == 0 or not _np.any(_env):
            return
        _wf = self._inner_frame
        if _wf is None or _wf is self._world_appraised:
            return
        self._world_appraised = _wf
        self._appraise_and_apply(float(((feat or {}).get("world") or {}).get("surprise") or 0.0))
        # …и заряд момента делает кадр памятным сверх события мира (`_world_step`): всплеск валентности над
        # своей нормой
        from core.primitives import Lived
        c_hist = self._seen_charge_hist
        if c_hist is None:
            c_hist = self._seen_charge_hist = Lived(120, 30, 2.0, robust=False)   # заряд момента: среднее ⊕ 2σ своей истории
        val = abs(float(self.loop.state.valence))
        c_bar = max(0.15, c_hist.width()) if c_hist.lived else 0.15
        c_hist.add(val)
        if val > c_bar:
            self._frame_memorable = True

    def look_moment(self, frame, label=None, frame_right=None, frame_wide=None,
                    gaze=None, body=None, extent: float = 0.0) -> dict:
        """Быстрый путь мига — «где»: шаг мира, один взгляд, вид в яму вещи по непрерывности, раскладка места.
        Наружу — снимок мига: всё, что нужно медленному пути (`recognise_moment`), не заглядывая в живые органы.

        Миг мира — один взгляд: куда смотреть, решил зовущий (`Stream._select_gaze`), и `gaze` приходит долей
        кадра (нет его — взгляд прямой); `extent` — протяжённость того, на что взгляд сел (рад), мерил её тот же
        выбор. `body` — тело с одометрией (`process.body.Body`): его каналы — поворот головы, шаг мира читает его
        ход и двигает его, его положение — файл места. `label` — слово учителя об этом миге: оно цепляется к тому,
        что осело (`_dig_thing`), а произносит его медленный путь."""
        import numpy as _np
        arr = _np.asarray(frame)
        gx, gy = (0.5, 0.5) if gaze is None else (float(gaze[0]), float(gaze[1]))
        _, _fr, _pre = self._eye_frame(arr, frame_right, frame_wide)
        # шаг мира — прямым взглядом, до фиксации и раз на кадр (повторный запрос отдаёт то же прожитое): перенос
        # актом саккады поле разрушил бы, а фиксация его только читает
        _world = self._world_step(_fr, _pre, body)
        try:
            # фовеация — взгляд, а не вырезка (кроп менял бы угловой размер вещи): взгляд долей полукадра, у каждой
            # оси своё полуполе (y вверх), разрешение туда даёт сама сетчатка
            feat = self._visual_features(arr, (2.0 * gx - 1.0, -(2.0 * gy - 1.0)), frame_right, frame_wide)
        except Exception:
            swallowed()
            feat = None
        self._appraise_frame(feat)
        _view = (feat or {}).get("envelope")
        _sight = (feat or {}).get("sight")
        # взгляд в радианах берётся у самого глаза (`Sight.gaze`), а не выводится обратно из округлённой доли кадра
        _at = None if _sight is None else (float(_sight.gaze[0]), float(_sight.gaze[1]))
        # вид мига идёт в яму вещи: «та же вещь» — по непрерывности взгляда, а не по имени
        dug = self._dig_thing([] if _view is None else [_view], label=label, at=_at, extent=float(extent))
        # снимок мига: событие и памятность — этого кадра; `*_since` медленный путь конвейера копит сам.
        # «Есть ли пара» (`paired`) спрашивается у глаза, а не у того, кто передал кадры: правый кадр может прийти
        # и не дать биения. Без пары дальность — nan, сведение — ноль
        return {"layout": self._scene_layout(arr),   # раскладка периферии прямого взгляда — вид места
                "world": _world,         # прожитое кадра: шаг мира прямым взглядом
                "event": bool(self._world_event), "event_since": bool(self._world_event),
                "cut_since": float(_world["surprise"]) >= 1.0, "memorable": bool(self._frame_memorable),
                "view": _view, "dug": dug, "label": label,
                "paired": bool(_pre.paired),
                "pose": None if body is None else (float(body.x), float(body.y), float(body.heading)),
                "body": body,
                # взгляд этого мига наружу: куда смотрел (рад), сведение и сам взгляд — им пробы спрашивают дальность
                "look": {"act": _at, "verge": (feat or {}).get("verge"), "sight": _sight}}

    def recognise_moment(self, m: dict) -> dict:
        """Медленный путь мига — узнавание и память по снимку мига (`look_moment`), а не по живым органам, под
        замком ядра: что это (`_read_dug` — ядро вещей, каким оно было до рытья), вещь — узлом общего ядра, где я
        (`_place_moment` — по раскладке и позе того мига; поправку позы место кладёт телу, вносит её хозяин), эпизод
        место ⊗ вещь. Медленный, потому что узнавание дорожает с памятью, а глаз ждать не должен."""
        if m["label"]:
            self.hearing.code(m["label"])      # незнакомое слово учителя рот произносит секундами — до замка ядра
        with self._core:                                         # одна сессия записи ядра и гиппокампа
            return self._recognise(m)

    def _recognise(self, m: dict) -> dict:
        from process.body import Pose
        pose = m["pose"]
        snap = Pose(*pose) if pose is not None else None
        # two reads of one frame, two organs: the fovea's inspection answers «what is that», the whole field's
        # layout «which place is this» (once per frame, not per fixation)
        _laid = self._read_dug(m["dug"])
        # осевшая вещь — узлом в общее ядро, прежде места: конец толчка мысли — последний вошедший в окно узел, и им
        # должна быть самая крупная единица мига (место содержит вещь), иначе мысль по карте не начинается
        self.publish_thing(_laid.get("key"), word=m["label"], seen=_laid.get("name"))
        place = self._place_moment(m["layout"], snap, m["event"], m["event_since"], m["cut_since"])
        if snap is not None and (snap.x, snap.y, snap.heading) != tuple(pose):
            m["body"].post_fix(pose, (snap.x, snap.y, snap.heading))
        # where I am ⊗ what stands here — one episode
        self.episodes._lay_episode(place, m["view"], event=m["event"], memorable=m["memorable"])
        return {"paired": m["paired"],
                "world": m["world"],     # прожитое кадра: шаг мира прямым взглядом
                "place": place,          # which place this frame is — «я это видел», or a view just laid
                "thing": _laid.get("key")}   # яма, в которую лёг осмотр (`t{n}`) — её файл держит взгляд потока

    def _stream(self):
        """Поток мигов — один на дом (`process.stream.Stream`), заводится первым кадром."""
        vs = self._video_stream
        if vs is None:
            from process.stream import Stream
            vs = self._video_stream = Stream(self)
            if self._cerebellum is None:                    # орган рождается вместе с телом — одно место рождения
                from process.cerebellum import Cerebellum
                self._cerebellum = Cerebellum()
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
        if trace.get("thin"):             # тонкий ход: без показа — сразу к рулю и наружу;
            self.wheel._motor_emit(trace, dt)   # толстый ли тик, знает тракт, а не зовущий, —
            return trace                  # он и говорит в следе
        if parvo:                         # parvo publishes held perception and leaves: no UI payload
            return trace                  # (FreeRun drops the trace), no motor — the wheel is thin's organ
        self.wheel._motor_emit(trace, dt)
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
        self._surprise_lived.add(s)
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

    # ── ФАСАДЫ ОРГАНОВ ───────────────────────────────────────────────────────────────────────
    # Имена, которыми в органы звонят снаружи (роуты, тракты, пробы). Часть их пробы подменяют (`_place_moment`,
    # `_dig_thing`), поэтому и свои зовут их отсюда, а не мимо.

    # ── ухо (`process.ear.Ear`) ──
    def feed_audio(self, waveform: "np.ndarray", store_memory: bool = False,
                   streaming: bool = False) -> dict:
        """Слышимое — уху (`Ear.feed_audio`)."""
        return self.ear.feed_audio(waveform, store_memory=store_memory, streaming=streaming)

    def tune_radio(self, source, loop: bool = True,
                   duration_s: "float | None" = None) -> "object | None":
        """Радио — уху (`Ear.tune_radio`)."""
        return self.ear.tune_radio(source, loop=loop, duration_s=duration_s)

    def stop_radio(self) -> None:
        """Тишина — уху (`Ear.stop_radio`)."""
        self.ear.stop_radio()

    def _mark_speaking(self, duration_s: float) -> None:
        """Свой голос звучит — уху (`Ear._mark_speaking`)."""
        self.ear._mark_speaking(duration_s)

    def _note_own_voice(self, wf) -> None:
        """Портрет своего голоса — уху (`Ear._note_own_voice`)."""
        self.ear._note_own_voice(wf)

    def _hear_voice(self, wf) -> None:
        """Чей это голос — уху (`Ear._hear_voice`)."""
        self.ear._hear_voice(wf)

    def ingest_book(self, text: str, source: str = "book", max_sentences: int = 500) -> int:
        """Книга входит речью — уху (`Ear.ingest_book`)."""
        return self.ear.ingest_book(text, source=source, max_sentences=max_sentences)

    @property
    def hearing(self):
        """Ухо (`process/hearing`): слова своим резонансом, vosk — учитель, который отмирает."""
        return self.ear.hearing

    @property
    def _hearing(self):
        return self.ear._hearing

    @property
    def _radio_feed(self):
        return self.ear._radio_feed

    @property
    def _radio_error(self) -> "str | None":
        return self.ear._radio_error

    @property
    def _active_profile(self) -> "int | None":
        return self.ear._active_profile

    @_active_profile.setter
    def _active_profile(self, idx: "int | None") -> None:
        self.ear._active_profile = idx

    @property
    def _identity_profiles(self) -> list:
        return self.ear._identity_profiles

    @_identity_profiles.setter
    def _identity_profiles(self, profiles: list) -> None:
        self.ear._identity_profiles = profiles

    # ── этаж места (`process.place_floor.PlaceFloor`) ──
    def _scene_layout(self, image) -> "np.ndarray":
        """Раскладка периферии прямого взгляда — этажу места (`PlaceFloor._scene_layout`)."""
        return self.place._scene_layout(image)

    def _places_core(self):
        """Ядро мест — этажу места (`PlaceFloor._places_core`)."""
        return self.place._places_core()

    def _path_gap(self, w, p):
        """Зазор до файла места — этажу места (`PlaceFloor._path_gap`)."""
        return self.place._path_gap(w, p)

    def _place_phases(self, view) -> "np.ndarray | None":
        """Фазы места для эпизодов — этажу места (`PlaceFloor._place_phases`)."""
        return self.place._place_phases(view)

    def _place_moment(self, f, body, event: bool, event_since: bool, cut_since: bool) -> dict:
        """«Где я» по раскладке одного мига — этажу места (`PlaceFloor._place_moment`)."""
        return self.place._place_moment(f, body, event, event_since, cut_since)

    def where_am_i(self) -> dict:
        """«Где я» словами — этажу места (`PlaceFloor.where_am_i`)."""
        return self.place.where_am_i()

    def _scene_map_to_dict(self) -> "dict | None":
        """Карта мест в связку — этажу места (`PlaceFloor._scene_map_to_dict`)."""
        return self.place._scene_map_to_dict()

    def _scene_map_from_dict(self, d: "dict | None") -> None:
        """Карта мест из связки — этажу места (`PlaceFloor._scene_map_from_dict`)."""
        self.place._scene_map_from_dict(d)

    @property
    def _places(self):
        return self.place._places

    @property
    def _place_cur(self):
        return self.place._place_cur

    @property
    def _place_prev(self):
        return self.place._place_prev

    @property
    def _place_known(self) -> bool:
        return self.place._place_known

    @property
    def _place_pos(self):
        return self.place._place_pos

    @property
    def _place_unc(self) -> float:
        return self.place._place_unc

    @property
    def _place_rho(self) -> float:
        return self.place._place_rho

    # ── этаж вещи (`process.thing_floor.ThingFloor`) ──
    @property
    def n_things(self) -> int:
        return self.thing.n_things

    def _things_core(self):
        """Ядро вещей — этажу вещи (`ThingFloor._things_core`)."""
        return self.thing._things_core()

    def see_thing(self, views, label: "str | None" = None, at=None, extent: float = 0.0) -> dict:
        """Осмотр → яма вещи — этажу вещи (`ThingFloor.see_thing`)."""
        return self.thing.see_thing(views, label=label, at=at, extent=extent)

    def _dig_thing(self, views, label: "str | None" = None, at=None, extent: float = 0.0) -> "dict | None":
        """Рыть — быстрая половина осмотра (`ThingFloor._dig_thing`)."""
        return self.thing._dig_thing(views, label, at, extent)

    def _read_dug(self, dug) -> dict:
        """Читать — медленная половина осмотра (`ThingFloor._read_dug`)."""
        return self.thing._read_dug(dug)

    def publish_thing(self, key: "str | None", word: "str | None" = None, seen: "str | None" = None) -> bool:
        """Осевшая вещь узлом в общее ядро — этажу вещи (`ThingFloor.publish_thing`)."""
        return self.thing.publish_thing(key, word=word, seen=seen)

    def _word_phases(self, word: str):
        """Фазы слова от его звука — этажу вещи (`ThingFloor._word_phases`)."""
        return self.thing._word_phases(word)

    def thing_word(self, key: "str | None", xt=None) -> "tuple[str | None, float]":
        """Вещь → слово — этажу вещи (`ThingFloor.thing_word`)."""
        return self.thing.thing_word(key, xt)

    @property
    def _things(self):
        return self.thing._things

    @_things.setter
    def _things(self, field) -> None:
        self.thing._things = field

    def sleep_wave_organs(self) -> dict:
        """Ночь для мест и вещей — каждый орган спит своим законом (`PlaceFloor.sleep_places`,
        `ThingFloor.sleep_things`); ответ один: {орган: {pruned, left}}."""
        out = self.place.sleep_places()
        out.update(self.thing.sleep_things())
        return out

    # ── взгляд сверху (`process.gaze.Gaze`) ──
    def _expectation(self) -> dict:
        """Что впереди и что в уме — взгляду (`Gaze._expectation`)."""
        return self.gaze._expectation()

    def _expect_now(self) -> dict:
        """Одно чтение ядра на миг — взгляду (`Gaze._expect_now`)."""
        return self.gaze._expect_now()

    def _gaze_bias(self, arr, ex: "dict | None" = None) -> "tuple | None":
        """Тяга взгляда сверху — взгляду (`Gaze._gaze_bias`)."""
        return self.gaze._gaze_bias(arr, ex)

    def what_is_ahead(self, steps: int = 1) -> dict:
        """Что впереди — взгляду (`Gaze.what_is_ahead`)."""
        return self.gaze.what_is_ahead(steps=steps)

    @property
    def _expect_snap(self):
        return self.gaze._expect_snap

    @_expect_snap.setter
    def _expect_snap(self, snap) -> None:
        self.gaze._expect_snap = snap

    # ── гиппокамп (`process.episodes.Episodes`) ──
    def where_was_i(self, ts: float) -> dict:
        """«Я был там, когда случилось X» — гиппокампу (`Episodes.where_was_i`)."""
        return self.episodes.where_was_i(ts)

    # ── своё тело (`process.vestibular.Vestibular`) ──
    def _feel_load(self, g_lat: float, g_lon: float) -> None:
        """Две вестибулярные грани нагрузки — телу (`Vestibular._feel_load`)."""
        self.vestibular._feel_load(g_lat, g_lon)

    def how_is_my_body(self) -> list:
        """«Каково мне телом» — телу (`Vestibular.how_is_my_body`)."""
        return self.vestibular.how_is_my_body()

    # ── единица пути тела, которой мерит место ──
    def _source_eye_h(self) -> float:
        """Высота глаза источника — единица пути тела (закон источника, приезжает с кадром); ею этаж места мерит
        свой файл и рождение ямы. Спрашивается у принимающего кадры, а не читается из чужого потока."""
        return float(self._video_stream._depth_law["eye_h"])
