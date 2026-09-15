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
    _saccading = False               # идёт скан: его фиксации вещь не читают — осмотр закрывает скан (`look_moment`)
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

    def field_picture(self):
        """Картинка поля: кадр · глаз · ждало · необъяснённое — сопряжённый глаза (`adapters.eye.field_strip`) на
        текущем стоячем поле. None, пока глаз не смотрел."""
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
        """Шаг мира — раз на кадр (узнаётся по разложению `fr`): стоячее поле переносится ходом мира и впитывает
        прямой взгляд. `turn` — объявленный поворот головы за кадр (рад): приор чтения хода, и от своего поворота
        поле не пугается. `body` (`process.body.Body`): его каналы (`Body.take`: поворот ⊕ тангаж) служат поворотом,
        когда тот не объявлен; охват тела за кадр (`V_REACH_MS`, разносы глаз) — диапазон ландшафта хода;
        прочитанный ход судит мозжечок, и тело делает шаг пути — здесь и больше нигде (спидометра и компаса у тела
        нет). `at` — время мира кадра: на нём тело отдаёт интегралы (одни часы с глазом); None — всё накопленное
        (запись, камера). Наружу — прожитое кадра: shift · surprise · explained · act_residual · advance · free
        (м, nan без тела)."""
        if self._inner_frame is fr:
            return self._inner_world
        reach = took = lane = None
        if body is not None:
            # одно чтение интегралов тела на шаг, на кадре глаза: поворот — приор поля, время — масштаб хода и шаг
            # пути; доложенное каналами, пока шаг идёт, достанется следующему
            body.take_fix()                    # поправки позы от узнанного места — хозяин тела вносит их здесь
            took = body.take(at)
            if turn is None:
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
        # два вопроса — два имени: событие мира кончает место; памятный кадр (событие ⊕ заряд аппрайзала в
        # `feed_image`) кладёт эпизод — место не кончается от того, что тело взволновалось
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

    def feed_image(self, image: "np.ndarray", label: "str | None" = None,
                   features: "dict | None" = None, gaze=(0.0, 0.0)) -> dict:
        """Vision path — one look at a frame. Nothing raw goes up: a settled thing is published as a node of the
        common core, and the frame's residue (what the standing field, carried by the world's motion, did not
        explain) moves the chemistry through the same appraisal as text and sound — once per frame. Own saccades
        cost nothing: the field stands in the head frame and a fixation only reads it.
        `label` (a teacher's «это кошка») grounds the word to the view's shape ⊕ colour. See adapters/eye and
        adapters/thing_field."""
        import numpy as _np
        try:
            # скан приносит признаки своей фиксации, одиночный взгляд считает их здесь
            feat = features if features is not None else self._visual_features(image, gaze)
        except Exception:
            return {"seen": False}
        _env = _np.asarray((feat or {}).get("envelope", ()), dtype=float)
        if _env.size == 0 or not _np.any(_env):
            return {"seen": False}          # flat / blank frame — a silent channel
        # неожиданность кадра — остаток шага мира: своё движение вычтено самим полем, остаётся «что изменилось в
        # мире». Кадр удивляет один раз, сколько бы фиксаций скана его ни читало; здесь же решается, памятен ли он
        surprise = 0.0
        _wf = self._inner_frame
        if _wf is not None and _wf is not self._world_appraised:
            self._world_appraised = _wf
            surprise = float(((feat or {}).get("world") or {}).get("surprise") or 0.0)
            self._appraise_and_apply(surprise, source="зрение")
            # …и заряд момента делает кадр памятным сверх события мира (`_world_step`): всплеск валентности над
            # своей нормой
            felt = self._felt_context()
            from core.primitives import Lived
            c_hist = self._seen_charge_hist
            if c_hist is None:
                c_hist = self._seen_charge_hist = Lived(120, 30, 2.0, robust=False)   # заряд момента: среднее ⊕ 2σ своей истории
            val = abs(float(felt.get("valence") or 0.0))
            c_bar = max(0.15, c_hist.width()) if c_hist.lived else 0.15
            c_hist.add(val)
            if val > c_bar:
                self._frame_memorable = True
        # осмотр копится: вещь — бассейн над несколькими посадками, и скан закрывает осмотр сам (`look_moment`)
        seen_concept, _tk = None, None
        if not self._saccading:
            # одиночный взгляд: с учителем (`label`) заводит вещь, без учителя только читает — вопросы похожи друг
            # на друга сильнее, чем на свои образцы, и ямы на каждый вопрос садили бы их друг на друга
            if str(label or "").strip():
                _l = self.see_thing([_env], label=label)
                seen_concept, _tk = _l.get("name"), _l.get("key")
                self.publish_thing(_tk, word=label)
            else:
                _tk, seen_concept, _s = self._read_thing([_env])
                # узнанное тоже публикуется — иначе «что это» доходило бы до мышления только при учителе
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
        """The eye scans a scene: saccades the fovea across it (process/saccade, docs/eye.md) and feeds each fixation
        through feed_image; the fovea on the object resolves what a whole frame drowns in background.

        Два пути одного мига: `look_moment` — быстрый (шаг мира, фиксации, вид в яму по непрерывности),
        `recognise_moment` — медленный (что это, ядро, место, эпизоды). Здесь они идут подряд, и поправку позы от
        места тело получает тут же; живой мир отдаёт медленный путь своему потоку (`FreeRun`).
        `turn` — собственный поворот головы за кадр (рад, рыскание ⊕ тангаж), если тело его объявило: эфферентная
        копия входит приором шага мира (`_world_step`), не выключателем.
        `body` — тело с одометрией (`process.body.Body`): его каналы — тот же поворот, когда он не объявлен; шаг мира
        читает его ход и двигает его; его положение — файл места.
        `extent` — протяжённость того, на что сел взгляд (рад), когда взгляд выбрал и посадил сам зовущий
        (`Stream._select_gaze`): скан тогда не садится, и мерить её ему нечем."""
        m = self.look_moment(frame, label=label, n_fixations=n_fixations, frame_right=frame_right,
                             frame_wide=frame_wide, gaze=gaze, turn=turn, body=body, extent=extent)
        out = self.recognise_moment(m)
        if body is not None:
            body.take_fix()
        return out

    def look_moment(self, frame, label=None, n_fixations: int = 1, frame_right=None, frame_wide=None,
                    gaze=None, turn=None, body=None, extent: float = 0.0) -> dict:
        """Быстрый путь мига — «где»: шаг мира, фиксации, вид в яму вещи по непрерывности, раскладка места. Наружу —
        снимок мига: всё, что нужно медленному пути (`recognise_moment`), не заглядывая в живые органы. Доводы —
        как у `feed_visual_field`."""
        import numpy as _np
        from process.saccade import saccade
        arr = _np.asarray(frame)
        def foveate(frame, gaze):
            """Посадка не узнаёт: один взгляд ненадёжен (саккада садится куда попало внутри вещи), и личность
            спрашивается у осмотра один раз, когда скан кончился. Наружу — признаки взгляда или None."""
            try:
                return self._visual_features(frame, gaze, frame_right, frame_wide)
            except Exception:
                swallowed()
                return None
        # тяга сверху нужна только выбирающему: взгляд, выбранный зовущим (`Stream._select_gaze`), притянут уже там
        bias = self._gaze_bias(arr) if (gaze is None or int(n_fixations) > 1) else None
        # одна фовея, и она стоит (саккад 3-4 в секунду — меньше одной за тик): её держат соперничество ⊕
        # усталость ⊕ релаксация (`saccade.hold_gaze`)
        _hold = self._gaze_hold
        # взгляд, уже выбранный на этом кадре (`gaze`), принимается, а не выбирается заново — иначе на кадре две фовеи
        _, _fr_scan, _pre_sight = self._eye_frame(arr, frame_right, frame_wide)
        # шаг мира — до скана и раз на кадр: остаток поля и есть предсаккадный ландшафт (что изменилось и что ново)
        _world = self._world_step(_fr_scan, _pre_sight, turn, body)
        fixations = saccade(arr, foveate, n_fixations=n_fixations, bias=bias, hold=_hold,
                            gaze=gaze, sight=_pre_sight,
                            # ландшафт скана — остаток поля без осмотренного: торможение возврата есть
                            # память об акте, а не радиус
                            field=self._inner_field(),
                            # разложенный кадр: взгляды фиксаций читаются из него даром
                            frames_obj=_fr_scan)
        # фиксации скана вещь не читают (`feed_image`): осмотр закрывается ниже, одним рытьём по видам. Скан не
        # глушат — своё движение глаз вычитает само стоячее поле
        self._saccading = True
        for k, f in enumerate(fixations):
            # взгляд фиксации в долях полукадра, у каждой оси своё полуполе (y вверх); глазу угол считается одним
            # фокусом по обеим осям (`adapters.eye.gaze_px`) — смешение нормировок даёт вертикали промах в W/H раз
            _fh, _fw = arr.shape[0], arr.shape[1]
            _gz = ((f["pos"][0] - _fw * 0.5) / max(_fw * 0.5, 1.0),
                   -(f["pos"][1] - _fh * 0.5) / max(_fh * 0.5, 1.0))
            # ярлык сюда не идёт: слово принадлежит осмотру и цепляется ниже, к тому, что осело
            self.feed_image(arr, gaze=_gz, features=f.get("features"))   # reuse the look from foveate
        self._saccading = False
        # осмотр закрывается здесь. Прибытие — посадка самой длинной саккады: она приходит издалека, грубая клетка
        # видит вещь целиком, и оседание (`saccade.settle_landing`) сажает её в центр вещи; следующие саккады идут
        # по штрихам. Саккада в нулевую фиксацию считается от прямого взгляда (с `hold` нулевая и есть посадка кадра)
        _acts = [(0.0, 0.0)] + [tuple(f["act"]) for f in fixations]
        _amps = [float(_np.hypot(_acts[k + 1][0] - _acts[k][0], _acts[k + 1][1] - _acts[k][1]))
                 for k in range(len(fixations))]
        _arr = int(_np.argmax(_amps)) if fixations else 0
        # в яму идут все виды осмотра с прибытия — та же вещь по непрерывности, — и читается она голосом по ним:
        # один вид ненадёжен. Фиксации до прибытия — унаследованный взгляд, личности в нём нет
        _views = [(f.get("features") or {}).get("envelope") for f in fixations[_arr:]]
        _ext = 0.0
        if fixations:
            _ext = (float(extent) if (gaze is not None and _arr == 0)
                    else float(fixations[_arr].get("scale") or 0.0))
        dug = self._dig_thing([v for v in _views if v is not None], label=label,
                              at=(tuple(fixations[_arr]["act"]) if fixations else None), extent=_ext)
        # снимок мига: событие и памятность — этого кадра; `*_since` медленный путь конвейера копит сам.
        # «Есть ли пара» (`paired`) спрашивается у глаза, а не у того, кто передал кадры: правый кадр может прийти
        # и не дать биения. Без пары дальность — nan, сведение — ноль
        return {"layout": self._scene_layout(arr),   # раскладка периферии прямого взгляда — вид места
                "world": _world,         # прожитое кадра: шаг мира прямым взглядом
                "event": bool(self._world_event), "event_since": bool(self._world_event),
                "cut_since": float(_world["surprise"]) >= 1.0, "memorable": bool(self._frame_memorable),
                "fixations": fixations, "dug": dug, "label": label,
                "paired": bool(_pre_sight.paired),
                "pose": None if body is None else (float(body.x), float(body.y), float(body.heading)),
                "body": body,
                "fix_out": [{"pos": f["pos"], "act": f["act"],
                               "scale": f.get("scale"),                             # размах найденного, рад
                               "verge": (f.get("features") or {}).get("verge"),
                               "sight": (f.get("features") or {}).get("sight")}     # взгляд фиксации — пробам (дальность)
                              for f in fixations]}

    def recognise_moment(self, m: dict) -> dict:
        """Медленный путь мига — узнавание и память по снимку мига (`look_moment`), а не по живым органам, под
        замком ядра: что это (`_read_dug` — ядро вещей, каким оно было до рытья), вещь — узлом общего ядра, где я
        (`_place_moment` — по раскладке и позе того мига; поправку позы место кладёт телу, вносит её хозяин), эпизод
        место ⊗ вещь. Медленный, потому что узнавание дорожает с памятью, а глаз ждать не должен."""
        with self._core:                                         # одна сессия записи ядра и гиппокампа
            return self._recognise(m)

    def _recognise(self, m: dict) -> dict:
        from process.body import Pose
        self.episodes.drain_incidents()                          # эпизоды удара — в ядро его же потоком
        pose = m["pose"]
        snap = Pose(*pose) if pose is not None else None
        # two reads of one frame, two organs: the fovea's inspection answers «what is that», the whole field's
        # layout «which place is this» (once per frame, not per fixation)
        _laid = self._read_dug(m["dug"])
        # осевшая вещь — узлом в общее ядро, прежде места: конец толчка мысли — последний вошедший в окно узел, и им
        # должна быть самая крупная единица мига (место содержит вещь), иначе мысль по карте не начинается
        self.publish_thing(_laid.get("key"), word=m["label"])
        place = self._place_moment(m["layout"], snap, m["event"], m["event_since"], m["cut_since"])
        if snap is not None and (snap.x, snap.y, snap.heading) != tuple(pose):
            m["body"].post_fix(pose, (snap.x, snap.y, snap.heading))
        # where I am ⊗ what stands here — one episode
        self.episodes._lay_episodes(place, m["fixations"], event=m["event"], memorable=m["memorable"])
        return {"n_fixations": len(m["fixations"]),
                "paired": m["paired"],
                "world": m["world"],     # прожитое кадра: шаг мира прямым взглядом
                "place": place,          # which place this frame is — «я это видел», or a view just laid
                "thing": _laid.get("key"),   # яма, в которую лёг осмотр (`t{n}`) — её файл держит взгляд потока
                "fixations": m["fix_out"]}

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

    def feed_video_frame(self, frame, focus=None, frame_right=None, depth_law=None, crashed=False, crash_speed=0.0, crash_kinds=0,
                         offroad=False,
                         dt=0.18, parvo=False,
                         # периферия — своя пара (кадр ⊕ свой закон), не подменяет острый кадр: у неё другая оптика
                         frame_wide=None) -> dict:
        """Streaming vision — one frame of a continuous video through the stateful `Stream` (state held across
        calls, unlike one-shot feed_image). The wheel lives the frame first and, unless parvo, acts on the trace.
        Returns the per-frame trace. `scripts/_tracts.py` passes only the keywords this signature names
        (`inspect.signature`): a renamed parameter silently drops out of its calls."""
        vs = self._stream()
        # чем кадр прожит телом за рулём — у руля (`Wheel.live_frame`): исход прошлого акта, удар, нагрузка,
        # пара «руль → поворот» мозжечку, полотно под колёсами
        self.wheel.live_frame(crashed, crash_speed, crash_kinds, offroad, depth_law, dt, parvo)
        if focus is not None:                # a click = a saccade: hold the gaze there ~8 frames, then the
            try:                             # saliency map resumes choosing the most interesting point
                vs._focus_point = (float(focus[0]), float(focus[1])) if focus else None
                vs._focus_age = 8 if focus else 0
            except Exception:
                swallowed()
        # тело едет в `depth_law` рядом с позой глаза (перегрузка, рыскание): это факты этого мига, отдельных
        # доводов у них нет
        trace = vs.feed_frame(frame, frame_right=frame_right,
                              depth_law=depth_law, dt=dt, parvo=parvo,
                              frame_wide=frame_wide)
        if trace.get("thin"):             # тонкий ход: без показа — сразу к рулю и наружу;
            self.wheel._motor_emit(trace, dt)   # толстый ли тик, знает тракт, а не зовущий, —
            return trace                  # он и говорит в следе
        if parvo:                         # parvo publishes held perception and leaves: no UI payload
            return trace                  # (FreeRun drops the trace), no motor — the wheel is thin's organ
        self.wheel._motor_emit(trace, dt)
        return trace

    # ── Appraisal of input ──

    def _appraise_and_apply(
        self, surprise: float, novelty: float = 0.0, novelty_optimum: float = 1.0, source: str = "input",
    ) -> dict:
        """Directional appraisal of an input, applied to chem under the core lock; `surprise` is clamped to [0, 1].

        Arousal: surprise → NE + ACh (Yu-Dayan). Information gain: novelty weighted by reducible uncertainty (Wundt
        curve, peak at `novelty_optimum`) → DA; noise and the alien don't pay. Valence: own ΔF across the arousal
        shove (Friston) + Yerkes-Dodson — the organism's own reaction to being moved, not an evaluation of the user.
        Returns the components. See core/appraisal.py."""
        with self._core:                           # химию, постериоры и голубое пятно пишет и миг мысли
            return self._appraise(surprise, novelty, novelty_optimum, source)

    def _appraise(self, surprise: float, novelty: float, novelty_optimum: float, source: str) -> dict:
        from core.diffusion_dynamics import total_inhibition
        from core.appraisal import AROUSAL_NE, NOVELTY_DA, appraise_valence, arouse, information_gain
        from core.state_vector import CHEM_AXES, nudge
        st = self.loop.state
        post = self.substrate.posteriors
        s = max(0.0, min(1.0, float(surprise)))
        # из ряда вон над прожитой неожиданностью входов (одна ось для речи, кадра и звука): фазический залп голубого
        # пятна и впитывание постериорами химии промаха — единственный учитель банков ядер. Тоническое возбуждение
        # ниже — на всякий вход, в меру удивления
        if self._surprise_lived.out_of_ordinary(s):
            self.substrate.locus_coeruleus.trigger(st.chem, s, gain=AROUSAL_NE, source=source, ts=self.loop.ts)
            for i, axis in enumerate(CHEM_AXES):
                post[axis].absorb(float(st.chem[i]))
        self._surprise_lived.add(s)
        f0 = total_inhibition(st, post)
        ne, ach = arouse(st.chem, s)              # CHEM_AXES = (gain[DA]=0, hyst, aperture[NE]=2, plasticity[ACh]=3, damping)
        f1 = total_inhibition(st, post)
        valence = appraise_valence(s, f1 - f0)
        # valence is evidence for the slow felt-sense, not an aux bump (aux relaxes toward the felt-sense);
        # main_loop.tick consumes it
        self.loop._pending_felt_valence = float(valence)
        # plasticity gate (three-factor: trace = discomfort × surprise): a tonic load alone leaves no trace; a load
        # bound to a surprising outcome deepens the felt evidence by surprise × the loudest grain
        _disc = self.loop._disc_sources
        if _disc and s > 1e-3:
            self.loop._pending_felt_valence = float(self.loop._pending_felt_valence or 0.0) - s * max(_disc.values())
        # ACh thaw: the phasic ACh bump also lifts the felt-sense decay for one tick (a surprise reopens the slow
        # feeling). Handed over here, at the source: once diffused, the bump can't be told from chem noise.
        self.loop._pending_felt_thaw = float(ach)
        # DA ← information gain, not raw novelty; applied after the ΔF measurement so valence stays the reaction
        # to arousal
        gain = information_gain(novelty, novelty_optimum)
        da = NOVELTY_DA * gain
        nudge(st.chem, 0, da)
        return {
            "arousal": round(float(ne), 4),
            "novelty": round(float(novelty), 4),
            "info_gain": round(float(gain), 4),
            "da_novelty": round(float(da), 4),
            "delta_f": round(float(f1 - f0), 4),
            "valence": round(float(valence), 4),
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
    def _last_voice_identity(self) -> "dict | None":
        return self.ear._last_voice_identity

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

    def see_place(self, image, body=None, right=None, wide=None) -> dict:
        """Кадр потока → яма места — этажу места (`PlaceFloor.see_place`)."""
        return self.place.see_place(image, body=body, right=right, wide=wide)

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

    def _read_thing(self, views) -> "tuple[str | None, str | None, float]":
        """Оседание видов в ядре вещей — этажу вещи (`ThingFloor._read_thing`)."""
        return self.thing._read_thing(views)

    def see_thing(self, views, label: "str | None" = None, at=None, extent: float = 0.0) -> dict:
        """Осмотр → яма вещи — этажу вещи (`ThingFloor.see_thing`)."""
        return self.thing.see_thing(views, label=label, at=at, extent=extent)

    def _dig_thing(self, views, label: "str | None" = None, at=None, extent: float = 0.0) -> "dict | None":
        """Рыть — быстрая половина осмотра (`ThingFloor._dig_thing`)."""
        return self.thing._dig_thing(views, label, at, extent)

    def _read_dug(self, dug) -> dict:
        """Читать — медленная половина осмотра (`ThingFloor._read_dug`)."""
        return self.thing._read_dug(dug)

    def publish_thing(self, key: "str | None", word: "str | None" = None) -> bool:
        """Осевшая вещь узлом в общее ядро — этажу вещи (`ThingFloor.publish_thing`)."""
        return self.thing.publish_thing(key, word=word)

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
