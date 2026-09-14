"""ВХОД ГЛАЗА И ДВА РАСПИСАНИЯ МИГА (`SensorsMixin`): кадр раскладывается по разу, стоячее поле шагает
ходом мира, быстрый путь смотрит (`look_moment`), медленный узнаёт (`recognise_moment`). Сами органы
живут в `process/`: ухо · место · вещь · взгляд · руль · эпизоды · вестибуляр — здесь их фасады,
которыми в них звонят снаружи, и общая шина коры (слот, свой акт, аппрайзал)."""
from __future__ import annotations
from utils.swallow import swallowed

# ⊙ Ширину и сид поля гиппокампа объявляет этаж места (`process.place_floor`); имя стои́т здесь, потому
#   что им зовут пробы, собирающие глаз без рантайма (`episode_bind_probe`, `place_composite_probe`).
from process.place_floor import _SCENE_SEED, _SCENE_UNITS  # noqa: F401


class SensorsMixin:
    # ⊙ ОРГАНЫ ЧУВСТВ — ПО ЭКЗЕМПЛЯРУ НА ДОМ, и каждый держит СВОЁ (`process/{ear,place_floor,thing_floor,
    #   gaze,wheel,episodes,vestibular}.py`). Здесь остаётся вход глаза (кадр → разложение → стоячее поле) и
    #   два расписания мига — быстрое `look_moment` и медленное `recognise_moment`, — да фасады, которыми в
    #   органы звонят снаружи. Ухо рождается в `Runtime.__init__` (ему нужен рот), остальные — `_birth_organs`.
    ear = None                       # слух, голос, книга (`process.ear.Ear`)
    place = None                     # этаж места (`process.place_floor.PlaceFloor`)
    thing = None                     # этаж вещи (`process.thing_floor.ThingFloor`)
    gaze = None                      # ожидание и тяга взгляда (`process.gaze.Gaze`)
    wheel = None                     # тело за рулём (`process.wheel.Wheel`)
    episodes = None                  # место ⊗ вещь в гиппокамп (`process.episodes.Episodes`)
    vestibular = None                # своё тело: нагрузка, пол, гул мотора (`process.vestibular.Vestibular`)
    # ⊙ СЛЕДЫ, РОЖДАЮЩИЕСЯ ПЕРВЫМ КАДРОМ, — ОБЪЯВЛЕНЫ ЗДЕСЬ, не угадываются `getattr`-ом (09-12,
    #   118 → 1). Умолчания класса, а не конструктора: методы этого органа зовут и пробы на голом стубе (`_Eye`), и
    #   поле обязано существовать у всякого, кто носит орган. Изменяемых умолчаний здесь нет — только None и False.
    _inner_eye = None                # стоячее поле (`_inner_field`)
    _video_stream = None             # живой поток кадров — рождается первым кадром (`_stream`)
    _cerebellum = None                 # ожидаемое чувство своего акта против прожитого (`process.cerebellum`; рождается с потоком, как тело)
    _crashed_now = False               # удар на этом тонком тике
    _inner_frame = None
    _world_appraised = None
    _seen_surprise_hist = None
    _seen_charge_hist = None
    _eye_frame_memo = None
    _saccading = False               # идёт скан: его фиксация — не человек у камеры (`look_moment`)
    _parvo_owns_scan = False         # живой мир: взгляд и шаг мира у парво-потока, тонкий тик — тело и руль (`FreeRun`)

    def _birth_organs(self) -> None:
        """ОРГАНЫ ЗРЕНИЯ И ТЕЛА — по одному на дом, все на одном рантайме. Зовётся `Runtime.__init__`
        и пробами, собирающими глаз без рантайма (`_Eye`): орган обязан существовать у всякого, кто
        носит этот вход. Ухо родится раньше — у него связь с ртом (`Runtime.__init__`)."""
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
        from core.primitives import Lived
        hist = self._seen_surprise_hist
        if hist is None:
            hist = self._seen_surprise_hist = Lived(120, 30, 2.0 * 1.4826, robust=True)
        # ⊙ норма РОБАСТНА к своим же выбросам: кадр-разрыв (неожиданность ≥ 1) в окне поднимал
        #   mean+2σ так, что 200 кадров после него событий не было вовсе (мерено 09-09 на границе
        #   круга записи). Медиана ⊕ 2·1.4826·MAD — тот же k, устойчивый центр и разброс.
        bar = max(0.1, hist.width()) if hist.lived else 0.1
        sp = float(self._inner_world["surprise"])
        norm = hist.lived                           # пока нормы нет, «из ряда вон» сказать не о чем
        hist.add(sp)
        # ⊙ ДВА ВОПРОСА — ДВА ИМЕНИ: событие МИРА (кадр не объяснён сверх нормы потока) кончает место;
        #   памятный кадр = событие мира ⊕ заряд аппрайзала (`feed_image`) — кладёт эпизод. Место не
        #   кончается от того, что тело взволновалось (мерено 09-09: путь скана и путь одного взгляда
        #   резали дорогу в разных местах, и карта после перезагрузки рыла 4 новых места)
        self._world_event = bool(norm and sp > bar)
        self._frame_memorable = self._world_event
        t = self.thing._things                # объектные файлы едут с миром и гаснут его остатком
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
            from core.primitives import Lived
            c_hist = self._seen_charge_hist
            if c_hist is None:
                c_hist = self._seen_charge_hist = Lived(120, 30, 2.0, robust=False)   # заряд момента: среднее ⊕ 2σ своей истории
            val = abs(float(felt.get("valence") or 0.0))
            c_bar = max(0.15, c_hist.width()) if c_hist.lived else 0.15
            c_hist.add(val)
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
        self.episodes.drain_incidents()                          # эпизоды удара — в ядро его же потоком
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
        self.episodes._lay_episodes(place, m["fixations"], event=m["event"], memorable=m["memorable"])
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
        # ⊙ ЧЕМ ЭТОТ КАДР ПРОЖИТ ТЕЛОМ ЗА РУЛЁМ — у руля (`Wheel.live_frame`): исход прошлого акта,
        #   удар, нагрузка и пол, пара «руль → поворот» мозжечку, полотно под колёсами.
        self.wheel.live_frame(crashed, crash_speed, crash_kinds, offroad, depth_law, dt, parvo)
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
            self.wheel.apply(depth_law)   # чем вели этот тик (закон источника)
            self.wheel._motor_emit(trace, dt)   # виды толстого), сразу к рулю и наружу. ⊙ Толстый ли
            return trace                  # тик, знает ТРАКТ, а не зовущий — он и говорит в следе.
        if parvo:                         # parvo publishes HELD perception state and leaves: no UI
            return trace                  # payload (that feeds the browser-camera HTTP path; FreeRun
            #                               drops the trace) and no motor — the wheel is thin's organ
        # ⊗ 42: `object_fovea`/`object_bbox` в следе — писались каждый кадр, читателя не было (фовею живой читатель берёт
        #   у потока, `_last_fovea`).
        self.wheel._motor_emit(trace, dt)
        return trace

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

    # ── ФАСАДЫ ОРГАНОВ ───────────────────────────────────────────────────────────────────────
    # ⊙ Орган держит своё, дом отвечает своим именем. Здесь ровно те имена, которыми в органы звонят
    #   СНАРУЖИ — роуты, тракты, пробы (часть из них пробы ПОДМЕНЯЮТ: `_place_moment`, `_cortex_gaze`,
    #   `_dig_thing`, — поэтому свои же зовут их отсюда, а не мимо). Ни одного нового механизма.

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

    @property
    def _voice_unfamiliarity(self) -> float:
        return self.ear._voice_unfamiliarity

    @_voice_unfamiliarity.setter
    def _voice_unfamiliarity(self, value: float) -> None:
        self.ear._voice_unfamiliarity = float(value)

    @property
    def _last_audio_ts(self) -> float:
        return self.ear._last_audio_ts

    @_last_audio_ts.setter
    def _last_audio_ts(self, ts: float) -> None:
        self.ear._last_audio_ts = float(ts)

    @property
    def _audio_active_window_s(self) -> float:
        return self.ear._audio_active_window_s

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

    def thing_of_word(self, word: "str | None") -> "int | None":
        """Слово → вещь — этажу вещи (`ThingFloor.thing_of_word`)."""
        return self.thing.thing_of_word(word)

    @property
    def _things(self):
        return self.thing._things

    @_things.setter
    def _things(self, field) -> None:
        self.thing._things = field

    def sleep_wave_organs(self) -> dict:
        """НОЧЬ ДОХОДИТ ДО МЕСТ И ВЕЩЕЙ — каждый орган спит своим законом (`PlaceFloor.sleep_places`,
        `ThingFloor.sleep_things`), а ответ у ночи один: {орган: {pruned, left}}."""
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

    def _cortex_gaze(self) -> "tuple | None":
        """Кора целит глаз — взгляду (`Gaze._cortex_gaze`)."""
        return self.gaze._cortex_gaze()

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
    def hear_self_motion(self, speed_frac: float) -> None:
        """Гул своего мотора в фонемный слот — телу (`Vestibular.hear_self_motion`)."""
        self.vestibular.hear_self_motion(speed_frac)

    def release_self_motion(self) -> None:
        """Отдать фонемный слот на полном усилении — телу (`Vestibular.release_self_motion`)."""
        self.vestibular.release_self_motion()

    def _feel_gravity(self, pitch: float = 0.0, roll: float = 0.0, g_lon: float = 0.0, g_lat: float = 0.0,
                      yaw_rate: float = 0.0, fov_deg: float = 90.0) -> None:
        """Вестибулярный вход в поле — телу (`Vestibular._feel_gravity`)."""
        self.vestibular._feel_gravity(pitch=pitch, roll=roll, g_lon=g_lon, g_lat=g_lat,
                                      yaw_rate=yaw_rate, fov_deg=fov_deg)

    def _feel_load(self, g_lat: float, g_lon: float) -> None:
        """Две вестибулярные грани нагрузки — телу (`Vestibular._feel_load`)."""
        self.vestibular._feel_load(g_lat, g_lon)

    def how_is_my_body(self) -> list:
        """«Каково мне телом» — телу (`Vestibular.how_is_my_body`)."""
        return self.vestibular.how_is_my_body()

    # ── единица пути тела, которой мерит место ──
    def _source_eye_h(self) -> float:
        """ВЫСОТА ГЛАЗА ИСТОЧНИКА — единица пути тела (закон источника, приезжает с кадром). Ею этаж
        места мерит свой файл и рождение ямы; спрашивается она у того, кто кадры ПРИНИМАЕТ, а не
        читается этажом места из чужого потока."""
        return float(self._video_stream._depth_law["eye_h"])
