"""Зрение — орган одного дома (`rt.vision`): кадр раскладывается один раз, ОДИН ВЗГЛЯД НА МИГ (`look`: сетчатка там, куда
смотрит глаз, оба класса клеток одним чтением), стоячее поле шагает ходом мира этим взглядом, миг смотрит (`look_moment`) и
узнаётся (`recognise_moment`). Дому остаётся дверь пикселей (`feed_video_frame`), поток мигов и тело; этажи вещи и места,
взгляд, эпизоды — соседние органы (`process/`).

ПУТЬ — орган пространства тела (`body/path`): стоящее, края, свидетели, поле своих дуг.

Что орган держит: разложение текущего кадра (по тождеству объекта), взгляд мига, стоячее поле, прожитое последнего шага мира
(`world`), событие мира и памятность кадра (`event` · `memorable`), истории неожиданности и заряда (`Lived`).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np


#: окно прожитого глаза, секунд мира: история неожиданности шага мира (событие мира) и заряда момента (памятный кадр) —
#: одно окно, живьём и на записи одно
EVENT_WINDOW_S = 6.0


def ordinary():
    """ОДНО «ИЗ РЯДА ВОН» глаза — событию мира и заряду памятного кадра: своя история в окне глаза, медиана ⊕ два робастных
    разброса (`Lived.out_of_ordinary`; кадр-разрыв в окне не поднимает бар); пока история не прожита, «из ряда вон» сказать
    не о чем."""
    from house.laws import OUT_OF_ORDINARY, Lived
    return Lived(EVENT_WINDOW_S, 30, OUT_OF_ORDINARY, robust=True)


class Vision:
    """От света до снимка мига и его узнавания. Состояния между кадрами — стоячее поле и прожитое шага."""

    def __init__(self, rt):
        self.rt = rt
        self._memo = None                # разложение кадра — по тождеству кадра (`eye_frame`)
        self._look = None                # (разложение, взгляд мига) — прошлый даёт сведение следующему (`look`)
        self._inner = None               # стоячее поле (`vision/standing_field`), рождается первым кадром
        from vision.colliculus import Marks
        self.frame = None                # разложение кадра, которым поле шагнуло последним (`world_step` раз на кадр)
        self.when = 0.0                  # часы этого кадра, с мира: время источника, иначе часы тела; без обоих часов нет
        self._when_prev = None           # часы прошлого шага — их разность есть время шага для стоячего поля
        self._neck_prev = None           # где голова стояла на теле на прошлом шаге мира, рад
        self._back = None                # смотрит ли голова назад (тело идёт туда, куда смотрит); None — ещё не смотрела
        self._neck_now = 0.0             # где голова стоит на теле на этом шаге, рад
        self.world = None                # прожитое последнего шага мира: shift · surprise · explained · путь
        from body.path import Cone
        self.cone = Cone(rt)             # пространство тела: стоящее, края, своя линия — живёт само (`body.path`)
        self.event = False               # событие мира на последнем шаге — неожиданность из ряда вон над своей историей
        self.memorable = False           # памятен ли кадр: событие мира ⊕ заряд разбора (`_appraise_frame`)
        self._appraised = None           # кадр, разобранный аппрайзалом (раз на кадр)
        self._surprise_hist = None       # прожитая неожиданность шага мира (`Lived`)
        self._charge_hist = None         # прожитый заряд момента (`Lived`)

    # ── кадр ─────────────────────────────────────────────────────────────────────────────────────
    def eye_frame(self, image, right=None, optics=None):
        """Кадр раскладывается один раз на кадр → (arr, frames); память — по тождеству кадров. `optics` — оптика источника из его
        закона (`vision.optics.optics_of`: поле глаза, разворот, наклон и крен пары, объектив, порядок плоскостей кадра); без
        закона — глаз тела `CAM`, ровная дырочная пара, плоскости дома (RGB)."""
        from vision.optics import frames, optics_of
        # спрошенный без пары берёт снятый с парой: глаз смотрит обоими, когда пара есть
        memo = self._memo
        if memo is not None and memo[0] is image and (right is None or memo[3] is right):
            return memo[1], memo[2]
        # глаз читает источник как есть: сетка размечена в углах (`docs/eye.md` §4)
        arr = np.asarray(image)
        fr = frames(arr, None if right is None else np.asarray(right),
                                  **(optics_of({}) if optics is None else optics))
        self._memo = (image, arr, fr, right)
        return arr, fr

    def _pending(self, fr, gaze):
        """ВЗГЛЯД МИГА, ЕЩЁ НЕ ВЫГРУЖЕННЫЙ (`Eye.launch`): поле шагает им и путь читает его клетки там же, где он прочитан, — подряд,
        без поездки наружу между ними; строка взгляда едет наружу одна, после шага (`Eye.sight_of`). Геометрия источника (острота,
        σ колец, его ключ, есть ли пара) — прошлого взгляда: у источника она постоянна. → (взгляд на устройстве, его заготовка)
        или None — прошлого взгляда этого источника нет (первый взгляд читается целиком)."""
        from vision.eye import Form, default_eye, parvo_eye
        if self._look is None or self._look[0] is fr:
            return None
        pf, prev = self._look
        if pf.optics != fr.optics or pf.cam_shape != fr.cam_shape or (pf.right is None) != (fr.right is None):
            return None
        g = (float(gaze[0]), float(gaze[1]))
        h = default_eye().launch(fr, gaze=g, verge=prev.verge_for(g), fine=parvo_eye())
        o = h.out
        sight = SimpleNamespace(gaze=np.array(g), acuity=prev.acuity, sigma=prev.sigma, seen=prev.seen, ecc=prev.ecc,
                                source=prev.source, paired=prev.paired,
                                dev=(o["z"], o["seen"], o["disp"], o["fuse"]),
                                fine=Form(o["fz"], o["fhue"], o["fseen"], parvo_eye()._geom_t(), o["flum"], o["fcol"]))
        return h, sight

    def look(self, fr, gaze):
        """ВЗГЛЯД МИГА — одно чтение кадра на миг, как у человека: сетчатка стоит там, куда смотрит глаз (`gaze`, рад в системе
        головы), крупные и мелкие клетки одним чтением (`Eye.look`, `fine=parvo_eye()`). Сведение — от прошлого взгляда: его
        диспаритет там, куда глаз пришёл (грубая ступень лестницы — у зверя вергенция программируется с саккадой из
        предсаккадного сигнала; фовея следующего взгляда меряет малый остаток). Раз на разложение. """
        from vision.eye import default_eye, parvo_eye
        if self._look is not None and self._look[0] is fr:
            return self._look[1]
        prev = None if self._look is None else self._look[1]
        g = (float(gaze[0]), float(gaze[1]))
        sight = default_eye().look(fr, gaze=g, verge=prev.verge_for(g) if prev is not None else 0.0, fine=parvo_eye())
        self._look = (fr, sight)
        return sight

    def field(self):
        """Стоячее поле — одно на дом, в системе головы (`vision/standing_field`)."""
        inner = self._inner
        if inner is None:
            from vision.standing_field import InnerEye
            inner = self._inner = InnerEye()
        return inner

    # ── своё движение ⊕ шаг мира ──────────────────────────────────────────────────────────────────
    def feel(self, body=None, at=None, neck=None) -> dict:
        """СВОЁ ДВИЖЕНИЕ ЗА ШАГ — раз на кадр, прежде чем глаз двинется (им глаз и поворачивается навстречу, VOR): часы кадра,
        интегралы тела (`Body.take`: поворот ⊕ тангаж каналов, время) ⊕ поворот шеи — вместе поворот головы за кадр. `at` — время
        мира кадра: на нём тело отдаёт интегралы (одни часы с глазом); None — всё накопленное (запись, камера). `neck` — где
        голова стоит на теле, рад (проприоцепция шеи): голова, обернувшаяся дальше четверти оборота, смотрит НАЗАД, и тело идёт
        туда, куда смотрит (передача — у мира, `carla_host`). → {step_s, took, turn, at, back — голова смотрит назад, flip —
        только что обернулась или вернулась: глаза смотрят с другого конца тела, поле берёт взгляд заново} (без тела — поворота
        нет)."""
        # часы кадра — ими стареет прожитое глаза: время мира источника; без него — часы тела (сумма его тиков); у
        #   источника без тела и без времени (карточка) часов нет — история не стареет
        self.when = float(at) if at is not None else (float(body.t_sum) if body is not None else 0.0)
        step_s = 0.0 if self._when_prev is None else max(0.0, self.when - self._when_prev)   # секунд мира за шаг
        self._when_prev = self.when
        took = turn = None
        if body is not None:
            # одно чтение интегралов тела на шаг, на кадре глаза: поворот — приор поля, время — масштаб хода и шаг
            # пути; доложенное каналами, пока шаг идёт, достанется следующему
            took = body.take(at)
            turn = took[:2]
            if neck is not None:
                # голова на шее: каналы чувствуют поворот ТЕЛА, а поле стоит в системе ГОЛОВЫ — его приор есть поворот
                #   тела ⊕ поворот шеи за тот же шаг (путь и курс тела шея не трогает: `body.advance` берёт одни каналы)
                turn = (turn[0] + (0.0 if self._neck_prev is None else float(neck) - self._neck_prev), turn[1])
                self._neck_prev = float(neck)
        from body.self_motion import looks_back
        back = neck is not None and looks_back(neck)
        flip = self._back is not None and back != self._back
        return {"step_s": step_s, "took": took, "turn": turn, "at": at, "back": back, "flip": flip}

    def world_step(self, fr, sight, own, body=None, eye=(0.0, 0.0), saccade: bool = False, neck=None) -> dict:
        """Шаг мира — раз на кадр (узнаётся по разложению `fr`): стоячее поле переносится ходом мира и впитывает ВЗГЛЯД МИГА
        (`sight`). `own` — своё движение за шаг (`feel`): поворот головы — приор чтения хода (от своего поворота поле не
        пугается), охват тела — диапазон ландшафта хода; `eye` — поворот глаза в голове за шаг, рад (копия команды); `saccade`
        — глаз прыгнул: магно молчит (`InnerEye.step`). Прочитанный ход судит мозжечок, и тело делает шаг пути — здесь и больше
        нигде. `neck` — где голова стоит на теле: куда идёт тело в системе головы (фокус расширения). Наружу — прожитое кадра:
        shift · surprise · explained · путь (`Cone.read`) · suppressed."""
        if self.frame is fr:
            return self.world
        rt = self.rt
        step_s, took, turn = own["step_s"], own["took"], own["turn"]
        # куда идёт тело — в системе головы (`body.on_head`): вперёд тела лежит против поворота шеи; голова смотрит назад — тело
        #   идёт назад, и ход течёт оттуда, куда она смотрит. Обернулась — всё, что тело знает о своём пространстве, в системе хода
        #   разворачивается кругом; края и стоявшее на сетчатке — прежнего взгляда
        from body.self_motion import on_head
        back = bool(own["back"])
        with self.cone._lock:                       # оборот и система хода — разом для тонкого такта (исход, путь)
            if own["flip"]:
                self.cone.turned()                                                  # своя линия — заново, туда, куда иду
            self._back, self._neck_now = back, 0.0 if neck is None else float(neck)
        forward = on_head(np.pi if back else 0.0, 0.0, self._neck_now)
        # набегает только на тело, которое идёт: у источника без отолитов (стол, доска) тела нет — закон руля и взгляда
        vs = rt._video_stream
        goes = vs is not None and vs._depth_law is not None and "g_lat" in vs._depth_law
        # путь читает клетки этого взгляда там же, где шагает поле, — одной записью (`Cone.reader`, `body.witnesses.cells_t`)
        rd = self.cone.reader(np.shape(sight.seen))
        w = self.field().step(sight, turn=turn, eye=eye, saccade=saccade, forward=forward if goes else None, reader=rd if body is not None else None,
                              rargs=self.cone.cells_args(sight, took, step_s, body) if body is not None else None)
        fld = self.field()
        self.rt.gaze.marks.carry(fld.shift_at, fld.unexplained_at, step_s)   # метки осмотра едут с миром этого шага и тают его остатком
        self.frame = fr
        # прожитое кадра — одним присвоением: тонкий тик тела читает его из своего потока, и словаря без ключей пути он видеть
        #   не должен
        self.world = {"shift": (float(w["shift"][0]), float(w["shift"][1])),
                      "surprise": float(w["surprise"]), "explained": float(w["explained"]),
                      "suppressed": bool(w["suppressed"]),   # магно молчало (саккада): хода мира этот шаг не читали
                      **self.cone.read(sight, took, step_s, body, w["cells"])}
        if body is not None:
            body.advance(took[0], took[2])        # шаг пути — ходом тела, здесь и больше нигде
        # событие кадра — неожиданность шага мира из ряда вон своей истории (`ordinary`); смотреть ≠ запоминать. Шаг, на котором
        #   магно молчало (саккада), неожиданности не знает — и в её историю не входит
        hist = self._surprise_hist
        if hist is None:
            hist = self._surprise_hist = ordinary()
        sp = float(self.world["surprise"])
        # два вопроса — два имени: событие мира кончает место; памятный кадр (событие ⊕ заряд разбора,
        # `_appraise_frame`) кладёт эпизод — место не кончается от того, что тело взволновалось
        self.event = bool(not w["suppressed"] and hist.out_of_ordinary(sp))
        self.memorable = self.event
        if not w["suppressed"]:
            hist.add(sp, self.when)
        t = rt.thing._things                  # объектные файлы едут с миром и гаснут его остатком
        if t is not None:
            # …кроме того, за которым следил взгляд потока (`Stream._gaze_next` держит его яму)
            fld = self.field()
            t.step(fld.shift_at, fld.unexplained_at, attended=rt.gaze.hold["well"])
        return self.world

    # ── фиксация ─────────────────────────────────────────────────────────────────────────────────
    def _appraise_frame(self, sight) -> None:
        """Кадр разбирается один раз — остатком шага мира: своё движение вычло само поле, остаётся «что изменилось
        в мире», и оно двигает химию тем же разбором, что текст и звук, — ВХОДОМ, если это событие мира (неожиданность из ряда
        вон своей истории): поток кадров не есть поток реплик, и обычный кадр, толкая химию, как реплика, пять раз в секунду
        загонял её в углы коридора (роадмап 77). Здесь же решается, памятен ли кадр. Пустой (плоский) кадр — молчащий канал,
        разбирать в нём нечего; шаг, на котором магно молчало (саккада), остатка не мерил."""
        if not bool(sight.fine.z.abs().any()) or self.world["suppressed"]:   # плоский взгляд — канал молчит
            return
        wf = self.frame
        if wf is None or wf is self._appraised:
            return
        self._appraised = wf
        if self.event:
            self.rt._appraise_and_apply(float(self.world["surprise"]))
        # …и заряд момента делает кадр памятным сверх события мира (`world_step`): всплеск валентности из ряда вон своей
        #   истории — тем же правилом (`ordinary`)
        c_hist = self._charge_hist
        if c_hist is None:
            c_hist = self._charge_hist = ordinary()
        val = abs(float(self.rt.loop.state.valence))
        if c_hist.out_of_ordinary(val):
            self.memorable = True
        c_hist.add(val, self.when)

    # ── два пути мига ────────────────────────────────────────────────────────────────────────────
    def look_moment(self, frame, label=None, frame_right=None, gaze=(0.0, 0.0), body=None,
                    extent: float = 0.0, at=None, own=None, eye=(0.0, 0.0), saccade: bool = False,
                    neck=None, optics=None) -> dict:
        """Миг мира — ОДИН ВЗГЛЯД: кадр раскладывается, глаз читает его там, куда смотрит (`gaze`, рад в системе головы; куда
        смотреть, решил зовущий — `Stream`), поле шагает этим взглядом, вид мига идёт в яму вещи по непрерывности, раскладка
        места — картой головы. Наружу — снимок мига: всё, что нужно узнаванию (`recognise_moment`), не заглядывая в живые органы.

        `own` — своё движение за шаг (`feel`; не дано — чувствуется здесь); `eye` — поворот глаза в голове за шаг; `saccade` —
        глаз прыгнул. `extent` — протяжённость того, на что взгляд сел (рад); `body` — тело (его каналы — поворот головы, шаг
        мира читает его ход и двигает его путь, его пройденное — ход места); `label` — слово учителя об этом миге (оно
        цепляется к тому, что осело, `_dig_thing`); `at` — время мира кадра. `optics` — оптика закона источника
        (`vision.optics.optics_of`)."""
        fr = self.eye_frame(frame, frame_right, optics)[1]
        own = own if own is not None else self.feel(body, at, neck)
        # ОДИН МИГ — подряд на устройстве: взгляд читает кадр, поле шагает им, путь читает клетки, и наружу едет одно
        pend = self._pending(fr, gaze)
        if pend is None:
            sight = self.look(fr, gaze)
            world = self.world_step(fr, sight, own, body, eye, saccade, neck)
        else:
            world = self.world_step(fr, pend[1], own, body, eye, saccade, neck)
            from vision.eye import default_eye
            sight = default_eye().sight_of(pend[0])
            self._look = (fr, sight)
        self.rt.gaze.marks.inspect(sight.gaze)
        # ЛИЧНОСТЬ ВЕЩИ — с ПОЛЯ: плотный слой мелких клеток у взгляда, всем его полем (`InnerEye.view`; вентральный путь —
        #   парво): слова учителя — места и вещи сцены, и узнаются они всем видом (мерено 09-27: фовея 2.5° — своё 1 · чужое 10 из
        #   284; всё поле — 39 · 3 из 239); вид мира, каким его держит поле, узнаёт лучше вида мига (10-01: 114 · 21 против 75 · 85)
        view = self.field().view()
        self._appraise_frame(sight)
        act = (float(sight.gaze[0]), float(sight.gaze[1]))
        # вид мига идёт в яму вещи: «та же вещь» — по непрерывности взгляда, а не по имени; часы ямы — часы кадра
        dug = self.rt.thing._dig_thing([view], label=label, at=act, extent=float(extent))
        from memory.places import head_view
        fld = self.field()                         # карта головы — с поля: громкость его мод ⊕ цвет его поверхности
        head = head_view(sight, np.abs(fld.V.detach().cpu().numpy()), fld.coarse_col())
        layout = self.rt.place._scene_layout(head)
        # матрица проекции узнавания (вид вещи — в ядро) строится здесь, вне замка ядра: узнавание под замком её только читает
        bc = self.rt.substrate.belief_core
        if bc is not None:
            bc._projector.prepare(int(view.numel()) if hasattr(view, "numel") else int(np.asarray(view).size))
        # снимок мига: событие и памятность — этого кадра. «Есть ли пара» (`paired`) спрашивается у глаза, а не у того, кто
        # передал кадры: правый кадр может прийти и не дать биения. Без пары дальность — nan, сведение — ноль
        return {"layout": layout,                 # раскладка места — периферия карты головы
                "head": head,            # карта головы этого взгляда — ожидание места ему (`Stream`)
                "world": world,          # прожитое кадра: шаг мира взглядом мига
                "event": bool(self.event),
                "cut_since": float(world["surprise"]) >= 1.0, "memorable": bool(self.memorable),
                "view": view, "dug": dug, "label": label,
                "paired": bool(sight.paired),
                "walked": None if body is None else float(body.walked),   # ход тела к этому мигу — виду места
                # взгляд этого мига наружу: куда смотрел (рад), сведение и сам взгляд — им пробы спрашивают дальность
                "look": {"act": act, "verge": sight.verge_norm, "sight": sight}}

    def recognise_moment(self, m: dict) -> dict:
        """Узнавание и память мига по его снимку (`look_moment`), под замком ядра: что это (`_read_dug` — ядро вещей,
        каким оно было до рытья), вещь — узлом общего ядра, где я (`_place_moment` — по раскладке и ходу того мига; тело место
        не двигает), эпизод место ⊗ вещь. В такте глаза, подряд: миг узнаётся ~0.4 мс (мерено
        09-27 на записи кольца)."""
        if m["label"]:
            self.rt.ear.hearing.code(m["label"])   # незнакомое слово учителя рот произносит секундами — до замка ядра
        with self.rt._core:                         # одна сессия записи ядра и гиппокампа
            return self._recognise(m)

    def _recognise(self, m: dict) -> dict:
        rt = self.rt
        # два чтения одного кадра, два органа: осмотр фовеи отвечает «что это», раскладка всего поля — «какое это
        # место» (раз на кадр, не на фиксацию)
        # где вещь от тела — куда смотрел глаз в голове ⊕ где голова на теле (шея): «где в месте» для индекса
        toward = (float(m["look"]["act"][0]) + float(self._neck_now), float(m["look"]["act"][1]))
        laid = rt.thing._read_dug(m["dug"], scene=m["layout"], toward=toward)
        # наверх идёт только осевшее: вещь входит узлом в общее ядро ПО ПРАВУ — названа учителем, узнана как
        # названная или кадр памятен (событие мира ⊕ заряд разбора, из снимка мига); безымянный взгляд живёт на
        # своём этаже и мысль не толкает. Вещь — прежде места: конец толчка мысли — последний вошедший в окно узел, и
        # им должна быть самая крупная единица мига (место содержит вещь), иначе мысль по карте не начинается
        if m["label"] or laid["name"] or m["memorable"]:
            rt.thing.publish_thing(laid["key"], name=laid["name"], taught=bool(m["label"]), view=m["view"])
        place = rt.place._place_moment(m["layout"], m["walked"], m["event"], m["cut_since"])
        # ВЕЩЬ В КОНТЕКСТЕ — эпизод индекса на объектный файл: её код, сцена мига, место, имя, которое дал мир (одним показом,
        #   под вниманием — Barker & Warburton 2011); событие кончило место — кадр перехода своего места не имеет, и место
        #   эпизода — то, что прожито
        where = place["view"] or (f"p{rt.place._place_prev}" if m["event"] and rt.place._place_prev is not None else None)
        if laid["key"] is not None:
            rt.substrate.hippocampus.bind(laid["key"], laid["cells"], m["layout"], toward, m["walked"], where,
                                          laid["name"] if laid["lived"] else None, laid["heard"], ts=float(rt.loop.ts),
                                          felt=float(rt.loop.state.valence))
        return {"paired": m["paired"],
                "world": m["world"],     # прожитое кадра: шаг мира прямым взглядом
                "place": place,          # какое это место — «я это видел» или только что положенный вид
                "thing": laid["key"],    # яма, в которую лёг осмотр (`t{n}`) — её файл держит взгляд потока
                "name": laid["name"],    # имя, на котором осел осмотр — его скажет рот, если пропустит его порог
                "conf": laid["conf"]}
