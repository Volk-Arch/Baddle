"""Зрение (`rt.vision`): ОДИН ВЗГЛЯД НА МИГ (`moment`): своё движение за шаг (`feel`) → куда глаз смотрит (`Gaze.now`) →
взгляд ⊕ шаг стоячего поля ⊕ клетки пути одним чтением (`look_moment`) → узнавание (`recognise_moment`) → что сделал акт →
куда смотреть дальше (`Gaze.next`). Держит разложение, взгляд, стоячее поле, прожитое шага (`world`), `event` · `memorable`,
истории неожиданности и заряда, фовею на кадре (`fovea` — рисовальщику)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np


#: окно прожитого глаза, с мира: истории неожиданности шага и заряда момента — одно, живьём и на записи
EVENT_WINDOW_S = 6.0


def ordinary():
    """«Из ряда вон» глаза: медиана ⊕ два робастных разброса своей истории в окне (кадр-разрыв бар не поднимает); не
    прожита — молчит."""
    from house.laws import OUT_OF_ORDINARY, Lived
    return Lived(EVENT_WINDOW_S, 30, OUT_OF_ORDINARY, robust=True)


class Vision:
    """От света до снимка мига и его узнавания."""

    def __init__(self, rt):
        self.rt = rt
        self._memo = None                # по тождеству кадра
        self._look = None                # (разложение, взгляд); прошлый даёт сведение
        self._inner = None               # стоячее поле
        self.frame = None                # разложение последнего шага поля
        self.when = 0.0                  # часы кадра, с
        self._when_prev = None
        self._neck_prev = None           # шея прошлого шага, рад
        self._back = None                # голова смотрит назад; None — ещё не смотрела
        self._neck_now = 0.0             # шея этого шага, рад
        self.world = None                # shift · surprise · explained · путь
        from body.path import Cone
        self.cone = Cone(rt)             # пространство тела
        self.event = False               # неожиданность из ряда вон
        self.memorable = False           # событие ⊕ заряд
        self._appraised = None
        self._surprise_hist = None
        self._charge_hist = None
        self.fovea: dict = {}            # фовея на кадре левого глаза — рисовальщику

    # ── миг ──
    def moment(self, frame, frame_right=None, law=None, dt: float = 0.18) -> dict:
        """Миг глаза по кадру пары → след {thin, paired}. `law` — закон источника этого кадра (без него — прошлый)."""
        rt = self.rt
        arr = np.asarray(frame)
        ex = rt.gaze._expectation()          # до шага мира
        at = (law or {}).get("t")               # время мира кадра
        neck = (law or {}).get("neck")          # шея этого кадра, рад; у тела без шеи ключа нет
        own = self.feel(rt.body, at, neck)                  # прежде, чем глаз двинется
        gaze, eye, saccade = rt.gaze.now(own)
        from vision.optics import optics_of
        optics = optics_of(rt.law or {})
        self.fovea = self._fovea_shown(arr, optics)
        # каждый кадр, даже если взгляд стоит: вид вещи копится кадрами
        m = self.look_moment(arr, frame_right=frame_right, gaze=gaze,
                             body=rt.body, extent=float(rt.gaze.hold["extent"]), at=at, own=own, eye=eye,
                             saccade=saccade, neck=neck, optics=optics)
        known = self.recognise_moment(m)
        rt.acts.moment(m, law, float(dt))
        # файл вещи под глазом держит внимание; её вид — слову учителя вслед
        dug = m["dug"]
        st = rt.gaze.hold
        st["well"], st["view"], st["name"], st["conf"] = ((int(dug["w"]), m["view"], known["name"], known["conf"])
                                                          if dug is not None else (None, None, None, 0.0))
        rt.gaze.next(m, ex, own, dt)
        return {"thin": False, "paired": bool(m["paired"])}

    def _fovea_shown(self, arr, optics) -> dict:
        """Фовея на кадре левого глаза законом камеры источника (`gaze_frac`): центр долями кадра, радиус долей меньшей
        стороны."""
        import math
        from vision.eye import default_eye
        from vision.optics import eye_cams, gaze_frac
        left = eye_cams(optics["toe_deg"], optics["tilt_deg"], optics["roll_deg"])[0]
        g, e = self.rt.gaze.eye, float(default_eye().thf)
        u, v = gaze_frac(([g[0], g[0] + e], [g[1], g[1]]), arr.shape[:2], optics["fov_deg"], left, optics["lens"])
        h, w = arr.shape[0], arr.shape[1]
        rad = math.hypot((u[1] - u[0]) * w, (v[1] - v[0]) * h)
        return {"cx": round(float(u[0]), 3), "cy": round(float(v[0]), 3), "r": round(rad / min(h, w), 3)}

    # ── кадр ──
    def eye_frame(self, image, right=None, optics=None):
        """Раскладка раз на кадр → (arr, frames). `optics` — закон источника; без него — глаз тела `CAM`, RGB."""
        from vision.optics import frames, optics_of
        # без пары берёт снятый с парой
        memo = self._memo
        if memo is not None and memo[0] is image and (right is None or memo[3] is right):
            return memo[1], memo[2]
        # сетка размечена в углах (`docs/eye.md` §4)
        arr = np.asarray(image)
        fr = frames(arr, None if right is None else np.asarray(right),
                                  **(optics_of({}) if optics is None else optics))
        self._memo = (image, arr, fr, right)
        return arr, fr

    def _moment_look(self, fr, gaze):
        """Взгляд мига как часть записи мига (`Eye.recorded_look`): глаз читает кадр, поле шагает им и путь читает клетки одним
        повтором на устройстве; строка взгляда едет наружу после шага. Геометрия источника (острота, σ колец, есть ли пара) —
        прошлого взгляда: у источника она постоянна. → (запись взгляда, взгляд-заготовка, сведение, рад) или None — прошлого
        взгляда этого источника нет или раскладка не записана (первый взгляд читается целиком)."""
        from vision.eye import default_eye, parvo_eye
        if self._look is None or self._look[0] is fr:
            return None
        pf, prev = self._look
        if pf.optics != fr.optics or pf.cam_shape != fr.cam_shape or (pf.right is None) != (fr.right is None):
            return None
        spec = default_eye().recorded_look(fr, fine=parvo_eye())
        if spec is None:
            return None
        g = (float(gaze[0]), float(gaze[1]))
        sight = SimpleNamespace(gaze=np.array(g), acuity=prev.acuity, sigma=prev.sigma, seen=prev.seen, ecc=prev.ecc,
                                source=prev.source, paired=prev.paired, dev=None, fine=None)
        return spec, sight, prev.verge_for(g)

    def look(self, fr, gaze):
        """Одно чтение кадра на миг там, куда смотрит глаз (`gaze`, рад, система головы), магно и парво разом; сведение —
        диспаритет прошлого взгляда там, куда глаз пришёл (у зверя вергенция идёт с саккадой; остаток меряет фовея)."""
        from vision.eye import default_eye, parvo_eye
        if self._look is not None and self._look[0] is fr:
            return self._look[1]
        prev = None if self._look is None else self._look[1]
        g = (float(gaze[0]), float(gaze[1]))
        sight = default_eye().look(fr, gaze=g, verge=prev.verge_for(g) if prev is not None else 0.0, fine=parvo_eye())
        self._look = (fr, sight)
        return sight

    def field(self):
        """Стоячее поле, в системе головы."""
        inner = self._inner
        if inner is None:
            from vision.standing_field import InnerEye
            inner = self._inner = InnerEye()
        return inner

    # ── своё движение ⊕ шаг мира ──
    def feel(self, body=None, at=None, neck=None) -> dict:
        """Своё движение за шаг, до движения глаза (VOR): тело (`Body.take`) ⊕ шея = поворот головы. `at` — время мира
        кадра (None — всё накопленное); `neck` — шея, рад: дальше четверти оборота голова смотрит назад, и тело идёт туда,
        куда она смотрит. → {step_s, took, turn, at, back, flip — обернулась или вернулась}; без тела поворота нет."""
        # время мира источника, иначе часы тела; без обоих часов нет — история не стареет
        self.when = float(at) if at is not None else (float(body.t_sum) if body is not None else 0.0)
        step_s = 0.0 if self._when_prev is None else max(0.0, self.when - self._when_prev)   # с
        self._when_prev = self.when
        took = turn = None
        if body is not None:
            # одно чтение интегралов на шаг; доложенное, пока шаг идёт, достанется следующему
            took = body.take(at)
            turn = took[:2]
            if neck is not None:
                # поле в системе головы: приор — поворот тела ⊕ шеи; путь тела шея не трогает
                turn = (turn[0] + (0.0 if self._neck_prev is None else float(neck) - self._neck_prev), turn[1])
                self._neck_prev = float(neck)
        from body.self_motion import looks_back
        back = neck is not None and looks_back(neck)
        flip = self._back is not None and back != self._back
        return {"step_s": step_s, "took": took, "turn": turn, "at": at, "back": back, "flip": flip}

    def world_step(self, fr, sight, own, body=None, eye=(0.0, 0.0), saccade: bool = False, neck=None, look=None,
                   verge: float = 0.0) -> dict:
        """Шаг мира раз на кадр: поле переносится ходом и впитывает взгляд; поворот головы (`own`) — приор хода; `eye` —
        поворот глаза за шаг, рад; `saccade` — магно молчит; `neck` — шея, рад. Тело шагает путём только здесь.
        → shift · surprise · explained · путь · suppressed."""
        if self.frame is fr:
            return self.world
        rt = self.rt
        step_s, took, turn = own["step_s"], own["took"], own["turn"]
        # куда идёт тело в системе головы (фокус расширения): вперёд тела — против поворота шеи; обернулась — пространство
        #   тела разворачивается кругом
        from body.self_motion import on_head
        back = bool(own["back"])
        with self.cone._lock:                       # разом для тонкого такта
            if own["flip"]:
                self.cone.turned()
            self._back, self._neck_now = back, 0.0 if neck is None else float(neck)
        forward = on_head(np.pi if back else 0.0, 0.0, self._neck_now)
        # набегает только на идущее тело: без отолитов (`g_lat` закона источника) тела нет
        goes = rt.law is not None and "g_lat" in rt.law
        # путь читает клетки одной записью с шагом поля
        rd = self.cone.reader(np.shape(sight.seen))
        w = self.field().step(sight, turn=turn, eye=eye, saccade=saccade, forward=forward if goes else None,
                              reader=rd if body is not None else None,
                              rargs=self.cone.cells_args(sight, took, step_s, body) if body is not None else None,
                              look=look, verge=verge)
        fld = self.field()
        self.rt.gaze.marks.carry(fld.shift_at, fld.unexplained_at, step_s)   # метки едут с миром и тают его остатком
        self.frame = fr
        # одним присвоением: тонкий тик не должен видеть словаря без ключей пути
        self.world = {"shift": (float(w["shift"][0]), float(w["shift"][1])),
                      "surprise": float(w["surprise"]), "explained": float(w["explained"]),
                      "suppressed": bool(w["suppressed"]),   # магно молчало (саккада)
                      **self.cone.read(sight, took, step_s, body, w["cells"])}
        if body is not None:
            body.advance(took[0], took[2])        # шаг пути — только здесь
        # событие — неожиданность из ряда вон; шаг саккады в историю не идёт
        hist = self._surprise_hist
        if hist is None:
            hist = self._surprise_hist = ordinary()
        sp = float(self.world["surprise"])
        # событие кончает место; памятный кадр (событие ⊕ заряд) кладёт эпизод — смотреть ≠ запоминать
        self.event = bool(not w["suppressed"] and hist.out_of_ordinary(sp))
        self.memorable = self.event
        if not w["suppressed"]:
            hist.add(sp, self.when)
        t = rt.thing._things                  # объектные файлы едут с миром и гаснут его остатком
        if t is not None:
            # кроме следимого взглядом
            fld = self.field()
            t.step(fld.shift_at, fld.unexplained_at, attended=rt.gaze.hold["well"])
        return self.world

    # ── фиксация ──
    def _appraise_frame(self, sight) -> None:
        """Разбор кадра раз, остатком шага мира: событие мира двигает химию входом, тем же разбором, что текст и звук;
        обычный кадр — нет (кадры — не реплики). Здесь же памятность."""
        if not bool(sight.fine.z.abs().any()) or self.world["suppressed"]:   # плоский — канал молчит
            return
        wf = self.frame
        if wf is None or wf is self._appraised:
            return
        self._appraised = wf
        if self.event:
            self.rt._appraise_and_apply(float(self.world["surprise"]))
        # заряд из ряда вон — тоже памятен
        c_hist = self._charge_hist
        if c_hist is None:
            c_hist = self._charge_hist = ordinary()
        val = abs(float(self.rt.loop.state.valence))
        if c_hist.out_of_ordinary(val):
            self.memorable = True
        c_hist.add(val, self.when)

    # ── два пути мига ──
    def look_moment(self, frame, frame_right=None, gaze=(0.0, 0.0), body=None,
                    extent: float = 0.0, at=None, own=None, eye=(0.0, 0.0), saccade: bool = False,
                    neck=None, optics=None) -> dict:
        """Миг мира — один взгляд в `gaze` (рад, система головы): поле шагает, вид — в яму вещи, раскладка — картой головы.
        → снимок мига: всё, что нужно `recognise_moment`, не заглядывая в живые органы. `own` — `feel` (не дано —
        чувствуется здесь); `extent` — протяжённость цели, рад; `optics` — закон источника."""
        fr = self.eye_frame(frame, frame_right, optics)[1]
        own = own if own is not None else self.feel(body, at, neck)
        # подряд на устройстве: взгляд → поле → путь
        pend = self._moment_look(fr, gaze)
        if pend is None:
            sight = self.look(fr, gaze)
            world = self.world_step(fr, sight, own, body, eye, saccade, neck)
        else:
            spec, ready, verge = pend
            world = self.world_step(fr, ready, own, body, eye, saccade, neck, look=spec, verge=verge)
            from vision.eye import default_eye, parvo_eye
            g = (float(ready.gaze[0]), float(ready.gaze[1]))
            sight = default_eye().sight_of(SimpleNamespace(out=self.field().look_out, fr=fr, g=g, v=verge, fine=parvo_eye()))
            self._look = (fr, sight)
        self.rt.gaze.marks.inspect(sight.gaze)
        # личность вещи — с поля, всем видом, парво (вентральный путь)
        view = self.field().view()
        self._appraise_frame(sight)
        act = (float(sight.gaze[0]), float(sight.gaze[1]))
        # «та же вещь» — по непрерывности взгляда, не по имени
        dug = self.rt.thing._dig_thing([view], at=act, extent=float(extent))
        from memory.places import head_view
        fld = self.field()                         # громкость мод ⊕ цвет
        head = head_view(sight, np.abs(fld.V.detach().cpu().numpy()), fld.coarse_col())
        layout = self.rt.place._scene_layout(head)
        # проектор строится вне замка ядра: под замком только читается
        bc = self.rt.substrate.belief_core
        if bc is not None:
            bc._projector.prepare(int(view.numel()) if hasattr(view, "numel") else int(np.asarray(view).size))
        # `paired` — у глаза, не у передавшего кадры; без пары дальность nan, сведение 0
        return {"layout": layout,                 # периферия карты головы
                "head": head,            # ожидание места
                "world": world,
                "event": bool(self.event),
                "cut_since": float(world["surprise"]) >= 1.0, "memorable": bool(self.memorable),
                "view": view, "dug": dug,
                "paired": bool(sight.paired),
                "walked": None if body is None else float(body.walked),   # виду места
                "look": {"act": act, "sight": sight}}   # act — рад

    def recognise_moment(self, m: dict) -> dict:
        """Узнавание и память мига по снимку, под замком ядра: что это, вещь — узлом ядра, где я (по раскладке и ходу того
        мига; тело место не двигает), эпизод место ⊗ вещь."""
        with self.rt._core:                         # одна сессия ядра и гиппокампа
            return self._recognise(m)

    def _recognise(self, m: dict) -> dict:
        rt = self.rt
        # где вещь от тела: глаз в голове ⊕ шея
        toward = (float(m["look"]["act"][0]) + float(self._neck_now), float(m["look"]["act"][1]))
        laid = rt.thing._read_dug(m["dug"], scene=m["layout"], toward=toward)
        # наверх — по праву: названа, узнана названной или кадр памятен; безымянный взгляд мысль не толкает. Вещь прежде
        #   места: последним в окно входит самая крупная единица мига (место содержит вещь)
        if laid["name"] or m["memorable"]:
            rt.thing.publish_thing(laid["key"], name=laid["name"], view=m["view"])
        place = rt.place._place_moment(m["layout"], m["walked"], m["event"], m["cut_since"])
        # эпизод индекса — вещь в контексте (Barker & Warburton 2011); событие кончило место — место эпизода прожитое
        where = place["view"] or (f"p{rt.place._place_prev}" if m["event"] and rt.place._place_prev is not None else None)
        if laid["key"] is not None:
            rt.substrate.hippocampus.bind(laid["key"], laid["cells"], m["layout"], toward, m["walked"], where,
                                          laid["name"] if laid["lived"] else None, laid["heard"], ts=float(rt.loop.ts),
                                          felt=float(rt.loop.state.valence))
        return {"paired": m["paired"],
                "world": m["world"],
                "place": place,
                "thing": laid["key"],    # `t{n}`
                "name": laid["name"],
                "conf": laid["conf"]}
