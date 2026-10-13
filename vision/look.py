"""Зрение (`rt.vision`): глаз ⊕ стоячее поле — что видит миг (`see`): взгляд ⊕ шаг стоячего поля ⊕ клетки пути одним
чтением, и всё, что едет с миром (путь тела, метки осмотра, файлы вещей, шаг тела), событие мира, вид вещи под фовеей, карта
головы для места. Миг целиком ставит дом (`house/moment`). Держит разложение, взгляд, стоячее поле, прожитое шага (`world`),
`event` · `memorable`, истории неожиданности и заряда."""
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
        self.world = None                # shift · surprise · explained · путь
        self.event = False               # неожиданность из ряда вон
        self.memorable = False           # событие ⊕ заряд
        self._appraised = None
        self._surprise_hist = None
        self._charge_hist = None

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

    # ── шаг мира ──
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
        rt.head.turn(own, neck, rt.path)
        forward = on_head(np.pi if back else 0.0, 0.0, rt.head.neck)
        # набегает только на идущее тело: без отолитов (`g_lat` закона источника) тела нет
        goes = rt.law is not None and "g_lat" in rt.law
        # путь читает клетки одной записью с шагом поля
        rd = rt.path.reader(np.shape(sight.seen))
        w = self.field().step(sight, turn=turn, eye=eye, saccade=saccade, forward=forward if goes else None,
                              reader=rd if body is not None else None,
                              rargs=rt.path.cells_args(sight, step_s, body) if body is not None else None,
                              look=look, verge=verge)
        fld = self.field()
        self.rt.gaze.marks.carry(fld.shift_at, fld.unexplained_at, step_s)   # метки едут с миром и тают его остатком
        self.frame = fr
        # одним присвоением: тонкий тик не должен видеть словаря без ключей пути
        self.world = {"shift": (float(w["shift"][0]), float(w["shift"][1])),
                      "surprise": float(w["surprise"]), "explained": float(w["explained"]),
                      "suppressed": bool(w["suppressed"]),   # магно молчало (саккада)
                      **rt.path.read(step_s, w["cells"])}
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
            hist.add(sp, rt.head.when)
        rt.thing.carry(self.field().shift_at, step_s, rt.gaze.hold["well"])   # файлы вещей едут с миром, кроме следимого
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
        c_hist.add(val, self.rt.head.when)

    # ── что видит миг ──
    def see(self, frame, frame_right, gaze, body, own, eye=(0.0, 0.0), saccade: bool = False, neck=None,
            optics=None) -> dict:
        """Один взгляд в `gaze` (рад, система головы): поле шагает, вид вещи — следом фовеи, карта головы — месту. `own` —
        своё движение головы (`Head.feel`); `optics` — закон источника; вещь — докуда поле держит то же, что под фовеей
        (`InnerEye.reach`). → снимок мига: всё, что нужно памяти, акту и взгляду, не заглядывая в живые органы."""
        fr = self.eye_frame(frame, frame_right, optics)[1]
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
        # личность вещи — с поля, следом фовеи в протяжённости цели, парво (вентральный путь)
        from vision.eye import default_eye
        reach = max(float(default_eye().thf), self.field().reach())             # вещь — докуда поле держит то же
        view = self.field().view(reach)
        self._appraise_frame(sight)
        from memory.places import head_view, layout
        fld = self.field()                         # громкость мод ⊕ цвет
        head = head_view(sight, np.abs(fld.V.detach().cpu().numpy()), fld.coarse_col())
        surprise = float(world["surprise"])
        # `paired` — у глаза, не у передавшего кадры; без пары дальность nan, сведение 0
        return {"head": head,                     # карта головы: ожидание места — взгляду
                "layout": layout(head),           # раскладка — месту
                "world": world,
                # событие мира — неожиданность шага, когда она из ряда вон (от `TORN` — разрыв); иначе 0
                "event": surprise if self.event else 0.0, "memorable": bool(self.memorable),
                "view": view,
                # где вещь: направление взгляда, рад (та же вещь — по непрерывности взгляда) ⊕ протяжённость, рад
                "at": (float(sight.gaze[0]), float(sight.gaze[1]), float(reach)),
                "paired": bool(sight.paired),
                "walked": None if body is None else float(body.walked),   # виду места
                "look": {"act": (float(sight.gaze[0]), float(sight.gaze[1])), "sight": sight}}
