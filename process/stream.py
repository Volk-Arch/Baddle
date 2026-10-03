"""Поток: один тик от кадра до слотов, в порядке, в каком он происходит — ОДИН ВЗГЛЯД НА МИГ, как у человека.

  ① принять кадр — закон источника ⊕ своё движение от тела (`Body`, `Vision.feel`);
  ② куда смотрит глаз в этот миг — держимая точка мира, к которой глаз повернулся навстречу повороту головы (VOR), или
     саккада, которую взгляд наметил прошлым мигом (`_gaze_now`);
  ③ посмотреть — `look_moment` ⊕ `recognise_moment`: одно чтение кадра там, куда смотрит глаз, поле шагает им, вещь узнаётся;
  ④ куда смотреть дальше — процесс взгляда по ЭТОМУ взгляду: слежение (стабилизатор держит взятую вещь), саккада (`_gaze_next`).
"""
from __future__ import annotations

import math

import numpy as np

from process.body import Body


class Stream:
    """Один живой тик. Состояния — тело и взгляд (удержание · протяжённость · последняя фовеа) и
    закон источника последнего тонкого тика."""

    def __init__(self, rt):
        self.rt = rt
        self.body = Body()
        self._eye = None                  # куда глаз смотрел прошлым мигом, рад в системе головы (None — ещё не смотрел)
        self._extent = 0.0                # протяжённость того, на что сел держимый взгляд, рад
        self._last_fovea: dict = {}
        self._depth_law = None

    def _intake(self, depth_law, dt, parvo: bool):
        """① Закон источника ⊕ своё движение от тела: перегрузка, рыскание и поза глаза приезжают одним законом
        этого мига. Тело чувствует одним путём — тонким (`parvo` не чувствует): иначе поворот копился бы вдвое."""
        _dt = float(dt)                   # время мира с прошлого кадра; 0 — ничего не прожито (первый кадр)
        _bl = depth_law or self._depth_law or {}
        # каналы и отолиты — у источника с телом (гироскоп, акселерометр): поворот за тик и продольный толчок, который несёт
        #   ход между взглядами (`Body.feel`). Отолиты меряют силу, тело живёт в мере своего роста: высота глаза — его
        #   анатомия из закона источника, как разнос глаз и угол камеры; ею же — как быстро тело само меняет ход (прожитый
        #   толчок, `Body.see`)
        if not parvo and "yaw_rate" in _bl:
            self.body.yaw = float(_bl["yaw_rate"]) * _dt
            # тангаж — второй канал той же эфферентной копии (гироскоп, носом вверх — плюс); шаг мира прочтёт оба. Позы
            #   тело не спрашивает: глаз держит мир сам
            _dp = float(_bl["pitch_rate"]) * _dt if "pitch_rate" in _bl else 0.0
            eh = float(_bl["eye_h"]) if "eye_h" in _bl else 0.0
            push = float(_bl["g_lon"]) / eh if eh > 0.0 and "g_lon" in _bl else 0.0
            cb = self.rt._cerebellum
            lim = cb.limit("lon") if cb is not None else None
            self.body.reach = float(lim) / eh if lim and eh > 0.0 else None
            # приращение помечено временем мира своего кадра: шаг мира возьмёт интегралы на своём
            self.body.feel(yaw=self.body.yaw, pitch=_dp, dt=_dt, at=(depth_law or {}).get("t"), push=push)
        if depth_law is not None:
            self._depth_law = depth_law

    def _gaze_now(self, own) -> tuple:
        """② Куда глаз смотрит в этот миг → (взгляд, рад в системе головы; поворот глаза в голове с прошлого мига; прыгнул ли).

        Держимая (или намеченная) точка мира за шаг уехала по голове на её собственный поворот — глаз поворачивается навстречу
        (VOR, каналы тела ⊕ шея, `Vision.feel`), и точка остаётся на фовее. Прыжок глаза дальше фовеи — акт взгляда, наметивший
        его прошлым мигом (`_gaze_next`: саккада): на нём магно молчит. Держать нечего — глаз стоит, где
        стоял (в первый миг — в покое глаза, `EYE_REST_DEG`). Точка вышла за орбиту глаза (`EYE_ORBIT_DEG`, орбита тела, не кадра) — держать её нечем."""
        from adapters.eye import EYE_ORBIT_DEG, EYE_REST_DEG, default_eye
        st = self.rt._gaze_hold
        orb = float(np.radians(EYE_ORBIT_DEG))
        turn = own["turn"] if own["turn"] is not None else (0.0, 0.0)
        if st["dir"] is not None:
            st["dir"] = (st["dir"][0] - float(turn[0]), st["dir"][1] - float(turn[1]))     # глаз навстречу голове
            g = st["dir"]
        else:
            g = self._eye if self._eye is not None else (0.0, -float(np.radians(EYE_REST_DEG)))
        jump = float(st["jump"])
        st["jump"] = 0.0
        if own["flip"]:
            # голова обернулась (или вернулась): глаза смотрят с другого конца тела — держать прежнюю точку нечем, и поле берёт
            #   взгляд заново, как на саккаде
            st["dir"] = st["well"] = st["build"] = None
            st["held_s"], st["extent"], st["taken"] = 0.0, 0.0, 0.0
            g = (0.0, -float(np.radians(EYE_REST_DEG)))
        c = (float(np.clip(g[0], -orb, orb)), float(np.clip(g[1], -orb, orb)))
        if c != (float(g[0]), float(g[1])) and st["dir"] is not None:   # точка ушла за орбиту — держать её нечем
            st["dir"] = st["well"] = st["build"] = None
            st["held_s"], st["extent"], st["taken"] = 0.0, 0.0, 0.0
        prev = self._eye
        eye = (0.0, 0.0) if prev is None else (c[0] - prev[0], c[1] - prev[1])
        # прыжок — акт взгляда дальше фовеи, который глаз сделал (или первый взгляд): поле берёт его заново
        saccade = prev is None or jump > float(default_eye().thf) or bool(own["flip"])
        self._eye = c
        return self._eye, eye, saccade

    def _fovea_shown(self, arr, optics) -> dict:
        """Где фовея лежит на кадре левого глаза — рисовальщику ленты (`drive_runner`): доли кадра и радиус фовеи у взгляда долей
        его меньшей стороны — законом камеры источника (`gaze_frac`: объектив ⊕ поворот левого глаза, `optics`). Пиксели — у
        рисовальщика; взгляду они не нужны."""
        from adapters.eye import default_eye, eye_cams, gaze_frac
        left = eye_cams(optics["toe_deg"], optics["tilt_deg"], optics["roll_deg"])[0]
        g, e = self._eye, float(default_eye().thf)
        u, v = gaze_frac(([g[0], g[0] + e], [g[1], g[1]]), arr.shape[:2], optics["fov_deg"], left, optics["lens"])
        h, w = arr.shape[0], arr.shape[1]
        rad = math.hypot((u[1] - u[0]) * w, (v[1] - v[0]) * h)
        return {"cx": round(float(u[0]), 3), "cy": round(float(v[0]), 3), "r": round(rad / min(h, w), 3)}

    def _gaze_next(self, m, ex, own, *, dt) -> None:
        """④ Куда смотреть следующим мигом — процесс взгляда (`saccade.gaze_process`) по ЭТОМУ взгляду (`m` — снимок мига).

        СЛЕЖЕНИЕ: держимая точка мира уехала за шаг сверх поворота головы, на который глаз уже повернулся (VOR): остаток
        поворота мира ⊕ куда сдвинулся кусок, на котором стоит фовея (`InnerEye.held_shift`, стабилизатор: слежение) — туда
        глаз пойдёт; разрыв мира (неожиданность ≥ 1) —
        держать нечего. ПОБУЖДЕНИЕ — со стоячего поля этого взгляда: блуждание (энергия ⊕ остаток против ожидаемой раскладки
        места на карте головы, `Gaze.want_cells`) и РАЗРЫВ продолжения своим каналом (`saccade_field`): что порвалось, зовёт, но
        держимое не держит; МЫСЛЬ ВЕДЁТ — держимая мыслью вещь тянет сверху (`bias_field`);
        ИДУЩЕЕ ТЕЛО тянет взгляд туда, куда идёт (путь — слагаемым). Взгляд держит, пока накопление не зажжёт саккаду; уход
        садится в популяционный вектор накопленного — промах поправит следующее накопление. Торможение возврата не гасит идущую
        фиксацию (`spare`). `ex` — ожидание мига (`Gaze._expectation`)."""
        from adapters.eye import EYE_REST_DEG, cell_dirs, default_eye
        from process.saccade import bias_field, found_extent, gaze_process, saccade_field, spot
        st = self.rt._gaze_hold
        vision = self.rt.vision
        fld = vision.field()
        sight = m["look"]["sight"]
        eye = default_eye()
        d0 = st["dir"]
        if d0 is not None and float(m["world"]["surprise"]) < 1.0:
            s = fld.held_shift(d0)
            turn = own["turn"] if own["turn"] is not None else (0.0, 0.0)
            d0 = st["dir"] = (float(d0[0] + s[0] + turn[0]), float(d0[1] + s[1] + turn[1]))
        else:
            d0 = st["dir"] = st["well"] = st["build"] = None
            st["held_s"], st["extent"], st["taken"] = 0.0, 0.0, 0.0
        mem = self.rt.gaze.want_cells(m["head"], ex)
        prio, broke = saccade_field(sight, field=fld, marks=vision.marks, spare=d0, mem=mem)
        pulls = self.rt.gaze._gaze_bias(ex=ex)
        if pulls:
            prio = bias_field(prio, pulls, sight)
        cx, cy = cell_dirs(sight.ecc, sight.alpha, sight.gaze)
        going = self.rt.gaze._going()
        if going is not None:
            # ИДУЩЕЕ ТЕЛО ТЯНЕТ ВЗГЛЯД ТУДА, КУДА ИДЁТ — это покой взгляда идущего: путь входит слагаемым, пятном карты у точки
            #   пути (`spot`: шириной её клетки, не уже фовеи), и на полном ходу весит как самое заметное в поле (мера, не выбор);
            #   гладкая дорога объяснена и пуста, множить на ней нечего (мерено 09-20: с множителем взгляд стоял на земле впереди
            #   23…36% кадров)
            rest = float(going[2]) * float(prio.max()) * spot(sight, going)
        else:
            rest = np.zeros_like(prio)
        # ПРОЧИЕ ПРОСВЕТЫ ЗОВУТ ВЗГЛЯД (`Gaze._openings`) — у идущего и у стоящего, каждый в доле опоры выбранного: курс берёт один
        #   просвет, взгляд зовут все
        for ox, oy, share in self.rt.gaze._openings():
            rest = rest + share * float(prio.max()) * spot(sight, (ox, oy))
        # ПРИЗРАКИ ЗОВУТ ВЗГЛЯД (`Vision._way`): что-то у пути тела, что поле видит одним свидетелем и не судит, — рассмотреть его
        #   фовеей; рассмотренное ложится в околотелесное пространство и призраком быть перестаёт
        ghost = m["world"]["ghost"]
        if ghost is not None and bool(ghost.any()):
            from core.suppression_posterior import HALF_SATURATED
            rest = rest + HALF_SATURATED * float(prio.max()) * ghost
        # БАЗА ГЛАЗА — покой глаза (Игорь 09-28: звено само стремится к базе, поворот — акт, который стоит усилия; 09-29: у
        #   расслабленного глаза — на пару градусов ниже прямого, `EYE_REST_DEG`): пятно карты там весом обычного побуждения поля,
        #   всегда — где ничего необычного не зовёт, взгляд возвращается домой, и стоящее тело не остаётся у края орбиты; идущему
        #   путь весит больше — как самое заметное в поле
        ordinary = float(prio[prio > 0.0].mean()) if bool((prio > 0.0).any()) else 0.0
        # АКТ ЗОВЁТ И ДЕРЖИТ ВЗГЛЯД (`Acts.wanted`): целевая волна моих звеньев — где руке есть что сделать (внимание ради акта),
        #   там, где её больше всего, весом самого заметного в поле, остальное в доле его, как путь идущего; у держимого она
        #   держит, пока волны не сойдутся. Зовёт акт — домой глаз тянет меньше, в той же мере: база — там, где ничего не зовёт
        wanted = self.rt.acts.wanted(sight)
        calls = 0.0
        if wanted is not None:
            top = float(wanted.max())
            rest = rest + float(prio.max()) * (wanted / top if top > 0.0 else 0.0)
            calls = min(1.0, top)
        rest = rest + (1.0 - calls) * ordinary * spot(sight, (0.0, -float(np.radians(EYE_REST_DEG))))
        region = None
        if d0 is not None:
            # держимое идущей фиксации — фовея ⊕ протяжённость того, на что она села, вокруг её точки. Фиксация на пути едет с
            #   дорогой, как всякая держимая точка мира (оптокинетическое слежение): точка пути тянет взгляд назад саккадой —
            #   пила водителя (Lappi & Lehtonen 2013; Authié & Mestre 2011)
            reach = max(float(eye.thf), float(st["extent"]))
            region = np.hypot(cx - float(d0[0]), cy - float(d0[1])) <= reach
            # СКОЛЬКО ВИДА ПОЛЕ УЖЕ ВЗЯЛО: за шаг поле впитывает долю μ своей ошибки (`A = P + μE`) — на держимом взятое растёт
            #   как 1 − Π(1 − μ); шаг саккады вида не судил (μ = 0) и не берёт
            held = region & np.asarray(sight.seen, dtype=bool)
            if fld._mu0 is not None and bool(held.any()):
                st["taken"] = 1.0 - (1.0 - float(st["taken"])) * (1.0 - float(np.asarray(fld._mu0)[held].mean()))
        # ВЗГЛЯД — ПРОЦЕСС (`gaze_process`): держит, пока накопление не зажжёт саккаду; уходит в популяционный вектор. Копит
        #   место в меру того, сколько вида фиксации поле уже взяло, — а где мир порвал продолжение, сразу, мерой его
        #   необъяснённого
        tore = np.asarray(fld._mu0, dtype=float) * (np.asarray(broke) > 0.0)
        target = gaze_process(prio, rest, st, region, (cx, cy), dt=dt, moment=self.rt.MOMENT_S, broke=broke,
                              taken=1.0 - (1.0 - float(st["taken"])) * (1.0 - tore))
        g0 = (float(sight.gaze[0]), float(sight.gaze[1]))
        if target is not None:
            # САККАДА САДИТСЯ ТУДА, КУДА ЗОВЁТ ПОПУЛЯЦИЯ (Lee, Rohrer & Sparks 1988); промах поправит следующее накопление, как
            #   всякий уход. Протяжённость того, на что взгляд сел, — там же, в масштабе клетки под целью
            at = (float(target[0]) - g0[0], float(target[1]) - g0[1])
            r = int(np.clip(np.searchsorted(sight.edge, float(np.hypot(*at)), side="right") - 1, 0, len(sight.ecc) - 1))
            base = d0 if d0 is not None else g0
            st["jump"] = float(np.hypot(float(target[0]) - base[0], float(target[1]) - base[1]))
            st["dir"] = (float(target[0]), float(target[1]))
            st["taken"] = 0.0                                    # новый вид — поле его ещё не брало
            st["extent"] = found_extent(prio + broke + rest, at, sight.ecc, sight.alpha, sight.edge,
                                        float(sight.edge[r + 1] - sight.edge[r]))
        self._extent = float(st["extent"])

    def feed_frame(self, frame, frame_right=None, depth_law=None, dt: float = 0.18,
                   parvo: bool = False, label=None) -> dict:
        """Один тик → след {thin, paired}; motor и фовею кладёт `feed_video_frame`. В следе только ключи с читателями."""
        self._intake(depth_law, dt, parvo)
        # перцепцию держит парво-поток (живой мир с парой) — тонкий тик глаза не трогает вовсе, он тело и руль:
        #   второй звонящий шагал бы поле тем же или более старым кадром, и время кадра шло бы назад
        if not parvo and self.rt._parvo_owns_scan:
            return {"thin": True}
        arr = np.asarray(frame)
        # ожидание, с которым пришёл миг (ядро читается до шага мира): им целится взгляд (`_gaze_next`)
        ex = self.rt.gaze._expectation()
        at = (depth_law or {}).get("t")               # время мира кадра — часы шага мира и прожитого глаза
        neck = (depth_law or {}).get("neck")          # где голова стояла на теле на ЭТОМ кадре (у тела без шеи ключа нет)
        vision = self.rt.vision
        own = vision.feel(self.body, at, neck)                  # своё движение за шаг — прежде, чем глаз двинется
        gaze, eye, saccade = self._gaze_now(own)
        from adapters.eye import optics_of
        optics = optics_of(self._depth_law or {})             # оптика источника — одним чтением его закона
        self._last_fovea = self._fovea_shown(arr, optics)
        # смотрит каждый кадр, даже если взгляд стоит: в движущемся мире это новый миг, и вид вещи копится кадрами

        # ③ посмотреть — один взгляд этого мига; дальше всё делает глаз
        m = vision.look_moment(arr, label=label, frame_right=frame_right, gaze=gaze,
                               body=self.body, extent=self._extent, at=at, own=own, eye=eye,
                               saccade=saccade, neck=neck, optics=optics)
        # узнавание мига (`recognise_moment`) — здесь же, подряд: поправку позы от места хозяин тела вносит сразу
        vision.recognise_moment(m)
        # что сделал мой акт — миг этого взгляда и закон кадра (что мир применил из звеньев, его исходы)
        self.rt.acts.moment(m, depth_law, float(dt))
        self.rt.vision.cone.follow(self.body.take_fix())    # ближнее пространство едет с телом, а не с картой мест
        # файл вещи, на которой стоит глаз, держит внимание: следующий шаг мира его не гасит
        #   (`ThingField.step(attended=…)`), пока фиксация едет за ней; рядом — её вид этого мига: слово учителя,
        #   сказанное вслед взгляду, назовёт вещь им (`ThingFloor.name_attended`)
        dug = m["dug"]
        st = self.rt._gaze_hold
        st["well"], st["view"] = (int(dug["w"]), m["view"]) if dug is not None else (None, None)
        # ④ куда смотреть дальше — по этому взгляду
        self._gaze_next(m, ex, own, dt=dt)
        # `paired` в следе: читатель видит, живы ли дальность и сведение в этом кадре, а не натыкается на `nan`
        return {"thin": False, "paired": bool(m["paired"])}
