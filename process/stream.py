"""Поток: один тик от кадра до слотов, в порядке, в каком он происходит — ОДИН ВЗГЛЯД НА МИГ, как у человека.

  ① принять кадр — закон источника ⊕ своё движение от тела (`Body`, `Vision.feel`);
  ② куда смотрит глаз в этот миг — держимая точка мира, к которой глаз повернулся навстречу повороту головы (VOR), или
     посадка, которую взгляд наметил прошлым мигом (`_gaze_now`);
  ③ посмотреть — `look_moment` ⊕ `recognise_moment`: одно чтение кадра там, куда смотрит глаз, поле шагает им, вещь узнаётся;
  ④ куда смотреть дальше — процесс взгляда по ЭТОМУ взгляду: слежение, поправка посадки, саккада (`_gaze_next`).
"""
from __future__ import annotations

import os

import math

import numpy as np

from process.body import Body


class Stream:
    """Один живой тик. Состояния — тело и взгляд (удержание · посадка · протяжённость · последняя фовеа) и
    закон источника последнего тонкого тика."""

    def __init__(self, rt):
        self.rt = rt
        self.body = Body()
        self._eye = None                  # куда глаз смотрел прошлым мигом, рад в системе головы (None — ещё не смотрел)
        self._extent = 0.0                # протяжённость того, на что сел держимый взгляд, рад
        self._settled = True              # осел ли взгляд этого мига (посадка кончена): у осевшего читается личность
        self._last_fovea: dict = {}
        self._depth_law = None
        self._seat_pitch_prev = None      # посадка прошлого тика — смена посадки есть свой поворот по тангажу
        self._g_prev = None               # сила на отолитах прошлого тика — та же тик в тик: сиденье неподвижно
        self._frame_wide = None

    def _intake(self, depth_law, dt, frame_wide, parvo: bool):
        """① Закон источника ⊕ своё движение от тела: перегрузка, рыскание и поза глаза приезжают одним законом
        этого мига. Тело чувствует одним путём — тонким (`parvo` не чувствует): иначе поворот копился бы вдвое."""
        _dt = float(dt)                   # время мира с прошлого кадра; 0 — ничего не прожито (первый кадр)
        _bl = depth_law or self._depth_law or {}
        # источник без тела (настольная пара) отолитов не даёт: скорость не ведётся вовсе, а не «ускорение ноль»
        if not parvo and "g_lon" in _bl:
            g_lon, g_lat = float(_bl["g_lon"]), float(_bl["g_lat"])
            # отолиты ведут скорость между чтениями поля — ожидание тела; саму скорость читает поле на шаге мира
            #   (`Vision.world_step`): один интеграл отолитов плывёт с тангажом
            # НЕПОДВИЖНОЕ СИДЕНЬЕ — тело стоит (62, 09-24): катящееся колесо трясёт кузов всегда, стоящего не трясёт ничто, и
            #   сила на отолитах тик в тик та же (мерено на десяти записях: у стоящего тела 94% тиков, на ходу — 2 из 20 тыс.).
            #   Постоянная сила неподвижного сиденья — наклон дороги, не толчок: её отолиты не несут, а ход падает к покою не
            #   быстрее, чем тело само останавливается, — прожитым продольным толчком (`Cerebellum.push_limit`; не прожит —
            #   ход стоит): одиночный тик тишины на ходу стоит ~0.05 м/с, а не хода. ⊗ Отолиты, несущие ход и у стоящего (до
            #   09-24): наклон дороги стоя 0.01…0.16 м/с², глаз тянет обратно лишь за прожитое время хода (9.5 с) — стоящему
            #   0.5…1.5 м/с (на записи `carla_live_taken` p50 0.93, p90 1.46; глаз же стоя читает ноль, ±0.006 разноса за шаг),
            #   и набегание на ложном ходу тормозило каждый трог за фургоном (09-23 живьём)
            still = self._g_prev == (g_lon, g_lat)
            self._g_prev = (g_lon, g_lat)
            # ХОД СО ЗНАКОМ (09-24): назад — минус; отолиты несут его в обе стороны (⊗ ход вперёд-только, до 09-24: пятящееся
            #   тело читало ход 0 на 5 м/с назад, а шум силы у стоящего, обрезанный нулём, копился в ложный ход вперёд)
            if self.body.v == self.body.v:                    # отолиты интегрируют на известную скорость; неизвестную задаёт глаз
                v0 = float(self.body.v)
                if still:
                    cb = self.rt._cerebellum
                    stop = cb.push_limit() if cb is not None else None
                    fall = float(stop) * _dt if stop is not None else 0.0
                    self.body.v = v0 - math.copysign(min(abs(v0), fall), v0)    # к покою — с любой стороны
                else:
                    self.body.v = v0 + g_lon * _dt
            _w = _bl.get("yaw_rate")
            if _w is None:                    # гироскопа нет — центростремительное
                _w = (g_lat / self.body.v) if self.body.v > 0.5 else 0.0
            self.body.yaw = float(_w) * _dt
            # смена посадки (тангаж) — вторая ось той же эфферентной копии; шаг мира прочтёт обе
            _sp = _bl.get("seat_pitch")
            _dp = (-(float(_sp) - float(self._seat_pitch_prev))
                   if _sp is not None and self._seat_pitch_prev is not None else 0.0)
            self._seat_pitch_prev = None if _sp is None else float(_sp)
            # приращение помечено временем мира своего кадра: шаг мира возьмёт интегралы на своём
            self.body.feel(yaw=self.body.yaw, pitch=_dp, dt=_dt, at=(depth_law or {}).get("t"))
        _b = _bl.get("baseline")
        if _b is not None:
            self.body.baseline = float(_b)    # разнос глаз — масштаб тела, объявлен тем, кто ставит камеры
        if frame_wide is not None:
            self._frame_wide = frame_wide
        if depth_law is not None:
            self._depth_law = depth_law

    def _gaze_now(self, own) -> tuple:
        """② Куда глаз смотрит в этот миг → (взгляд, рад в системе головы; поворот глаза в голове с прошлого мига; прыгнул ли).

        Держимая (или намеченная) точка мира за шаг уехала по голове на её собственный поворот — глаз поворачивается навстречу
        (VOR, каналы тела ⊕ шея, `Vision.feel`), и точка остаётся на фовее. Прыжок глаза дальше фовеи — акт взгляда, наметивший
        его прошлым мигом (`_gaze_next`: саккада или поправка посадки): на нём магно молчит. Держать нечего — глаз стоит, где
        стоял (в первый миг — прямо). Точка вышла за орбиту глаза (`EYE_ORBIT_DEG`, орбита тела, не кадра) — держать её нечем.
        BADDLE_EYE_POSE для замеров: `random` — слепой соперник взгляда; `0` — взгляд прямо (прежний прямой взгляд поля)."""
        from adapters.eye import EYE_ORBIT_DEG, default_eye
        st = self.rt._gaze_hold
        orb = float(np.radians(EYE_ORBIT_DEG))
        turn = own["turn"] if own["turn"] is not None else (0.0, 0.0)
        if st["dir"] is not None:
            st["dir"] = (st["dir"][0] - float(turn[0]), st["dir"][1] - float(turn[1]))     # глаз навстречу голове
            g = st["dir"]
        else:
            g = self._eye if self._eye is not None else (0.0, 0.0)
        jump = float(st["jump"])
        st["jump"] = 0.0
        _pose = os.environ.get("BADDLE_EYE_POSE", "1")
        if _pose == "random":
            g = (float(np.random.uniform(-orb, orb)), float(np.random.uniform(-orb, orb)))
        elif _pose == "0":
            g = (0.0, 0.0)
        c = (float(np.clip(g[0], -orb, orb)), float(np.clip(g[1], -orb, orb)))
        if c != (float(g[0]), float(g[1])) and st["dir"] is not None:   # точка ушла за орбиту — держать её нечем
            st["dir"] = st["land"] = st["well"] = st["build"] = None
            st["held_s"], st["extent"] = 0.0, 0.0
        prev = self._eye
        eye = (0.0, 0.0) if prev is None else (c[0] - prev[0], c[1] - prev[1])
        # прыжок — акт взгляда дальше фовеи, который глаз сделал (или первый взгляд): поле берёт его заново; глаз, прибитый
        #   замером к оси, не прыгает
        saccade = prev is None or (_pose == "1" and jump > float(default_eye().thf)) or _pose == "random"
        self._eye = c
        return self._eye, eye, saccade

    def _fovea_shown(self, arr) -> dict:
        """Где фовея лежит на остром кадре — рисовальщику ленты (`drive_runner`): доли кадра и радиус фовеи долей его меньшей
        стороны. Пиксели — у рисовальщика; взгляду они не нужны."""
        from adapters.eye import SHARP_CAM, default_eye, focal_px
        from process.saccade import gaze_frac
        fov = (self._depth_law or {}).get("fov_deg") or SHARP_CAM[1]
        gx, gy = gaze_frac(self._eye, arr.shape[:2], fov)
        rad = focal_px(fov, arr.shape[1]) * math.tan(float(default_eye().thf))
        return {"cx": round(float(gx), 3), "cy": round(float(gy), 3), "r": round(rad / min(arr.shape[0], arr.shape[1]), 3)}

    def _gaze_next(self, m, ex, own, *, dt) -> None:
        """④ Куда смотреть следующим мигом — процесс взгляда (`saccade.gaze_process`) по ЭТОМУ взгляду (`m` — снимок мига).

        СЛЕЖЕНИЕ: держимая точка мира уехала за шаг сверх поворота головы, на который глаз уже повернулся (VOR): остаток
        поворота мира ⊕ ход вперёд в её клетке (`InnerEye.shift_at`) — туда глаз пойдёт; разрыв мира (неожиданность ≥ 1) —
        держать нечего. ПОБУЖДЕНИЕ — со стоячего поля этого взгляда: остаток ⊕ энергия ⊕ остаток против ожидаемой раскладки
        места (на карте головы, `InnerEye.want_cells`); МЫСЛЬ ВЕДЁТ — держимая мыслью вещь тянет сверху (`bias_field`);
        ИДУЩЕЕ ТЕЛО тянет взгляд туда, куда идёт (путь — слагаемым). Взгляд держит, пока накопление не зажжёт саккаду; уход
        сажается оседанием ландшафта от популяционного вектора накопленного; ПОПРАВКА ПОСАДКИ — из этого же взгляда (глаз сел,
        увидел, поправляется следующим мигом, как корректирующая саккада зверя). Торможение возврата не гасит идущую фиксацию
        (`spare`). `ex` — ожидание мига (`Gaze._expectation`)."""
        from adapters.eye import cell_dirs, default_eye
        from process.saccade import bias_field, gaze_process, land_step, saccade_field, settle_landing, spot
        st = self.rt._gaze_hold
        vision = self.rt.vision
        fld = vision.field()
        sight = m["look"]["sight"]
        eye = default_eye()
        d0 = st["dir"]
        if d0 is not None and float(m["world"]["surprise"]) < 1.0:
            s = fld.shift_at([d0])[0]
            turn = own["turn"] if own["turn"] is not None else (0.0, 0.0)
            d0 = st["dir"] = (float(d0[0] + s[0] + turn[0]), float(d0[1] + s[1] + turn[1]))
        else:
            d0 = st["dir"] = st["land"] = st["well"] = st["build"] = None
            st["held_s"], st["extent"] = 0.0, 0.0
        mem = fld.want_cells(m["head"], self.rt.gaze.expected_layout(ex))
        prio = saccade_field(sight, field=fld, spare=d0, mem=mem)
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
        # БАЗА ГЛАЗА — центр орбиты (Игорь 09-28: звено само стремится к базе, поворот — акт, который стоит усилия): пятно карты в
        #   центре орбиты весом обычного побуждения поля, всегда — где ничего необычного не зовёт, взгляд возвращается домой, и
        #   стоящее тело не остаётся у края орбиты (⊗ до 09-28 у стоящего тела покоя взгляда не было вовсе: живьём в потоке машин
        #   глаз уходил за орбиту и тянул за собой голову в упор); идущему путь весит больше — как самое заметное в поле
        ordinary = float(prio[prio > 0.0].mean()) if bool((prio > 0.0).any()) else 0.0
        rest = rest + ordinary * spot(sight, (0.0, 0.0))
        region = None
        if d0 is not None:
            reach = max(float(fld._fovea), float(st["extent"]))
            if going is not None and float(np.hypot(float(going[0]) - d0[0], float(going[1]) - d0[1])) <= reach:
                # ВЗГЛЯД ОТДЫХАЕТ НА ПУТИ: фиксация, держащая точку пути, не едет с дорогой (дорога течёт под взглядом) — она
                #   оседает на точку пути за миг: идущий и думающий смотрит туда, куда идёт, и почти не двигает глазами
                k = min(1.0, float(dt) / float(self.rt.MOMENT_S))
                d0 = st["dir"] = (d0[0] + (float(going[0]) - d0[0]) * k, d0[1] + (float(going[1]) - d0[1]) * k)
            # держимое идущей фиксации — фовея ⊕ протяжённость того, на что она села (`land_step`), вокруг её точки
            region = np.hypot(cx - float(d0[0]), cy - float(d0[1])) <= reach
        # ВЗГЛЯД — ПРОЦЕСС (`gaze_process`): держит, пока накопление не зажжёт саккаду; уходит в популяционный вектор
        target = gaze_process(prio, rest, st, region, (cx, cy), dt=dt, moment=self.rt.MOMENT_S)
        g0 = (float(sight.gaze[0]), float(sight.gaze[1]))
        if target is not None:
            # саккада садится оседанием ландшафта от популяционного вектора, в масштабе клетки под ним
            x, y, sig0 = settle_landing(prio + rest, (target[0] - g0[0], target[1] - g0[1]), sight.ecc, sight.alpha, sight.edge)
            new = (g0[0] + x, g0[1] + y)
            base = d0 if d0 is not None else g0
            st["jump"] = float(np.hypot(new[0] - base[0], new[1] - base[1]))
            st["dir"] = new
            st["land"], st["last"], st["extent"] = sig0, None, 0.0
        elif st["land"] and d0 is not None:
            # ПОПРАВКА ПОСАДКИ — из этого взгляда: глаз сел, увидел — и поправляется следующим мигом (корректирующая саккада
            #   зверя идёт после взгляда). Посадка кончается, когда поправка стала тоньше фовеи (тоньше глаз не правит) или
            #   перестала сжиматься (неподвижной точки нет); первая поправка — всегда. Протяжённость найденного — по ней же.
            ox, oy, st["extent"] = land_step(sight, st["land"])
            step = float(np.hypot(ox, oy))
            if st["last"] is not None and (step < float(eye.thf) or step >= st["last"]):
                st["land"] = None
            else:
                st["dir"] = (st["dir"][0] + ox, st["dir"][1] + oy)
                st["last"], st["jump"] = step, step
        self._extent = float(st["extent"])
        self._settled = st["land"] is None           # следующий взгляд — осевший, если посадка кончена

    def feed_frame(self, frame, frame_right=None, depth_law=None, dt: float = 0.18,
                   parvo: bool = False, frame_wide=None, label=None) -> dict:
        """Один тик → след {thin, paired}; motor и фовею кладёт `feed_video_frame`. В следе только ключи с читателями."""
        self._intake(depth_law, dt, frame_wide, parvo)
        # перцепцию держит парво-поток (живой мир с парой) — тонкий тик глаза не трогает вовсе, он тело и руль:
        #   второй звонящий шагал бы поле тем же или более старым кадром, и время кадра шло бы назад
        if not parvo and self.rt._parvo_owns_scan:
            return {"thin": True}
        arr = np.asarray(frame)
        # ожидание, с которым пришёл миг (ядро читается до шага мира): им целится взгляд (`_gaze_next`)
        ex = self.rt.gaze._expectation()
        at = (depth_law or {}).get("t")               # время мира кадра — часы шага мира и прожитого глаза
        neck = (depth_law or {}).get("neck")          # где голова стояла на теле на ЭТОМ кадре (у тела без шеи ключа нет)
        tilt = (depth_law or {}).get("tilt")          # насколько голова наклонена к плечу на этом кадре (у тела без наклона ключа нет)
        nod = (depth_law or {}).get("nod")            # насколько голова кивнута на этом кадре (у тела без кивка ключа нет)
        vision = self.rt.vision
        own = vision.feel(self.body, at, neck, tilt, nod)       # своё движение за шаг — прежде, чем глаз двинется
        gaze, eye, saccade = self._gaze_now(own)
        self._last_fovea = self._fovea_shown(arr)
        # смотрит каждый кадр, даже если взгляд стоит: в движущемся мире это новый миг, и вид вещи копится кадрами

        # темп — доля проектной скорости источника; источник, который не едет (настольная пара), её не
        #   объявляет — тогда темп ноль, а не выдуманный ход
        _law = self._depth_law
        if _law and "v_design" in _law and self.body.v == self.body.v:     # скорости нет — темпа нет
            self.body.pace = float(np.clip(abs(float(self.body.v)) / float(_law["v_design"]), 0.0, 1.2))
        else:
            self.body.pace = 0.0

        # ③ посмотреть — один взгляд этого мига; дальше всё делает глаз
        law = self._depth_law or {}
        m = vision.look_moment(arr, label=label, frame_right=frame_right, frame_wide=self._frame_wide, gaze=gaze,
                               body=self.body, extent=self._extent, at=at, settled=self._settled, own=own, eye=eye,
                               saccade=saccade, neck=neck, tilt=tilt, nod=nod, fov_deg=law.get("fov_deg"),
                               wide_fov=law.get("wide_fov"), planes=law.get("planes"))
        # узнавание мига (`recognise_moment`) — здесь же, подряд: поправку позы от места хозяин тела вносит сразу
        vision.recognise_moment(m)
        self.body.take_fix()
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
