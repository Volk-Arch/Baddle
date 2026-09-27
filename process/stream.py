"""Поток: один тик от кадра до слотов, в порядке, в каком он происходит.

  ① принять кадр — закон источника ⊕ своё движение от тела (`Body`);
  ② взгляд мига — шаг мира ⊕ держать фиксацию (она едет за точкой мира) или уйти (`process/saccade`);
  ③ посмотреть — `look_moment` ⊕ `recognise_moment`: один взгляд этого мига.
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
        self._gaze = (0.5, 0.5)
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

    def _select_gaze(self, arr, right=None, wide=None, ex=None, at=None, neck=None, tilt=None, nod=None, *, dt):
        """② Взгляд этого мига → точка фиксации долей кадра (та же единица, что у саккадного поля и фиксации).

        Взгляд — процесс (`saccade.gaze_process`): держит то, на что сел, пока накопление побуждения не зажжёт саккаду; уход
        сажается этим же мигом оседанием ландшафта от популяционного вектора накопленного, поправки посадки — следующими
        мигами, как корректирующий взгляд зверя. Держимая фиксация едет за точкой мира (VOR ⊕ OKR ⊕ слежение) тем же
        ходом, что метки осмотра (`InnerEye.shift_at`); разрыв мира (неожиданность ≥ 1) или уход точки за кадр острой
        камеры — держать нечего. Торможение возврата не гасит идущую фиксацию (`spare`). Мысль, вещи и путь тянут взгляд
        сверху (`_gaze_bias`, путь — слагаемым). `ex` — снимок ожидания этого мига (`Runtime._expectation`); `at` — время
        мира кадра: на нём шаг мира берёт интегралы тела."""
        from adapters.eye import cell_dirs, default_eye
        from process.saccade import (bias_field, gaze_frac, gaze_process, land_step, saccade_field,
                                     settle_landing, fovea_radius as _fov_r)
        arr = np.asarray(arr)
        sh, sw = arr.shape[0], arr.shape[1]
        # оптика — из закона источника (протокол: чего источник не объявил, того нет); без закона глаз читает кадр
        #   камерами самого тела
        law = self._depth_law or {}
        fov, wfov, planes = law.get("fov_deg"), law.get("wide_fov"), law.get("planes")
        rad = max(6, int(_fov_r((sh, sw), fov)))
        rx, ry = rad / sw, rad / sh                  # орбита: фовея целиком внутри источника
        st = self.rt._gaze_hold
        vision = self.rt.vision
        # падение взгляда — падение органа: оно обязано быть видно, а не глотаться взглядом в центр кадра
        _, _fr, _pre = vision.eye_frame(arr, right, wide, fov_deg=fov, wide_fov=wfov, planes=planes)
        # шаг мира — здесь, раз на кадр: каналы тела входят приором поворота, и тело делает шаг пути;
        #   ландшафт взгляда — остаток стоячего поля без осмотренного
        vision.world_step(_fr, _pre, body=self.body, at=at, neck=neck, tilt=tilt, nod=nod)
        fld = vision.field()
        d0 = st["dir"]
        if d0 is not None and float(vision.world["surprise"]) < 1.0:
            s = fld.shift_at([d0])[0]
            d0 = st["dir"] = (float(d0[0] + s[0]), float(d0[1] + s[1]))
        else:
            d0 = st["dir"] = st["land"] = st["well"] = st["build"] = None
            st["held_s"], st["extent"] = 0.0, 0.0
        # ПОБУЖДЕНИЕ ВЗГЛЯДА — всё со стоячего поля: остаток ⊕ энергия ⊕ остаток против ожидаемой раскладки места (предсказание —
        #   в поле); МЫСЛЬ ВЕДЁТ — держимая мыслью вещь тянет сверху (`bias_field`, множитель — цель)
        want = self.rt.gaze.expected_layout(ex)
        prio = saccade_field(arr, sight=_pre, field=fld, spare=d0, want=want)
        pulls = self.rt.gaze._gaze_bias(arr, ex=ex)
        if pulls:                            # поле зрения — у разложения кадра (`Frames.fov`)
            prio = bias_field(prio, pulls, arr.shape[:2], _fr.fov, _pre)
        cx, cy = cell_dirs(_pre.ecc, _pre.alpha, _pre.gaze)
        going = self.rt.gaze._going()
        if going is not None:
            # ИДУЩЕЕ ТЕЛО ТЯНЕТ ВЗГЛЯД ТУДА, КУДА ИДЁТ — это покой взгляда идущего: путь входит слагаемым, пятном шириной фовеи
            #   вокруг точки пути, и на полном ходу весит как самое заметное в поле (мера, не выбор); гладкая дорога объяснена и
            #   пуста, множить на ней нечего (мерено 09-20: с множителем взгляд стоял на земле впереди 23…36% кадров)
            d2 = (cx - float(going[0])) ** 2 + (cy - float(going[1])) ** 2
            rest = float(going[2]) * float(prio.max()) * np.exp(-d2 / (2.0 * float(fld._fovea) ** 2))
        else:
            rest = np.zeros_like(prio)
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
        eye = default_eye()
        if target is not None:
            # саккада садится оседанием ландшафта от популяционного вектора, в масштабе клетки под ним
            g0 = (float(_pre.gaze[0]), float(_pre.gaze[1]))
            x, y, sig0 = settle_landing(prio + rest, (target[0] - g0[0], target[1] - g0[1]), _pre.ecc, _pre.alpha, _pre.edge)
            st["dir"] = (g0[0] + x, g0[1] + y)
            st["land"], st["last"], st["extent"] = sig0, None, 0.0
        elif st["land"] and st["seen"] is not None:
            # ПОПРАВКА ПОСАДКИ — из того, что глаз увидел, сев: фиксация прошлого мига (`st["seen"]`) оседает в масштабе запуска
            #   с места, где глаз стоял, — корректирующая саккада зверя идёт ПОСЛЕ взгляда. ⊗ До 09-27 — отдельный взгляд посадки
            #   в тот же миг, до фиксации: третье чтение кадра в 11% тиков, на 0.34° (p50) от фиксации (запись кольца). Посадка
            #   кончается, когда поправка стала тоньше фовеи (тоньше глаз не правит) или перестала сжиматься (неподвижной точки
            #   нет); первая поправка — всегда. Протяжённость найденного — по ней же.
            ox, oy, st["extent"] = land_step(arr, st["seen"], st["land"])
            step = float(np.hypot(ox, oy))
            if st["last"] is not None and (step < float(eye.thf) or step >= st["last"]):
                st["land"] = None
            else:
                st["dir"] = (st["dir"][0] + ox, st["dir"][1] + oy)
                st["last"] = step
        if st["dir"] is None:                        # взгляду не на что сесть (ни поля, ни побуждения) — смотрит прямо
            st["dir"] = (float(_pre.gaze[0]), float(_pre.gaze[1]))
        gx, gy = gaze_frac(st["dir"], arr.shape[:2], _fr.fov)
        # BADDLE_EYE_POSE для замеров: `random` — слепой соперник взгляда; `0` — взгляд прямо (парный замер
        #   на одном населении клеток)
        _pose = os.environ.get("BADDLE_EYE_POSE", "1")
        if _pose == "random":
            gx, gy = float(np.random.uniform(rx, 1.0 - rx)), float(np.random.uniform(ry, 1.0 - ry))
        elif _pose == "0":
            gx, gy = 0.5, 0.5
        cx, cy = float(np.clip(gx, rx, 1.0 - rx)), float(np.clip(gy, ry, 1.0 - ry))
        if (cx, cy) != (float(gx), float(gy)):       # точка ушла за кадр острой камеры — держать её нечем
            st["dir"] = st["land"] = st["well"] = st["build"] = None
            st["held_s"], st["extent"] = 0.0, 0.0
        gx, gy = cx, cy
        self._extent = float(st["extent"])
        self._settled = st["land"] is None           # посадка кончена — взгляд осел на том, на что сел
        self._gaze = (gx, gy)                        # доля кадра, не угол
        self._last_fovea = {"cx": round(gx, 3), "cy": round(gy, 3), "r": round(rad / min(sh, sw), 3)}
        return gx, gy, sh, sw

    def feed_frame(self, frame, frame_right=None, depth_law=None, dt: float = 0.18,
                   parvo: bool = False, frame_wide=None, label=None) -> dict:
        """Один тик → след {thin, paired}; motor и фовею кладёт `feed_video_frame`. В следе только ключи с читателями."""
        self._intake(depth_law, dt, frame_wide, parvo)
        # перцепцию держит парво-поток (живой мир с парой) — тонкий тик глаза не трогает вовсе, он тело и руль:
        #   второй звонящий шагал бы поле тем же или более старым кадром, и время кадра шло бы назад
        if not parvo and self.rt._parvo_owns_scan:
            return {"thin": True}
        arr = np.asarray(frame)
        # ожидание, с которым пришёл миг (ядро читается до шага мира): им целится взгляд (`_select_gaze`)
        ex = self.rt.gaze._expectation()
        at = (depth_law or {}).get("t")               # время мира кадра — часы шага мира и прожитого глаза
        neck = (depth_law or {}).get("neck")          # где голова стояла на теле на ЭТОМ кадре (у тела без шеи ключа нет)
        tilt = (depth_law or {}).get("tilt")          # насколько голова наклонена к плечу на этом кадре (у тела без наклона ключа нет)
        nod = (depth_law or {}).get("nod")            # насколько голова кивнута на этом кадре (у тела без кивка ключа нет)
        gx, gy, H, W = self._select_gaze(arr, frame_right, self._frame_wide, ex, at=at, neck=neck, tilt=tilt, nod=nod, dt=dt)
        # смотрит каждый кадр, даже если взгляд стоит: в движущемся мире это новый миг, и вид вещи копится кадрами

        # темп — доля проектной скорости источника; источник, который не едет (настольная пара), её не
        #   объявляет — тогда темп ноль, а не выдуманный ход
        _law = self._depth_law
        if _law and "v_design" in _law and self.body.v == self.body.v:     # скорости нет — темпа нет
            self.body.pace = float(np.clip(abs(float(self.body.v)) / float(_law["v_design"]), 0.0, 1.2))
        else:
            self.body.pace = 0.0

        # ③ посмотреть — дальше всё делает глаз
        m = self.rt.vision.look_moment(arr, label=label, frame_right=frame_right, frame_wide=self._frame_wide,
                                       gaze=self._gaze, body=self.body, extent=self._extent, at=at,
                                       settled=self._settled)
        # узнавание мига (`recognise_moment`) — здесь же, подряд: поправку позы от места хозяин тела вносит сразу
        self.rt.vision.recognise_moment(m)
        self.body.take_fix()
        # файл вещи, на которой стоит глаз, держит внимание: следующий шаг мира его не гасит
        #   (`ThingField.step(attended=…)`), пока фиксация едет за ней; рядом — её вид этого мига: слово учителя,
        #   сказанное вслед взгляду, назовёт вещь им (`ThingFloor.name_attended`)
        dug = m["dug"]
        st = self.rt._gaze_hold
        st["well"], st["view"] = (int(dug["w"]), m["view"]) if dug is not None else (None, None)
        st["seen"] = m["look"]["sight"]              # фиксация этого мига — ею глаз поправит посадку следующим (`_select_gaze`)
        # `paired` в следе: читатель видит, живы ли дальность и сведение в этом кадре, а не натыкается на `nan`
        return {"thin": False, "paired": bool(m["paired"])}
