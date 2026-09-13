"""ПОТОК — ОДИН ТИК ОТ КАДРА ДО СЛОТОВ, И БОЛЬШЕ НИЧЕГО.

⭐ ЗАЧЕМ ОН ОДИН ФАЙЛ (Игорь 08-28: «а мы не можем нужное собрать где-то в одном месте, остальное
тупо выпилить? нас держит только разбиение файлов»). До этого дня тик жил в `process/video`
(840 строк) классом `VideoStream(LettersFloor)` — то есть НАСЛЕДОВАЛ этаж букв (749) и тянул за
собой рисование (150). Разделить их было нельзя по построению, и всякий раз, когда я шёл по тракту,
внутренности приговорённых файлов читались как живая работа.

⊙ Здесь собрано ровно то, что в ЦЕЛЕВОЙ, и в том порядке, в каком оно происходит:

    ① ПРИНЯТЬ КАДР   закон источника ⊕ своё движение от тела (`Body`)
    ② ВЗГЛЯД МИГА    шаг мира ⊕ держать фиксацию (она едет за точкой мира) или уйти — `process/saccade`
    ③ СДВИНУТЬ МЕСТО эгодвижение двигает карту мест, а не рисует вторую
    ④ ПОСМОТРЕТЬ     `feed_visual_field` — ОДНА фиксация этого мига, и это уже глаз

⊗ ЧЕГО ЗДЕСЬ НЕТ И ПОЧЕМУ (каждое — вердикт, а не забывчивость):
  · ЧТЕНИЕ СТРАНИЦЫ и ПИСЬМО — чтение есть ПОВЕДЕНИЕ, а не орган зрения; переделается от обычного
    зрения, а не наследованием тика (Игорь 08-28);
  · ТРЕКЕР ВЕЩЕЙ — список прототипов с argmax по косинусам, то есть та самая «база данных, которой
    мозг не является»; верная форма — ПОЛЕ (`accrete_window` планирует каждый вид своей ямой),
    и она приходит с пунктом 1 роадмапа;
  · ОКНО КАДРОВ и МАСКИ ДВИЖУЩИХСЯ — их читали только карта чернил и вид «движущиеся»;
  · ЗУМ ОКНА — мерено: зажим ±4% связывал 86% кадров, то есть шесть кадров из семи получали
    константу; правил окном зажим, а не дальность.
"""
from __future__ import annotations

import math
import os

import numpy as np

from adapters.eye import focal_px as _focal_px
from process.body import Body
from utils.swallow import swallowed


class Stream:
    """Один живой тик. Состояния держит ровно два: тело и взгляд."""

    def __init__(self, rt):
        self.rt = rt
        self.body = Body()
        self._gaze = (0.5, 0.5)
        self._extent = 0.0                # протяжённость того, на что сел держимый взгляд, рад
        # ⊙ МЕДЛЕННЫЙ ПУТЬ МИГА — узнавание и память: здесь же, подряд; живой мир подставляет свой поток
        #   узнавания (`FreeRun`, конвейер), который берёт самый свежий миг
        self.recognise = rt.recognise_moment
        self._last_fovea: dict = {}
        self._focus_point = None
        self._focus_age = 0.0
        self._depth_law = None
        self._seat_pitch_prev = None      # посадка прошлого тика — смена посадки есть свой поворот по тангажу
        self._yaw_map = 0.0               # рыскание с прошлого толстого тика — им едет карта актов
        self._frame_wide = None
        self._last_frame_arr = None       # последний принятый кадр — созвездие перекрёстка читает его (`_route_scene_cues`)

    def _intake(self, frame, depth_law, dt, frame_wide, parvo: bool):
        """① Закон источника ⊕ своё движение ОТ ТЕЛА: перегрузка, рыскание и поза глаза суть факты
        ЭТОГО МИГА и приезжают ОДНИМ законом, а не отдельными параметрами.
        ⊙ ТЕЛО ЧУВСТВУЕТ ОДНИМ ПУТЁМ — тем, что держит его время (`dt_acc`): интеграл датчика берётся раз.
        ⊗ Живой Ⓓ 09-10: каналы интегрировали оба потока `FreeRun` — за круг квартала 363.5° тонкий и
          372.0° парво при 360.2° по позе CARLA, — и тело копило поворот вдвое."""
        _dt = float(dt) if dt else 0.18
        rel = float(np.clip(_dt / 0.18, 0.25, 8.0))
        _bl = depth_law or self._depth_law or {}
        # ⊙ источник без тела (настольная пара) отолитов не даёт: скорость между чтениями поля не ведётся, а не
        #   «ускорение ноль» — ноль был бы утверждением о теле, которого у источника нет
        if not parvo and "g_lon" in _bl:
            self.body.dt_rel = rel
            g_lon, g_lat = float(_bl["g_lon"]), float(_bl["g_lat"])
            # ⊙ ОТОЛИТЫ ВЕДУТ СКОРОСТЬ МЕЖДУ ЧТЕНИЯМИ ПОЛЯ (09-10): интеграл продольной силы — ожидание тела,
            #   темп между шагами мира; сама скорость читается полем на шаге мира — вершиной ландшафта во всём
            #   охвате тела, без приора (09-11) — и пишется в тело там (`_world_step`). ⊗ Один интеграл отолитов
            #   плыл с тангажом.
            self.body.v = max(0.0, float(self.body.v) + g_lon * _dt)
            _w = _bl.get("yaw_rate")
            if _w is None:                    # ⊙ гироскоп есть — берём его; нет — центростремительное
                _w = (g_lat / self.body.v) if self.body.v > 0.5 else 0.0
            self.body.yaw = float(_w) * _dt
            self._yaw_map += self.body.yaw
            # ⊙ смена посадки (тангаж) — вторая ось той же эфферентной копии; шаг мира прочтёт обе
            _sp = _bl.get("seat_pitch")
            _dp = (-(float(_sp) - float(self._seat_pitch_prev))
                   if _sp is not None and self._seat_pitch_prev is not None else 0.0)
            self._seat_pitch_prev = None if _sp is None else float(_sp)
            # ⊙ приращение помечено временем мира СВОЕГО кадра (09-11): шаг мира возьмёт интегралы на своём
            self.body.feel(yaw=self.body.yaw, pitch=_dp, dt=_dt, at=(depth_law or {}).get("t"))
        _b = _bl.get("baseline")
        if _b is not None:
            self.body.baseline = float(_b)    # разнос глаз — масштаб тела, объявлен тем, кто ставит камеры
        _law = depth_law or self._depth_law
        self.body.ego_dx = (_focal_px(float(_law["fov_deg"]), np.shape(frame)[1])
                            * math.tan(self.body.yaw_acc)
                            if _law and abs(self.body.yaw_acc) < 1.2 else 0.0)
        if frame_wide is not None:
            self._frame_wide = frame_wide
        if depth_law is not None:
            self._depth_law = depth_law
        return _dt, rel

    def _select_gaze(self, arr, right=None, wide=None, expect=(None, 0.0), ex=None, at=None):
        """② ВЗГЛЯД ЭТОГО МИГА → точка фиксации, ДОЛЕЙ КАДРА — та же единица, в какой её отдаёт саккадное
        поле и в какой её читает фиксация.

        ⊙⊙ МИГ МИРА — ОДНА ФИКСАЦИЯ (09-11, Игорь: «близко к человеку»). В движущемся мире всякий взгляд есть
        новый миг: три фиксации на одном кадре смотрели в мир, застывший, пока глаз прыгал (~15 фиксаций в
        секунду при 3…4 у человека). Здесь решается одно — держать фиксацию или уйти, физикой удержания
        (`hold_gaze`: соперничество ⊕ усталость ⊕ релаксация). Уход сажается этим же мигом — оседанием
        ландшафта от победителя; поправка посадки — следующими мигами: корректирующий взгляд зверя приходит
        спустя ~0.1…0.2 с, а не на тот же застывший кадр (у скана застывшей картинки поправки идут подряд —
        там мир и правда стоит, `saccade._land`).
        ⊙ ДЕРЖИМАЯ ФИКСАЦИЯ ЕДЕТ ЗА ТОЧКОЙ МИРА (VOR ⊕ OKR ⊕ слежение): её направление сдвигается тем же ходом
          мира, что везёт метки осмотра и объектные файлы (`InnerEye.shift_at`), — глаз остаётся на вещи, пока
          тело едет. ⊗ Прежде держалась КЛЕТКА головы, и взгляд съезжал с вещи (мерено 09-11 на записи:
          23…27% кадров «держались» в голове мимо точки мира). Разрыв мира (неожиданность ≥ 1) или уход
          точки за кадр острой камеры — держать нечего.
        ⊙ ТОРМОЖЕНИЕ ВОЗВРАТА ТОРМОЗИТ ВОЗВРАТ, А НЕ ИДУЩУЮ ФИКСАЦИЮ (`spare`, `InnerEye.inspected`).
        ⊙ ОЖИДАНИЕ И МЫСЛЬ ЦЕЛЯТ ВЗГЛЯД ЗДЕСЬ (`_gaze_bias`) — после шага мира, когда файлы вещей уже доехали.
        `expect` — (что жду, уверенность): ожидание, с которым пришёл этот миг; `ex` — снимок ожидания этого мига
        (`Runtime._expectation`: что впереди, что держит ядро); `at` — время мира кадра (живьём — пары глаза):
        на нём шаг мира берёт интегралы тела."""
        from adapters.eye import default_eye
        from process.saccade import (bias_field, found_extent, gaze_frac, hold_gaze, saccade_field,
                                     settle_landing, fovea_radius as _fov_r)
        arr = np.asarray(arr)
        sh, sw = arr.shape[0], arr.shape[1]
        rad = max(6, int(_fov_r((sh, sw), (self._depth_law or {}).get("fov_deg"))))
        rx, ry = rad / sw, rad / sh                  # орбита: фовея целиком внутри источника
        st = self.rt._gaze_hold
        click, age = self._focus_point, float(self._focus_age or 0.0)
        if click is not None and age > 0:            # клик = саккада: взгляд держится ~1.5 с
            gx, gy = click
            self._focus_age = age - self.body.dt_rel
        else:
            try:
                _, _fr, _pre = self.rt._eye_frame(arr, right, wide)
                # ⊙ ЛАНДШАФТ ЕСТЬ ОСТАТОК СТОЯЧЕГО ПОЛЯ: манит то, чего перенос ходом мира не
                #   объяснил, и не манит осмотренное. Шаг мира — здесь, раз на кадр (скан этого же
                #   кадра второй раз не шагает). Пустому полю это тождественно прежней заметности.
                # ⊙ ТЕЛО ВХОДИТ В ШАГ МИРА ЗДЕСЬ (09-10): его каналы — приор поворота, его ожидание —
                #   приор хода, и здесь же оно делает шаг пути. ⊗ Прежде поворот объявлялся только
                #   скану, а шаг мира кадра уже был сделан тут без него — копия не доходила до поля.
                self.rt._world_step(_fr, _pre, body=self.body, at=at)
                fld = self.rt._inner_field()
                d0 = st.get("dir")
                if d0 is not None and float(self.rt._inner_world["surprise"]) < 1.0:
                    s = fld.shift_at([d0])[0]
                    d0 = st["dir"] = (float(d0[0] + s[0]), float(d0[1] + s[1]))
                    rr, ss = fld._cells([d0])
                    st["cell"] = (int(rr[0]), int(ss[0]))
                else:
                    d0 = st["dir"] = st["cell"] = st["land"] = st["well"] = None
                    st["n"], st["extent"] = 0.0, 0.0
                prio = saccade_field(arr, sight=_pre, field=fld, spare=d0)
                bias = self.rt._gaze_bias(arr, *expect, ex=ex)
                # ⊗ Поле источника бралось `getattr(_pre, "half", 0.0) … or 90.0` — у взгляда такого имени нет,
                #   и это всегда было 90; поле объявляет разложение кадра (`Frames.fov`).
                if bias is not None:
                    prio = bias_field(prio, bias, arr.shape[:2], _fr.fov, _pre)
                held = st["cell"]
                hold_gaze(prio, st, arr.shape[:2], _fr.fov, _pre)
                eye = default_eye()
                if d0 is None or st["cell"] != held:
                    # УХОД — саккада садится оседанием ландшафта от победителя, в масштабе его клетки
                    r, sp = st["cell"]
                    x, y, sig0 = settle_landing(prio, (float(_pre.ecc[r] * np.cos(_pre.alpha[sp])),
                                                       float(_pre.ecc[r] * np.sin(_pre.alpha[sp]))),
                                                _pre.ecc, _pre.alpha, _pre.edge)
                    st["dir"] = (float(_pre.gaze[0]) + x, float(_pre.gaze[1]) + y)
                    st["land"], st["k"], st["extent"] = sig0, 0, 0.0
                if st.get("land"):
                    # ПОПРАВКА ПОСАДКИ — корректирующий взгляд этого мига: взгляд с места, где глаз стоит,
                    # оседает в масштабе ЗАПУСКА; поправка меньше своей фовеи — посадка кончилась (тоньше глаз
                    # не правит). Протяжённость найденного мерится по нему же (`found_extent`).
                    s_land = eye.look(_fr, gaze=st["dir"])
                    p_land = saccade_field(arr, sight=s_land)
                    ox, oy, _ = settle_landing(p_land, (0.0, 0.0), s_land.ecc, s_land.alpha, s_land.edge,
                                               kernel=st["land"])
                    st["extent"] = found_extent(p_land, (0.0, 0.0), s_land.ecc, s_land.alpha, s_land.edge,
                                                st["land"])
                    if (st["k"] and float(np.hypot(ox, oy)) < float(eye.thf)) or st["k"] >= 8:
                        st["land"] = None                   # учёт сходимости, не физика
                    else:
                        st["dir"] = (st["dir"][0] + ox, st["dir"][1] + oy)
                        st["k"] += 1
                rr, ss = fld._cells([st["dir"]])
                st["cell"] = (int(rr[0]), int(ss[0]))
                gx, gy = gaze_frac(st["dir"], arr.shape[:2], _fr.fov)
            except Exception:
                swallowed()
                gx, gy = 0.5, 0.5
        # ⊙ Зажимы ЗАМЕРА: `random` — соперник, который ходит ВСЛЕПУЮ; `0` — взгляд ПРЯМО, чтобы
        #   парный замер шёл на одном населении клеток.
        _pose = os.environ.get("BADDLE_EYE_POSE", "1")
        if _pose == "random":
            gx, gy = float(np.random.uniform(rx, 1.0 - rx)), float(np.random.uniform(ry, 1.0 - ry))
        elif _pose == "0":
            gx, gy = 0.5, 0.5
        cx, cy = float(np.clip(gx, rx, 1.0 - rx)), float(np.clip(gy, ry, 1.0 - ry))
        if (cx, cy) != (float(gx), float(gy)):       # точка ушла за кадр острой камеры — держать её нечем
            st["dir"] = st["cell"] = st["land"] = st["well"] = None
            st["n"], st["extent"] = 0.0, 0.0
        gx, gy = cx, cy
        self._extent = float(st.get("extent") or 0.0)
        self._gaze = (gx, gy)                        # ⚠ ДОЛЯ КАДРА, не угол
        self._last_fovea = {"cx": round(gx, 3), "cy": round(gy, 3), "r": round(rad / min(sh, sw), 3)}
        return gx, gy, sh, sw

    def _gaze_frac(self, _hw=None):
        return self._gaze or (0.5, 0.5)

    @staticmethod
    def _focus(fixations, expected=None):
        """ФОКУС — САМАЯ ГРОМКАЯ ВОЛНА: сила узнавания, ПОДНЯТАЯ у неожиданного (ошибка предсказания
        делает его громче), а не голое большинство."""
        amps: dict = {}
        for f in fixations:
            c = f.get("concept")
            if not c:
                continue
            amp = float(f["score"])
            if expected and c != expected:
                amp += 0.5                          # неожиданное → громче
            amps[c] = max(amps.get(c, 0.0), amp)
        return max(amps, key=amps.get) if amps else None

    def feed_frame(self, frame, frame_right=None, depth_law=None, dt: float = 0.18,
                   parvo: bool = False, frame_wide=None) -> dict:
        """ОДИН ТИК → {scene, focus, thin, fixations, spatial} — ровно те ключи, у которых есть живые
        читатели: перепись 08-28 нашла, что ВОСЕМЬ прежних ключей следа не читал никто."""
        self._last_frame_arr = np.asarray(frame)
        self._intake(frame, depth_law, dt, frame_wide, parvo)
        # ⊙ ЕСЛИ ПЕРЦЕПЦИЮ ДЕРЖИТ ПАРВО-ПОТОК (живой мир с парой), тонкий тик ГЛАЗА НЕ ТРОГАЕТ ВОВСЕ — он
        #   тело и руль. ⊗ Скан отсюда снят 09-02 (моно-кадр, два потока по одним органам), а выбор взгляда с
        #   шагом мира остался — живой Ⓓ 09-10: поле шагали ТРИ звонящих (тонкий моно-кадром; парво своим —
        #   тем же кадром в 912 шагах из 1150, более старым в 234; и скан парво ещё раз, когда тонкий
        #   вытеснял его разложение), время кадра шло назад в 1527 шагах из 5342, разрывов мира 423 за
        #   144 с, путь тела по минутам ×6.6 · ×0.37 · ×0.49 против позы CARLA.
        if not parvo and getattr(self.rt, "_parvo_owns_scan", False):
            return {"thin": True}
        arr = np.asarray(frame)
        # ⊙ ЧТО ВПЕРЕДИ — ожидание, с которым пришёл этот миг: им целятся и взгляд (`_select_gaze`), и
        #   фиксация (`feed_visual_field`); общее ядро читается до шага мира — это ожидание прошлого мига.
        ex = self.rt._expectation()
        ahead = ex["ahead"]
        expected, conf = ahead.get("expect"), float(ahead.get("confidence") or 0.0)
        self.rt._ahead_expect = (expected, conf)
        gx, gy, H, W = self._select_gaze(arr, frame_right, self._frame_wide, (expected, conf), ex,
                                         at=(depth_law or {}).get("t"))
        # ⊗ «ТОНКИЙ ТИК» (взгляд повернулся меньше фовеи ⇒ смотреть заново нечего) снят 09-11: в движущемся
        #   мире фиксация, что стоит, видит вещь в новый миг — фовея едет за ней, и вид вещи копится кадрами;
        #   прежде такой кадр не смотрел вовсе (на записи 31…44% кадров проходили без фиксации).

        # ④ эгодвижение двигает КАРТУ МЕСТ, а не рисует вторую
        # ⊙ И ДВИГАЕТ ЕЁ СВОИМ УГЛОМ. Прежде поворот переводился в ПИКСЕЛИ острого кадра
        #   (`ego_dx = f·tan(yaw)`), делился на ширину и подавался «нормализованным смещением» —
        #   три перевода там, где карта теперь живёт в тех же радианах, что и сам поворот.
        _yaw, self._yaw_map = float(self._yaw_map), 0.0   # интеграл принадлежит ОДНОМУ толстому интервалу
        if _yaw:
            try:
                self.rt._spatial.shift(_yaw)
            except Exception:
                swallowed()
        # ⊙ ТЕМП — ДОЛЯ ПРОЕКТНОЙ СКОРОСТИ ИСТОЧНИКА; источник, который не едет (настольная пара), темпа не
        #   объявляет — и тогда хода нет, а не 8.3 м/с, выдуманные неподвижному (роадмап 9: умолчание снято)
        _law = self._depth_law
        if _law and "v_design" in _law:
            self.body.pace = float(np.clip(abs(float(self.body.v)) / float(_law["v_design"]), 0.0, 1.2))
        else:
            self.body.pace = 0.0
        try:
            self.rt.hear_self_motion(float(np.clip(self.body.pace, 0.05, 1.0)))
        except Exception:
            swallowed()

        # ⑤ дальше всё делает ГЛАЗ
        # ⊙ ЭФФЕРЕНТНАЯ КОПИЯ — В ПОЛЕ (09-09): собственный поворот (интеграл рыскания ⊕ смена
        #   посадки по тангажу) входит ПРИОРОМ чтения хода мира (`InnerEye.motion`), а невязка «ждал X,
        #   мир повернулся на Y» уходит наверх как `act_residual`. Знак: поворот головы вправо есть
        #   сдвиг содержимого влево — мерено на записи по позе тела. С 09-10 копию несёт само тело
        #   (накопители каналов), и шаг мира берёт её там, где делается, — в `_select_gaze`.
        m = self.rt.look_moment(arr, n_fixations=1, frame_right=frame_right, frame_wide=self._frame_wide,
                                expect=expected, mu=conf, gaze=self._gaze_frac(), body=self.body,
                                extent=self._extent)
        # ⊙ МЕДЛЕННЫЙ ПУТЬ МИГА — узнавание и память (`recognise_moment`): здесь же, подряд, либо поток
        #   узнавания конвейера, который берёт самый свежий миг (тогда здесь ответа нет — `None`); поправку
        #   позы, если место её положило, хозяин тела вносит сразу
        res = self.recognise(m) or {}
        self.body.take_fix()
        # ⊙ ФАЙЛ ВЕЩИ, НА КОТОРОЙ ГЛАЗ СТОИТ, ДЕРЖИТ ВНИМАНИЕ: следующий шаг мира его не гасит
        #   (`ThingField.step(attended=…)`), пока фиксация едет за ней
        dug = m["dug"]
        self.rt._gaze_hold["well"] = int(dug["w"]) if dug is not None else None
        fixations = m["fix_out"]
        return {"scene": res.get("scene", []), "focus": self._focus(fixations, expected),
                "thin": False, "fixations": fixations, "spatial": res.get("spatial", []),
                # ⊙ ПАРА — ЧАСТЬ СЛЕДА, а не деталь источника: по ней читатель понимает, живы ли
                #   дальность и сведение в ЭТОМ кадре, вместо того чтобы наткнуться на `nan`.
                "paired": bool(m["paired"])}
