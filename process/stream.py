"""ПОТОК — ОДИН ТИК ОТ КАДРА ДО СЛОТОВ, И БОЛЬШЕ НИЧЕГО.

⭐ ЗАЧЕМ ОН ОДИН ФАЙЛ (Игорь 08-28: «а мы не можем нужное собрать где-то в одном месте, остальное
тупо выпилить? нас держит только разбиение файлов»). До этого дня тик жил в `process/video`
(840 строк) классом `VideoStream(LettersFloor)` — то есть НАСЛЕДОВАЛ этаж букв (749) и тянул за
собой рисование (150). Разделить их было нельзя по построению, и всякий раз, когда я шёл по тракту,
внутренности приговорённых файлов читались как живая работа.

⊙ Здесь собрано ровно то, что в ЦЕЛЕВОЙ, и в том порядке, в каком оно происходит:

    ① ПРИНЯТЬ КАДР   закон источника ⊕ своё движение от тела (`Body`)
    ② ВЫБРАТЬ ВЗГЛЯД заметность глаза ⊕ удержание — саккадное поле (`process/saccade`)
    ③ ТОНКИЙ ЛИ ТИК  взгляд повернулся меньше фовеи ⇒ смотреть заново нечего
    ④ СДВИНУТЬ МЕСТО эгодвижение двигает карту мест, а не рисует вторую
    ⑤ ПОСМОТРЕТЬ     `feed_visual_field` — скан фиксаций, и это уже глаз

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

    def __init__(self, rt, n_fixations: int = 3):
        self.rt = rt
        self.body = Body()
        self.n_fixations = int(n_fixations)
        self._gaze = (0.5, 0.5)
        self._last_fovea: dict = {}
        self._focus_point = None
        self._focus_age = 0.0
        self._depth_law = None
        self._seat_pitch_prev = None      # посадка прошлого тика — смена посадки есть свой поворот по тангажу
        self._yaw_map = 0.0               # рыскание с прошлого толстого тика — им едет карта актов
        self._frame_wide = None
        self._gaze_at_measure = None

    def _intake(self, frame, depth_law, dt, frame_wide, parvo: bool):
        """① Закон источника ⊕ своё движение ОТ ТЕЛА: перегрузка, рыскание и поза глаза суть факты
        ЭТОГО МИГА и приезжают ОДНИМ законом, а не отдельными параметрами.
        ⊙ ТЕЛО ЧУВСТВУЕТ ОДНИМ ПУТЁМ — тем, что держит его время (`dt_acc`): интеграл датчика берётся раз.
        ⊗ Живой Ⓓ 09-10: каналы интегрировали оба потока `FreeRun` — за круг квартала 363.5° тонкий и
          372.0° парво при 360.2° по позе CARLA, — и тело копило поворот вдвое."""
        _dt = float(dt) if dt else 0.18
        rel = float(np.clip(_dt / 0.18, 0.25, 8.0))
        _bl = depth_law or self._depth_law or {}
        if not parvo:
            self.body.dt_rel = rel
            g_lon, g_lat = float(_bl.get("g_lon", 0.0)), float(_bl.get("g_lat", 0.0))
            # ⊙ ОТОЛИТЫ ВЕДУТ СКОРОСТЬ МЕЖДУ ЧТЕНИЯМИ ПОЛЯ (09-10): интеграл продольной силы — ожидание тела,
            #   и оно входит приором чтения хода (`InnerEye.advance`); сама скорость читается полем на шаге
            #   мира и пишется в тело там (`_world_step`). ⊗ Один интеграл отолитов плыл с тангажом.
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
            self.body.feel(yaw=self.body.yaw, pitch=_dp, dt=_dt)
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

    def _select_gaze(self, arr, right=None, wide=None):
        """② Заметность глаза ⊕ удержание → точка фиксации, ДОЛЕЙ КАДРА — та же единица, в какой её
        отдаёт саккадное поле и в какой её читает фиксация."""
        from process.saccade import saccade_field, hold_gaze, fovea_radius as _fov_r
        arr = np.asarray(arr)
        sh, sw = arr.shape[0], arr.shape[1]
        rad = max(6, int(_fov_r((sh, sw), (self._depth_law or {}).get("fov_deg"))))
        rx, ry = rad / sw, rad / sh                  # орбита: фовея целиком внутри источника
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
                self.rt._world_step(_fr, _pre, body=self.body)
                prio = saccade_field(arr, sight=_pre, field=self.rt._inner_field())
                st = getattr(self.rt, "_gaze_hold", None)
                if st is None:
                    st = self.rt._gaze_hold = {}
                gx, gy = hold_gaze(prio, st, arr.shape[:2],
                                   float(getattr(_pre, "half", 0.0) or 0.0) * 2.0 * 180.0 / np.pi
                                   or 90.0, _pre)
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
        gx, gy = float(np.clip(gx, rx, 1.0 - rx)), float(np.clip(gy, ry, 1.0 - ry))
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
            amp = float(f.get("score", 0.0))
            if expected and c != expected:
                amp += 0.5                          # неожиданное → громче
            amps[c] = max(amps.get(c, 0.0), amp)
        return max(amps, key=amps.get) if amps else None

    def feed_frame(self, frame, frame_right=None, depth_law=None, dt: float = 0.18,
                   parvo: bool = False, frame_wide=None) -> dict:
        """ОДИН ТИК → {scene, focus, thin, fixations, spatial} — ровно те ключи, у которых есть живые
        читатели: перепись 08-28 нашла, что ВОСЕМЬ прежних ключей следа не читал никто."""
        from process.saccade import fovea_radius as _fov_r2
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
        gx, gy, H, W = self._select_gaze(arr, frame_right, self._frame_wide)

        # ③ ⚠ У УСЛОВИЯ ОСТАЛАСЬ ОДНА ПОЛОВИНА: вторая жила медианой оптического потока в снесённом
        #   поле движения, и роадмап и без того говорит, что бюджета у тонкого хода нет.
        _at = self._gaze_at_measure
        _turn = max(abs(gx - _at[0]), abs(gy - _at[1])) if _at is not None else float("inf")
        if _turn < float(_fov_r2((H, W), (self._depth_law or {}).get("fov_deg"))) / max(min(H, W), 1):
            return {"thin": True}
        self._gaze_at_measure = self._gaze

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
        _vd = float((self._depth_law or {}).get("v_design", 8.3)) or 8.3
        self.body.pace_raw = self.body.pace = float(np.clip(abs(float(self.body.v)) / _vd, 0.0, 1.2))
        try:
            self.rt.hear_self_motion(float(np.clip(self.body.pace, 0.05, 1.0)))
        except Exception:
            swallowed()

        # ⑤ дальше всё делает ГЛАЗ
        ahead = self.rt.what_is_ahead(steps=1)
        expected, conf = ahead.get("expect"), float(ahead.get("confidence") or 0.0)
        self.rt._ahead_expect = (expected, conf)
        # ⊙ ЭФФЕРЕНТНАЯ КОПИЯ — В ПОЛЕ (09-09): собственный поворот (интеграл рыскания ⊕ смена
        #   посадки по тангажу) входит ПРИОРОМ чтения хода мира (`InnerEye.motion`), а невязка «ждал X,
        #   мир повернулся на Y» уходит наверх как `act_residual`. Знак: поворот головы вправо есть
        #   сдвиг содержимого влево — мерено на записи по позе тела. С 09-10 копию несёт само тело
        #   (накопители каналов), и шаг мира берёт её там, где делается, — в `_select_gaze`.
        res = self.rt.feed_visual_field(arr, n_fixations=self.n_fixations,
                                        frame_right=frame_right, frame_wide=self._frame_wide,
                                        expect=expected, mu=conf, gaze=self._gaze_frac(),
                                        body=self.body)
        fixations = res.get("fixations", [])
        return {"scene": res.get("scene", []), "focus": self._focus(fixations, expected),
                "thin": False, "fixations": fixations, "spatial": res.get("spatial", []),
                # ⊙ ПАРА — ЧАСТЬ СЛЕДА, а не деталь источника: по ней читатель понимает, живы ли
                #   дальность и сведение в ЭТОМ кадре, вместо того чтобы наткнуться на `nan`.
                "paired": bool(res.get("paired", False))}
