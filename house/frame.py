"""Поток: один тик от кадра до слотов, ОДИН ВЗГЛЯД НА МИГ: ① кадр ⊕ своё движение (`_intake`); ② куда смотрит глаз —
навстречу повороту головы (VOR) или намеченная саккада (`_gaze_now`); ③ посмотреть (`look_moment` ⊕ `recognise_moment`);
④ куда смотреть дальше (`_gaze_next`)."""
from __future__ import annotations

import math

import numpy as np

from body.self_motion import Body


def _let_go(st: dict) -> None:
    """Взгляд отпускает держимое."""
    st["dir"] = st["well"] = st["build"] = None
    st["held_s"], st["extent"], st["taken"] = 0.0, 0.0, 0.0


class Stream:
    """Один живой тик: тело, последняя фовея (рисовальщику), закон источника."""

    def __init__(self, rt):
        self.rt = rt
        self.body = Body(rt.MOMENT_S)
        self._last_fovea: dict = {}
        self._depth_law = None

    def _intake(self, depth_law, dt, parvo: bool):
        """① Закон источника ⊕ своё движение. Тело чувствует только тонким путём, иначе поворот копился бы вдвое."""
        _dt = float(dt)                   # с мира; 0 — первый кадр
        _bl = depth_law or self._depth_law or {}
        # каналы ⊕ отолиты (`Body.feel`): отолиты меряют силу с тяжестью в ней; обе — в высотах глаза (анатомия из закона
        #   источника)
        if not parvo and "yaw_rate" in _bl:
            _dy = float(_bl["yaw_rate"]) * _dt
            # тангаж: носом вверх — плюс; позы тело не спрашивает — глаз держит мир сам
            _dp = float(_bl["pitch_rate"]) * _dt if "pitch_rate" in _bl else 0.0
            eh = float(_bl["eye_h"]) if "eye_h" in _bl else 0.0
            felt = eh > 0.0 and "g_lon" in _bl
            push = float(_bl["g_lon"]) / eh if felt else 0.0
            gravity = float(_bl["gravity"]) / eh if felt else 0.0
            # помечено временем мира кадра: шаг мира возьмёт интегралы на своём
            self.body.feel(yaw=_dy, pitch=_dp, dt=_dt, at=(depth_law or {}).get("t"), push=push, gravity=gravity)
        if depth_law is not None:
            self._depth_law = depth_law

    def _gaze_now(self, own) -> tuple:
        """② → (взгляд, рад, система головы; поворот глаза за миг; саккада ли). Держимая точка — навстречу голове (VOR);
        держать нечего — глаз стоит (сначала — в покое `EYE_REST_DEG`); за орбитой глаза (`EYE_ORBIT_DEG`: тела, не кадра) —
        отпускает."""
        from vision.eye import EYE_ORBIT_DEG, EYE_REST_DEG, default_eye
        st = self.rt.gaze.hold
        orb = float(np.radians(EYE_ORBIT_DEG))
        turn = own["turn"] if own["turn"] is not None else (0.0, 0.0)
        if st["dir"] is not None:
            st["dir"] = (st["dir"][0] - float(turn[0]), st["dir"][1] - float(turn[1]))     # глаз навстречу голове
            g = st["dir"]
        else:
            g = self.rt.gaze.eye if self.rt.gaze.eye is not None else (0.0, -float(np.radians(EYE_REST_DEG)))
        jump = float(st["jump"])
        st["jump"] = 0.0
        if own["flip"]:
            # голова обернулась или вернулась: держать нечего, взгляд заново, как на саккаде
            _let_go(st)
            g = (0.0, -float(np.radians(EYE_REST_DEG)))
        c = (float(np.clip(g[0], -orb, orb)), float(np.clip(g[1], -orb, orb)))
        if c != (float(g[0]), float(g[1])) and st["dir"] is not None:   # за орбитой — держать нечем
            _let_go(st)
        prev = self.rt.gaze.eye
        eye = (0.0, 0.0) if prev is None else (c[0] - prev[0], c[1] - prev[1])
        # прыжок дальше фовеи, первый взгляд или оборот — магно молчит
        saccade = prev is None or jump > float(default_eye().thf) or bool(own["flip"])
        self.rt.gaze.eye = c
        return self.rt.gaze.eye, eye, saccade

    def _fovea_shown(self, arr, optics) -> dict:
        """Фовея на кадре левого глаза законом камеры источника (`gaze_frac`) — рисовальщику (`drive_runner`): центр долями
        кадра, радиус долей меньшей стороны."""
        from vision.eye import default_eye
        from vision.optics import eye_cams, gaze_frac
        left = eye_cams(optics["toe_deg"], optics["tilt_deg"], optics["roll_deg"])[0]
        g, e = self.rt.gaze.eye, float(default_eye().thf)
        u, v = gaze_frac(([g[0], g[0] + e], [g[1], g[1]]), arr.shape[:2], optics["fov_deg"], left, optics["lens"])
        h, w = arr.shape[0], arr.shape[1]
        rad = math.hypot((u[1] - u[0]) * w, (v[1] - v[0]) * h)
        return {"cx": round(float(u[0]), 3), "cy": round(float(v[0]), 3), "r": round(rad / min(h, w), 3)}

    def _gaze_next(self, m, ex, own, *, dt) -> None:
        """④ Процесс взгляда по снимку мига `m` и ожиданию `ex`: слежение — держимая точка едет со сдвигом куска под фовеей
        (`InnerEye.held_shift`), разрыв мира (неожиданность ≥ 1) отпускает; побуждение — `saccade_field` ⊕ тяги мысли;
        покой — путь, просветы, призраки, акт, база глаза. Взгляд держит, пока накопление не зажжёт саккаду; промах поправит
        следующее накопление. Идущую фиксацию торможение возврата не гасит (`spare`)."""
        from vision.eye import EYE_REST_DEG, cell_dirs, default_eye
        from vision.colliculus import bias_field, found_extent, gaze_process, saccade_field, spot
        st = self.rt.gaze.hold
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
            _let_go(st)
            d0 = None
        mem = self.rt.gaze.want_cells(m["head"], ex)
        prio, broke = saccade_field(sight, field=fld, marks=self.rt.gaze.marks, spare=d0, mem=mem)
        pulls = self.rt.gaze._gaze_bias(ex=ex)
        if pulls:
            prio = bias_field(prio, pulls, sight)
        cx, cy = cell_dirs(sight.ecc, sight.alpha, sight.gaze)
        going = self.rt.gaze._going()
        if going is not None:
            # путь идущего — слагаемым, на полном ходу весом самого заметного: гладкая дорога пуста, множить нечего
            rest = float(going[2]) * float(prio.max()) * spot(sight, going)
        else:
            rest = np.zeros_like(prio)
        # просветы: курс берёт один, взгляд зовут все
        for ox, oy, share in self.rt.gaze._openings():
            rest = rest + share * float(prio.max()) * spot(sight, (ox, oy))
        # призраки (`Cone.read`: у пути, одним свидетелем) — рассмотреть фовеей
        ghost = m["world"]["ghost"]
        if ghost is not None and bool(ghost.any()):
            from house.laws import HALF_SATURATED
            rest = rest + HALF_SATURATED * float(prio.max()) * ghost
        # база глаза (`EYE_REST_DEG`): звено само стремится к базе, поворот — акт; весом обычного побуждения поля
        ordinary = float(prio[prio > 0.0].mean()) if bool((prio > 0.0).any()) else 0.0
        # акт зовёт взгляд (`Acts.wanted`) весом самого заметного; база тянет меньше в той же мере
        wanted = self.rt.acts.wanted(sight)
        calls = 0.0
        if wanted is not None:
            top = float(wanted.max())
            rest = rest + float(prio.max()) * (wanted / top if top > 0.0 else 0.0)
            calls = min(1.0, top)
        rest = rest + (1.0 - calls) * ordinary * spot(sight, (0.0, -float(np.radians(EYE_REST_DEG))))
        region = None
        if d0 is not None:
            # держимое — фовея ⊕ протяжённость; на пути едет с дорогой, назад — саккадой: пила водителя (Lappi & Lehtonen
            #   2013; Authié & Mestre 2011)
            reach = max(float(eye.thf), float(st["extent"]))
            region = np.hypot(cx - float(d0[0]), cy - float(d0[1])) <= reach
            # взятое полем: 1 − Π(1 − μ) (`A = P + μE`); саккада (μ = 0) не берёт
            held = region & np.asarray(sight.seen, dtype=bool)
            if fld._mu0 is not None and bool(held.any()):
                st["taken"] = 1.0 - (1.0 - float(st["taken"])) * (1.0 - float(np.asarray(fld._mu0)[held].mean()))
        # копит в меру взятого полем; где мир порвал продолжение — сразу, мерой необъяснённого
        tore = np.asarray(fld._mu0, dtype=float) * (np.asarray(broke) > 0.0)
        target = gaze_process(prio, rest, st, region, (cx, cy), dt=dt, moment=self.rt.MOMENT_S, broke=broke,
                              taken=1.0 - (1.0 - float(st["taken"])) * (1.0 - tore))
        g0 = (float(sight.gaze[0]), float(sight.gaze[1]))
        if target is not None:
            # протяжённость — в масштабе клетки под целью
            at = (float(target[0]) - g0[0], float(target[1]) - g0[1])
            r = int(np.clip(np.searchsorted(sight.edge, float(np.hypot(*at)), side="right") - 1, 0, len(sight.ecc) - 1))
            base = d0 if d0 is not None else g0
            st["jump"] = float(np.hypot(float(target[0]) - base[0], float(target[1]) - base[1]))
            st["dir"] = (float(target[0]), float(target[1]))
            st["taken"] = 0.0
            st["extent"] = found_extent(prio + broke + rest, at, sight.ecc, sight.alpha, sight.edge,
                                        float(sight.edge[r + 1] - sight.edge[r]))

    def feed_frame(self, frame, frame_right=None, depth_law=None, dt: float = 0.18,
                   parvo: bool = False, label=None) -> dict:
        """Один тик → след {thin, paired}; в следе только ключи с читателями."""
        self._intake(depth_law, dt, parvo)
        # перцепцию держит парво-поток; тонкий тик глаза не трогает, иначе время кадра шло бы назад
        if not parvo and self.rt._parvo_owns_scan:
            return {"thin": True}
        arr = np.asarray(frame)
        ex = self.rt.gaze._expectation()          # до шага мира
        at = (depth_law or {}).get("t")               # время мира кадра
        neck = (depth_law or {}).get("neck")          # шея этого кадра, рад; у тела без шеи ключа нет
        vision = self.rt.vision
        own = vision.feel(self.body, at, neck)                  # прежде, чем глаз двинется
        gaze, eye, saccade = self._gaze_now(own)
        from vision.optics import optics_of
        optics = optics_of(self._depth_law or {})
        self._last_fovea = self._fovea_shown(arr, optics)
        # ③ каждый кадр, даже если взгляд стоит: вид вещи копится кадрами
        m = vision.look_moment(arr, label=label, frame_right=frame_right, gaze=gaze,
                               body=self.body, extent=float(self.rt.gaze.hold["extent"]), at=at, own=own, eye=eye,
                               saccade=saccade, neck=neck, optics=optics)
        known = vision.recognise_moment(m)
        self.rt.acts.moment(m, depth_law, float(dt))
        # файл вещи под глазом держит внимание; её вид — слову учителя вслед
        dug = m["dug"]
        st = self.rt.gaze.hold
        st["well"], st["view"], st["name"], st["conf"] = ((int(dug["w"]), m["view"], known["name"], known["conf"])
                                                          if dug is not None else (None, None, None, 0.0))
        # ④ куда смотреть дальше
        self._gaze_next(m, ex, own, dt=dt)
        return {"thin": False, "paired": bool(m["paired"])}
