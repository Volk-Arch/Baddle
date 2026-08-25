"""EyeField — поле «куда можно» в координатах ГЛАЗА: среда → волна → чтения телу.

Сетка угловая и приходит от сетчатки; «что там» спрашивается у сцены. Законы органа и чем каждый
куплен — `docs/affordance-field.md` (в конце: законы, снятые с кода 08-26).
"""
from __future__ import annotations

import os

import math

import numpy as np

from process.retina_ops import focal_px, fovea_deg

from process.affordance_field import _GATE_K, R_MIN as R_MIN_H, wave_field
from utils.swallow import swallowed

MU_LOW = 0.5           # сцепление ЧУЖОЙ поверхности к своей — физический факт (асфальт ~0.8 против
BODY_HALF_M = 0.9      # полуширина тела, МЕТРЫ (половина легковой)
A_BRAKE_MS2 = 4.5      # тормозная способность при μ=1, м/с²
A_LAT_MS = 1.755       # боковая власть тела, м/с — ею же меряется, насколько спуск может уйти
_EYE_H_REF = 1.5       # ⊗ ТОЛЬКО для тех, кто спрашивает величину БЕЗ поля (пробы-старожилы):
#                        высота, на которой сняты все прежние числа. Живой перевод — в `build`.
BODY_HALF = BODY_HALF_M / _EYE_H_REF


def sway_amplitude(v_ms: float) -> float:
    """РАЗМАХ БОКОВОЙ СТОЙКИ ГОЛОВЫ, метры — сколько базы телу нужно, чтобы видеть свою остановку."""
    from adapters.phase_visual import baseline as _bl
    return float(_bl()) if float(v_ms) > 0.5 else 0.0


def _half_axis(thf: float, s0: float, ext: float) -> np.ndarray:
    """ОДНА ПОЛОВИНА ОСИ от фовеи наружу: `θ(u) = thf·(e^{u·k} − 1)`, `k = ln(1 + ext/thf)`."""
    if not (ext > 1e-9) or not (thf > 0.0) or not (s0 > 0.0):
        return np.zeros(0, dtype=float)
    k = math.log1p(ext / thf)
    n = max(1, int(round((thf / s0) * k)))
    v = np.linspace(0.0, 1.0, n + 1)[1:]
    return thf * np.expm1(v * k)


def retina_angles(fovea_deg, step0_deg, ext_l, ext_r, ext_u, ext_d, pose=(0.0, 0.0)):
    """УГЛЫ СЕТЧАТКИ — ЕДИНСТВЕННОЕ МЕСТО, ГДЕ ОНИ ОБЪЯВЛЯЮТСЯ. → (углы строк, углы столбцов)."""
    thf = math.radians(max(float(fovea_deg), 1e-3))
    s0 = math.radians(max(float(step0_deg), 1e-4))
    th_x = np.concatenate([-_half_axis(thf, s0, float(ext_l))[::-1],
                           np.zeros(1), _half_axis(thf, s0, float(ext_r))])
    th_y = np.concatenate([-_half_axis(thf, s0, float(ext_u))[::-1],
                           np.zeros(1), _half_axis(thf, s0, float(ext_d))])
    return th_y + float(pose[0]), th_x + float(pose[1])


def world_x(z, th_x):
    """ПОПЕРЕЧНАЯ КООРДИНАТА КЛЕТКИ — `X = Z·tan θ`, и ЕДИНСТВЕННОЕ её объявление.

    ⊗⊗⊗⊗ ФОРМА СТОЯЛА В ТРЁХ МЕСТАХ И ЛОМАЛАСЬ ВО ВСЕХ ТРЁХ ОДИНАКОВО. Где земля не приходит
    вовсе (горизонт и выше), `Z = inf`, и произведение даёт `inf·0 = nan` в столбце курса и `±inf`
    в прочих. Ни то, ни другое не есть точка мира — а поле усредняло их в луч, и план получал
    точку-nan, на которой `int(nan)` валил построение целиком. При 90° таких клеток мало и обвал
    случался редко; при 150° он стал каждым кадром.
    ⊙ ФИЗИКА, А НЕ ЗАЖИМ: у клетки, до которой земля НЕ ДОХОДИТ, поперечной координаты НЕТ.
    Она возвращается `nan` — и тот, кто её читает, обязан считать такую клетку отсутствующей,
    а не подставлять число.
    """
    _z = np.asarray(z, float)
    if _z.ndim == 1:
        _z = _z[:, None]
    _t = np.tan(np.asarray(th_x, float))[None, :]
    out = np.full(np.broadcast_shapes(_z.shape, _t.shape), np.nan)
    np.multiply(_z, _t, out=out, where=np.isfinite(_z))
    return out


class EyeField:
    """Поле, чья сетка есть кадр. Состояние: 0 неизвестно · 1 свободно · 2 занято."""

    def __init__(self):
        self.psi = self.psi_me = None
        self.state = None
        self.figure = None    # ⊙окно: величина фигуры (см. `build`)
        self.regions = None   # ⊙окно: ОЧЕРТАНИЯ — области одной дальности, для объектного этажа
        self.goal = None       # ⊙ маска клеток-семян эйконала (внутренняя: читателя снаружи НЕТ)
        self.intent = None
        # ⊙окно: ТОЧКА ПРИЦЕЛА — тангенс потребного курса (вбок/вперёд), знак у мира. Читает РУЛЬ.
        self.aim = 0.0
        self.v_open = 1.0
        self.pedal = 0.0           # доля продольной власти тела, потребная чтобы прийти к v_plan
        self._sf = 1.0   # ⊙окно: против какого темпа лицензия — читает `city_throttle_probe`
        self.pressure = 0.0
        self.block = "none"
        self.block_z = None
        self.squeeze = 0.0
        self.y0 = 0
        self.body_half = BODY_HALF_M / _EYE_H_REF
        self.a_brake = A_BRAKE_MS2 / _EYE_H_REF
        self._limits = {}   # ⊙окно: пределы тела; читает `carla_live_probe`
        self._line_bev = None
        self._chead = 0          # он же индексом — «моя клетка» и отсчёт прицела
        self._z_floor = None

    def retina(self, law, frame_hw, fovea_deg: float, pose=(0.0, 0.0),
               step_deg: "float | None" = None) -> "tuple[int, int]":
        """ОБЪЯВИТЬ СЕТЧАТКУ — углы клеток по закону эксцентриситета ОТ ФОВЕИ. → (строк, столбцов)."""
        _h, _w = int(frame_hw[0]), int(frame_hw[1])
        _f = focal_px(law, _w)
        _hf = float(law["horizon_frac"])
        _xf = float(law["heading_frac"])
        _pit, _yaw = float(pose[0]), float(pose[1])
        _up = math.atan(_hf * _h / _f)
        _dn = math.atan((1.0 - _hf) * _h / _f)
        _lf = math.atan(_xf * _w / _f)
        _rt = math.atan((1.0 - _xf) * _w / _f)
        # ⚠ ТЕЛО ЗАГОРАЖИВАЕТ НИЗ, и это факт тела, а не кадра: ближе половины своей ширины пола не
        _dn = min(_dn, math.atan(1.0 / max(float(self.body_half), 1e-3)))
        # ⊙ ОСТРОТА — У САМОГО ОСТРОГО ИСТОЧНИКА В КАДРЕ, а протяжённость — у того, кто шире.
        _st = math.degrees(math.atan(1.0 / _f)) if step_deg is None else float(step_deg)
        self._th_y, self._th_x = retina_angles(
            fovea_deg, _st, _lf, _rt, _up, _dn, pose=(_pit, _yaw))
        self._chead = int(np.argmin(np.abs(self._th_x)))        # «моя клетка» — по КУРСУ
        self.y0 = 0
        return len(self._th_y), len(self._th_x)


    @property
    def _lam(self) -> float:
        """ДЛИНА ВОЛНЫ ПОЛЯ — ширина тела, и потому она СВОЙСТВО ТЕЛА, а не сетки и не настройки.
        ⚠ Хранить её нельзя: `body_half` переводится ЖИВОЙ высотой глаза каждый тик, а копия
        перевода расходится молча при первом же движении камеры (мерено 08-13: подъём до 3 м
        удвоил тело). Выводится — значит не может разойтись."""
        return 2.0 * max(float(self.body_half), 1e-3)

    def angles(self) -> "tuple[np.ndarray, np.ndarray]":
        """(углы строк вниз от горизонта, углы столбцов вбок от курса) — по ним и берутся данные."""
        return self._th_y, self._th_x

    def world_zx(self):
        """(Z, X) клетки в высотах глаза — по ЕЁ ИЗМЕРЕННОЙ дальности, а не по земле под ней.

        Земля под клеткой есть дальность ПОЛА в этом направлении: машина на 30 высотах, попавшая в
        строку, где пол на 60, получала шестьдесят. Одна дальность у клетки — `_zg` (измерение там,
        где канал ответил; найденная земля там, где он молчит)."""
        z = getattr(self, "_zg", None)
        if z is None:
            z = self._z_floor[:, None] * np.ones((1, self.state.shape[1]))
        return np.asarray(z, float), world_x(z, self._th_x)

    # ── build ────────────────────────────────────────────────────────────────
    def _medium_step(self, mu, free, v_design, scene, st, occ,
                     ds_row, nav, nr, w):
        """ШАГ ПОЛЯ: СРЕДА — «с какой скоростью тут вообще можно ехать»."""
        v_cell = np.maximum(np.minimum(mu * v_design,
                                       np.sqrt(np.maximum(2.0 * mu * self.a_brake * free, 1e-6))),
                            1e-3)
        _ab = getattr(scene, "absorb", None)
        if _ab is None or np.shape(_ab) != (nr, w):
            self.psi = self.psi_me = None
        absorb = np.where(occ, _ab, 0.0)
        n_med = v_design / np.maximum(v_cell, 1e-6)
        self._vc = v_cell        # ⊙ достижимая скорость клетки — из неё время вдоль ЛУЧА (`ray_time`)
        self._n_med = n_med      # ⊙окно: показатель преломления среды; читает `flow_th`
        z_row = self._z_floor
        gm = np.zeros((nr, w), bool)
        _fl_rows = np.flatnonzero((st == 1).any(axis=1))
        _top = int(_fl_rows[0]) if _fl_rows.size else 0
        _zf_ok = np.where((st == 1).any(axis=1) & np.isfinite(z_row), z_row, -np.inf)
        _z_far = float(np.max(_zf_ok)) if np.isfinite(_zf_ok).any() else 0.0
        gm = (st == 1) & np.isfinite(z_row)[:, None] & (z_row[:, None] >= 0.8 * _z_far)
        gm &= ~occ                                         # занятое целью быть не может
        if not gm.any():
            gm[_top, :] = True
        self.goal = gm      # ⊙ сама цель эйконала. ⚠ ЧИТАТЕЛЯ СНАРУЖИ НЕТ с 08-13: единственная
        goal_phi = None
        if abs(float(nav)) > 1e-3:
            xg = np.arange(w, dtype=float) / max(w - 1, 1)
            lean = xg if float(nav) > 0 else (1.0 - xg)
            tau_free = float(np.sum(ds_row[:, self._chead] / np.maximum(v_cell[:, self._chead], 1e-6)))
            # ⚠ 0.35 ВЗЯТО из снесённого органа, не выведено ни из чего. Голая константа честна:
            goal_phi = np.tile((1.0 - lean) * min(1.0, abs(float(nav))) * 0.35 * tau_free, (nr, 1))
        return v_cell, n_med, absorb, gm, goal_phi

    def _readings_step(self, _cc_w, _cr_w, _zg, cc0, corr, cr, free_ahead, mu_here, nr, occ, psi, reachable, speed_frac, v_cell, v_design, w):
        """ШАГ ПОЛЯ: ЧТЕНИЯ — что поле ОТВЕЧАЕТ телу: темп, прицел, открытость, педаль, давление."""
        tr = self.trajectory(max_steps=96)
        v_now = max(1e-2, float(speed_frac)) * v_design
        d_commit = max(v_now * v_now / (2.0 * mu_here * self.a_brake), 1.0)
        v_plan = float(v_cell[cr, cc0])
        _bm = self.beam()
        _tr_n, _dz, _dx, _v_curv, _wid = (len(tr) if tr else 0), 0.0, 0.0, float("inf"), 0.0
        self.aim = 0.0
        self.z_aim = float("nan")   # ⊙окно: ДАЛЬНОСТЬ ПРИЦЕЛА, высот глаза — выбор органа
        if tr and _bm is not None:
            _zw, _xw_mean, _wid_x, _s_row = _bm
            _fl0 = self.flow_th()      # ⊙ строка прицела выбирается ТЕМ ЖЕ чтением, что и команда
            _cr_b = len(_zw) - 1
            _kmax0 = min(1.0 / R_MIN_H,
                         mu_here * self.a_lat / max(v_now * v_now, 1e-6))
            _r_end = 0
            for _r in range(_cr_b - 1, -1, -1):
                if not np.isfinite(_zw[_r]) or _s_row[_r] <= 0.0:
                    continue
                # ⊙ Поток даёт НАПРАВЛЕНИЕ (угол), луч — ПОЛОЖЕНИЕ (`x`). Обе величины физические,
                _xr = (float(_zw[_r]) * math.tan(float(_fl0[_r]))
                       if _fl0 is not None and np.isfinite(_fl0[_r]) else float(_xw_mean[_r]))
                _dzr = abs(float(_zw[_r] - _zw[_cr_b]))
                _d2r = max(_dzr * _dzr + _xr * _xr, 1e-6)
                if 2.0 * abs(_xr) / _d2r <= _kmax0:
                    _r_end = _r
                    break
            self.z_aim = float(_zw[_r_end])   # ⊙окно: та же величина, живая ветка
            if _r_end != _cr_b and _s_row[_r_end] > 0.0:
                _dz = float(abs(_zw[_r_end] - _zw[_cr_b]))
                _seg = [(float(_zw[_i]), float(_xw_mean[_i])) for _i in range(_r_end, _cr_b + 1)]
                _cl = self.cells(_seg)
                _rows = np.array([int(_r0) for _r0, _ in _cl], dtype=int)
                _cols = np.clip(np.round([_c0 for _, _c0 in _cl]), 0, w - 1).astype(int)
                v_plan = float(np.min(v_cell[_rows, _cols]))
                _x_mid = (float(_zw[_r_end]) * math.tan(float(_fl0[_r_end]))
                          if _fl0 is not None and np.isfinite(_fl0[_r_end])
                          else float(_xw_mean[_r_end]))
                _dx = abs(_x_mid)
                _wid = float(_wid_x[_r_end])
                _d2 = max(_dz * _dz + _x_mid * _x_mid, 1e-6)
                _k_max = min(1.0 / R_MIN_H, mu_here * self.a_lat / max(v_now * v_now, 1e-6))
                self.aim = float(np.clip(-(2.0 * _x_mid / _d2) / max(_k_max, 1e-9), -1.0, 1.0))
                if _dz > 1e-3 and _dx > 1e-3:
                    _v_curv = float(np.sqrt(mu_here * self.a_lat * _dz * _dz / (2.0 * _dx)))
                    v_plan = min(v_plan, _v_curv)
        self.v_open = float(np.clip(v_plan / max(v_design, 1e-9), 0.0, 1.3)) if reachable else 0.0
        _vn = max(float(v_now), 1e-2)
        self.pedal = (float(np.clip((v_plan * v_plan) / (_vn * _vn) - 1.0, -1.0, 1.0))
                      if reachable else -1.0)
        self.pressure = float(np.clip(1.0 - abs(complex(psi[_cr_w, _cc_w])), 0.0, 1.0))
        self._limits = {"free_ahead": free_ahead, "mu_here": mu_here,   # ⊙окно: читает `carla_live_probe`
                        "v_plan": v_plan, "v_design": v_design, "v_curv": float(_v_curv),
                        "blocked_share": float(occ.mean()), "cells": int(nr * w),
                        "churn_share": float(getattr(self, "_churn", np.zeros(1)).mean()),
                        "d_commit": float(d_commit), "trace_n": int(_tr_n),
                        "dz": _dz, "dx": _dx,
                        "beam_width_x": float(_wid), "lam": float(self._lam)}

        occ_ahead = occ & (_zg < 9.0) & corr
        self.block = "geometry" if (not reachable and bool(occ_ahead.any())) else "none"
        _blk = occ & corr
        self.block_z = float(np.min(_zg[_blk])) if _blk.any() else None


    def _wave_step(self, _kw, absorb, dt_s, gm, goal_phi, n_med, nr, speed_frac, v_design, w):
        """ШАГ ПОЛЯ: ВОЛНА — как среда пропускает возможность двигаться."""
        _rows_w = np.flatnonzero(np.isfinite(self._z_floor))
        if _rows_w.size < 4:
            _rows_w = np.arange(len(self._z_floor))
        _zmax_w = float(np.max(self._z_floor[np.isfinite(self._z_floor)]))             if np.isfinite(self._z_floor).any() else 1.0
        _dth_w = self._lam / max(_zmax_w, 1e-6) / 8.0
        _step_w = max(1, int(round(_dth_w / max(float(np.median(np.abs(np.diff(self._th_x)))), 1e-9))))
        _cols_w = np.arange(0, len(self._th_x), _step_w)
        if self._chead not in _cols_w:      # «моя клетка» обязана уцелеть: от неё второе решение
            _cols_w = np.unique(np.append(_cols_w, self._chead))
        self._cols_w = _cols_w   # ⊙окно: столбцы, которые читает волна; читает `beam`/`flow_th`
        self._th_x_w = self._th_x[_cols_w]
        _zf_w = self._z_floor[_rows_w]
        _xph = world_x(_zf_w, self._th_x_w)
        self._zf_w = _zf_w   # ⊙окно: дальность строк ВОЛНЫ, высот глаза; читают `beam`, `trajectory`
        self._x_w = _xph     # ⊙окно: поперечная координата клеток волны, высот глаза
        # ⊙ Наклон цели живёт ФАЗОЙ ИСТОЧНИКА, а не добавкой ко времени: задержка `goal_phi` есть
        _samp = (None if goal_phi is None
                 else np.exp(-1j * _kw * v_design * np.asarray(goal_phi, float)))
        _adv = max(0.05, float(speed_frac)) * v_design * float(dt_s)
        self._roll = float(getattr(self, "_roll", 1e9)) + _adv
        _prev = getattr(self, "psi", None)
        _fresh = (self._roll >= self._lam or _prev is None
                  or np.shape(_prev) != (len(_rows_w), len(_cols_w))
                  or np.shape(getattr(self, "psi_me", None)) != (len(_rows_w), len(_cols_w)))
        _n_w = n_med[np.ix_(_rows_w, _cols_w)]
        self._n_med_w = _n_w   # ⊙окно: среда В КООРДИНАТАХ ВОЛНЫ; читает `flow_th`
        if _fresh:
            self._roll = 0.0
            psi = wave_field(_xph, _zf_w, absorb[np.ix_(_rows_w, _cols_w)],
                             gm[np.ix_(_rows_w, _cols_w)],
                             src_amp=(None if _samp is None else _samp[np.ix_(_rows_w, _cols_w)]),
                             k=_kw, n=_n_w, dz_min=self._lam, down=True)
            self.psi = psi
        else:
            psi = _prev
        cr, cc0 = nr - 1, self._chead      # ⊙ «моя клетка» — по КУРСУ ТЕЛА, а не по оси взгляда
        _me = np.zeros((nr, w), bool)
        _me[cr, cc0] = True     # ⊙ на сетчатке; в сетку волны попадёт через `np.ix_` ниже
        if _fresh:
            self.psi_me = wave_field(_xph, _zf_w, absorb[np.ix_(_rows_w, _cols_w)],
                                     _me[np.ix_(_rows_w, _cols_w)],
                                     k=_kw, n=_n_w, dz_min=self._lam, down=False)
        _cr_w = int(np.searchsorted(_rows_w, cr).clip(0, len(_rows_w) - 1))
        _cc_w = int(np.searchsorted(_cols_w, cc0).clip(0, len(_cols_w) - 1))
        reachable = bool(np.abs(psi[_cr_w, _cc_w]) > 0.0)

        return _cc_w, _cr_w, cc0, cr, psi, reachable


    def _grip_step(self, _unlike, _zc, churn, h, nr, r0, st, w):
        """ШАГ ПОЛЯ: СЦЕПЛЕНИЕ И ОСТАТОК — «похожа ли клетка на поверхность подо мной» и «что тут
        чужое»."""
        # ── СЦЕПЛЕНИЕ от вида: похожесть на поверхность ПОДО МНОЙ. Классов нет.
        mu = np.ones((nr, w))
        if _unlike is not None:
            # ⊙ Медиана и разброс берутся у ВИДИМОГО: за краем поля зрения величины нет, и считать
            _uf = np.asarray(_unlike, dtype=float)
            mg = float(np.nanmedian(_uf)); sg = float(np.nanmedian(np.abs(_uf - mg))) + 1e-6
            mu = 1.0 - (1.0 - MU_LOW) * np.clip((_uf - mg) / (_GATE_K * sg), 0.0, 1.0)
            mu = np.where(np.isfinite(mu), mu, MU_LOW)   # невидимое не даёт сцепления, но и не NaN

        _zr = self._z_floor[:, None] * np.ones((1, w))
        _zg = _zr if _zc is None else np.where(np.isfinite(_zc), _zc, _zr)
        _zg = np.maximum(np.asarray(_zg, dtype=float), self.body_half)
        self._zg = _zg          # ⊙окно: ОДНА дальность клетки — читает `world_zx` и пробы поля
        _res = None
        _pc = None if churn is None else np.asarray(churn, dtype=bool)
        if _pc is not None and _pc.shape == (h, w):
            _pc = _pc[r0:r0 + nr]
        if _pc is not None and _pc.shape == (nr, w):
            _res = _pc
        self._churn = churn = (_res if _res is not None else np.zeros((nr, w), bool))
        seen, occ = st != 0, st == 2
        return _zg, mu, occ, seen

    def _peripersonal_step(self, _zg, occ, x_h):
        """ШАГ ПОЛЯ: ОКОЛОТЕЛЕСНОЕ — «что стои́т вплотную ко мне»."""
        # ── ОКОЛОТЕЛЕСНОЕ: масса рядом со мной, взвешенная близостью
        win = occ & (_zg < 7.5) & (np.abs(x_h) < 1.9)
        wcl = np.clip(1.0 - _zg / 7.5, 0.0, 1.0)
        nrm = max(float((self._z_floor < 7.5).sum()) * 1.25, 1.0)
        pl = float((wcl * win * (x_h < 0)).sum()) / nrm
        pr = float((wcl * win * (x_h >= 0)).sum()) / nrm
        msq = 0.5 * (pl + pr)
        self.squeeze = float(msq / (1.0 + msq))

        self.intent = [(float(z), float(x)) for z, x in self.trajectory(max_steps=96)]
        return self

    def _reach_step(self, _dg, _unlike, _zc, churn, fig, h, lab, nr, r0, w):
        """ШАГ ПОЛЯ: ШАГ МИРА И ВИДИМАЯ ДАЛЬ — «сколько мира в одной клетке» и «докуда я вижу
        свободно»."""
        _no_depth = ~np.isfinite(_dg)
        st = np.where(lab > 0, 2,
                      np.where(np.isfinite(fig) | _no_depth, 1, 0)).astype(np.uint8)
        _no_src = _unlike is None or ~np.isfinite(np.asarray(_unlike, dtype=float))
        if _unlike is not None:
            st = np.where(_no_src, 0, st).astype(np.uint8)
        self.state = st
        seen, occ = st != 0, st == 2

        _zg, mu, occ, seen = self._grip_step(_unlike, _zc, churn, h, nr, r0, st, w)

        _dthy = np.abs(np.gradient(self._th_y))[:, None]
        _dthx = np.abs(np.gradient(self._th_x))[None, :]
        ds_row = _zg * _zg * _dthy

        # ── ВИДИМАЯ ДАЛЬ по коридору тела ⇒ предел скорости по Ли
        x_h = world_x(_zg, self._th_x)            # ⊙ дальность СВОЯ у клетки
        corr = np.abs(x_h) < self.body_half * 2.0
        passable = seen & ~occ & ~getattr(self, "_churn", np.zeros_like(seen))
        return _zg, corr, ds_row, mu, occ, passable, st, x_h

    def _intake_step(self, depth, dt_s, floor, image, law, noise_px, scene, speed_frac, z_meas):
        """ШАГ ПОЛЯ: ПРИНЯТЬ СЦЕНУ — «что мне дали и на какой сетке я буду с этим работать»."""
        h, w = np.shape(depth)[:2]
        self._sf = max(1e-2, float(speed_frac))   # ⊙окно: читает `city_throttle_probe`
        r0, nr = 0, len(self._th_y)
        _zc = None
        if z_meas is not None:
            _zm = np.asarray(z_meas, dtype=float)
            if _zm.shape == (h, w):
                _zc = _zm[r0:r0 + nr]     # без зажима: `q = 0` есть небо, а не «сорок высот»
        v_design = float(law["v_design"])
        _eh = float(law["eye_h"])
        self.body_half = BODY_HALF_M / _eh      # ⊙окно: полуширина тела в единице поля
        self.a_brake = A_BRAKE_MS2 / _eh
        self.a_lat = A_LAT_MS / _eh
        if nr < 8:
            self.psi = self.psi_me = None
            return self
        _dg = np.asarray(depth, dtype=float)[r0:r0 + nr]
        _flr = np.asarray(floor, dtype=float).reshape(-1)[r0:r0 + nr] if floor is not None else None
        _err = 0.0
        if noise_px is not None:
            _nz = np.asarray(noise_px, dtype=float)
            _err = _nz[r0:r0 + nr] if (_nz.ndim and _nz.shape == (h, w)) else _nz
        if _flr is None:
            self.psi = self.psi_me = None
            return self
        if scene is None:
            from process.scene import Scene as _Scene
            scene = _Scene().adopt(self._th_y[:nr] if len(self._th_y) >= nr else self._th_y,
                                   self._th_x)
            _im = np.asarray(image) if image is not None else None
            if _im is not None and _im.ndim == 3 and _im.shape[:2] == (h, w):
                _im = _im[r0:r0 + nr]
            scene.feed_sampled(_dg, noise=(_err if np.ndim(_err) else None), img=_im,
                               dt=max(float(dt_s), 1e-6))
        # ⭐⭐⭐⭐⭐ ЗЕМЛЯ ПРИХОДИТ ИЗ Ψ ПЛОСКОСТЬЮ, А НЕ ОБЪЯВЛЯЕТСЯ ПОСАДКОЙ (08-26). Прежде поле
        # держало СВОЮ геометрию `z = 1/tan θ` — контракт источника внутри органа, — тогда как Ψ
        # каждый тик НАХОДИТ землю тем же телом, что и всякую поверхность: прямой в тангенсах
        # `q = b·(tan θ − tan θ₀)`. Мерено: найденная описывает мир на 29% точнее объявленной
        # (0.0132 против 0.0185 от истины) и находится в 66 случаях из 66 на двух записях —
        # поэтому запасного пути нет: нет земли у Ψ, поле молчит.
        # ⊙ Обратно в КАНАЛ эта величина по-прежнему не идёт (там она замкнула бы петлю), поле её
        # только ЧИТАЕТ.
        _ff = getattr(scene, "floor_fit", None)
        if _ff is None or not np.isfinite(_ff[1]) or abs(float(_ff[1])) < 1e-6:
            self.psi = self.psi_me = None
            return self
        _qf = float(_ff[1]) * (np.tan(self._th_y) - math.tan(float(_ff[0])))
        self._z_floor = np.where(_qf > 1e-9, 1.0 / np.maximum(_qf, 1e-9), np.inf)
        fig = scene.figure
        if fig is None or np.shape(fig) != (nr, w):
            self.psi = self.psi_me = None
            return self          # ⊙ без «что там» у поля нет вопроса — молчать честнее, чем гадать
        self.figure = fig   # ⊙окно: САМА величина «не ходит как пол» — её и надо судить,
        lab = scene.regions
        if lab is None:
            lab = np.zeros(np.shape(fig), dtype=int)   # сцена не собрала областей — их и нет
        # ⊙ Непохожесть на поверхность подо мной родится там же и приходит сюда ГОТОВОЙ — одна
        _unlike = getattr(scene, "unlike", None)
        if _unlike is not None and np.shape(_unlike) != (nr, w):
            _unlike = None
        self.regions = lab   # ⊙окно: ОЧЕРТАНИЯ для объектного этажа — области одной дальности
        return _dg, _unlike, _zc, fig, h, lab, nr, r0, scene, v_design, w

    def build(self, depth, image=None, speed_frac=1.0, nav=0.0,
              law=None, noise_px=0.0, dt_s=0.18, floor=None,
              z_meas=None, churn=None, scene=None):
        _dg, _unlike, _zc, fig, h, lab, nr, r0, scene, v_design, w = self._intake_step(
            depth, dt_s, floor, image, law, noise_px, scene, speed_frac, z_meas)
        # ⊙ ТРИ СОСТОЯНИЯ ОДНОЙ СТРОКОЙ: область ⇒ занято · вопрос имел ответ ⇒ пол · иначе ⇒ не знаю.
        _zg, corr, ds_row, mu, occ, passable, st, x_h = self._reach_step(
            _dg, _unlike, _zc, churn, fig, h, lab, nr, r0, w)
        # отдельное решение (осталось ЗНАЧЕНИЕМ у бампера, для `_limits` и закона Ли у тела).
        z_row = self._z_floor
        _zf = float(np.max(_zg)) if np.isfinite(_zg).all() else float(np.nanmax(_zg))
        free = np.empty((nr, w), dtype=float)
        _last = np.full(w, -1, dtype=int)
        _cols = np.arange(w)
        _stop = ~passable
        for _r in range(nr):                      # сверху (даль) вниз (машина)
            _z_ob = np.where(_last >= 0, _zg[np.maximum(_last, 0), _cols], _zf)
            free[_r] = _z_ob - _zg[_r]
            _last = np.where(_stop[_r], _r, _last)
        # ⚠ Зажим снизу тот же, что у дальности: ближе полуширины тела — уже внутри меня.
        free = np.maximum(free, self.body_half)
        _c_car = corr[nr - 1]
        free_ahead = float(np.median(free[:, self._chead]))

        mu_here = float(np.median(mu[-3:, max(self._chead - 8, 0):self._chead + 8]))

        v_cell, n_med, absorb, gm, goal_phi = self._medium_step(
            mu, free, v_design, scene, st, occ, ds_row, nav, nr, w)
        _kw = 2.0 * np.pi / max(self._lam, 1e-6)
        _cc_w, _cr_w, cc0, cr, psi, reachable = self._wave_step(
            _kw, absorb, dt_s, gm, goal_phi, n_med, nr, speed_frac, v_design, w)
        self._readings_step(
            _cc_w, _cr_w, _zg, cc0, corr, cr, free_ahead, mu_here, nr, occ, psi, reachable, speed_frac, v_cell, v_design, w)
        self._peripersonal_step(_zg, occ, x_h)
        return self

    # ── чтение ───────────────────────────────────────────────────────────────
    def _density(self, _cache={}):
        """ПЛОТНОСТЬ ПУТЕЙ ЧЕРЕЗ КЛЕТКУ — произведение двух волн, прочитанное ТЕЛОМ."""
        ps, pm = getattr(self, "psi", None), getattr(self, "psi_me", None)
        if ps is None or pm is None:
            return None
        w = np.abs(ps * pm)
        if not np.isfinite(w).any() or w.max() <= 0.0:
            return None
        x_w = getattr(self, "_x_w", None)
        if x_w is None or np.shape(x_w) != w.shape:
            return None
        step = np.abs(np.gradient(x_w, axis=1))
        nb = np.maximum(1, np.round(self._lam / np.maximum(step, 1e-9)).astype(int))
        out = np.zeros_like(w)
        for r in range(w.shape[0]):
            k = int(min(max(1, int(np.median(nb[r]))), w.shape[1]))
            out[r] = np.convolve(w[r], np.ones(k) / k, mode="same")
        return out

    def flow_th(self):
        """НАПРАВЛЕНИЕ ПОТОКА ПО СТРОКАМ — «куда течёт волна», а не «где она ярче»."""
        ps = getattr(self, "psi", None)
        zf = getattr(self, "_zf_w", None)
        x_w = getattr(self, "_x_w", None)
        if ps is None or zf is None or x_w is None or np.shape(x_w) != np.shape(ps):
            return None
        nr = ps.shape[0]
        lam = float(self._lam)
        # ⊙ «Моя клетка» в поперечной координате волны — та, что ближе всего к курсу тела.
        _cc = int(np.argmin(np.abs(np.asarray(self._th_x_w, float)
                                   - float(self._th_x[self._chead]))))
        out = np.full(nr, np.nan)
        for r in range(nr):
            if not np.isfinite(zf[r]) or zf[r] <= 0.0:
                continue
            xr = np.asarray(x_w[r], float)
            j1 = int(np.argmin(np.abs(xr - (xr[_cc] - 0.5 * lam))))
            j2 = int(np.argmin(np.abs(xr - (xr[_cc] + 0.5 * lam))))
            if j2 <= j1:
                continue
            p1, p2 = ps[r, j1], ps[r, j2]
            if abs(p1) < 1e-300 or abs(p2) < 1e-300:
                continue
            dphi = float(np.angle(p2 * np.conj(p1)))
            dx = float(xr[j2] - xr[j1])
            if abs(dx) < 1e-9:
                continue
            _nm = getattr(self, "_n_med_w", None)
            _nr = float(np.nanmedian(_nm[r])) if _nm is not None else 1.0
            _kz = (2.0 * math.pi / max(lam, 1e-9)) * max(_nr, 1e-6)
            out[r] = math.atan2(dphi / dx, _kz)
        return out

    def beam(self):
        """ЛУЧ КАК РАСПРЕДЕЛЕНИЕ: `(z, x_среднее, x_ширина, вес)` — ВСЁ В ВЫСОТАХ ГЛАЗА."""
        w = self._density()
        x_w = getattr(self, "_x_w", None)
        zf = getattr(self, "_zf_w", None)
        if w is None or x_w is None or zf is None or np.shape(x_w) != w.shape:
            return None
        # ⊙ КЛЕТКА БЕЗ МИРОВОЙ КООРДИНАТЫ НЕ ВЕСИТ. Прежде её `nan` уходил в среднее, и весь луч
        #   становился `nan`; строка, где таких клеток НЕТ ни одной, теперь честно даёт вес ноль,
        #   и план на ней просто останавливается — тем же условием, что и всегда.
        _fin = np.isfinite(x_w)
        w = np.where(_fin, w, 0.0)          # клетка без координаты не весит…
        x_w = np.where(_fin, x_w, 0.0)      # …и не входит в произведение: `0·nan` тоже nan
        s = w.sum(axis=1)
        den = np.maximum(s, 1e-300)
        mean = (w * x_w).sum(1) / den
        var = (w * (x_w - mean[:, None]) ** 2).sum(1) / den
        return np.asarray(zf, float), mean, np.sqrt(np.maximum(var, 0.0)), s

    def cells(self, pts):
        """ЕДИНСТВЕННОЕ МЕСТО, ГДЕ ФИЗИЧЕСКОЕ СТАНОВИТСЯ НОМЕРОМ. `[(z, x)] → [(строка, столбец)]`."""
        zf = getattr(self, "_z_floor", None)
        if zf is None or self._th_x is None:
            return []
        _zf = np.asarray(zf, float)
        _fin = np.flatnonzero(np.isfinite(_zf))
        if _fin.size == 0:
            return []
        _idx = np.arange(len(self._th_x), dtype=float)
        out = []
        for z, x in pts:
            _r = int(_fin[int(np.argmin(np.abs(_zf[_fin] - float(z))))])
            _th = math.atan2(float(x), max(float(z), 1e-6))
            _c = float(np.clip(np.interp(_th, self._th_x, _idx), 0, len(self._th_x) - 1))
            out.append((float(_r), _c))
        return out

    def trajectory(self, max_steps=64, max_time_s=None):
        """ПЛАН ЕСТЬ СЕЧЕНИЕ ПОЛЯ, А НЕ ХОДЬБА ПО НЕМУ. → `[(z, x)]` в высотах глаза."""
        bm = self.beam()
        if bm is None or getattr(self, "psi", None) is None:
            return []
        zs, xs, _wid, s = bm
        nr = self.psi.shape[0]
        r0 = nr - 1
        if s[r0] <= 0.0:
            return []
        gm_rows = (self.goal.any(axis=1) if getattr(self, "goal", None) is not None
                   else np.zeros(nr, bool))
        out = []
        _acc = 0.0
        for r in range(r0, -1, -1):
            if s[r] <= 0.0 or len(out) >= int(max_steps):
                break
            if max_time_s is not None and len(out) >= 2:
                (_z0, _x0), (_z1, _x1) = out[-2], out[-1]
                _acc += math.hypot(_z1 - _z0, _x1 - _x0) / max(self._v_at(_z1, _x1), 1e-6)
                if _acc >= float(max_time_s):
                    break
            out.append((float(zs[r]), float(xs[r])))
            if gm_rows[r]:
                break
        return out



    def _v_at(self, z, x) -> float:
        """Достижимая скорость в точке `(z, x)` — единственное место, где план спрашивает СЕТКУ."""
        vc = getattr(self, "_vc", None)
        if vc is None:
            return 0.0
        c = self.cells([(z, x)])
        if not c:
            return 0.0
        _r, _c = c[0]
        return float(vc[int(np.clip(_r, 0, vc.shape[0] - 1)),
                        int(np.clip(round(_c), 0, vc.shape[1] - 1))])

    def time_index(self, tr, t_s: float) -> int:
        """Первая точка линии, куда я приеду через `t_s` — план сам себе прямая модель, и время
        берётся его собственным интегралом (`ray_time`), а не сводкой поля."""
        if t_s <= 1e-6 or len(tr) < 4:
            return 0
        if getattr(self, "_vc", None) is None:
            return len(tr) - 3
        acc = 0.0
        for j in range(1, len(tr)):
            (z0, x0), (z1, x1) = tr[j - 1], tr[j]
            acc += math.hypot(float(z1 - z0), float(x1 - x0)) / max(self._v_at(z1, x1), 1e-6)
            if acc >= t_s:
                return min(j, len(tr) - 3)
        return len(tr) - 3


    # ⊗ `to_image` СНЕСЕНА 08-25 — ноль упоминаний во всём дереве, включая пробы.


    @property
    def amp(self):
        """АМПЛИТУДА ПОЛЯ — «сколько сюда доходит». Носитель поля стал комплексным (`psi`), и
        всё, что прежде читало φ как уровень решения, читает эту величину: она безразмерна,
        градуирована и не заворачивается, в отличие от фазы. ⚠ Это НЕ время: время берёт
        `ray_time` вдоль своего луча."""
        ps = getattr(self, "psi", None)
        return None if ps is None else np.abs(ps)


    def amp_along(self, pts):
        """Амплитуда ВДОЛЬ плана — `[(z, x)] → [|ψ|]`, чтобы читатель не индексировал `psi` сам."""
        ps = getattr(self, "psi", None)
        zf, x_w = getattr(self, "_zf_w", None), getattr(self, "_x_w", None)
        if ps is None or zf is None or x_w is None:
            return []
        out = []
        for z, x in pts:
            r = int(np.argmin(np.abs(np.asarray(zf, float) - float(z))))
            c = int(np.argmin(np.abs(np.asarray(x_w[r], float) - float(x))))
            out.append(float(np.abs(ps[r, c])))
        return out

    def lane_paths(self, max_steps=24, max_time_s=None):
        """АЛЬТЕРНАТИВЫ ЕСТЬ САМА ПЛОТНОСТЬ. → `[(смещение по x, [(z, x)])]`, высот глаза."""
        w = self._density()
        b = self.beam()
        x_w = getattr(self, "_x_w", None)
        if w is None or b is None or x_w is None:
            return []
        zs, mean, _wid, s = b
        base = self.trajectory(max_steps=max_steps, max_time_s=max_time_s)
        if len(base) < 3:
            return []
        rows = [int(np.argmin(np.abs(zs - float(z)))) for z, _ in base]
        out = []
        for q in (0.15, 0.85):
            x_q = np.full(len(mean), np.nan)
            for r in rows:
                if s[r] <= 0.0:
                    continue
                cw = np.cumsum(w[r]) / s[r]
                x_q[r] = float(np.interp(q, cw, np.asarray(x_w[r], float)))
            pts = [(float(zs[r]), float(x_q[r])) for r in rows if np.isfinite(x_q[r])]
            if len(pts) >= 3:
                off = float(x_q[rows[len(rows) // 2]] - mean[rows[len(rows) // 2]])
                out.append((off, pts))
        return out
