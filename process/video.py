"""VideoStream — зрение как непрерывный ПОТОК: предсказали → кадр → невязка → поправили.

Здесь живут: канал (фаза ⊕ октавы ⊕ заработанная глубина) · сетчатка и её объявление · шаги тика ·
объектный этаж. Рамка тракта и законы каждого шага — `docs/vision-field.md` ⊕ `docs/vision-channel.md`.
"""
from __future__ import annotations

from typing import Iterable, Optional

import math
import os
import numpy as np

# ⊙ ПРИМИТИВЫ КАРТИНКИ ЛЕЖАТ НИЖЕ ТИКА — см. `process/retina_ops`. Здесь они только
from process.retina_ops import (  # noqa: F401
    _block_max, _close_gaps, _disparity_to_q, _feature_edge, _floor_disparity,
    gather_angles, own_error, q_per_px,
    _floor_q_rows, optic_frame, fovea_deg,
    _floor_q_angles, _grey, _motion_energy_coherence,
    _opponent_field, _read_coherence, _shift, _up_mask)




def _lk(x):
    """ВЗГЛЯД из чего угодно: если пришёл взгляд — он же, если массив — взгляд на него."""
    from adapters.phase_visual import Look, look as _look
    return x if isinstance(x, Look) else _look(x)


PHASE_NOISE_RAD = 3.3e-4
"""⭐⭐⭐⭐⭐ СОБСТВЕННАЯ ОШИБКА ФАЗЫ ЕСТЬ УГОЛ, А НЕ ЧИСЛО ПИКСЕЛЕЙ.

Это единица измерения ПРИТЯЗАНИЯ канала: заявляя диспаритет `d` при когерентности `coh`, он заявляет
и свою ошибку `σ₀/coh` — и там, где ошибка больше самого `d`, он не свидетельствует ни о чём.

⇒ в пикселях паспорт ЕДЕТ С ВХОДОМ, в углах стои́т. То есть канал ограничен СОПОСТАВЛЕНИЕМ, а не
квантованием — ровно то, что 08-19 вывел из удвоения входа, — и ошибка есть постоянная ДОЛЯ той
величины, которую канал меряет. Держать её пикселями значит завышать притязание втрое при 1024 и
вдвое при 2048, а при смене источника — молча."""


def phase_noise_px() -> float:
    """Паспорт канала В ПИКСЕЛЯХ ЭТОГО источника: угол × фокус. Один перевод на всех потребителей."""
    from adapters.phase_visual import focal_px
    return PHASE_NOISE_RAD * focal_px()




def _gaze_pose(law, hw, gaze):
    """ВЗГЛЯД КАК ПОЗА ГЛАЗА — (наклон, поворот) в радианах, в системе ГОЛОВЫ."""
    if gaze is None or os.environ.get("BADDLE_EYE_POSE", "1") == "0":
        return (0.0, 0.0)          # ⊙ ручка ЗАМЕРА: глаз смотрит ПРЯМО — зажим для атрибуции
    f = 0.5 / max(math.tan(math.radians(float(law["fov_deg"])) * 0.5), 1e-9)
    ar = float(hw[0]) / max(float(hw[1]), 1e-9)
    yaw = math.atan((float(gaze[0]) - float(law["heading_frac"])) / f)
    pit = math.atan((float(gaze[1]) - float(law["horizon_frac"])) * ar / f)
    return (pit, yaw)


def _frac_from_angle(law, hw, th_y, th_x):
    """УГОЛ → ДОЛЯ КАДРА — обратный `_gaze_pose`, и единственное место, где он делается."""
    f = 0.5 / max(math.tan(math.radians(float(law["fov_deg"])) * 0.5), 1e-9)
    ar = float(hw[0]) / max(float(hw[1]), 1e-9)
    x = float(law["heading_frac"]) + f * math.tan(float(th_x))
    y = float(law["horizon_frac"]) + f * math.tan(float(th_y)) / max(ar, 1e-9)
    return (float(np.clip(x, 0.05, 0.95)), float(np.clip(y, 0.05, 0.95)))


def _sample_angles(arr, law, th_y, th_x, order: int = 1):
    """Карта источника → УГЛОВАЯ сетка сетчатки. Вне кадра `nan` — там этой величины нет."""
    from scipy.ndimage import map_coordinates
    a = np.asarray(arr, dtype=float)
    h, w = a.shape[0], a.shape[1]
    f, cx, cy = optic_frame(law, (h, w))
    cc = cx + f * np.tan(np.asarray(th_x))[None, :]
    rr = cy + f * np.tan(np.asarray(th_y))[:, None]
    cc, rr = np.broadcast_arrays(cc, rr)
    out = map_coordinates(a, [rr, cc], order=order, mode="constant", cval=np.nan)
    out[(cc < 0) | (cc > w - 1) | (rr < 0) | (rr > h - 1)] = np.nan
    return out




def _onto_wide(arr, law_n, law_w, hw_w, order: int = 1):
    """Карта, снятая ОСТРЫМ глазом, — в сетке ПЕРИФЕРИИ. Вне острого поля `nan`, и это не дыра, а
    честный ответ: там этой величины НЕ СУЩЕСТВУЕТ."""
    from scipy.ndimage import map_coordinates
    a = np.asarray(arr, dtype=float)
    hn, wn = a.shape[0], a.shape[1]
    hw, ww = int(hw_w[0]), int(hw_w[1])
    f_n, c0n, r0n = optic_frame(law_n, (hn, wn))
    f_w, c0w, r0w = optic_frame(law_w, (hw, ww))
    k = f_n / f_w
    rr, cc = np.mgrid[0:hw, 0:ww].astype(np.float64)
    cn = c0n + k * (cc - c0w)
    rn = r0n + k * (rr - r0w)
    out = map_coordinates(a, [rn, cn], order=order, mode="constant", cval=np.nan)
    out[(cn < 0) | (cn > wn - 1) | (rn < 0) | (rn > hn - 1)] = np.nan
    return out


def _earned_disparity(left, right, with_conf: bool = False, gaze=None, witness=None, verge=None):
    """ЗАРАБОТАННАЯ ГЛУБИНА — два источника, построенные из РАЗНОГО, сложенные точностью."""
    from adapters.phase_visual import RETINA_REF_W as _RETINA_REF_W
    from adapters.phase_visual import baseline, eye_h, horizon_frac, focal_px
    import torch
    _dev = _ph_adapter().device
    src = np.asarray(left)
    H, W = src.shape[0], src.shape[1]
    _y0 = horizon_frac() * float(H)
    dy = (torch.arange(H, dtype=torch.float32, device=_dev) - _y0).clamp_min(0.0)[:, None] \
        * torch.ones((1, W), dtype=torch.float32, device=_dev)
    _d_floor = _floor_disparity(dy, eye_h(), baseline())
    _hrow0 = float(os.environ.get("BADDLE_HOR_SD_RAD") or 4.7e-3) * focal_px()
    _sig_pl0 = ((baseline() * _hrow0 / max(eye_h(), 1e-6))
                * (_hrow0 / dy.clamp_min(1e-6)).clamp_min(1.0))
    _prior = _d_floor
    if os.environ.get("BADDLE_PRIOR") == "plane":
        verge = None
    if verge is not None:
        _vd, _vs = (verge if isinstance(verge, (tuple, list)) else (verge, None))
        _v = torch.as_tensor(np.asarray(_vd, np.float32), device=_dev)
        if tuple(_v.shape) == tuple(_d_floor.shape):
            if _vs is None:
                _prior = torch.where(torch.isfinite(_v), _v, _d_floor)
            else:
                _s = torch.as_tensor(np.asarray(_vs, np.float32), device=_dev)
                _pp = torch.where(torch.isfinite(_v) & torch.isfinite(_s) & (_s > 0),
                                  1.0 / _s.clamp_min(1e-6) ** 2, torch.zeros_like(_v))
                _pl = 1.0 / _sig_pl0.clamp_min(1e-6) ** 2
                _prior = (_pp * torch.nan_to_num(_v) + _pl * _d_floor) / (_pp + _pl).clamp_min(1e-12)
    got = triangulate(left, right, baseline(), gaze=gaze, prior=_prior)
    if got is None:
        return None
    d_st, coh = got
    dy = dy[:d_st.shape[0], :d_st.shape[1]]
    d_pl = _d_floor
    from process.figure_ground import figure as _figure_fg
    _dn = d_st.detach().cpu().numpy()
    _cn = coh.detach().cpu().numpy()
    _hs, _ws = _dn.shape[0], _dn.shape[1]
    _rows = np.arange(_hs, dtype=float)
    _plr = float(baseline()) * np.maximum(_rows - _y0, 0.0) / max(float(eye_h()), 1e-6)
    _kf = max(1, int(round(_ws / float(_RETINA_REF_W))))
    _db = _block_max(_dn, (max(_hs // _kf, 2), max(_ws // _kf, 2))) if _kf > 1 else _dn
    _cb = _block_max(_cn, _db.shape) if _kf > 1 else _cn
    _rb = np.arange(_db.shape[0], dtype=float) * (_hs / float(_db.shape[0]))
    _plb = float(baseline()) * np.maximum(_rb - _y0, 0.0) / max(float(eye_h()), 1e-6)
    _fl_b, _fl_s = _figure_fg(_db, _plb, phase_noise_px() / np.maximum(_cb, 1e-6),
                              with_sigma=True)
    _fl = np.isfinite(_fl_b) & np.isfinite(_fl_s) & (np.abs(_fl_b) < _fl_s)
    floor = torch.as_tensor(_up_mask(_fl, (_hs, _ws)) if _kf > 1 else _fl, device=_dev)
    _s0 = phase_noise_px()
    _fg_d, _fg_s = _figure_fg(_dn, _plr, _s0 + _s0 * _s0 / np.maximum(np.abs(_dn), 1e-6),
                              with_sigma=True)
    # ⚠ Пороги ниже — не выбраны, а ИЗМЕРЕНЫ: 0.48 px это ошибка фазы в верхней десятине по
    p_st = (coh / coh.max().clamp_min(1e-9)) ** 2 / (phase_noise_px() ** 2)
    sig_pl = _sig_pl0
    p_pl = torch.where(floor, 1.0 / sig_pl.clamp_min(1e-6) ** 2, torch.zeros_like(sig_pl))
    _den = p_st + p_pl
    _num = p_st * d_st + p_pl * d_pl
    if witness is not None:
        d_pr, coh_pr, b_pr = witness
        _kp = float(baseline()) / max(abs(float(b_pr)), 1e-9)
        _sig0 = (p_st + p_pl).clamp_min(1e-12).rsqrt()
        p_pr = ((coh_pr / coh_pr.max().clamp_min(1e-9)) ** 2
                / ((phase_noise_px() * _kp) ** 2 + _sig0 ** 2))
        _num = _num + p_pr * d_pr
        _den = _den + p_pr
    d = _num / _den.clamp_min(1e-12)
    sig_all = _den.clamp_min(1e-12).rsqrt()      # ⊙ своя ошибка сшивки, в тех же пикселях, что `d`
    if not with_conf:
        return d.cpu().numpy()
    return (d.cpu().numpy(), sig_all.cpu().numpy(), _fg_d, _fg_s)


from adapters.phase_visual import box_filter as _box  # noqa: E402  — общий, см. там
from utils.swallow import swallowed
from process.letters import LettersFloor


def _up(t, size):
    """Билинейный подъём — то же, что делал `scipy.ndimage.zoom(order=1)`. У scipy при
    `grid_mode=False` крайние отсчёты закреплены, а это в точности `align_corners=True`
    (сверено на подъёме ×4: max|Δ| = 1.4e-14). ⚠ Поднимать так можно только ГЛАДКУЮ величину —
    диспаритет, согласие, точность; комплексный отклик нельзя, и его здесь и не поднимают."""
    import torch.nn.functional as F
    return F.interpolate(t[None, None], size=(int(size[0]), int(size[1])),
                         mode="bilinear", align_corners=True)[0, 0]


def _ph_adapter():
    """Банк на процесс один — глаз один. Заводится лениво и НЕ на импорте модуля: `process/video`
    достижим с хоста CARLA, а тот живёт на venv без torch."""
    global _PH_ADAPTER
    if _PH_ADAPTER is None:
        from adapters.phase_visual import default_adapter
        _PH_ADAPTER = default_adapter()
    return _PH_ADAPTER


def triangulate(a, b, base_m, prior=None, gaze=None):
    """⭐⭐⭐⭐⭐ ЕДИНСТВЕННОЕ МЕСТО, ГДЕ ДАЛЬНОСТЬ РОЖДАЕТСЯ ИЗ РАЗНОСА ТОЧЕК СЪЁМКИ."""
    from adapters.phase_visual import baseline
    bm = float(base_m)
    if abs(bm) < 1e-9:
        return None                      # базы нет — триангулировать нечем, и молчать нельзя
    got = _phase_field(a, b, prior=prior, gaze=gaze)
    if got is None:
        return None
    d, coh = got
    return d * (baseline() / bm), coh


def _undo_travel(img, travel, z_prior, foe, shift=(0.0, 0.0)):
    """СНЯТЬ С ЗАДЕРЖАННОГО КАДРА СВОЙ ПРОЕЗД И СВОЙ ПОВОРОТ — до того, как его увидит
    триангуляция."""
    import torch
    import torch.nn.functional as F
    a = np.asarray(img, dtype=np.float32)
    if a.ndim == 3:
        a = a.mean(-1)
    h, w = a.shape[:2]
    dev = _ph_adapter().device
    ta = torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)[None, None]
    zp = torch.as_tensor(np.ascontiguousarray(np.asarray(z_prior, dtype=np.float32)), device=dev)
    if tuple(zp.shape) != (h, w):
        zp = _up(zp, (h, w))
    s = 1.0 / (1.0 - (float(travel) / zp.clamp_min(1e-3)).clamp(0.0, 0.95))
    fy, fx = float(foe[0]), float(foe[1])
    rr, cc = torch.meshgrid(torch.arange(h, device=dev, dtype=torch.float32),
                            torch.arange(w, device=dev, dtype=torch.float32), indexing="ij")
    src_r = (rr - float(shift[0]) - fy) / s + fy
    src_c = (cc - float(shift[1]) - fx) / s + fx
    grid = torch.stack((2.0 * src_c / max(w - 1, 1) - 1.0,
                        2.0 * src_r / max(h - 1, 1) - 1.0), dim=-1)[None]
    return F.grid_sample(ta, grid, mode="bilinear", padding_mode="border",
                         align_corners=True)[0, 0].cpu().numpy()


def _phase_disparity(left, right, with_conf: bool = False, prior=None, gaze=None):
    """КРАЙ ОРГАНА для numpy-потребителей — проб и соперника в гейте. Поле снимается с устройства
    ЗДЕСЬ и только здесь: внутри субстрата его снимать незачем, `_earned_disparity` сшивает поле с
    плоскостью прямо там, где оно посчитано."""
    got = _phase_field(left, right, prior=prior, gaze=gaze)
    if got is None:
        return None
    d, conf = got[0].cpu().numpy(), got[1].cpu().numpy()
    return (d, conf) if with_conf else d


def _phase_field(left, right, prior=None, gaze=None):
    """⭐⭐⭐⭐⭐ У КАЖДОЙ КЛЕТКИ СЕТЧАТКИ ВОЛНА СВОЯ, И ЕЁ ТОНКОСТЬ ЕСТЬ РАЗМЕР САМОЙ КЛЕТКИ."""
    _kenv = os.environ.get("BADDLE_STEREO_K", "")
    return _phase_at(left, right, prior=prior, gaze=gaze,
                     k=max(1, int(round(float(_kenv)))) if _kenv else 1)


def _phase_at(left, right, prior=None, gaze=None, k=None, probe=None):
    """СТЕРЕО КАК РАЗНОСТЬ ФАЗ НА ОДНОЙ ПЛОТНОСТИ — то, чем меряет глубину V1, а не перебор
    сдвигов."""
    import torch
    import torch.nn.functional as F
    from adapters.phase_visual import scale
    ad = _ph_adapter()
    _L, _R = np.asarray(left), np.asarray(right)
    if _L.shape != _R.shape or _L.size == 0:
        return None
    _k = max(1, int(round(float(k)))) if k else max(1, int(round(scale())))

    def _lum(a):
        a = np.asarray(a, dtype=float)
        if _k > 1:
            _h, _w = a.shape[0] // _k * _k, a.shape[1] // _k * _k
            b = a[:_h, :_w].reshape((_h // _k, _k, _w // _k, _k) + a.shape[2:])
            return b.mean((1, 3, 4)) if b.ndim == 5 else b.mean((1, 3))
        return _grey(a)

    L, R = _lum(_L), _lum(_R)
    s = float(_k)
    m = 0.5 * (float(L.mean()) + float(R.mean()))
    sd = float(np.sqrt(0.5 * (L.var() + R.var())))
    if sd < 1e-9:
        return None
    Ln, Rn = (L - m) / sd, (R - m) / sd
    n_or = ad.n_orientations
    th = np.pi * np.arange(n_or) / n_or
    ct = np.cos(th)
    _dev = ad.device
    if prior is not None:
        pr = torch.as_tensor(prior, dtype=torch.float32, device=_dev)
        if _k > 1:
            _h, _w = pr.shape[0] // _k * _k, pr.shape[1] // _k * _k
            pr = pr[:_h, :_w].reshape(_h // _k, _k, _w // _k, _k).mean((1, 3)) / s
        d = pr[:Ln.shape[0], :Ln.shape[1]].clone()
    else:
        d = torch.zeros(Ln.shape, dtype=torch.float32, device=_dev)
    conf = torch.zeros_like(d)
    prec = torch.zeros_like(d)   # точность ОТВЕТИВШЕЙ октавы (не накопленная: октавы не складываются)
    vouch = torch.zeros_like(d)  # чьё ручательство сильнее — та октава и отвечает
    d0 = d                       # ⊙ ПРИОР — общий старт всех октав (все меряют ОДНУ вергенцию)
    _octs = list(range(len(ad.freqs)))
    zl = {fi: ad._one_octave(Ln, ad._oct_k[fi]) for fi in _octs}
    zr = {fi: ad._one_octave(Rn, ad._oct_k[fi]) for fi in _octs}
    for fi in _octs:
        f = ad.freqs[fi]
        a, b = zl[fi], zr[fi]
        if a is None or b is None:
            continue
        A = torch.complex(a[:n_or], a[n_or:])
        B = torch.complex(b[:n_or], b[n_or:])
        hs, ws = A.shape[-2], A.shape[-1]
        dpt = d0 if (hs, ws) == tuple(d0.shape) else _up(d0, (hs, ws))
        _fwd = torch.angle(A[:, :, 1:] * A[:, :, :-1].conj())
        kloc = 0.5 * (F.pad(_fwd, (0, 1), mode="replicate") + F.pad(_fwd, (1, 0), mode="replicate"))
        kloc = kloc / float(ad._oct_k[fi])
        # ⊙ Канал молчит, когда у него НЕТ горизонтальной несущей ни номинально, ни на деле —
        _kn = torch.as_tensor(2.0 * np.pi * f * ct, dtype=torch.float32, device=A.device)
        alive = ~((_kn.abs() < 1e-6) & (kloc.abs().amax(-1).amax(-1) <= 1e-3))
        alive = alive.to(torch.float32)[:, None, None]
        x = B * A.conj()
        _wl = max(3, int(round(1.0 / ad._ref_f)))
        env = _box(A.abs() * B.abs(), _wl)
        coh = torch.hypot(_box(x.real, _wl), _box(x.imag, _wl)) / env.clamp_min(1e-12)
        xr = x * torch.polar(torch.ones_like(kloc), -kloc * dpt)   # ОСТАТОК от приора, комплексный
        dphi = torch.angle(xr)                                     # НЕВЯЗКА
        w = env * (coh ** 2) * (kloc ** 2) * alive
        _kd = torch.where(kloc.abs() > 1e-6, kloc, torch.full_like(kloc, float("inf")))
        num = (w * (dpt + dphi / _kd)).sum(0)
        den = w.sum(0)
        _wq = (env * coh * coh * alive)
        cnum = (_wq * coh).sum(0) / _wq.sum(0).clamp_min(1e-12)
        if probe is not None:
            _cr = (torch.hypot(_box(xr.real, _wl), _box(xr.imag, _wl))
                   / env.clamp_min(1e-12)).clamp(0.0, 1.0)
            cres_oct = (_wq * _cr).sum(0) / _wq.sum(0).clamp_min(1e-12)
        d_oct = num / den.clamp_min(1e-12)
        # ⊙ Согласие уже безразмерно и уже лежит в [0..1] по построению — нормировать его нечем
        c_oct = cnum.clamp(0.0, 1.0)
        p_oct = den
        if tuple(d_oct.shape) != tuple(d.shape):         # ГЛАДКУЮ величину поднимать можно
            d_oct, c_oct, p_oct = (_up(t, tuple(d.shape)) for t in (d_oct, c_oct, den))
            if probe is not None:
                cres_oct = _up(cres_oct, tuple(d.shape))
        v_oct = 1.0 / (1.0 + p_oct.clamp_min(1e-12).rsqrt() / d_oct.abs().clamp_min(1e-6))
        take = v_oct > vouch
        d = torch.where(take, d_oct, d)
        conf = torch.where(take, c_oct, conf)
        prec = torch.where(take, p_oct, prec)
        vouch = torch.where(take, v_oct, vouch)
        if probe is not None:
            cres = cres_oct if "cres" not in probe else torch.where(take, cres_oct, probe["cres"])
            probe["cres"] = cres
    _pool = max(3, int(round(ad._oct_k[0] * 4.0 * 2.0)))
    _pool_on = _pool > 1 and os.environ.get("BADDLE_PHASE_POOL", "1") != "0"  # ручка ЗАМЕРА: выкл
    _w = prec + 1e-9
    if probe is not None:
        probe["d_raw"] = d.clone()                       # ⊙ ДО объединения — вход обоих считываний
    if _pool_on:
        from process.saccade import fovea_radius
        _hh, _ww = int(d.shape[0]), int(d.shape[1])
        _r = max(float(fovea_radius(_L.shape[:2])) / float(_k), 1.0)
        _gx = (0.5 if gaze is None else float(gaze[0])) * _ww
        _gy = (0.5 if gaze is None else float(gaze[1])) * _hh
        _ax = torch.arange(_ww, dtype=torch.float32, device=_dev)[None, :] - _gx
        _ay = torch.arange(_hh, dtype=torch.float32, device=_dev)[:, None] - _gy
        _e = torch.hypot(_ax, _ay) / _r
        _fine = max(3, int(round(4.0 * 2.0)))            # огибающая ТОНКОЙ октавы, 4σ — окно ФОВЕИ
        _res = d - d0
        _dw = _res * _w
        _pf = d0 + _box(_dw, _fine) / _box(_w, _fine).clamp_min(1e-12)
        _pp = d0 + _box(_dw, _pool) / _box(_w, _pool).clamp_min(1e-12)
        _a = ((((1.0 + _e) * 0.5) ** 2 - 0.25) / 0.75).clamp(0.0, 1.0)   # 0 у взгляда, 1 при e=1
        d = (1.0 - _a) * _pf + _a * _pp
    if probe is not None:                                # ⊙ ручка ЗАМЕРА: внутренности наружу
        # ⊙ КАНДИДАТ: то же объединение, но КОМПЛЕКСНОЕ — остаток кладётся на общий носитель,
        _kb = 2.0 * np.pi * float(min(ad.freqs))         # НОСИТЕЛЬ ГРУБЫЙ: полуволна обязана вмещать уступ
        _dr = probe.pop("d_raw")
        _wf = max(3, int(round(4.0 * 2.0)))
        _zz = torch.polar(_w, _kb * (_dr - d0))
        _zb = torch.complex(_box(_zz.real, _wf), _box(_zz.imag, _wf))
        _wb = _box(_w, _wf).clamp_min(1e-12)
        probe.update({"d_nopool": _dr.clamp_min(0.0) * s,
                      "d_cplx": (d0 + torch.angle(_zb) / _kb).clamp_min(0.0) * s,
                      # ⚠ СОПЕРНИК ОБЯЗАН БЫТЬ НА ТОМ ЖЕ ОКНЕ: вещественное объединение того же
                      "d_real": (d0 + _box((_dr - d0) * _w, _wf) / _wb).clamp_min(0.0) * s,
                      "agree": (_zb.abs() / _wb).clamp(0.0, 1.0),
                      "d_pre": (d * s).clamp_min(0.0), "coh": conf, "prec": prec, "d0": d0 * s})
    d = d.clamp_min(0.0) * s                             # обратно в пиксели СЕТЧАТКИ
    if s > 1.0:
        _out = tuple(np.shape(left)[:2])
        d, conf = (_up(t, _out) for t in (d, conf))
    return d, conf


_PH_ADAPTER = None


def _warp_scale(img, s: float, cy: float, cx: float):
    """Scale `img` by `s` about (cy, cx) — the un-zoom that removes forward-motion expansion."""
    from scipy.ndimage import affine_transform
    M = np.array([[1.0 / s, 0.0], [0.0, 1.0 / s]])
    off = [cy - cy / s, cx - cx / s]
    return affine_transform(img, M, offset=off, order=1, mode="nearest")


# ⊙ Заодно ушёл `select` из числа живых клиентов: `vision-primitive` §7 называл `_ground_flow`

def _warp_batch(imgs, s: float, cy: float, cx: float):
    """`_warp_scale` для СТОПКИ кадров одним проходом — та же карта, одни параметры на всех."""
    import torch
    import torch.nn.functional as F
    from adapters.phase_visual import _resolve_device
    a = np.stack([np.asarray(i, dtype=float) for i in imgs])
    n, h, w = a.shape
    dev = _resolve_device()
    t = torch.as_tensor(a, dtype=torch.float32, device=dev)[:, None]
    ys = torch.arange(h, dtype=torch.float32, device=dev)[:, None]
    xs = torch.arange(w, dtype=torch.float32, device=dev)[None, :]
    gy = (2.0 * ((ys - cy) / s + cy) / (h - 1) - 1.0).expand(h, w)
    gx = (2.0 * ((xs - cx) / s + cx) / (w - 1) - 1.0).expand(h, w)
    g = torch.stack([gx, gy], -1)[None].expand(n, h, w, 2)
    out = F.grid_sample(t, g, mode="bilinear", padding_mode="border", align_corners=True)[:, 0]
    return list(out.cpu().numpy())


def _motion_stack(frames):
    """The egomotion-compensated window as a mean-subtracted float stack (per-frame exposure removed),
    or None if too short / empty. BOTH motion signals read it: energy = its temporal std, coherence =
    its spatially-pooled std ratio — one window, one exposure-normalisation, two readouts."""
    if frames is None or len(frames) < 3:
        return None
    stack = np.array([_grey(f) if np.ndim(f) == 3 else np.asarray(f, dtype=float)
                      for f in frames], dtype=float)
    return stack - stack.reshape(len(stack), -1).mean(1)[:, None, None]


def _mask_components(field, thr_k: float = 0.3, min_frac: float = 0.008, close_iter: int = 2):
    """Substrate-relative figure/ground: a scalar field → connected masks above its OWN mean+kσ, LARGEST
    first; [] if none. The SHARED segmentor for both motion readouts — temporal-activity ENERGY and motion
    COHERENCE — so a second signal reuses ONE substrate-relative cut, not a second magic threshold."""
    field = np.asarray(field, dtype=float)
    if field.size == 0 or field.max() < 1e-9:
        return []
    m = field > field.mean() + thr_k * field.std()
    try:
        from scipy.ndimage import binary_closing, binary_fill_holes, label
        from adapters.phase_visual import px as _px
        m = binary_fill_holes(binary_closing(m, iterations=_px(close_iter)))
        lbl, n = label(m)
        if n == 0:
            return []
        sizes = np.bincount(lbl.ravel()); sizes[0] = 0
        min_px = max(4, int(min_frac * m.size))
        comps = sorted([(int(sizes[i]), i) for i in range(1, n + 1) if sizes[i] >= min_px], reverse=True)
        return [lbl == i for _, i in comps]
    except Exception:
        return [m] if m.any() else []


def _temporal_activity(frames, thr_k: float = 0.3, min_frac: float = 0.008):
    """Objects from MOTION ENERGY — the emergent figure/ground primitive (no colour, no learned objectness).
    Per-pixel temporal VARIANCE over a frame window: a moving thing varies in time, the still background
    ~doesn't. Returns a LIST of boolean masks — every connected mover ≥ min_frac of the frame, LARGEST
    first; [] if none. Several movers → several objects (the click picks which is in focus). Assumes a
    still background — the caller egomotion-compensates the window first so only own-motion remains."""
    stack = _motion_stack(frames)
    if stack is None:
        return []
    return _mask_components(stack.std(0), thr_k, min_frac)


def _motion_coherence(frames, sig: float = 3.0):
    """MT motion COHERENCE — does the NEIGHBOURHOOD move together, not just «is there motion» (that's
    energy). On a motion-DEFINED form — a shape made only of coherently-moving noise, with no static edge
    (text-in-flicker) — energy (`_temporal_activity`'s std) fires EQUALLY on figure and ground: the form
    is invisible to it. Coherence = std_t(spatially-blurred stack) / blur(std_t(stack)): motion that agrees
    across a neighbourhood survives the spatial pool, independent flicker cancels. Returns a [0,1] map —
    the coherently-moving figure bright, incoherent noise dark — gated to where motion EXISTS (energy above
    its own mean; coherence is undefined in the still background). Still / too-short window → None.

    Energy and coherence see DIFFERENT things (probe 2026-07-13): energy draws a clean object but only
    noise on motion-text; coherence reads the text but smears a smooth object — two aspects of one motion
    (how much / how agreed), like magno/parvo of one light. So this ADDS a readout, it does not replace."""
    stack = _motion_stack(frames)
    if stack is None:
        return None
    e = stack.std(0)
    if e.max() < 1e-9:
        return None
    from scipy.ndimage import gaussian_filter
    blur = np.stack([gaussian_filter(f, sig) for f in stack])
    coh = gaussian_filter(blur.std(0) / (gaussian_filter(e, sig) + 1e-6), 2.0)
    coh = coh * (e > e.mean() + 0.3 * e.std())
    m = float(coh.max())
    return coh / m if m > 1e-9 else None


















def _mask_to_pixels(m, law, th_y, th_x, hw):
    """УГЛОВАЯ МАСКА → ПИКСЕЛИ, обратное к `_sample_angles`, а не блочный повтор."""
    a = np.asarray(m, dtype=bool)
    th, tw = int(hw[0]), int(hw[1])
    jy, jx = _pixel_cells(law, th_y, th_x, (th, tw))
    return a[jy[:, None], jx[None, :]]


def _pixel_cells(law, th_y, th_x, hw):
    """У КАЖДОГО ПИКСЕЛЯ — СВОЯ КЛЕТКА СЕТЧАТКИ. Один закон на оба направления перевода."""
    th, tw = int(hw[0]), int(hw[1])
    f, cx, cy = optic_frame(law, hw)
    ax = np.arctan((np.arange(tw) - cx) / f)
    ay = np.arctan((np.arange(th) - cy) / f)
    # ⊙ Середины ВЫВОДЯТСЯ из тех же углов, ничего не заводя: `0.5·(θ_k + θ_{k+1})`.
    _my = 0.5 * (np.asarray(th_y, float)[1:] + np.asarray(th_y, float)[:-1])
    _mx = 0.5 * (np.asarray(th_x, float)[1:] + np.asarray(th_x, float)[:-1])
    jx = np.clip(np.searchsorted(_mx, ax), 0, len(th_x) - 1)
    jy = np.clip(np.searchsorted(_my, ay), 0, len(th_y) - 1)
    return jy, jx


def _cell_pixels(law, th_y, th_x, hw):
    """У КАЖДОЙ КЛЕТКИ СЕТЧАТКИ — СВОЙ ПИКСЕЛЬ. Прямое к `_pixel_cells`, тем же законом и в том же
    теле: `x = f·tan θ + x₀`. Отдаёт (строки, столбцы) — ДРОБНЫЕ, потому что клетка не обязана
    попадать в центр пикселя."""
    f, cx, cy = optic_frame(law, hw)
    return (cy + np.tan(np.asarray(th_y, float)) * f,
            cx + np.tan(np.asarray(th_x, float)) * f)


def _fovea_cells(th, law, hw, gaze=None):
    """ФОВЕЯ НА УГЛАХ — круг высокой остроты в той же мере, в какой объявлена сетчатка."""
    ty = np.asarray(th[0], float)[:, None]
    tx = np.asarray(th[1], float)[None, :]
    r = math.radians(max(fovea_deg(law, hw), 1e-3))
    gy, gx = (0.0, 0.0) if gaze is None else (float(gaze[0]), float(gaze[1]))
    return np.hypot(ty - gy, tx - gx) <= r


def _fov_cells(fov, scene, law):
    """ФОВЕЯ, СПРОШЕННАЯ У КЛЕТОК. Круг высокой остроты объявлен В КАДРЕ (он и есть плотность
    выборки), очертания живут на углах — значит спрашивать надо на одной сетке: клетка в фовее,
    если её пиксель в круге. Тем же переводом, что и всё остальное."""
    if fov is None or scene is None or getattr(scene, "th_y", None) is None:
        return None
    hw = np.shape(fov)
    if len(hw) != 2:
        return None
    py, px = _cell_pixels(law, scene.th_y, scene.th_x, hw)
    jy = np.clip(np.round(py).astype(int), 0, hw[0] - 1)
    jx = np.clip(np.round(px).astype(int), 0, hw[1] - 1)
    return np.asarray(fov, bool)[jy[:, None], jx[None, :]]


def _grain_bar(px_bar, th=None, cellpx=None):
    """БАР ПЛОЩАДИ НА ТОЙ СЕТКЕ, ГДЕ ЛЕЖИТ МАСКА — постоянным числом КЛЕТОК, а не отсчётов кадра."""
    if th is None or cellpx is None:
        return max(1, int(round(float(px_bar))))
    _cells = float(len(th[0]) * len(th[1]))
    _pix = float(int(cellpx[2]) * int(cellpx[3]))
    return max(1, int(round(float(px_bar) * _cells / max(_pix, 1.0))))       # ГАРАНТ


def _mask_extent(mask, th=None):
    """ПРОТЯЖЁННОСТЬ МАСКИ — площадь, не зависящая от того, на какой сетке маска лежит. У пиксельной
    это её же число отсчётов (сетка равномерна), у угловой — сумма СОБСТВЕННЫХ площадей клеток в
    квадрате тангенса, потому что у сетчатки шаг растёт от фовеи к краю.
    ⊙ Нужна там, где размер вещи сравнивают с размером другой вещи (октава грубого пути): считать
    его в КЛЕТКАХ значило бы объявить дальнюю вещь мельче ближней только за то, что она сбоку."""
    m = np.asarray(mask, dtype=bool)
    if th is None:
        return float(m.sum())
    dv = np.gradient(np.tan(np.asarray(th[0], float)))
    dh = np.gradient(np.tan(np.asarray(th[1], float)))
    ys, xs = np.where(m)
    return float((dv[ys] * dh[xs]).sum())


def _cell_edges(law, th_y, th_x, hw):
    """ГРАНИЦЫ КЛЕТОК СЕТЧАТКИ В ПИКСЕЛЯХ — коробки, в которые банк усредняет свою энергию.
    Середины между соседними клетками, зажатые кадром: у клетки нет своего края, край есть там, где
    начинается соседка. Тот же закон `x = f·tan θ`, только прочитанный между клетками."""
    py, pxs = _cell_pixels(law, th_y, th_x, hw)

    def _ed(c, n):
        c = np.asarray(c, float)
        m = 0.5 * (c[1:] + c[:-1]) if len(c) > 1 else np.zeros(0)
        return np.concatenate([[0.0], np.clip(m, 0.0, float(n)), [float(n)]])

    return _ed(py, int(hw[0])), _ed(pxs, int(hw[1]))


def _scene_for(depth=None, law=None, image=None, noise=None, scene=None):
    """СЦЕНА, НА КОТОРОЙ ЖИВУТ ОЧЕРТАНИЯ. Живая принимается как есть; своя строится ровно тем же
    путём, каким её строит тракт. Отдаёт (сцена, закон, углы строк, углы столбцов) или None."""
    if depth is None and scene is None:
        return None
    from process.scene import Scene
    from process.eye_field import retina_angles
    d = np.asarray(depth, dtype=float) if depth is not None else None
    lw = dict(law or {})
    if not all(k in lw for k in ("fov_deg", "horizon_frac", "heading_frac", "eye_h")):
        return None
    if scene is not None and getattr(scene, "th_y", None) is not None:
        return scene, lw, scene.th_y, scene.th_x      # ⊙ живая сцена — второй раз не считаем
    if d is None:
        return None
    fpx = 0.5 * d.shape[1] / max(math.tan(math.radians(float(lw["fov_deg"])) * 0.5), 1e-9)
    # ⊙ ДВЕРЬ СУДЬЯМ: своя сцена строится ТЕМ ЖЕ законом, но со взглядом ПРЯМО — у пробы без
    _hf = float(lw["horizon_frac"])
    _xf = float(lw["heading_frac"])
    ty, tx = retina_angles(
        fovea_deg(lw, d.shape[:2]), math.degrees(math.atan(1.0 / fpx)),
        math.atan(_xf * d.shape[1] / fpx), math.atan((1.0 - _xf) * d.shape[1] / fpx),
        math.atan(_hf * d.shape[0] / fpx), math.atan((1.0 - _hf) * d.shape[0] / fpx))
    # ⊙ Ошибка переносится на углы ТОЙ ЖЕ выборкой, что и карта: у кого две выборки, у того две
    _nz = None if noise is None else _sample_angles(np.asarray(noise, float), lw, ty, tx)
    # ⊙ Каналы выбираются ПО УГЛАМ каждый своим проходом и складываются обратно: у выборки один
    _im = None
    if image is not None and np.ndim(image) >= 2:
        _a = np.asarray(image, float)
        _im = (_sample_angles(_a, lw, ty, tx) if _a.ndim == 2 else
               np.stack([_sample_angles(_a[..., _k], lw, ty, tx)
                         for _k in range(min(3, _a.shape[2]))], axis=-1))
    sc = Scene().adopt(ty, tx)
    # ⚠ ТО ЖЕ: своя сцена вердикта не получит, и поле очертаний на ней будет пустым. Живая
    sc.feed_sampled(_sample_angles(d, lw, ty, tx), noise=_nz, img=_im)
    return sc, lw, ty, tx


def _scene_masks(scene):
    """ОЧЕРТАНИЯ СЦЕНЫ → МАСКИ НА ЕЁ ЖЕ УГЛАХ, крупные первыми. Ни перевода, ни второй сетки."""
    lab = getattr(scene, "regions", None)
    if lab is None or not np.isfinite(np.nanmax(lab)) or np.nanmax(lab) < 1:
        return []
    lab = np.asarray(lab)
    out = [(lab == i) for i in range(1, int(np.nanmax(lab)) + 1)]
    return sorted((m for m in out if m.any()), key=lambda m: -int(m.sum()))


def _segment_objects(depth=None, out_hw=None, law=None, image=None,
                     noise=None, scene=None):
    """ПРЕДМЕТЫ — ЧЕРЕЗ СЦЕНУ, И ЭТО ТЕПЕРЬ ЕДИНСТВЕННЫЙ ПУТЬ. Тонкая обёртка, а не второй орган."""
    got = _scene_for(depth, law, image, noise, scene)
    if got is None:
        return []
    sc, lw, ty, tx = got
    ms = _scene_masks(sc)
    if not out_hw:
        return ms
    hw = tuple(out_hw)
    # ⊙ Если очертания УЖЕ в спрошенном размере, переводить нечего — тождество, а не выборка.
    return [m if m.shape == hw else _mask_to_pixels(m, lw, ty, tx, hw) for m in ms]


_PARTS_MEMO: list = []                # [(кадр, маска, результат), …] — двоих хватает
_RIDE: list = []
_RIDE_MAX = 6


def _keep(i: int, mask, cent) -> None:
    """Положить разбиение на место `i` (или новым, если −1), не давая списку расти."""
    import numpy as _np
    ent = (_np.asarray(mask, dtype=bool).copy(), cent)
    if 0 <= i < len(_RIDE):
        _RIDE[i] = ent
    else:
        _RIDE.append(ent)
        del _RIDE[:-_RIDE_MAX]


def _object_parts(frame, mask, min_px: "int | None" = None, kmax: int = 4, sil_bar: float = 0.5):
    """РАЗБОР НА ЧАСТИ ДЕРЖИТСЯ, А НЕ СЧИТАЕТСЯ ДВАЖДЫ (физика — в `_object_parts_raw` ниже)."""
    for _f, _m, _out in _PARTS_MEMO:
        if _f is frame and _m is mask:
            return _out
    _res = _object_parts_raw(frame, mask, min_px=min_px, kmax=kmax, sil_bar=sil_bar)
    _PARTS_MEMO.append((frame, mask, _res))
    del _PARTS_MEMO[:-2]
    return _res


def _object_parts_raw(frame, mask, min_px: "int | None" = None, kmax: int = 4, sil_bar: float = 0.5):
    """Split an object into PARTS — the DATA-DRIVEN number of appearance-coherent regions (cab+bed
    = 2, a uniform sign = 1), NOT a fixed k. Colour is the part cue (skin, shirt, cab, bed are each
    ~uniform); position is a WEAK tiebreaker (down-weighted) so a split follows appearance, not the
    grid. The count EMERGES from the silhouette: the k∈[2,kmax] with the best cluster separation, or
    1 when no split beats the bar (the object is one uniform thing). The old fixed k=5 carved EVERY
    object — even a plain sign — into 5 arbitrary clusters (probe 2026-07-06: foveal parts were
    ALWAYS ~5). Returns (label_map, part_ids) or (None, [])."""
    # ⊙ Бар площади объявляет ЗОВУЩИЙ (`_grain_bar`): он один знает, на какой сетке лежит маска.
    arr = np.asarray(frame, dtype=float)
    if arr.ndim != 3 or mask is None or getattr(mask, "shape", None) != arr.shape[:2]:
        return None, []
    from adapters.phase_visual import area_px as _area_px
    min_px = _area_px(25) if min_px is None else int(min_px)   # ПЛОЩАДЬ ⇒ растёт как квадрат
    ys, xs = np.where(mask)
    # Клетка вне источника несёт `nan` (сетчатка объявлена шире кадра) — часть считается по
    # КОНЕЧНЫМ пикселям. Прежде такой пиксель ронял кластеризацию, `except` глотал ValueError,
    # и молчание читалось как «вещь однородна»: 11 вызовов из 70 при живом взгляде.
    _fin = np.isfinite(arr[ys, xs]).all(axis=-1)
    ys, xs = ys[_fin], xs[_fin]
    if len(xs) < min_px * 2:
        return None, []
    h, w = mask.shape
    try:
        from scipy.cluster.vq import kmeans2
        from sklearn.metrics import silhouette_score
        # colour-dominant features: RGB raw-scaled, position ×0.25 (a weak split of same-colour blobs)
        feat = np.stack([arr[ys, xs, 0], arr[ys, xs, 1], arr[ys, xs, 2],
                         xs * 0.25 * 255.0 / w, ys * 0.25 * 255.0 / h], axis=-1).astype(float)
        fz = (feat - feat.mean(0)) / (feat.std(0) + 1e-9)
        _best_i, _best_iou, _ride = -1, 0.5, None      # 0.5 = БОЛЬШИНСТВО общих пикселей
        for _i, (_hm, _hc) in enumerate(_RIDE):
            if _hm.shape != mask.shape:
                continue
            _u = int(np.count_nonzero(mask | _hm))
            _iou = (int(np.count_nonzero(mask & _hm)) / _u) if _u else 0.0
            if _iou >= _best_iou:
                _best_i, _best_iou, _ride = _i, _iou, _hc
        if _ride is not None and _ride.shape[1] == fz.shape[1]:
            k_star = int(_ride.shape[0])
            lab = np.stack([((fz - c) ** 2).sum(1) for c in _ride], 1).argmin(1)
            _keep(_best_i, mask, np.stack([fz[lab == j].mean(0) if np.any(lab == j) else _ride[j]
                                           for j in range(k_star)]))
            parts = np.full(mask.shape, -1, dtype=int)
            parts[ys, xs] = lab
            return parts, [p for p in range(k_star) if int((parts == p).sum()) >= min_px]
        # emergent k via silhouette on a subsample (O(n²)); final kmeans uses all pixels
        idx = np.random.default_rng(2).choice(len(fz), min(len(fz), 300), replace=False)
        from sklearn.metrics import pairwise_distances
        _sub = fz[idx]
        _D = pairwise_distances(_sub)
        best_k, best_s = 1, -1.0
        for k in range(2, min(kmax, len(fz) // 15) + 1):
            _c, lab = kmeans2(_sub, k, minit="++", seed=2, iter=25)
            if len(set(lab.tolist())) < k:
                continue
            s = float(silhouette_score(_D, lab, metric="precomputed"))
            if s > best_s:
                best_s, best_k = s, k
        k_star = best_k if best_s >= sil_bar else 1
        if k_star <= 1:
            lab = np.zeros(len(fz), dtype=int)     # однородная вещь: ехать не на чем
        else:
            _c, lab = kmeans2(fz, k_star, minit="++", seed=2, iter=25)
            _keep(-1, mask, np.stack([fz[lab == j].mean(0) if np.any(lab == j) else _c[j]
                                      for j in range(k_star)]))
    except Exception:
        return None, []
    parts = np.full(mask.shape, -1, dtype=int)
    parts[ys, xs] = lab
    pids = [p for p in range(k_star) if int((parts == p).sum()) >= min_px]
    return parts, pids


_SHAPE_N = 10    # гармоник у контурной подписи — ОДНО объявление, из него выводятся границы блоков


def _shape_signature(mask, n_bins: int = 64, n_harm: int = _SHAPE_N, with_conf: bool = False,
                     th=None):
    """The silhouette's SHAPE as a frequency signature — the contour organ the retina lacked (V4).
    r(θ) = centroid→boundary distance per angle → FFT magnitudes, normalised: translation-invariant
    (centroid-relative), scale-invariant (÷mean r), rotation-invariant (magnitudes). «Shape as
    resonant modes» — the same wave/resonator physics as the rest of the substrate. A truck's
    silhouette, a face's oval ARE curves; this reads them. Probe 2026-07-06: separates 6 shapes at
    acc 1.0 pose-invariant (a raw silhouette 0.5), and the sim's own object silhouettes at retina res
    0.67 (trees 0.80). Feeds category recognition by FORM where the raw Gabor patch was probe-NEG.
    `th=(th_y, th_x)` — the mask is on the RETINA'S ANGLES, and the radius is then read in the
    TANGENT plane, where a rigid thing keeps its outline (see below). Without it the mask is taken
    as an even grid (pixels), which is what the tangent plane IS up to `f`.
    Returns a unit n_harm-vector, or None if the silhouette is too small.

    ⭐⭐ КОНТУР ЧИТАЕТСЯ ЛУЧОМ, А НЕ ПЕРЕБОРОМ ГРАНИЧНЫХ КЛЕТОК (08-19). Силуэт есть КРИВАЯ, и
    вопрос «докуда вещь тянется в эту сторону» задаётся ЕЙ. Прежнее чтение спрашивало, попала ли
    граничная клетка в сектор, и на угловой сетчатке этого не хватает: у края поля клетка 1.36°
    против 0.114° в фовее, вещь занимает сотню клеток, а секторов 64 — половина остаётся пустой и
    ДОДУМЫВАЕТСЯ интерполяцией. ⊙ Луч отвечает всегда, а шаг у него доля клетки, а не клетка.

    ⊙⊙⊙⊙ И ГЛАВНОЕ — В КАКИХ КООРДИНАТАХ. Угловая сетка логарифмична по эксцентриситету, поэтому
    «просто отдать угловую маску» значит мерить силуэт в лог-варпе: у края поля вещь сжата по
    столбцам вдвенадцатеро сильнее, чем по строкам, и три объявленные инвариантности подписи
    (перенос · масштаб · поворот) держатся только для ПОДОБИЯ. Фронтально-параллельная вещь
    проецируется как `x = f·tan θ`, значит форма её постоянна в ПЛОСКОСТИ ТАНГЕНСА — и `f` из
    подписи уходит сам, потому что радиус делится на свой средний.
    ⊙ Мерено 08-19 инвариантностью по эксцентриситету (та же вещь, уехавшая от фовеи к краю, обязана
    дать ТУ ЖЕ подпись), 0°→40°, три силуэта × три размера:
        пиксельный подъём (как было)   1.0000 · 0.9991 · 0.9958 · 0.9912 · 0.9625   молчал 0 раз
        угловая маска, номера клеток   1.0000 · 0.9614 · 0.9025 · 0.8640 · 0.8883   молчал 8
        угловая маска, тангенс         1.0000 · 0.9401 · 0.9447 · 0.9629 · 0.8894   молчал 8
        ⭐ угловая ⊕ тангенс ⊕ ЛУЧ     1.0000 · 0.9997 · 0.9972 · 0.9954 · 0.9799   молчал 0
    ⊗ И атрибуция сделана ДО правки: луч САМ ПО СЕБЕ не даёт ничего (по пикселям 0.9620 против
    0.9625) — выигрыш даёт ПАРА, потому что подъём в пиксели есть БЛОЧНАЯ ЛЕСТНИЦА, чей шаг растёт
    с эксцентриситетом. Он работал не носителем, а уплотнителем контура, и луч уплотняет честнее."""
    m = np.asarray(mask, dtype=bool)
    ys, xs = np.where(m)
    if len(xs) < 16 or m.shape[0] < 2 or m.shape[1] < 2:
        return (None, 0.0) if with_conf else None
    if th is None:
        Y = np.arange(m.shape[0], dtype=float)            # ⊙ равномерная сетка (пиксели) есть та же
        X = np.arange(m.shape[1], dtype=float)            #   плоскость тангенса, только в шагах `f`
    else:
        Y, X = np.tan(np.asarray(th[0], float)), np.tan(np.asarray(th[1], float))
    dv, dh = np.gradient(Y), np.gradient(X)               # размер клетки В ТЕХ ЖЕ координатах
    w = dv[ys] * dh[xs]                                   # ⊙ центр — по ПЛОЩАДИ: у клетки на краю
    cy = float((Y[ys] * w).sum() / w.sum())               #   она больше, и на равномерной сетке это
    cx = float((X[xs] * w).sum() / w.sum())               #   вырождается в прежнее среднее
    rmax = float(np.hypot(Y[ys] - cy, X[xs] - cx).max()) + float(max(dh.max(), dv.max()))
    step = 0.5 * float(min(dh.min(), dv.min()))
    if not np.isfinite(rmax) or rmax <= 0 or step <= 0:
        return (None, 0.0) if with_conf else None
    t = np.arange(step, rmax + step, step)
    ang = (np.arange(n_bins) + 0.5) / n_bins * 2 * np.pi - np.pi
    ry = cy + np.sin(ang)[:, None] * t[None, :]
    rx = cx + np.cos(ang)[:, None] * t[None, :]
    jy = np.clip(np.searchsorted(0.5 * (Y[1:] + Y[:-1]), ry), 0, len(Y) - 1)
    jx = np.clip(np.searchsorted(0.5 * (X[1:] + X[:-1]), rx), 0, len(X) - 1)
    inside = m[jy, jx] & (rx >= X.min()) & (rx <= X.max()) & (ry >= Y.min()) & (ry <= Y.max())
    hit = inside.any(1)
    if int(hit.sum()) < n_bins // 2:
        return (None, 0.0) if with_conf else None
    last = inside.shape[1] - 1 - np.argmax(inside[:, ::-1], axis=1)   # ВНЕШНЯЯ граница по лучу
    r = np.where(hit, t[last], 0.0)
    r = r / (r.mean() + 1e-9)                             # scale-invariant
    fd = np.abs(np.fft.rfft(r))[1:1 + n_harm]             # rotation/translation-invariant magnitudes
    v = fd / (np.linalg.norm(fd) + 1e-9)
    _d = np.maximum(dv[jy[np.arange(n_bins), last]], dh[jx[np.arange(n_bins), last]])
    _r = np.where(hit, t[last], np.nan)
    conf = float(np.nanmean(1.0 / (1.0 + _d / np.maximum(_r, 1e-9))))
    return (v, conf) if with_conf else v


def _mask_chroma(frame, mask, field=None):
    """The OBJECT's colour as a compact opponent summary — mean (a = red−green, b = yellow−blue) over
    the silhouette's OWN pixels. Category recognition's colour half: a red sign and a blue sign share
    a silhouette (the frequency signature is form-blind), so form alone collapses them; the mean
    opponent is what tells them apart. Coarse on purpose (parvo colour IS coarse — a colour, not a
    texture map). Greyscale frame / empty mask → zeros: a silent channel, no colour pull, like a flat
    retinal field. Reuses the parvo opponency (`_opponent`), the same «what is it» axis as recall.

    ⭐ ЦВЕТ ЕСТЬ ПОЛЕ, А НЕ ВЫРЕЗКА (08-19, тот же перенос, что сделан фактуре 08-18). Сцена уже
    считает оппонентные каналы РАЗ ЗА ТИК на углах сетчатки (`Scene.chroma`), а этаж звал этот
    расчёт ЗАНОВО на каждую маску — перебор той же величины. Дано поле — маска лишь ВЫБИРАЕТ свои
    клетки; величина у обоих путей одна, и место рождения у неё теперь одно."""
    raw = np.asarray(frame)
    m = np.asarray(mask, dtype=bool)
    if field is not None and m.any() and os.environ.get("BADDLE_CHROMA_FIELD", "1") != "0":
        _cf, _law, _th = field
        _cf = np.asarray(_cf, float)
        if _cf.ndim == 3 and _cf.shape[2] >= 2 and _cf.shape[:2] == m.shape:
            # ⭐ МАСКА УЖЕ НА СЕТКЕ ПОЛЯ — переводить нечего, она сама и есть выбор клеток.
            v = _cf[m]
            v = v[np.isfinite(v).all(-1)]
            return np.zeros(2) if not v.size else np.asarray(v.mean(0)[:2], float)
        if _cf.ndim == 3 and _cf.shape[2] >= 2 and _th is not None:
            # ⚠ ПЕРЕВОД ТОЛЬКО ЗАКОНОМ УГЛОВ: у сетчатки шаг неравномерен, и линейное растяжение
            ys, xs = np.where(m)
            jy, jx = _pixel_cells(_law, _th[0], _th[1], m.shape[:2])
            sel = np.zeros(_cf.shape[:2], bool)
            sel[jy[ys], jx[xs]] = True
            v = _cf[sel]
            v = v[np.isfinite(v).all(-1)]
            return np.zeros(2) if not v.size else np.asarray(v.mean(0)[:2], float)
    if raw.ndim != 3 or raw.shape[2] < 3 or not m.any():
        return np.zeros(2)
    _ys, _xs = np.where(m)
    _y0, _y1, _x0, _x1 = _ys.min(), _ys.max() + 1, _xs.min(), _xs.max() + 1
    arr = np.asarray(raw[_y0:_y1, _x0:_x1, :3], dtype=float)
    if float(raw[..., :3].max()) > 1.0:              # диапазон объявляет ВЕСЬ кадр (одна редукция),
        arr = arr / 255.0                            # а оппонентность считается локально
    from adapters.phase_chromatic import _opponent
    a, yb = _opponent(arr)
    mc = m[_y0:_y1, _x0:_x1]
    return np.array([float(a[mc].mean()), float(yb[mc].mean())])


_STRUCT_N = 16   # oscillators of the part-graph FHRR signature (small — colour+role, not a texture map)


def _object_structure(frame, mask, with_conf: bool = False, min_px=None):
    """The object's STRUCTURE as a wave signature — «часть→целое», the piece the holistic contour is
    blind to (a mirror flips its parts but not its outline). Each part is bound (FHRR: phase addition,
    belief_core's binding primitive) to its ROLE (star ⊕ gravity-asym from _part_roles), and the parts
    are superposed. So «red-ABOVE-blue» ⊛ its role ≠ «blue-above-red» ⊛ its role ≠ their bare sum
    (probe 2026-07-06: mirror cos 0.39, sum-cos 0.17 — a NEW pattern, not the sum). Reuses the wave
    algebra already in belief_core — no new mechanism, gravity is the order the asym axis needs. Returns
    a (2·_STRUCT_N,) real vector (cos⊕sin of the superposed phases), or None for a uniform 1-part object
    (no internal structure → the channel is silent, the object rides on form⊕colour)."""
    parts, pids = _object_parts(frame, mask, min_px=min_px)
    if parts is None or len(pids) < 2:
        return (None, 0.0) if with_conf else None
    roles = _part_roles(parts, pids)
    arr = np.asarray(frame, dtype=float)
    _g = np.asarray(_grey(arr), dtype=float)             # ЯРКОСТЬ — канал сетчатки, считается ОДИН раз
    if float(_g.max() if _g.size else 0.0) > 1.0:        # ⚠ ОДНА ШКАЛА С ОППОНЕНТНОСТЬЮ: та живёт в
        _g = _g / 255.0                                  # [-1,1], и яркость в 0-255 загоняла бы tanh
    #                                                      в насыщение — подпись схлопывалась в 1.0000
    rng = np.random.default_rng(7)                       # seed-fixed projection (deterministic across calls)
    Rp = rng.standard_normal((_STRUCT_N, 3))             # part colour (L ⊕ a·b) → phases
    Rr = rng.standard_normal((_STRUCT_N, 2))             # role (star, gravity-asym) → phases

    def _proj(R, e, unit: bool = True):
        e = np.asarray(e, dtype=float)
        if unit:
            e = e / (np.linalg.norm(e) + 1e-9)
        return (np.tanh(R @ e) + 1.0) * np.pi

    _cols = []
    for p in pids:
        _pm = parts == p
        _cols.append(np.concatenate([[float(_g[_pm].mean())],
                                     np.asarray(_mask_chroma(arr, _pm), float)]))
    _C = np.asarray(_cols, dtype=float)
    _sd = _C.std(0)
    _rel = (_C - _C.mean(0)) / np.where(_sd > 1e-6, _sd, 1.0)
    acc = np.zeros(_STRUCT_N, dtype=complex)
    for _i, p in enumerate(pids):
        col = _rel[_i]
        role = roles[p]                                  # (class, star, asym)
        bound = (_proj(Rp, col, unit=False) + _proj(Rr, [role[1], role[2]])) % (2 * np.pi)
        acc += np.exp(1j * bound)                        # superpose the bound parts
    ph = np.angle(acc) % (2 * np.pi)
    v = np.concatenate([np.cos(ph), np.sin(ph)])
    return (v, float(np.abs(acc).mean()) / max(len(pids), 1)) if with_conf else v


def _tex_dim() -> int:
    """Texture-signature width — DERIVED from the bank, not hardcoded: V1 marginals (VISUAL_DIM) ⊕ V2
    correlations (cross-orientation Δθ within each scale, + cross-scale Δθ for each ADJACENT octave
    pair). Octave bank (0.05, 0.10, 0.25) × 8 orientations → 24 + 3·4 + 2·5 = 46. Add a scale to the
    bank and this follows; nothing else in the facet needs touching."""
    from adapters.phase_visual import VISUAL_DIM, N_ORIENTATIONS, SPATIAL_FREQS
    S, O = len(SPATIAL_FREQS), N_ORIENTATIONS
    return VISUAL_DIM + S * (O // 2) + (S - 1) * (O // 2 + 1)


def _texture_stat(E, sel, S, O):
    """V2-СТАТИСТИКА ПО КЛЕТКАМ ПОЛЯ — ОДНО ТЕЛО НА ВЕСЬ ДОМ."""
    Ef = np.asarray(E)[:, np.asarray(sel, bool)]
    if Ef.shape[1] < 4:
        return None
    marg = Ef.mean(1)
    marg = marg / (np.linalg.norm(marg) + 1e-9)
    En = Ef.reshape(S, O, -1)
    En = En - En.mean(2, keepdims=True)
    En = En / (np.linalg.norm(En, axis=2, keepdims=True) + 1e-9)
    corr = []
    for s_ in range(S):
        for d in range(1, O // 2 + 1):
            corr.append(float(np.mean([En[s_, o] @ En[s_, (o + d) % O] for o in range(O)])))
    for s_ in range(S - 1):
        for d in range(0, O // 2 + 1):
            corr.append(float(np.mean([En[s_, o] @ En[s_ + 1, (o + d) % O] for o in range(O)])))
    corr = np.asarray(corr)
    corr = corr / (np.linalg.norm(corr) + 1e-9)
    v = np.concatenate([marg, corr])
    return v / (np.linalg.norm(v) + 1e-9)


def _object_texture(frame, mask, retina, with_conf: bool = False, field=None, th=None, law=None):
    """The object's SURFACE as a V1→V2 texture signature — «мех или гладкий клубок» INSIDE one outline,
    the facet form/colour/structure are all blind to (a cat and a ball of yarn can share the silhouette,
    the mean colour AND the part-graph; the WEAVE is what separates them). V1 = the Gabor bank already
    run; V2 (Freeman & Simoncelli 2013) = CORRELATIONS across V1 channels — cross-orientation within
    scale ⊕ cross-scale energy correlations, ROTATION-AVERAGED over absolute orientation (only Δθ kept),
    so a fur rotated is still fur — the same invariance move _shape_signature gave form. Read over the
    silhouette's OWN grid cells (background excluded, like _mask_chroma) → the surface, not the scene.
    marg (V1, 1st order) ⊕ corr (V2, 2nd order), each unit. Probe 2026-07-07: fur↔yarn 93% through the
    real belief path (79% on the old 2-freq bank — the octave 0.05 lifted it), 8 real textures. None for
    a silhouette too small to carry a statistic (a silent channel — the object rides on form⊕colour⊕structure)."""
    m = np.asarray(mask, dtype=bool)
    ys, xs = np.where(m)
    if not len(xs):
        return (None, 0.0) if with_conf else None
    S, O = len(retina.freqs), retina.n_orientations
    if field is not None:
        _Ef, _g = field
        gy, gx = int(_g[0]), int(_g[1])
        # ⭐ ПОЛЕ ЛЕЖИТ НА КЛЕТКАХ СЕТЧАТКИ, и угловая маска ЕСТЬ выбор его клеток — переводить
        if m.shape == (gy, gx):
            sel = m.ravel()
        elif th is not None:
            _jy, _jx = _pixel_cells(law or {}, th[0], th[1], m.shape)
            sel = np.zeros(gy * gx, bool)
            sel[_jy[ys] * gx + _jx[xs]] = True
        else:
            return (None, 0.0) if with_conf else None
        v = _texture_stat(np.asarray(_Ef).reshape(-1, gy * gx), sel, S, O)
        if v is None:
            return (None, 0.0) if with_conf else None
        return (v, float(int(sel.sum())) / float(gy * gx)) if with_conf else v
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    if len(xs) < 64 or min(y1 - y0, x1 - x0) < 24:
        return (None, 0.0) if with_conf else None
    grid = int(np.clip(min(y1 - y0, x1 - x0) // 10, 6, 16))
    loc = np.asarray(retina.encode_local(np.asarray(frame)[y0:y1, x0:x1], grid=grid))
    C = retina.n_channels
    E = np.abs(loc.reshape(C, grid, grid))
    from scipy.ndimage import zoom
    mc = m[y0:y1, x0:x1].astype(float)
    sel = (zoom(mc, (grid / mc.shape[0], grid / mc.shape[1]), order=1) > 0.5).ravel()
    if int(sel.sum()) < 4:
        return (None, 0.0) if with_conf else None
    v = _texture_stat(E.reshape(C, -1), sel, S, O)
    if v is None:
        return (None, 0.0) if with_conf else None
    return (v, float(int(sel.sum())) / float(grid * grid)) if with_conf else v


def _facet_spans():
    """ГРАНИЦЫ БЛОКОВ В СПЛАВЕ — форма · цвет · структура · фактура, ОДНИМ объявлением."""
    n_tx = _tex_dim()
    a = _SHAPE_N
    b = a + 2
    c = b + 2 * _STRUCT_N
    return (("форма", 0, a), ("цвет", a, b), ("структура", b, c), ("фактура", c, c + n_tx))


def _fuse_recognition(shape, colour, structure, texture=None, beta_s: float = 0.6, beta_t: float = 0.6):
    """Category feature = FORM ⊕ COLOUR ⊕ STRUCTURE ⊕ TEXTURE — the silhouette's frequency signature, the
    object's mean opponent colour, its part-graph FHRR signature, and its V1→V2 surface texture, each
    unit-normed then concatenated. Form is the outline, colour tells a red sign from a blue, structure
    tells «колесо под корпусом» from its mirror (which form+colour share), texture tells a cat from a
    ball of yarn (which share the outline, the colour AND the parts — only the WEAVE differs). beta_s /
    beta_t < 1 keep form/colour leading and structure/texture refining. Fixed dim 10+2+2·_STRUCT_N+_tex_dim()
    → the shape belief_core never re-projects; a uniform / colourless / silhouette-less / smooth object
    rides its silent channels (zeros). Whole unit-normed downstream by VisionConcepts."""
    if shape is None:
        return None
    s = np.asarray(shape, dtype=float)
    ns = float(np.linalg.norm(s))
    s = s / ns if ns > 1e-9 else s
    c = np.asarray(colour if colour is not None else np.zeros(2), dtype=float)
    nc = float(np.linalg.norm(c))
    c = c / nc if nc > 1e-9 else c
    st = np.asarray(structure if structure is not None else np.zeros(2 * _STRUCT_N), dtype=float)
    nst = float(np.linalg.norm(st))
    st = (beta_s * st / nst) if nst > 1e-9 else st
    tx = np.asarray(texture if texture is not None else np.zeros(_tex_dim()), dtype=float)
    ntx = float(np.linalg.norm(tx))
    tx = (beta_t * tx / ntx) if ntx > 1e-9 else tx
    return np.concatenate([s, c, st, tx])


def _part_roles(parts, pids):
    """Topological role of each part — REUSE role_topology over the parts' spatial co-occ. Returns
    {pid: (role, star, asym)}: role/star = centre-core vs periphery-detail (undirected shape); asym =
    the part's GRAVITY DIRECTION (+ = sits ABOVE, − = below). The co-occ is ORIENTED top→bottom (the
    higher part is the source), so the SAME role_topology.asym that carries causality reads part
    ARRANGEMENT — «колесо под корпусом» — which the holistic contour is blind to (a mirror flips the
    sign; probe 2026-07-06). No new mechanism: gravity is the ORDER the asym axis needs, as word order
    is in text. One level of the recursive scene>object>parts hierarchy."""
    if parts is None or len(pids) < 2:
        return {p: ("centre", 0.0, 0.0) for p in pids}
    cy = {p: float(np.where(parts == p)[0].mean()) for p in pids}    # row centroid — gravity order (y grows DOWN)
    co = {f"p{p}": {} for p in pids}
    inc = {f"p{p}": {} for p in pids}                                 # in-edge mirror (asym needs it)
    _keep = np.isin(parts, np.asarray(list(pids)))
    for dy, dx in ((1, 0), (0, 1)):
        a = parts[:-dy or None, :-dx or None]
        b = parts[dy:, dx:]
        ka = _keep[:-dy or None, :-dx or None]
        kb = _keep[dy:, dx:]
        m = (a != b) & ka & kb
        for pa, pb in zip(a[m], b[m]):
            src, dst = (pa, pb) if cy[pa] < cy[pb] else (pb, pa)      # HIGHER part = source → lower = sink
            ks, kd = f"p{src}", f"p{dst}"
            co[ks][kd] = co[ks].get(kd, 0.0) + 1.0
            inc[kd][ks] = inc[kd].get(ks, 0.0) + 1.0
    rt = type("_RT", (), {})()
    rt._word_cooc = co
    rt._word_cooc_in = inc
    from process.role_topology import asym_over, node_role, role_class
    out = {}
    for p in pids:
        key = f"p{p}"
        nb = set(co.get(key, {})) | set(inc.get(key, {}))
        asym = asym_over(co, inc, key, nb) if nb else 0.0
        try:                                          # ⊙ формы может и не быть — направленность есть
            cls = role_class(rt, key)
            r = node_role(rt, key)
        except Exception:
            cls, r = None, None
        out[p] = (cls or "periphery", float(r[0]) if r else 0.0, asym)
    return out


class ObjectTracker:
    """Objects as RIDING attractors. An object is a belief_core node whose prototype SLIDES with it
    frame-to-frame; identity is the CONTINUITY of that chain (front→profile→back stays ONE object),
    NOT class-recognition (which can't bridge those views — front↔back overlap ~0.3 on the wave
    feature; 11 probes confirmed low-level class recognition fails on real backgrounds). observe():
    the current view resonates with a tracked object → SAME, ride its prototype; no clear winner →
    a NEW object is planted. The wave SETTLES onto the nearest object (substrate-relative); reuses
    belief_core — no separate matcher. This subsumes «invariant recognition»: not needed, continuity
    carries identity (probe br_track_wave: riding held 25/25 through a turn, static lost it)."""

    _STALE_TICKS = 40

    def __init__(self, n_units: int = 256, lr: float = 0.25, bar: float = 0.6, seed: int = 5):
        self._n = int(n_units)
        self.lr = float(lr)            # how fast the prototype rides toward the new view
        self.bar = float(bar)          # resonance below this = a different / new object
        self._seed = int(seed)
        self._protos: "dict[int, np.ndarray]" = {}     # object id → riding prototype feature
        self._thumbs: "dict[int, np.ndarray]" = {}     # object id → last-seen thumbnail (visual memory)
        self._chroma: "dict[int, np.ndarray]" = {}     # object id → last-seen opponent chroma (COLOUR memory)
        self._next = 0
        self._last_seen: "dict[int, int]" = {}
        self._tick = 0                 # monotonic observe counter (len(_frames) is capped → useless for recency)

    def _stands_out(self, feature):
        """⊙⊙⊙ WHAT STANDS OUT OF THE HABITUAL — the fourth floor to need this and the same law each
        time: the object address separates a thing from a stranger 0.277 raw and 1.022 as a residual,
        the view layout 0.165 and 0.896, a place only became readable as a residual. The tracker was
        the last one still comparing RAW features, and its symptom is the extreme case — on a driven
        street it collapsed to ONE identity over 300 frames, because at a fixed bar of 0.6 everything
        resonates with everything (two DIFFERENT city streets already sit at ~0.53).
        ⚠ Its own running mean, at its own rate: there is NO universal average view — measured, the
        mean of letters and the mean of a city are ANTI-correlated (−0.237), so each organ subtracts
        what IT habitually sees. First look has nothing to stand out against and passes through."""
        v = np.asarray(feature, dtype=float)
        m = getattr(self, "_habit", None)
        if m is None or m.shape != v.shape:
            self._habit = v.copy()
            return v
        self._habit = 0.98 * self._habit + 0.02 * v
        return v - self._habit

    def _resonance(self, feature):
        """Settle the feature onto the tracked-object attractors → (best_id, overlap, bar)."""
        if not self._protos:
            return None, 0.0, self.bar
        from core.belief_core import BeliefCore
        bc = BeliefCore(n_units=self._n, seed=self._seed)
        for oid, proto in self._protos.items():
            bc.plant_belief(str(oid), self._stands_out(proto))
        settled = bc._settle(bc._project(self._stands_out(feature)), 80)
        sims = {k: float(np.cos(settled - xi).mean()) for k, xi in bc._nodes.items()}
        if not sims:
            return None, 0.0, self.bar
        key = max(sims, key=sims.get)
        rest = [v for k, v in sims.items() if k != key]
        bar = (float(np.mean(rest) + np.std(rest)) if len(rest) >= 3 else self.bar)
        return int(key), float(sims[key]), bar

    def observe(self, feature, thumb=None, chroma=None):
        """Identify the object in this view — SAME tracked object (ride its prototype) or NEW (plant).
        Returns (object_id, is_new, overlap). Identity persists across views by the riding chain.
        `thumb` (a small crop) + `chroma` (the opponent a/b feature) are the VISUAL MEMORY — the held
        form ⊕ COLOUR refresh to the latest view, so a daydream / a glance away recalls it (form from the
        riding proto, colour wave-reconstructed from the held chroma — same L⊕ab as the live recall).

        ⊗ `allow_new=False` — вторая половина туннельного зрения — снята 08-21 вместе с туннелем:
        причину («пролетело — не заметил») снял V8, где прототип едет ДОЛЕЙ РАЗРЕШЁННОГО."""
        if feature is None or not np.any(feature):
            return None, False, 0.0
        feature = np.asarray(feature, dtype=float)
        self._tick += 1
        if self._protos:                                # forget objects long gone from view BEFORE the
            stale = [k for k, s in self._last_seen.items()   # resonance re-plants them — keeps it O(few)
                     if self._tick - s > self._STALE_TICKS]
            for k in stale:
                self._protos.pop(k, None); self._thumbs.pop(k, None)
                self._chroma.pop(k, None); self._last_seen.pop(k, None)
        oid, ov, _bar = self._resonance(feature)
        if oid is not None and ov >= _bar:
            self._protos[oid] = (1.0 - self.lr) * self._protos[oid] + self.lr * feature   # RIDE
            self._last_seen[oid] = self._tick
            if thumb is not None:
                self._thumbs[oid] = thumb               # refresh the held image to the latest view
            if chroma is not None:
                self._chroma[oid] = chroma              # refresh the held COLOUR (last view, not riding-averaged)
            return oid, False, ov
        nid = self._next
        self._next += 1
        self._protos[nid] = feature.copy()                  # a NEW object enters the scene
        self._last_seen[nid] = self._tick
        if thumb is not None:
            self._thumbs[nid] = thumb
        if chroma is not None:
            self._chroma[nid] = chroma
        return nid, True, ov

    @property
    def n_objects(self) -> int:
        return len(self._protos)


_CAM_PRESENT_ENTER = 0.04   # ≥4% of the frame in motion → a close body arrived (the rising edge)
_CAM_PRESENT_STILL = 0.01   # <1% → still or empty; sustained ⇒ they left
_CAM_GONE_FRAMES = 30       # frames of stillness before presence drops (~3-6 s at webcam cadence) —
#                             hysteresis so a still moment isn't «gone» and doesn't re-fire the greet


class VideoStream(LettersFloor):
    """Drive the predictive vision loop over a frame sequence; report focus + prediction error."""

    _PEN_BRUSH = 2.2

    def __init__(self, runtime, n_fixations: int = 1, parvo_window: int = 5,
                 looming_threshold: float = 0.1205, activity_window: int = 8):
        self.rt = runtime
        self.n_fixations = int(n_fixations)
        self.parvo_window = int(parvo_window)
        self._window: list = []                  # recent foci — the parvo integration window
        self._prev_parvo: Optional[str] = None
        self.looming_threshold = float(looming_threshold)
        self._pace_abs = 0.0          # ТЕМП: доля проектного, сглаженная — единственное имя наружу
        self._pace_raw = 0.0          # ⊙окно: он же до сглаживания — читает `drive_reference_probe`
        self.activity_window = int(activity_window)
        self._frames: list = []                  # recent frames, warped into the latest frame's coords
        from adapters.phase_visual import default_adapter
        from adapters.phase_chromatic import ChromaticPhaseAdapter
        self._retina = default_adapter()
        self._chroma = ChromaticPhaseAdapter(grid=6)   # foveal colour for RECALL — finer than parvo-recognition
        #                                                grid 2 (which upsamples to ~monochrome) yet coarser than form 16
        self._tracker = ObjectTracker()
        from core.vision_concepts import VisionConcepts
        self._shape_concepts = VisionConcepts(n_units=128, seed=17)
        from collections import deque
        self._colour_concepts = VisionConcepts(n_units=64, seed=19)    # opponent → «серый/красный»
        self._texture_concepts = VisionConcepts(n_units=128, seed=23)  # decorrelated V2 → «пушистое/гладкое»
        self._texture_hist = deque(maxlen=200)   # recent textures → their mean is the decorrelation baseline
        self._last_shape = None           # the foveal object's silhouette signature (form half)
        self._last_form_colour = None     # the foveal object's mean opponent colour (colour half)
        self._last_structure = None       # the foveal object's part-graph FHRR signature (structure half)
        self._last_texture = None         # the foveal object's V1→V2 surface texture (the surface facet)
        self._shape_conf = 0.0            # running recognition confidence (the «earns it» read)
        self._shape_teacher_w = 1.0       # teacher-decay: 1 = leans on naming/DINO, →0 as shapes are learned
        from process.learned_semantic import LearnedSemantic
        self._learned_sem = LearnedSemantic(grid=8)
        self._sem_teacher_w = 1.0         # exposed maturation read: 1 = pure teacher, →0 as the eye earns it
        self._use_learned_sem = True      # toggle: field reads the LEARNED layer once mature (else pure teacher)
        self._last_label = None           # что субстрат узнал в предмете ЭТОГО тика (показ читает)
        self._last_frame_arr = None
        self._coherence_map = None        # MT motion-coherence layer — bright on a motion-defined form (reading)
        from collections import deque as _deque
        self._read_frames = _deque(maxlen=16)   # raw window for the reading map — ~16 frames is the MT sweet spot
        #                                          (clean glyphs at ~290ms full-res; longer only adds cost)
        self._read_map = None                   # 1 − direction-coherence, letters bright
        self._read_scan = []                    # fixation path [{x,y,r,row}] in reading order
        self._read_labels = []                  # the letter belief recognises at each fixation (None = unsure)
        self._read_tick = 0                     # throttle counter for the costly farneback pass
        self._letter_concepts = VisionConcepts(n_units=256, seed=29)
        self._letter_hist = _deque(maxlen=60)   # recent letter features → their mean is the decorrelation baseline
        self._read_teacher_w = 1.0              # teacher-decay: 1 = leans on naming, →0 as glyphs are learned
        self._drawing = None                    # last hand-drawing: {traj, ink, …} — the motor echo of reading
        self._letter_forms = {}                 # imprinted DRAWABLE form per glyph — the hand draws from memory
        self._object_forms = {}                 # imprinted DRAWABLE form per NAMED thing (shape/object) it has SEEN
        self._form_concepts = VisionConcepts(n_units=256, seed=31)   # SHAPE/object recognition (separate from letters)
        self._form_hist = _deque(maxlen=60)     # decorrelation baseline for shape features (own, not letters')
        self._last_form_name = None             # last named shape — context for the next recognition's prior
        self._word_memory = set()               # KNOWN words — the top-down prior that corrects noisy letters
        self._last_object_id = None
        self._last_chroma = None          # current foveal opponent chroma — the COLOUR half of recall (a/b)
        # What was learned in an earlier life — hydrated here rather than at load, so a runtime that
        self.learned_from_dict(getattr(runtime, "_vision_saved", None))

    # ── persistence — the alphabet and the shapes must outlive the process ────────────
    def learned_to_dict(self) -> dict:
        """Everything the eye LEARNED: what it recognises (letters, shapes) and what it can DRAW."""
        def _forms(d):
            return {k: [[round(float(v), 4) for v in row] for row in np.asarray(f)]
                    for k, f in (d or {}).items()}
        return {
            "letter_concepts": self._letter_concepts.to_dict(),
            "form_concepts": self._form_concepts.to_dict(),
            "shape_concepts": self._shape_concepts.to_dict(),
            "colour_concepts": self._colour_concepts.to_dict(),
            "texture_concepts": self._texture_concepts.to_dict(),
            "letter_forms": _forms(self._letter_forms),
            "object_forms": _forms(self._object_forms),
            "word_memory": sorted(self._word_memory),
            # the teacher-decay curves — «вес к S1» is a lifetime measure, not a per-session one
            "read_teacher_w": float(getattr(self, "_read_teacher_w", 1.0)),
            "sem_teacher_w": float(getattr(self, "_sem_teacher_w", 1.0)),
            "shape_teacher_w": float(getattr(self, "_shape_teacher_w", 1.0)),
        }

    def learned_from_dict(self, d: "dict | None") -> None:
        """Wake up remembering. Deliberately NOT wrapped in a silent except: a swallowed error here
        looks exactly like «nothing was ever learned», and that is the one failure that must never be
        quiet — it hid this very bug (the ctor's parameter is `runtime`, not `rt`, so the lookup threw
        NameError and the whole learned life was dropped without a word)."""
        if not d:
            return
        from core.vision_concepts import VisionConcepts
        self._letter_concepts = VisionConcepts.from_dict(d.get("letter_concepts") or {})
        self._form_concepts = VisionConcepts.from_dict(d.get("form_concepts") or {})
        # taught objects + their facets — restore only when the bundle carries them (old bundles
        if d.get("shape_concepts"):
            self._shape_concepts = VisionConcepts.from_dict(d["shape_concepts"])
        if d.get("colour_concepts"):
            self._colour_concepts = VisionConcepts.from_dict(d["colour_concepts"])
        if d.get("texture_concepts"):
            self._texture_concepts = VisionConcepts.from_dict(d["texture_concepts"])
        self._letter_forms = {k: np.asarray(f, dtype=float)
                              for k, f in (d.get("letter_forms") or {}).items()}
        self._object_forms = {k: np.asarray(f, dtype=float)
                              for k, f in (d.get("object_forms") or {}).items()}
        self._word_memory = set(d.get("word_memory") or [])
        self._read_teacher_w = float(d.get("read_teacher_w", 1.0))
        self._sem_teacher_w = float(d.get("sem_teacher_w", 1.0))
        self._shape_teacher_w = float(d.get("shape_teacher_w", 1.0))

    def _focus(self, fixations: list, expected: Optional[str] = None) -> Optional[str]:
        """FOCUS = the loudest WAVE — what occupies the «inner space of thought». Amplitude = the
        recognition strength, RAISED for the UNEXPECTED (a concept the wave didn't predict): the
        prediction error makes it louder, so the new / looming thing steals focus — the cyclist over
        the familiar friend. argmax amplitude across the scene's objects, not a bare majority."""
        amps: dict = {}
        for f in fixations:
            c = f.get("concept")
            if not c:
                continue
            amp = float(f.get("score", 0.0))
            if expected and c != expected:
                amp += 0.5                      # unexpected → louder (prediction-error boost)
            amps[c] = max(amps.get(c, 0.0), amp)
        return max(amps, key=amps.get) if amps else None

    @staticmethod
    def _warp(f, dx, dy, s, cy, cx):
        """Shift ⊕ scale a held frame into the new frame's coordinates (egomotion compensation)."""
        out = np.roll(np.roll(f, int(dy), axis=0), int(dx), axis=1)
        if abs(s - 1.0) > 1e-3:
            try:
                out = _warp_scale(out, s, cy, cx)
            except Exception:
                swallowed()
        return out

    def _push_frame(self, arr, dx=None, dy=None, s=None):
        """Accrue an egomotion-COMPENSATED window: warp the held frames into the new frame's coords
        (сдвиг и зум — ОТ ТЕЛА, `_last_ego` ⊕ `_last_scale`) so the BACKGROUND is stable across the
        window and `_temporal_activity` sees only the object's OWN motion. Bounded to activity_window.
        The caller passes the already-computed self-motion (dx,dy,s) so it isn't recomputed per frame."""
        _l = _lk(arr)
        _kw = np.shape(_l.field)[1] / max(_l.shape[1], 1)       # пиксельные сдвиги — в единицы окна
        g = _l.grey if np.ndim(_l.field) == 3 else np.asarray(_l.field, dtype=float)
        prev = getattr(self, "_prev_frame", None)
        if self._frames and prev is not None and getattr(prev, "shape", None) == arr.shape:
            if dx is None:
                # ⇒ берётся ПОСЛЕДНЯЯ известная, а её отсутствие честно означает «своего
                dx, dy = getattr(self, "_last_ego", (0, 0))
                s = float(getattr(self, "_last_scale", 1.0) or 1.0)
            dx, dy = float(dx) * _kw, float(dy) * _kw
            h, w = g.shape
            # ⊙ ОДНОЙ СТОПКОЙ, а не покадрово: параметры эгодвижения у всех кадров окна ОДНИ.
            rolled = [np.roll(np.roll(f, int(dy), axis=0), int(dx), axis=1) for f in self._frames]
            self._frames = (_warp_batch(rolled, s, h / 2.0, w / 2.0)
                            if abs(s - 1.0) > 1e-3 and rolled else rolled)
        self._frames.append(g)
        self._frames = self._frames[-self.activity_window:]

    def _gaze_priority(self):
        """ЧЕМ ГЛАЗ ПОБУЖДАЕТСЯ — СОБСТВЕННЫМ НЕЗНАНИЕМ, на углах. → карта или None."""
        _sc = getattr(self, "_scene", None)
        _q = None if _sc is None else getattr(_sc, "q", None)
        if _q is None or getattr(_sc, "th_y", None) is None:
            return None
        _q = np.asarray(_q, float)
        if _q.shape != (len(_sc.th_y), len(_sc.th_x)) or _q.size < 9:
            return None
        _fl = np.maximum(np.tan(np.asarray(_sc.th_y, float)), 0.0)[:, None]
        _dy = np.abs(np.gradient(_q - _fl, axis=0))
        _dx = np.abs(np.gradient(_q, axis=1))
        _sg = getattr(_sc, "_noise", None)
        _sg = np.asarray(_sg, float) if (_sg is not None and np.shape(_sg) == _q.shape) else None
        if _sg is None or not np.isfinite(_sg).any():
            return None
        _sm = float(np.nanmedian(_sg[np.isfinite(_sg)]))
        _sg = np.where(np.isfinite(_sg) & (_sg > 0), _sg, max(_sm, 1e-9))
        _sp = np.hypot(_dy, _dx) / _sg
        _law = getattr(self, "_depth_law", None) or {}
        _lt = getattr(self, "_look_target", None)
        _hw = np.shape(self._frames[-1])[:2] if getattr(self, "_frames", None) else (1.0, 1.0)
        _thf = math.radians(max(fovea_deg(_law, _hw), 1e-3))
        _ty0, _tx0 = _gaze_pose(_law, _hw, _lt) if _lt is not None else (0.0, 0.0)
        _dy = (np.asarray(_sc.th_y, float)[:, None] - _ty0) / _thf
        _dx = (np.asarray(_sc.th_x, float)[None, :] - _tx0) / _thf
        return np.nan_to_num(_sp, nan=0.0) / (1.0 + _dy * _dy + _dx * _dx)

    def _gaze_from_angles(self, fx, fy):
        """Место в УГЛОВОЙ карте → взгляд в долях кадра. Один перевод, и он уже объявлен."""
        _sc = getattr(self, "_scene", None)
        _ty, _tx = np.asarray(_sc.th_y, float), np.asarray(_sc.th_x, float)
        _r = int(np.clip(round(float(fy) * len(_ty)), 0, len(_ty) - 1))
        _c = int(np.clip(round(float(fx) * len(_tx)), 0, len(_tx) - 1))
        _law = getattr(self, "_depth_law", None) or {}
        _hw = np.shape(self._frames[-1])[:2] if getattr(self, "_frames", None) else (1.0, 1.0)
        return _frac_from_angle(_law, _hw, float(_ty[_r]), float(_tx[_c]))

    def _select_gaze(self, arr, full: bool = True):
        """GAZE SELECTION — the fast half of foveation (the fast-thin steering tick runs ONLY this):
        saccade priority (contrast ⊕ colour ⊕ motion ⊕ centre) × the forward-gaze horizon band ×
        smooth pursuit → the fovea; plus depth-nearness at the gaze («близко впереди» → NE). Updates
        `_last_fovea` / `_gaze` / `_last_nearness` and returns (gx, gy, fov_mask, g, H, W) for the
        thick path to continue with (segmentation, foveal encode, tracking).

        ⊙⊙⊙⊙ ВЫБОР ВЗГЛЯДА ЖИВЁТ НА ОПОРНОЙ СЕТКЕ. Выход отсюда — НОРМИРОВАННАЯ точка и два скаляра;
        ни одна из этих величин не становится точнее от шестнадцатикратной выборки. Мерено
        (`vision_scaling_probe`): при росте стороны вчетверо это место росло в 31 раз — больше всех.
        ⊙ `full=False` (тонкий тик) — маска фовеи и полный серый НЕ строятся: тонкий вызов их
        отбрасывал, а стоили они полнокадровых `mgrid` и `_grey`. Толстому они нужны, и он их берёт
        на ПОЛНОЙ плотности — фовея и есть то единственное, что читает источник как он есть."""
        from process.saccade import priority_map
        _l = _lk(arr)
        arr = _l.src                                    # ⊙ ДВЕРЬ: фовея живёт в пикселях источника
        fld = _l.field                                  # ПОЛЕ — одна выборка на кадр, на всех
        H, W = fld.shape[0], fld.shape[1]                # величины ниже — В ЕДИНИЦАХ ПОЛЯ
        click, age = getattr(self, "_focus_point", None), float(getattr(self, "_focus_age", 0))
        if click is not None and age > 0:               # a click saccade holds the gaze ~1.5s of REAL time
            gx, gy = click                              # (age counts 180ms design ticks; a slow cadence
            self._focus_age = age - getattr(self, "_dt_rel", 1.0)   # burns them faster, not longer)
        else:
            try:
                _ang_prio = self._gaze_priority()
                prio = (None if _ang_prio is not None else
                        priority_map(fld, self._frames[-2] if len(self._frames) >= 2 else None))
                _, lt_y = getattr(self, "_look_target", (0.5, 0.5))
                _yy = getattr(self, "_yy_grid", None)
                if prio is not None and (_yy is None or _yy.shape != prio.shape):
                    _yy = self._yy_grid = np.mgrid[0:H, 0:W][0].astype(float)
                if prio is not None:
                    prio = prio * (0.55 + 0.45 * np.exp(-((_yy - lt_y * H) / (0.20 * H)) ** 2))
                from process.saccade import hold_gaze
                st = getattr(self.rt, "_gaze_hold", None)
                if st is None:
                    st = self.rt._gaze_hold = {}
                if _ang_prio is not None:
                    gx, gy = self._gaze_from_angles(*hold_gaze(_ang_prio, st))
                else:
                    gx, gy = hold_gaze(prio, st)
            except Exception:
                gx, gy = 0.5, 0.5
        self._gaze = (gx, gy)                            # remember the gaze for next frame's pursuit
        from process.saccade import fovea_radius as _fov_r
        sh, sw = arr.shape[0], arr.shape[1]             # ИСТОЧНИК: фовея объявлена в ЕГО пикселях
        rad = max(6, int(_fov_r((sh, sw))))             # round fovea — central high-acuity zone
        self._last_fovea = {"cx": round(gx, 3), "cy": round(gy, 3), "r": round(rad / min(sh, sw), 3)}
        depth = getattr(self, "_depth_map", None)       # stereo disparity (opt-in); None on the mono path
        self._last_nearness = 0.0
        if depth is not None:
            # ⊙ БЛИЗОСТЬ СУБСТРАТ-ОТНОСИТЕЛЬНА (фовея против медианы сцены) — а такая величина от
            dfl = _lk(depth).field
            fh, fw = dfl.shape[0], dfl.shape[1]
            rf = max(2.0, rad * fh / max(1, sh))
            _yo, _xo = np.ogrid[0:fh, 0:fw]
            fov_f = ((_xo - gx * fw) ** 2 + (_yo - gy * fh) ** 2) <= rf * rf
            depth = dfl
            near = float(dfl[fov_f].mean()) - float(np.median(dfl))
            self._last_nearness = round(near, 2)
            spread = float(np.std(depth)) + 1e-6
            self.rt._feel("near", max(0.0, near) / spread)
        if not full:
            return gx, gy, None, None, sh, sw           # тонкий тик их и отбрасывал
        # ФОВЕЯ — единственное, что читает источник как он есть: её радиус объявлен в его пикселях.
        _yo, _xo = np.ogrid[0:sh, 0:sw]
        fov = ((_xo - int(gx * sw)) ** 2 + (_yo - int(gy * sh)) ** 2) <= rad * rad
        return gx, gy, fov, _l, sh, sw

    def _track_object(self, frame, gaze=None):
        """Active FOVEATION (biology) → (object_id, is_new). The gaze lands on the most INTERESTING point
        (see `_select_gaze` — the fast half); the FOVEA is a ROUND high-acuity patch there, and ONLY it
        enters the wave — the periphery is suppressed (the input IS the aperture, no extra denoise).
        Tracked as a riding attractor. Other movers are SEEN (peripheral outlines `_last_masks`), drawn
        dim, not the focus. Blank fovea → (None, False).

        `gaze=(gx, gy)` — a parallel parvo tick CONSUMES the thin-owned gaze instead of moving it
        (the _select_gaze double-writer mine): the fovea mask is rebuilt on THIS frame at that spot,
        and none of the gaze/fovea/nearness state is touched."""
        _l = _lk(frame)
        arr = np.asarray(_l.src, dtype=np.float32)      # ⊙ ДВЕРЬ: грани объявлены полными
        from process.saccade import fovea_radius as _fov_r   # нужен ОБЕИМ ветвям ниже
        if gaze is None:
            # ⊙ СЫРОЙ кадр, а не его float64-копия: выборка поля памятлива по ТОЖДЕСТВУ, и с копией
            gx, gy, fov, _l, H, W = self._select_gaze(_l)
        else:
            H, W = np.shape(arr)[0], np.shape(arr)[1]
            gx, gy = float(gaze[0]), float(gaze[1])
            rad = max(6, int(_fov_r((H, W))))           # same round fovea _select_gaze builds
            cx, cy = int(gx * W), int(gy * H)
            yy, xx = np.mgrid[0:H, 0:W]
            fov = ((xx - cx) ** 2 + (yy - cy) ** 2) <= rad ** 2
        depth = getattr(self, "_depth_map", None)       # stereo disparity (opt-in); None on the mono path
        _scn = getattr(self, "_scene", None)
        self._last_masks = _scene_masks(_scn) if _scn is not None else []
        self._coherence_map = _motion_coherence(self._frames) if depth is None else None
        e_compact = any(0.01 < float(m.mean()) < 0.6 for m in _temporal_activity(self._frames))
        text_here = False
        if depth is None and not e_compact:
            g = _l.grey_src                              # ⊙ ДВЕРЬ: чтению нужен весь кадр
            mx = float(g.max())                          # dark ink is a MINORITY on a light page, so measure
            ink = float((g < 0.6 * mx).mean()) if mx > 5 else 0.0   # the fraction notably darker than the paper
            static_text = (0.01 < ink < 0.5) and (mx - float(g.min()) > 40)   # dark structure on a light field
            text_here = static_text or bool(self._coherence_summary().get("present"))
        if text_here:
            self._read_frames.append(g)
            self._read_tick += 1
            fw = np.asarray(list(self._read_frames), dtype=float)
            moved = (float((fw - fw.mean((1, 2), keepdims=True)).std(0).mean())
                     if len(self._read_frames) > 1 else 0.0)
            is_static = moved <= 0.5
            # STATIC contrast is cheap → recompute every tick (a page is read at a glance); MOTION energy is
            if is_static or self._read_map is None or self._read_tick % 4 == 1:
                rm = _read_coherence(list(self._read_frames))
                if rm is not None:
                    from process.saccade import reading_scan
                    self._read_map = rm
                    self._read_scan = reading_scan(rm)
                    self._read_frame_gray = g            # recognise on the crisp glyph for a still page
                    self._read_from_frame = is_static
                    self._read_labels = [self._recognise_letter(f) for f in self._read_scan]
        else:
            if self._read_frames:
                self._read_frames.clear()
            self._read_map = None
            self._read_scan = []
            self._read_labels = []
            self._read_from_frame = False
        self._last_shape = None
        self._last_form_colour = None
        self._last_structure = None
        self._last_texture = None
        _fcell = (_fov_cells(fov, self._scene, getattr(self, "_depth_law", None) or {})
                  if getattr(self, "_scene", None) is not None else None)
        if self._last_masks and _fcell is not None:
            best = max(self._last_masks,
                       key=lambda m: int((m & _fcell).sum()) if m.shape == _fcell.shape else 0)
            if best.shape == _fcell.shape and int((best & _fcell).sum()) > 4:
                _sc0 = self._scene
                best = _mask_to_pixels(best, getattr(self, "_depth_law", None) or {},
                                       _sc0.th_y, _sc0.th_x, (H, W))
                self._last_shape = _shape_signature(best)
                self._last_form_colour = _mask_chroma(arr, best)   # the object's colour, from its own pixels
                self._last_structure = _object_structure(arr, best)   # the part-graph «часть→целое» wave signature
                self._last_texture = _object_texture(
                    arr, best, self._retina, field=getattr(self, "_tex_field", None),
                    th=(_sc0.th_y, _sc0.th_x), law=getattr(self, "_depth_law", None) or {})
                if self._last_texture is not None:
                    self._texture_hist.append(self._last_texture)   # feed the decorrelation baseline
        # ⊙ Рамка фовеи ИЗВЕСТНА арифметически: она круг радиуса `rad` вокруг (cx, cy), и сканировать
        _rr = int(max(1, round(_fov_r((H, W)))))
        _cx2, _cy2 = int(round(gx * W)), int(round(gy * H))
        y0, y1 = max(0, _cy2 - _rr), min(H, _cy2 + _rr + 1)
        x0, x1 = max(0, _cx2 - _rr), min(W, _cx2 + _rr + 1)
        if y1 <= y0 or x1 <= x0:
            ys, xs = np.where(fov)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        # ⊙ Серый ПОЭЛЕМЕНТЕН, поэтому `grey(кроп)` и `grey(кадр)[кроп]` совпадают БИТ В БИТ —
        _gc = _grey(np.asarray(arr)[y0:y1, x0:x1])
        c = self._retina.encode_local(_gc * fov[y0:y1, x0:x1], grid=16)   # round foveal patch → wave (periphery
        #                                          off); grid 16 (not 6) — a sharper recall («о чём думает» was too blurry)
        feat = np.concatenate([c.real, c.imag]) if np.any(np.abs(c) > 1e-9) else None
        self._last_feat = feat                          # the CURRENT foveal wave — the recall reconstructs THIS
        #                                                 (sharp, one view) not the riding-averaged proto (mush)
        self._last_frame_arr = arr
        if feat is None:
            self._last_object_id = None
            self._last_chroma = None
            return None, False
        rgb = arr if arr.ndim == 3 else np.stack([arr] * 3, axis=-1)
        sq = (rgb * fov[..., None])[y0:y1, x0:x1]
        self._last_chroma = self._chroma.encode_complex(sq)   # hold the fovea's opponent colour for recall
        try:
            from PIL import Image as _Im
            thumb = np.asarray(_Im.fromarray(np.clip(sq, 0, 255).astype("uint8")).resize((44, 44), _Im.BILINEAR), "uint8")
        except Exception:
            thumb = None
        # ⊙ И замер, которым туннель снесён, шёл при уже ОТКРЫТОМ гейте (при σ = 1.2/(1+2.2·темп)
        oid, new, _ov = self._tracker.observe(feat, thumb=thumb, chroma=self._last_chroma)
        self._last_object_id = oid
        self._last_label = self._object_label()
        return oid, new

    def name_object(self, word: str) -> bool:
        """Ground a word to the CURRENTLY tracked object's wave feature (its riding belief prototype) —
        teaching by show-and-tell («это человек»). Recognition then names the object by phase resonance,
        no DINOv2. Called from the chat hook when the user names what's on screen."""
        # ⊙окно ЗАМЕРА: зажать канал признаков и спросить, ЧТО ОН НЕСЁТ (`BADDLE_FEAT=-цвет`).
        _off = os.environ.get("BADDLE_FEAT", "")
        feat = _fuse_recognition(
            self._last_shape,
            None if "colour" in _off else self._last_form_colour,
            None if "struct" in _off else self._last_structure,
            None if "tex" in _off else self._last_texture)
        if feat is None or not str(word or "").strip():
            return False
        self._shape_concepts.learn(feat, str(word).strip())   # ground the WORD to FORM⊕COLOUR⊕STRUCTURE
        return True

    def _object_label(self):
        """The class the wave recognises this object as («человек»), or None → UI shows «объект #N».
        Recognition is by the silhouette's SHAPE (V4) fused with its COLOUR and its part-graph STRUCTURE
        — a truck is known by its OUTLINE, a red sign by colour (a blue one shares the outline), «колесо
        под корпусом» by structure (its mirror shares outline AND colour).

        ⊗ Здесь был параметр `oid`, и докстринг САМ признавал, что он ни на что не влияет:
        «form⊕colour⊕structure is the current foveal object's». Имя обещало АДРЕСНОСТЬ, которой у
        функции нет — она всегда отвечает про ТЕКУЩИЙ фовеальный предмет. Оба вызывающих и так
        передавали текущий, так что снятие ничего не меняет и делает контракт честным (08-10)."""
        # ⊙окно ЗАМЕРА: зажать канал признаков и спросить, ЧТО ОН НЕСЁТ (`BADDLE_FEAT=-цвет`).
        _off = os.environ.get("BADDLE_FEAT", "")
        feat = _fuse_recognition(
            self._last_shape,
            None if "colour" in _off else self._last_form_colour,
            None if "struct" in _off else self._last_structure,
            None if "tex" in _off else self._last_texture)
        if feat is None:
            return None
        try:
            word, score = self._shape_concepts.recognize(feat)
            self._shape_conf = 0.9 * self._shape_conf + 0.1 * (float(score) if word is not None else 0.0)
            cov = min(1.0, len(self._shape_concepts.concepts()) / 6.0)
            self._shape_teacher_w = round(1.0 - cov * max(0.0, self._shape_conf), 2)
            return word
        except Exception:
            return None

    def _texture_decorr(self, sig):
        """Decorrelate a texture signature — subtract the running-mean texture (cortical divisive-norm),
        so belief SEPARATES dense surfaces instead of collapsing them (probe 07-07: raw 7% → decorr 76%).
        Empty history → pass through (cold start plants the absolute signature, re-centres as it fills)."""
        if sig is None:
            return None
        s = np.asarray(sig, dtype=float)
        return s - np.mean(self._texture_hist, axis=0) if self._texture_hist else s

    def learn_object_properties(self, category: "str | None" = None, colour: "str | None" = None,
                                texture: "str | None" = None) -> dict:
        """Teach the foveal object its NAME and its PROPERTIES by show-and-tell («это кошка, серая,
        пушистая») — each word grounds to its OWN facet (category→fuse, colour→opponent, surface→
        decorrelated V2), so the facet can later be SPOKEN, not only fused into the category. Each is
        the same VisionConcepts.learn (a teacher that decays). Returns what actually grounded — a facet
        whose signature is silent this frame is skipped (no colour on a grey frame, no texture on a
        silhouette too small)."""
        got = {}
        c = str(category or "").strip()
        if c and self.name_object(c):
            got["что"] = c
        col = str(colour or "").strip()
        if col and self._last_form_colour is not None:
            self._colour_concepts.learn(self._last_form_colour, col); got["цвет"] = col
        tex = str(texture or "").strip()
        if tex and self._last_texture is not None:
            self._texture_concepts.learn(self._texture_decorr(self._last_texture), tex); got["поверхность"] = tex
        return got

    def describe_object(self) -> dict:
        """«Какое оно» — the foveal object read back through EACH facet's concepts: category (fuse),
        colour (opponent), surface (decorrelated V2). Only facets the substrate has been TAUGHT and now
        recognises resonate; an untaught / unsure facet stays absent — honest «не знаю», not a guessed
        word. The read side of the property concepts: what the substrate can SAY about what it sees."""
        out = {}
        lbl = self._object_label()
        if lbl:
            out["что"] = lbl
        try:
            if self._last_form_colour is not None and self._colour_concepts.concepts():
                w, _s = self._colour_concepts.recognize(self._last_form_colour)
                if w:
                    out["цвет"] = w
            if self._last_texture is not None and self._texture_concepts.concepts():
                w, _s = self._texture_concepts.recognize(self._texture_decorr(self._last_texture))
                if w:
                    out["поверхность"] = w
        except Exception:
            swallowed()
        return out

    def describe_scene(self, max_objects: int = 5) -> list:
        """EVERY figure-ground object with its spoken facets — not only the focal one. Each object mask
        (_last_masks) read through the SAME facet concepts (category·colour·surface) + its centroid, so
        the substrate can say «слева серый гладкий, справа коричневый пушистый», and search-by-description
        can match a NON-focal object. Computed on demand (not per frame) — reuses the facet functions, no
        per-object store. Only objects that resonate with SOMETHING taught are returned (honest silence)."""
        out = []
        arr = self._last_frame_arr
        _sc_c = getattr(self, "_scene", None)
        if not self._last_masks or arr is None or _sc_c is None:
            return out
        # ⊙ ЯЗЫК СПРАШИВАЕТ ПО ТРЕБОВАНИЮ, А НЕ КАЖДЫЙ ТИК — поэтому перевод очертаний в пиксели
        _lw_c = getattr(self, "_depth_law", None) or {}
        for _mc in sorted(self._last_masks, key=lambda mm: -int(mm.sum()))[:max_objects]:
            m = _mask_to_pixels(_mc, _lw_c, _sc_c.th_y, _sc_c.th_x, np.shape(arr)[:2])
            try:
                col = _mask_chroma(arr, m, field=(
                    None if _sc_c is None or getattr(_sc_c, "chroma", None) is None else
                    (_sc_c.chroma, getattr(self, "_depth_law", None), (_sc_c.th_y, _sc_c.th_x))))
                tex = _object_texture(arr, m, self._retina,
                                      field=getattr(self, "_tex_field", None),
                                      th=(_sc_c.th_y, _sc_c.th_x), law=_lw_c)
                _off = os.environ.get("BADDLE_FEAT", "")   # ⊙окно ЗАМЕРА, см. выше
                feat = _fuse_recognition(
                    _shape_signature(m),
                    None if "colour" in _off else col,
                    None if "struct" in _off else _object_structure(arr, m),
                    None if "tex" in _off else tex)
                e = {}
                if feat is not None and self._shape_concepts.concepts():
                    w, _s = self._shape_concepts.recognize(feat)
                    if w: e["что"] = w
                if col is not None and self._colour_concepts.concepts():
                    w, _s = self._colour_concepts.recognize(col)
                    if w: e["цвет"] = w
                if tex is not None and self._texture_concepts.concepts():
                    w, _s = self._texture_concepts.recognize(self._texture_decorr(tex))
                    if w: e["поверхность"] = w
                if e:
                    ys, xs = np.where(m)
                    e["pos"] = (round(float(xs.mean()) / max(1, arr.shape[1]), 2),
                                round(float(ys.mean()) / max(1, arr.shape[0]), 2))
                    out.append(e)
            except Exception:
                continue
        return out

    def _sense_camera_presence(self, prev, cur) -> None:
        """A close moving body in a REAL camera = the user is here — the third presence channel
        beside chat + typing. This is where camera presence is EARNED honestly: the raw «any frame
        marks the user active» was cut (a saccade scan / a driven car POV / an empty-room webcam
        are not a user), so presence now comes from a PERSON. Motion FRACTION is the closeness cue
        (a near person fills much of the frame). While a body is present → mark_user_activity (the
        user is here); on the ARRIVAL edge → mark_user_arrived («looked up when someone walked in»
        — greet-first if they'd been missed). Held through stillness (rarely gone the instant they
        stop moving). Only called on a bare monocular frame — a driven POV declares a depth_law and
        is filtered at the call site."""
        # ⊙ Выход отсюда — ДОЛЯ движущегося в кадре, то есть величина, которой плотность не нужна:
        a = np.asarray(_lk(cur).field, dtype=float); p = np.asarray(_lk(prev).field, dtype=float)
        if a.shape != p.shape or a.size == 0:
            return
        if a.ndim == 3:                                      # RGB camera → luminance
            a = _grey(a); p = _grey(p)
        rng = float(a.max() - a.min()) + 1e-6
        moving = float(np.mean(np.abs(a - p) > 0.15 * rng))  # fraction of the frame in motion
        if moving > _CAM_PRESENT_ENTER:
            if not getattr(self, "_cam_present", False):
                self._cam_present = True
                try:
                    self.rt.mark_user_arrived()              # the meeting edge — greet-first if missed
                except Exception:
                    swallowed()
            self._cam_quiet = 0
        elif getattr(self, "_cam_present", False):
            if moving < _CAM_PRESENT_STILL:
                self._cam_quiet = getattr(self, "_cam_quiet", 0) + 1
                if self._cam_quiet > _CAM_GONE_FRAMES:
                    self._cam_present = False                # sustained stillness ⇒ they left
            else:
                self._cam_quiet = 0
        if getattr(self, "_cam_present", False):
            try:
                self.rt._mark_user_activity()                # a body is here → the user is present
            except Exception:
                swallowed()

    def _earn_depth_step(self, lk, frame_right, depth_law, rel_thick, _dt_b, parvo):
        """ШАГ ТИКА: ЗАРАБОТАТЬ ГЛУБИНУ — «как далеко всё, что я вижу»."""
        if frame_right is not None:
            _dly = _dly_b = None
            _pvs = getattr(self, "_prev_src_grey", None)
            _dmp = getattr(self, "_depth_map", None)
            _hb = (float(getattr(self.rt, "_head_sway", 0.0) or 0.0)
                   - float(getattr(self, "_prev_sway", 0.0)))
            if (_pvs is not None and np.shape(_pvs) == np.shape(lk.src)[:2]
                    and abs(_hb) > 1e-9 and _dmp is not None):
                from process.affordance_field import Z_MAX as _ZMH2
                _lw2 = depth_law or getattr(self, "_depth_law", None) or {}
                _eh2 = float(_lw2["eye_h"])
                _qp = np.asarray(_dmp, float)
                with np.errstate(divide="ignore", invalid="ignore"):
                    _zpr = _eh2 / np.where(_qp > 0.0, _qp, np.nan)       # МЕТРЫ, как и `travel`
                _zpr = np.maximum(np.where(np.isfinite(_zpr), _zpr,
                                           float(_ZMH2) * _eh2), 0.5)
                _dly = _undo_travel(_pvs, self._v_body * _dt_b * rel_thick, _zpr,
                                    (float(_lw2["horizon_frac"]) * np.shape(lk.src)[0],
                                     0.5 * np.shape(lk.src)[1]),
                                    shift=(0.0, float(self._ego_dx)))
                _dly_b = _hb
            _wit = None
            _gnow = np.asarray(lk.grey_src, dtype=np.float32)
            if _dly is not None and np.shape(_dly) == np.shape(_gnow):
                _gp = triangulate(_dly, _gnow, float(_dly_b),
                                  gaze=getattr(self, "_gaze", None))
                if _gp is not None:
                    _wit = (_gp[0], _gp[1], float(_dly_b))
            # ⊙ ПРЕДСКАЗАНИЕ СЦЕНЫ НА ПЛОТНОСТЬ ИСТОЧНИКА — тем же телом, каким пиксель находит
            _verge = None
            if True:
                _psc = getattr(self, "_scene", None)
                if (_psc is not None and getattr(_psc, "z", None) is not None
                        and getattr(_psc, "th_y", None) is not None):
                    try:
                        _hw = np.shape(lk.src)[:2]
                        _lw2 = getattr(self, "_depth_law", None) or {"fov_deg": 90.0}
                        from adapters.phase_visual import baseline as _bl, eye_h as _eh
                        from adapters.phase_visual import focal_px as _fp
                        _cy, _cx = _pixel_cells(_lw2, _psc.th_y, _psc.th_x, _hw)
                        _qm = getattr(_psc, "q_model", None)
                        if _qm is None or np.shape(_qm) != np.shape(_psc.z):
                            raise ValueError("нет кусков поверхности — приора не из чего родить")
                        _qs = np.asarray(_qm, float)[_cy[:, None], _cx[None, :]]
                        with np.errstate(divide="ignore", invalid="ignore"):
                            _zs = 1.0 / np.where(_qs > 0.0, _qs, np.nan)
                        _verge = (_fp() * _bl()
                                  / np.maximum(_zs * float(_eh()), 1e-6)).astype(np.float32)
                        _nz = getattr(_psc, "q_model_sigma", None)
                        _vsig = None
                        if _nz is not None and np.shape(_nz) == np.shape(_psc.z):
                            _ns = np.asarray(_nz, float)[_cy[:, None], _cx[None, :]]
                            _vsig = (_ns / max(q_per_px(np.shape(lk.src)[1]), 1e-12)).astype(np.float32)
                        _verge = _verge if _vsig is None else (_verge, _vsig)
                    except Exception:
                        _verge = None
            _got = _earned_disparity(lk.src, np.asarray(frame_right), with_conf=True,
                                     gaze=getattr(self, "_gaze", None), witness=_wit,
                                     verge=_verge)
            # ⊙ ОПОРА И СТОЙКА ЗАПОМИНАЮТСЯ ВМЕСТЕ, и тут же голова идёт на другую сторону:
            self._prev_src_grey = np.asarray(lk.grey_src if hasattr(lk, "grey_src")
                                             else np.asarray(lk.src).mean(-1), dtype=np.float32)
            self._prev_sway = float(getattr(self.rt, "_head_sway", 0.0) or 0.0)
            self.rt._head_flip = True
            if _got is not None:
                _dm, _dc = _got[0], None   # ⊙ доверие больше НЕ публикуется — выводится сценой
                self._depth_st_fig = _got[2] if len(_got) > 2 else None
                self._depth_st_figsig = _got[3] if len(_got) > 3 else None
                _sgm = _got[1] if len(_got) > 1 and _got[1] is not None else phase_noise_px()
                self._depth_map = None if _dm is None else _disparity_to_q(_dm)
                _kq = np.float32(q_per_px(np.shape(_dm)[1])) if _dm is not None else None
                self._depth_noise = None if _dm is None else np.broadcast_to(
                    np.asarray(_sgm, dtype=np.float32) * _kq,
                    np.shape(_dm)).astype(np.float32)
            else:
                self._depth_map = None
        elif not parvo:
            self._depth_map = None

    def _own_motion_step(self, frame, depth_law, rel_thick, depth_now, _dt_b):
        """ШАГ ТИКА: УЗНАТЬ СВОЁ ДВИЖЕНИЕ — «куда и насколько я сам сдвинулся с прошлого кадра»."""
        dx = dy = 0; scale = 1.0
        _f_ego = 0.5 * float(np.shape(frame)[1]) / max(math.tan(math.radians(
            float((depth_law or getattr(self, "_depth_law", None))["fov_deg"])
        ) * 0.5), 1e-9)
        dx = int(round(float(self._ego_dx)))      # ⊙ ТА ЖЕ величина, что читало стерео выше
        self._yaw_acc = 0.0                       # интеграл принадлежит ОДНОМУ толстому интервалу
        dy = 0                                    # тангажа у жёстко посаженной камеры нет
        _zmed = None
        if depth_now is not None and np.ndim(depth_now) == 2:
            _dv = np.asarray(depth_now, float)
            _dv = _dv[np.isfinite(_dv) & (np.abs(_dv) > 1e-6)]
            if _dv.size:
                from adapters.phase_visual import baseline as _BLz
                _zmed = _f_ego * float(_BLz()) / float(np.median(np.abs(_dv)))
        _tr_b = float(self._v_body) * float(_dt_b) * float(rel_thick)
        scale = 1.0 / max(1.0 - min(_tr_b / _zmed, 0.5), 1e-3) if _zmed and _zmed > 1e-3 else 1.0
        scale = float(np.clip(scale, 0.96 ** rel_thick, 1.04 ** rel_thick))
        self._last_scale = scale                  # ⊙ окну активности — та же величина, не своя
        self._last_ego = (dx, dy)                 # ⊙ окну активности — та же величина, не своя
        return dx, dy, scale

    def _texture_boundary_step(self, law, _thy, _thx, frame):
        """ШАГ ТИКА: ГРАНИЦА ВТОРОГО ПОРЯДКА — «где меняется ФАКТУРА», там, где яркость и цвет
        молчат."""
        self._tex_edge_ang = None
        self._tex_field = None
        _ad = getattr(self, "_visual_adapter", None) or getattr(self.rt, "_cortical_visual_adapter", None)
        if _ad is None or frame is None:
            return None
        try:
            if _thy is None or _thx is None:
                return None
            _ey, _ex = _cell_edges(law, _thy, _thx, np.shape(frame)[:2])
            E = np.abs(np.asarray(_ad.encode_cells(np.asarray(frame), _ey, _ex))).astype(np.float32)
            # ⊙окно: САМО ПОЛЕ наружу — читает `_object_texture` (грань узнавания); орган по
            self._tex_field = (E, (int(E.shape[1]), int(E.shape[2])))
        except Exception:
            return None
        from scipy.ndimage import uniform_filter as _uf, sobel as _sb
        _K = 3                          # ⊙ вторая ступень грубее первой втрое — нижний край 3-6
        _T = np.stack([_uf(e, _K) for e in E])            # ВТОРОЙ ФИЛЬТР: статистика окна
        _gx = np.stack([_sb(t, axis=1) for t in _T])
        _gy = np.stack([_sb(t, axis=0) for t in _T])
        _grad = np.sqrt(np.maximum((_gx ** 2 + _gy ** 2).sum(axis=0), 0.0))
        # ⊙ бар субстрат-относителен и берётся у самой величины: медиана ⊕ три её же разброса
        _md = float(np.median(_grad))
        _mad = float(np.median(np.abs(_grad - _md))) + 1e-9
        # ⊙ Выборка на углы отсюда УШЛА: величина уже родилась на них, и второй перевод был бы
        self._tex_edge_ang = (_grad > _md + 3.0 * _mad).astype(np.float32)
        return self._tex_edge_ang

    def _foreign_motion_step(self, law, _thy, _thx, hw=None):
        """ШАГ ТИКА: ЧТО ДВИЖЕТСЯ САМО — «где мир живёт своей жизнью, а не едет вместе со мной»."""
        _res_f = None
        self._foreign_px = None      # ⊙окно: пиксельный ответ читает `foreign_motion_gate` (окна в кадре)
        self._foreign_cells = None   # ⊙окно: тот же ответ НА УГЛАХ — его читает объектный этаж
        _mv = getattr(self, "_motion_vxy", None)
        if _mv is not None and _thy is not None:
            from scipy.ndimage import uniform_filter as _uf2
            _vx, _vy, _cf = (np.asarray(a, np.float32) for a in _mv)
            _K = 9                                   # окружение — «вокруг», а не весь кадр
            _sx, _sy = _uf2(_vx, _K), _uf2(_vy, _K)
            _dev = np.hypot(_vx - _sx, _vy - _sy)     # насколько я иду не как соседи
            _rip = np.sqrt(np.maximum(_uf2(_dev * _dev, _K), 0.0)) + 1e-3   # рябь окружения
            _odd = (_dev > _rip) & (_cf > np.median(_cf))
            _res_f = self._foreign_cells = _sample_angles(
                _odd.astype(np.float32), law, _thy, _thx) > 0.5
            if hw is not None:
                self._foreign_px = _mask_to_pixels(_res_f, law, _thy, _thx, hw)
        return _res_f

    def _declare_retina_step(self, lk, fobj, law, dxf, dyf, _fovea_deg, _fs,
                             depth_f, noise_f, src=None):
        noise_ch_f = noise_f      # ⊙ σ ИЗМЕРЕНИЯ; ветви ниже уточняют
        """ШАГ ТИКА: ОБЪЯВИТЬ СЕТЧАТКУ — «в каких НАПРАВЛЕНИЯХ я смотрю».

        Вход: кадр взгляда ⊕ глаз ⊕ закон камеры. Выход: углы строк и столбцов, изображение
        на них, профиль пола и закон, дополненный фовеей. Все остальные шаги кладут свои
        величины НА ЭТИ УГЛЫ — потому шаг и идёт раньше них.

        """
        _wf, _lw = getattr(self, "_frame_wide", None), getattr(self, "_wide_law", None)
        _img_field, _floor_ang = lk.field, None
        if _wf is None or not _lw:
            _fs0 = np.shape(np.asarray(lk.src))[:2]
            _fg0 = 0.5 * _fs0[1] / max(
                math.tan(math.radians(float(law["fov_deg"])) * 0.5), 1e-9)
            fobj.retina(law, _fs0, _fovea_deg,
                        pose=_gaze_pose(law, _fs0, getattr(self, "_gaze", None)))
            _thy, _thx = fobj.angles()
            _img_field = _sample_angles(np.asarray(lk.field, np.float32), law, _thy, _thx)                         if np.ndim(lk.field) == 2 else np.stack(
                    [_sample_angles(np.asarray(lk.field, np.float32)[..., _c], law, _thy, _thx)
                     for _c in range(np.shape(lk.field)[2])], axis=-1)
            _depth_frame = depth_f
            _src_d = None if src is None else src[0]
            _src_n = None if src is None else src[1]
            _use = depth_f if _src_d is None else _src_d
            _use_n = noise_f if _src_d is None or _src_n is None else _src_n
            from adapters.phase_visual import SPATIAL_FREQS as _SF
            _kq2 = q_per_px(np.shape(_use)[1])
            _tune_q = (0.5 / max(_SF)) * _kq2      # ШИРИНА настройки — полуволна ТОНКОЙ октавы
            _span_q = (0.5 / min(_SF)) * _kq2      # ДИАПАЗОН предпочтений — полуволна ГРУБЕЙШЕЙ
            depth_f = gather_angles(
                _use, law, _thy, _thx,
                weight=(None if not np.ndim(_use_n)
                        else 1.0 / np.maximum(np.asarray(_use_n, float), 1e-6) ** 2),
                prior=_floor_q_rows(np.shape(_use)[0], np.shape(_use)[1], law),
                tune=_tune_q, span=_span_q)
            _nz_src = None
            if np.ndim(_use_n):
                _nz_src = _sample_angles(_use_n, law, _thy, _thx)
                _nzm = float(np.nanmedian(_nz_src)) if np.isfinite(_nz_src).any() else 0.0
                _nz_src = np.where(np.isfinite(_nz_src), _nz_src, _nzm)
            noise_ch_f = _nz_src if _nz_src is not None else noise_f
            noise_f = own_error(depth_f, noise_ch_f)
            _floor_ang = _floor_q_angles(_thy)
        if _wf is not None and _lw:
            _f_src = 0.5 * np.shape(lk.src)[1] / max(
                math.tan(math.radians(float(law["fov_deg"])) * 0.5), 1e-9)
            _f_grid = max(_f_src, 0.5 * _fs[1] / max(
                math.tan(math.radians(float(law["fov_deg"])) * 0.5), 1e-9))
            _step0 = math.degrees(math.atan(1.0 / _f_grid))
            # ⊙ Докуда камера смотрит ВНИЗ — её же геометрия: доля кадра ниже горизонта,
            _hw = np.shape(_wf)[:2]
            _fpw = 0.5 * _hw[1] / max(math.tan(math.radians(float(_lw["fov_deg"])) * 0.5), 1e-9)
            _down = math.degrees(math.atan(
                (1.0 - float(_lw["horizon_frac"])) * _hw[0] / _fpw))
            fobj.retina(_lw, _hw, _fovea_deg,
                        pose=_gaze_pose(law, np.shape(lk.src)[:2], getattr(self, "_gaze", None)),
                        step_deg=_step0)
            _thy, _thx = fobj.angles()
            _pick = lambda _n, _w: np.where(np.isfinite(_n), _n, _w)   # noqa: E731
            _img_field = np.stack(
                [_pick(_sample_angles(np.asarray(lk.src, np.float32)[..., _c], law, _thy, _thx),
                       _sample_angles(np.asarray(_wf, np.float32)[..., _c], _lw, _thy, _thx))
                 for _c in range(3)], axis=-1)
            _depth_frame = depth_f
            _src_d = None if src is None else src[0]
            _src_n = None if src is None else src[1]
            _use = depth_f if _src_d is None else _src_d
            _use_n = noise_f if _src_d is None or _src_n is None else _src_n
            from adapters.phase_visual import SPATIAL_FREQS as _SF
            _kq2 = q_per_px(np.shape(_use)[1])
            _tune_q = (0.5 / max(_SF)) * _kq2      # ШИРИНА настройки — полуволна ТОНКОЙ октавы
            _span_q = (0.5 / min(_SF)) * _kq2      # ДИАПАЗОН предпочтений — полуволна ГРУБЕЙШЕЙ
            depth_f = gather_angles(
                _use, law, _thy, _thx,
                weight=(None if not np.ndim(_use_n)
                        else 1.0 / np.maximum(np.asarray(_use_n, float), 1e-6) ** 2),
                prior=_floor_q_rows(np.shape(_use)[0], np.shape(_use)[1], law),
                tune=_tune_q, span=_span_q)
            _nz_src = None
            if np.ndim(noise_f):
                _nz_src = _sample_angles(noise_f, law, _thy, _thx)
                _nzm = float(np.nanmedian(_nz_src)) if np.isfinite(_nz_src).any() else 0.0
                _nz_src = np.where(np.isfinite(_nz_src), _nz_src, _nzm)
            noise_ch_f = _nz_src if _nz_src is not None else noise_f
            noise_f = own_error(depth_f, noise_ch_f)
            # ⚠ Сдвиг эгодвижения объявлен в пикселях сетки: у угловой сетки его единица —
            dxf, dyf = dxf * (_fn_step := 1.0), dyf * _fn_step
            _floor_ang = _floor_q_angles(_thy)
            law = dict(_lw)
        return (_img_field, _floor_ang, _thy, _thx, law, dxf, dyf,
                depth_f, noise_f, noise_ch_f)

    def _scene_and_field_step(self, fobj, law, depth_f, noise_f, noise_ch_f, _floor_ang,
                              _floor_f, _img_field, _thy, _thx, _res_f, _z_h, spd, nav,
                              rel_thick):
        """ШАГ ТИКА: СОБРАТЬ СЦЕНУ И ПОСТРОИТЬ ПОЛЕ — «что там» и следом «куда можно»."""
        _sc = getattr(self, "_scene", None)
        if _sc is None:
            from process.scene import Scene as _Scene
            _sc = self._scene = _Scene()
        _ang = fobj.angles()
        if _ang is not None and _ang[0] is not None:
            _fs_ang = (_sample_angles(np.asarray(self._depth_st_figsig, float), law, _thy, _thx)
                       if getattr(self, "_depth_st_figsig", None) is not None else None)
            _fg_ang = (_sample_angles(np.asarray(self._depth_st_fig, float), law, _thy, _thx,
                                      order=0)
                       if getattr(self, "_depth_st_fig", None) is not None else None)
            _sc.adopt(_ang[0], _ang[1]).feed_sampled(
                depth_f, noise=noise_f, noise_ch=noise_ch_f,
                fig=_fg_ang,
                fig_sigma=_fs_ang,
                tex_edge=getattr(self, "_tex_edge_ang", None),
                img=_img_field,
                travel=max(float(spd) * float(law["v_design"])
                           * float(rel_thick) * 0.18, 0.0),
                dt=float(rel_thick) * 0.18)
        self._last_field = fobj.build(depth_f, image=_img_field,
                                      speed_frac=spd,
                                      nav=float(nav), law=law,
                                      noise_px=noise_f, floor=_floor_f, z_meas=_z_h,
                                      churn=_res_f,
                                      dt_s=float(rel_thick) * 0.18, scene=_sc)
        return _sc

    def _recognise_step(self, frame, depth_now, expected, expected_conf):
        """ШАГ ТИКА: УЗНАТЬ, ЧТО ЭТО — перцептивный вход, которому уже всё подано готовым."""
        ahead = self.rt.what_is_ahead(steps=1)
        if ahead.get("expect"):
            expected, expected_conf = ahead["expect"], float(ahead.get("confidence") or 0.0)
        self.rt._ahead_expect = (ahead.get("expect"), float(ahead.get("confidence") or 0.0))
        res = self.rt.feed_visual_field(frame, n_fixations=self.n_fixations, earned=depth_now,
                                        expect=expected, mu=float(expected_conf),
                                        gaze=getattr(self, "_gaze", None),
                                        world_scene=getattr(self, "_scene", None),
                                        masks=getattr(self, "_last_masks", None))
        scene = res.get("scene", [])
        return scene, res

    def _motion_field_step(self, depth_law, lk, parvo, rel):
        """ШАГ ТИКА: ПОЛЕ ДВИЖЕНИЯ — «как течёт картинка», из чего потом читается чужое движение."""
        # ⊙ Значение по умолчанию — ПРОШЛОЕ надвигание: тонкий тик может не считать поле,
        looming = float(getattr(self, "_last_looming", 0.0))
        if not parvo:
            prev_any = getattr(self, "_prev_any_frame", None)
            if prev_any is not None and prev_any.shape == lk.shape:
                if depth_law is None:                           # bare mono frame = a real webcam, not a
                    try:                                        # car POV (drive declares its sensor contract);
                        self._sense_camera_presence(prev_any, lk)  # → «someone is here» (3rd presence channel)
                    except Exception:
                        swallowed()
            self._prev_any_frame = lk
            mfd = getattr(self, "_motion_field", None)
            if mfd is None:
                from process.motion_field import MotionField
                mfd = self._motion_field = MotionField(scale=4)
            _mo = mfd.feed(np.asarray(lk.grey, dtype=np.float32))
            if _mo is not None:
                self._motion_vxy = _mo          # ⊙окно: считывания берут СВЕЖУЮ, короткую задержку;
                _vx, _vy, _cf = _mo
                _b = max(4, min(_vx.shape) // 8)   # без краёв: свёртка там врёт по построению
                from process.motion_field import MotionField as _MF
                _sl = (slice(_b, -_b), slice(_b, -_b))
                _sc = 1.0 + _MF.expansion(_vx[_sl], _vy[_sl], _cf[_sl])
                looming = (_sc - 1.0) / rel      # расширение за интервал → темп за проектный тик
                if looming >= self.looming_threshold:
                    self.rt._appraise_and_apply(
                        min(1.0, 0.5 * looming / max(1e-6, self.looming_threshold)))
                self._last_looming = float(looming)
        return looming

    def _intake_frame_step(self, depth_law, dt, frame, frame_wide, parvo, wide_law):
        """ШАГ ТИКА: ПРИНЯТЬ КАДР — взгляд, закон источника и своё движение от ТЕЛА."""
        lk = _lk(frame)
        if lk.ndim >= 2:
            from adapters.phase_visual import set_retina
            set_retina(lk.shape[1])
        rel = float(np.clip((float(dt) if dt else 0.18) / 0.18, 0.25, 8.0))
        if not parvo:
            self._dt_rel = rel          # the thin/lockstep cadence owns the live-rate state; a parallel
            #                             parvo tick measures thick-to-thick via the accumulator below
            self._dt_thick_acc = float(getattr(self, "_dt_thick_acc", 0.0)) + (float(dt) if dt else 0.18)
        _bl = depth_law or getattr(self, "_depth_law", None) or {}
        g_lon = float(_bl.get("g_lon", 0.0))
        g_lat = float(_bl.get("g_lat", 0.0))
        self._v_body = max(0.0, float(getattr(self, "_v_body", 0.0))
                           + float(g_lon) * (float(dt) if dt else 0.18))
        _dt_b = float(dt) if dt else 0.18
        _w = _bl.get("yaw_rate")
        if _w is None:
            _w = (float(g_lat) / self._v_body) if self._v_body > 0.5 else 0.0
        self._yaw_body = float(_w) * _dt_b
        # ⊙ ТОЛСТОМУ ПОТРЕБИТЕЛЮ — ИНТЕГРАЛ, как и у измеренного: углы за тонкие тики складываются.
        self._yaw_acc = float(getattr(self, "_yaw_acc", 0.0)) + self._yaw_body
        self._ego_dx = (0.5 * float(np.shape(frame)[1]) / max(math.tan(math.radians(
            float((depth_law or getattr(self, "_depth_law", None))["fov_deg"])
        ) * 0.5), 1e-9)) * math.tan(self._yaw_acc) if abs(self._yaw_acc) < 1.2 else 0.0
        if frame_wide is not None:
            self._frame_wide = frame_wide
        if wide_law is not None:
            self._wide_law = wide_law
        if depth_law is not None:                            # the source's sensor contract
            self._depth_law = depth_law
            from adapters.phase_visual import set_optics
            set_optics(fov_deg=depth_law.get("fov_deg"), eye_h=depth_law.get("eye_h"),
                       baseline=depth_law.get("baseline"),
                       horizon_frac=depth_law.get("horizon_frac"))
        # ⇒ дальность у субстрата ровно одна — заработанная парой (`_earn_depth_step`), и если пары
        return _dt_b, lk, rel

    def _world_step(self, depth_now, dx, dy, frame, lk, nav, rel_thick, semantic):
        """ШАГ ТИКА: ПОСТРОИТЬ МИР — сцена, поле и предметы на углах сетчатки."""
        if depth_now is not None:
            try:
                from adapters.phase_visual import look as _fieldz
                from process.eye_field import EyeField
                _fs = np.shape(lk.field)[:2]            # опорная сетка ЭТОГО кадра
                # ⚠ близость — МАКСИМУМОМ, не средним; ⊕ УВЕРЕННОСТЬ той же победившей клетки
                depth_f = None
                noise_f = getattr(self, "_depth_noise", None)
                if noise_f is None:
                    noise_f = phase_noise_px()
                _k = float(_fs[1]) / max(np.shape(depth_now)[1], 1)
                dxf, dyf = float(dx) * _k, float(dy) * _k
                # the sensor's declared nearness law (rectification-grade): the sim world hands its
                law = getattr(self, "_depth_law", None) or {"fov_deg": 90.0, "v_design": 1.0}
                _shp = np.shape(lk.src)[:2]
                _fovea_deg = fovea_deg(law, _shp)
                law = dict(law)
                # ⊙ ОДНО поле на все тики — оно несёт краткую пространственную память; заводится
                fobj = getattr(self, "_field_obj", None)
                if fobj is None:
                    fobj = self._field_obj = EyeField()
                (_img_field, _floor_ang, _thy, _thx, law, dxf, dyf,
                 depth_f, noise_f, noise_ch_f) = self._declare_retina_step(
                    lk, fobj, law, dxf, dyf, _fovea_deg, _fs, depth_f, noise_f,
                    src=(depth_now, getattr(self, "_depth_noise", None)))
                _vb_h = float(getattr(self, "_v_body", 0.0)) / max(float(law["eye_h"]), 1e-6)
                spd = float(max(0.05, _vb_h / max(float(law["v_design"]), 1e-6)))
                _floor_f = (_floor_ang if _floor_ang is not None
                            else _floor_q_rows(depth_f.shape[0], depth_f.shape[1], law))
                # ⊙ `figure` на сетке поля считается ЗДЕСЬ ОДИН РАЗ и читается обоими потребителями:
                _res_f = self._foreign_motion_step(law, _thy, _thx, np.shape(frame)[:2])
                self._texture_boundary_step(law, _thy, _thx, lk.src)
                sem_for_field = (_block_max(semantic, depth_f.shape)
                                 if semantic is not None else None)
                if semantic is not None:
                    self._learned_sem.observe(frame, semantic)
                learned = self._learned_sem.predict(frame, depth_f.shape)
                mat = self._learned_sem.maturity
                self._sem_teacher_w = round(1.0 - mat, 2)
                if learned is not None and mat >= 0.5 and self._use_learned_sem:
                    sem_for_field = learned
                vd = None
                from process.affordance_field import BIG as _BIGv, X_MAX as _XMv, Z_MAX as _ZMv
                from process.voxel_field import VoxelField as _VF
                vd = getattr(self, "_voxel_drive", None)
                if vd is None:
                    vd = self._voxel_drive = _VF(
                        ((-_XMv, _XMv), (-1.5, 1.5), (0.5, _ZMv), 0.5))
                h_d, w_d = depth_f.shape[0], depth_f.shape[1]
                v_design = float(law["v_design"])
                self._vox_warp = (spd * v_design * float(rel_thick) * 0.18,
                                  2.0 * float(dxf) / max(w_d, 1))  # yaw = dx/f (fov-90 pinhole)
                vd.warp(*self._vox_warp)
                t_map = np.clip(np.asarray(depth_f, float)
                                / (float(np.max(depth_f)) + 1e-9), 1e-3, 1.0)
                z_map = np.where(t_map >= 0.995, np.nan, (1.0 - t_map) * _ZMv)
                near_thr = vd.z0 + 0.04 * (vd.z1 - vd.z0)
                bf = getattr(self, "_vox_body_freq", None)
                if bf is None or bf.shape != z_map.shape:
                    bf = self._vox_body_freq = np.zeros_like(z_map)
                lower = np.zeros_like(z_map, bool)
                lower[z_map.shape[0] // 2:, :] = True
                bf += 0.02 * (((np.nan_to_num(z_map, nan=0.0) < near_thr) & lower)
                              .astype(float) - bf)
                z_map = np.where(bf > 0.3, np.nan, z_map)
                vd.ingest(z_map, f=w_d / 2.0, cx=w_d / 2.0, cy=h_d / 2.0, baseline=_BIGv)
                # the drive depth VIEWER (/api/sim/drive/depth.jpg): what the depth eye
                import time as _t
                if _t.time() - getattr(self, "_depth_jpg_t", 0.0) > 0.5:
                    self._depth_jpg_t = _t.time()
                    try:
                        import cv2 as _cv2
                    except ImportError:
                        _cv2 = None          # ⊙молчит: вьюера нет — рисовать не на чем
                    if _cv2 is not None:
                        # ⊙ «не знаю» рисуется ЧЁРНЫМ: с приходом периферии карта законно
                        _d8 = np.clip(np.nan_to_num(t_map, nan=0.0) * 255, 0, 255).astype(np.uint8)
                        _ok, _buf = _cv2.imencode(".jpg", _cv2.applyColorMap(
                            np.kron(_d8, np.ones((2, 2), np.uint8)), _cv2.COLORMAP_TURBO))
                        if _ok:
                            self._depth_jpg = _buf.tobytes()

                from process.affordance_field import Z_MAX as _ZMH
                with np.errstate(divide="ignore", invalid="ignore"):
                    _z_h = 1.0 / np.where(np.asarray(depth_f, float) > 0.0, depth_f, np.nan)
                _z_h = np.clip(np.where(np.isfinite(depth_f) & (np.asarray(depth_f, float) <= 0.0),
                                        float(_ZMH), _z_h), 0.0, float(_ZMH))
                _sc = self._scene_and_field_step(
                    fobj, law, depth_f, noise_f, noise_ch_f, _floor_ang, _floor_f,
                    _img_field, _thy, _thx, _res_f, _z_h, spd, nav, rel_thick)
                _NXf = (self._last_field.state.shape[1]
                        if getattr(self._last_field, "state", None) is not None else 64)
                # the eye rests on the HELD intention — stable, not rebuilt per tick
                _tr = (getattr(self._last_field, "intent", None)
                       or self._last_field.trajectory(max_time_s=3.0))
                _aim_col, _aim_row = 0.5 * _NXf, 0
                if len(_tr) >= 4:
                    _ta = float(getattr(self.rt, "_tau_act", 0.0) or 0.0)
                    _i1 = self._last_field.time_index(_tr, max(3.0 * _ta, 0.6))
                    _i0 = self._last_field.time_index(
                        _tr, float(getattr(self.rt, "_tau_act", 0.0)))
                    # ⊙ План приходит в ФИЗИЧЕСКИХ `(z, x)`, а взгляду нужен СТОЛБЕЦ кадра —
                    _pt = _tr[max(_i1, min(_i0 + 1, len(_tr) - 1))]
                    _cl = self._last_field.cells([_pt])
                    if _cl:
                        _aim_row, _aim_col = float(_cl[0][0]), float(_cl[0][1])
                _lt_y = _thy[int(np.clip(_aim_row, 0, len(_thy) - 1))] if len(_thy) else 0.0
                _lt_x = _thx[int(np.clip(_aim_col, 0, len(_thx) - 1))] if len(_thx) else 0.0
                self._look_target = _frac_from_angle(law, np.shape(frame)[:2], _lt_y, _lt_x)
                pr = float(max(self._last_field.pressure, self._last_field.squeeze))
                self.rt._feel("pressure", pr)
            except Exception as e:
                import traceback as _tb
                self._field_err = f"{type(e).__name__}: {e} | " + " ← ".join(
                    f"{_f.name}:{_f.lineno}" for _f in reversed(_tb.extract_tb(e.__traceback__)[-3:]))
        else:
            self._last_field = None
            self._field_obj = None

    def feed_frame(self, frame, frame_right=None, semantic=None, nav: float = 0.0,
                   depth_law=None, dt: float = 0.18, thin: bool = False, parvo: bool = False,
                   frame_wide=None, wide_law=None) -> dict:
        """One stream tick — perceive a frame (saccade + recognise + loop), then judge it against the
        TEMPORAL prediction. The cross-frame followed_by lives HERE, not in feed_image: предсказали
        следующий фокус → увидели → ошибка. A focus the wave didn't expect (cut, cyclist) spikes
        prediction error and an NE jolt, so the loud new thing steals focus. Returns the per-frame
        trace {scene, focus, prediction_error}.

        thin=True — the FAST steering tick (мозжечок, «три волны» fast layer): only what the wheel
        consumes runs — looming + gaze selection (priority×band×pursuit → fovea, nearness off the HELD
        depth) — ~20-35ms instead of ~110-135. Everything else (zoom/speed, the compensated window,
        segmentation, tracking, recognition, belief, parvo) is THICK-only and its latest values HOLD
        between thick ticks; thick rates are measured thick-to-thick over the ACCUMULATED interval.

        parvo=True — the same full perception running on a WORKER thread BESIDE the thin ticks (the
        magno/parvo split is parallel in a brain too). The magno channel belongs to thin: no looming,
        no gaze write (the tracker consumes a SNAPSHOT of the thin-owned gaze), no live-depth blanking
        — the parvo tick computes and then PUBLISHES held state (field, tracker, concepts, windows) by
        plain assignment. thin=False, parvo=False = the synchronous lockstep tick, byte-for-byte the
        probe harness's behaviour."""
        _dt_b, lk, rel = self._intake_frame_step(
            depth_law, dt, frame, frame_wide, parvo, wide_law)
        looming = self._motion_field_step(depth_law, lk, parvo, rel)
        if thin:
            _sc_t = getattr(self, "_scene", None)
            if _sc_t is not None and getattr(_sc_t, "z", None) is not None:
                _eh_t = float((depth_law or getattr(self, "_depth_law", None))["eye_h"])
                _v_h = float(getattr(self, "_v_body", 0.0)) / max(_eh_t, 1e-6)
                _sc_t.carry(max(_v_h * float(dt or 0.06), 0.0))
        if thin:
            self._select_gaze(lk, full=False)          # fovea + pursuit + nearness (held depth) → the wheel
            return {"thin": True, "looming": round(float(looming), 2),
                    "n_objects": self._tracker.n_objects}
        rel_thick = float(np.clip(float(getattr(self, "_dt_thick_acc", 0.0)) / 0.18, 0.25, 8.0))
        # ⊙ И доказательство есть не только чтением: мёртвый вызов шёл как `carry(travel, dt=dt)`, а
        self._dt_thick_acc = 0.0
        self._earn_depth_step(lk, frame_right, depth_law, rel_thick, _dt_b, parvo)
        depth_now = getattr(self, "_depth_map", None)
        prev = getattr(self, "_prev_frame", None)
        dx, dy, scale = self._own_motion_step(frame, depth_law, rel_thick, depth_now,
                                              _dt_b)
        # ⊙ СВОЯ СКОРОСТЬ — ОТ ТЕЛА (`_v_body`, интеграл продольного ускорения), а не из картинки:
        _law = getattr(self, "_depth_law", None) or {}
        _vb = float(getattr(self, "_v_body", 0.0)) / max(float(_law["eye_h"]), 1e-6)
        # ⊙окно: `_pace_raw` — темп ДО сглаживания, читают `drive_reference_probe` и
        self._pace_raw = self._pace_abs = float(
            _vb / max(float(_law["v_design"]), 1e-6))
        self.rt.hear_self_motion(float(np.clip(self._pace_abs, 0.05, 1.0)))
        self._ego_pub = (int(getattr(self, "_ego_pub", (0, 0.0))[0]) + 1,
                         float(dx), float(dy), float(scale))
        self._push_frame(lk, dx, dy, scale)               # accrue the compensated window (RAW inter-frame
        if prev is not None and prev.shape == lk.shape:
            h, w = lk.shape[:2]
            self.rt._spatial.shift(np.array([dx / w, dy / h]))
        self._prev_frame = lk
        self._world_step(depth_now, dx, dy, frame, lk, nav, rel_thick, semantic)
        object_id, object_new = None, False
        # parvo consumes the thin-owned gaze as a snapshot (never moves the fovea from the worker);
        gaze = getattr(self, "_gaze", None) if parvo else None
        object_id, object_new = self._track_object(lk, gaze=gaze)
        if object_new and object_id is not None and object_id > 0:   # a new object (not the first seen)
            self.rt._appraise_and_apply(0.0, novelty=1.0)
        expected, expected_conf = (self.rt.vision_concepts.next_after(self._prev_parvo)
                                   if self._prev_parvo else (None, 0.0))   # what I expect to see next
        scene, res = self._recognise_step(frame, depth_now, expected, expected_conf)
        focus = self._focus(res.get("fixations", []), expected)   # MAGNO — loudest wave (recognition + PE boost)
        # PARVO integration window — узнавание накапливается за окно (~200ms), осознание устойчиво и
        self._window.append(focus)
        self._window = self._window[-self.parvo_window:]
        voted = [w for w in self._window if w]
        parvo = max(set(voted), key=voted.count) if voted else None
        # MAGNO startle — the fast focus diverged from the slow parvo awareness («вижу новое, ещё не
        magno_startle = 1.0 if (focus and parvo and focus != parvo) else 0.0
        if self._prev_parvo and parvo and self._prev_parvo != parvo:
            self.rt.vision_concepts.learn_transition(self._prev_parvo, parvo)
        prediction_error = 0.0
        if expected and parvo and parvo != expected:
            prediction_error = float(expected_conf)
            try:
                self.rt._appraise_and_apply(min(1.0, float(expected_conf)))
            except Exception:
                swallowed()
        self._prev_parvo = parvo or self._prev_parvo
        if depth_law is not None:                    # a driven POV declares its sensor contract — I am moving
            _resid = max(float(prediction_error),
                         min(1.0, float(looming) / max(1e-6, float(self.looming_threshold))))
            self.rt._relay_attend("visual", _resid)
        predicted_next, predicted_conf = (
            self.rt.vision_concepts.next_after(parvo) if parvo else (None, 0.0))
        self.rt._relay_expected_visual = float(predicted_conf or 0.0)   # top-down: is the next view confidently expected?
        return {"scene": scene, "focus": focus, "parvo": parvo,
                "field_err": getattr(self, "_field_err", None),
                "spatial": res.get("spatial", []),   # «что где» — objects' layout, read from the grid field
                "magno_startle": magno_startle, "prediction_error": prediction_error,
                "looming": round(float(looming), 2),
                "object_id": object_id, "object_new": bool(object_new),
                "n_objects": self._tracker.n_objects,
                "predicted_next": predicted_next,
                "predicted_conf": round(float(predicted_conf), 3),
                # the two «учитель отмирает» maturation curves (weight to S1) — the field's semantic
                "sem_teacher_w": float(getattr(self, "_sem_teacher_w", 1.0)),
                "shape_teacher_w": float(getattr(self, "_shape_teacher_w", 1.0)),
                "motion_coherence": self._coherence_summary(),   # MT согласованность движения — есть ли форма
                "fixations": res.get("fixations", [])}

    def _coherence_summary(self) -> dict:
        """Compact trace read of the motion-coherence layer: is a motion-defined figure present (a
        shape that moves TOGETHER where energy sees only flicker), and its area fraction. The full
        map is served for preview via `coherence_preview()`; the trace carries only this summary."""
        coh = getattr(self, "_coherence_map", None)
        if coh is None:
            return {"present": False}
        movers = _mask_components(coh, thr_k=0.5)
        frac = float(sum(int(m.sum()) for m in movers) / coh.size) if movers else 0.0
        return {"present": bool(movers) and frac > 0.02, "figure_frac": round(frac, 3)}

    def coherence_preview(self):
        """The motion-coherence layer as a uint8 map (drive preview / reading input) — bright where
        motion is spatially AGREED (a motion-defined form), dark on incoherent flicker. None until
        a window exists."""
        coh = getattr(self, "_coherence_map", None)
        if coh is None:
            return None
        return (np.clip(coh, 0.0, 1.0) * 255).astype(np.uint8)


    def feed(self, frames: Iterable) -> list:
        """Run the whole stream; returns the per-frame trace (focus, prediction_error). The
        substrate LIVES the video — узнаёт знакомое, прогноз сходится на предсказуемом, рвётся и
        смещает фокус на неожиданном. The trace is what a demo plots (PE + focus over time)."""
        return [{"t": i, **self.feed_frame(fr)} for i, fr in enumerate(frames)]
