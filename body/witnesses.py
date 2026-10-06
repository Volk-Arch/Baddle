"""СВИДЕТЕЛИ БЛИЖНЕГО, без метров: ДВА ГЛАЗА (диспаритет) и ХОД (набегание) сверх узора земли судят, насколько луч ближе
земли (`nearer`), каждый в своей точности (`Precision`); края на земле — вещь из ориентированной энергии (`ground_lines`).
Чтения клеток — на устройстве, в записи шага поля (`cells_t`; MST и теменная кора читают карту, не выгружают её); держит их и
читает путь `body.path`.
"""
from __future__ import annotations

import numpy as np

from house.device import torch_device
from house.laws import HALF_SATURATED, TWO_PI


class Precision:
    """ТОЧНОСТЬ СВИДЕТЕЛЯ по кольцам сетчатки (клетки кольца — одного размера) — 1.4826·MAD земли от узора в единице канала,
    прожитая, пока мир течёт, за окно тела; ∞ — не прожита (свидетель молчит)."""

    def __init__(self, rings: int):
        from house.laws import BODY_WINDOW_S, Lived
        self._h = [Lived(BODY_WINDOW_S) for _ in range(int(rings))]

    def __len__(self) -> int:
        return len(self._h)

    def live(self, ring_spread, at: float) -> None:
        """Разброс земли шага по кольцам (`cells_t`; nan — не было) — в историю кольца."""
        for h, v in zip(self._h, ring_spread):
            if np.isfinite(v):
                h.add(float(v), at)

    def of(self) -> np.ndarray:
        c = [h.center() for h in self._h]
        return np.array([np.inf if v is None else v for v in c])

    def to_list(self) -> list:
        return [h.to_list() for h in self._h]

    def restore(self, rings) -> None:
        for h, r in zip(self._h, rings):
            h.restore(r)


def lived(source, rings: int) -> dict:
    """Свидетели пути камеры `source`: точности хода и глаз ⊕ узор пары."""
    from house.laws import BODY_WINDOW_S, Lived
    return {"source": source, "flow": Precision(rings), "eyes": Precision(rings), "D": Lived(BODY_WINDOW_S)}


# ── чтения клеток на устройстве
def _neighbours(m):
    """Соседи клеток (кольца × спицы, спицы замкнуты)."""
    torch, _dev = torch_device()
    z = torch.zeros_like(m[:1])
    return (torch.roll(m, 1, dims=1) | torch.roll(m, -1, dims=1) | torch.cat((z, m[:-1]), dim=0) | torch.cat((m[1:], z), dim=0))


def _around(m):
    """Клетки ⊕ их соседи."""
    return m | _neighbours(m)


def _ring_spread(r, m):
    """По кольцам: 1.4826·медиана |r| клеток `m` (nan — нет)."""
    torch, _dev = torch_device()
    v = torch.where(m, r.abs(), torch.full_like(r, float("nan")))
    return 1.4826 * torch.nanquantile(v, 0.5, dim=1)


def _wmedian(v, a, m):
    """Медиана `v` по весам `a` среди `m` (плоско): первая с накопленным весом ≥ ½."""
    torch, _dev = torch_device()
    vv = torch.where(m, v, torch.full_like(v, float("inf"))).reshape(-1)
    aa = torch.where(m, a, torch.zeros_like(a)).reshape(-1)
    o = torch.argsort(vv)
    c = torch.cumsum(aa[o], dim=0)
    i = torch.clamp(torch.searchsorted(c, (0.5 * c[-1]).reshape(1)), max=vv.numel() - 1)
    return vv[o][i][0]


def ground_of(gam, v, m, least: int, area):
    """УЗОР ЗЕМЛИ `V` в канале `v` (земля — `V·sin γ`, γ — ниже горизонта): медиана `v / sin γ` любого знака по телесному углу
    (`area`: доля мира, не счёт клеток); мир течёт (|медиана| > двух ошибок `√(π/2)·разброс/√n`) — едущее с телом (< ½
    медианы) уходит, медиана читается снова. → (V, прочтён ли — клеток ≥ `least`)."""
    torch, _dev = torch_device()
    cand = m & (gam > 0.0)
    sg = torch.where(cand, torch.sin(gam), torch.ones_like(gam))
    r = torch.where(cand, v / sg, torch.zeros_like(v))
    a = area.expand_as(gam).to(r.dtype)
    g = _wmedian(r, a, cand)
    mad = _wmedian((r - g).abs(), a, cand)
    ac = torch.where(cand, a, torch.zeros_like(a))
    wide = g.abs() > 2.0 * np.sqrt(0.5 * np.pi) * 1.4826 * mad * torch.sqrt((ac * ac).sum()) / torch.clamp(ac.sum(), min=1e-12)
    g2 = _wmedian(r, a, cand & (r * torch.sign(g) >= HALF_SATURATED * g.abs()))
    return torch.where(wide, g2, g), cand.sum() >= least


def nearer(ed, sd, eq, sq):
    """НАСКОЛЬКО ЛУЧ БЛИЖЕ ЗЕМЛИ, 1/высота глаза (`1/R − sin γ`, у земли 0): глаза `ed` (в мере узора пары) и ход `eq` (в мере
    хода), nan — не читает; точности `sd`, `sq` (∞ — не прожита). Судят глаза, ход обязан согласиться в меру точностей; чтение
    взвешено точностями. → (чтение, точность, судится ли)."""
    torch, _dev = torch_device()
    eyes = torch.isfinite(ed) & torch.isfinite(sd)
    flow = eyes & torch.isfinite(eq) & torch.isfinite(sq)
    wd = torch.where(eyes, 1.0 / (sd * sd), torch.zeros_like(ed))
    wq = torch.where(flow, 1.0 / (sq * sq), torch.zeros_like(ed))
    one = torch.where(eyes, wd + wq, torch.ones_like(ed))
    eps = (torch.nan_to_num(ed) * wd + torch.nan_to_num(eq) * wq) / one
    agree = ~flow | ((torch.nan_to_num(ed) - torch.nan_to_num(eq)).abs() <= 2.0 * torch.sqrt(sd * sd + sq * sq))
    return eps, 1.0 / torch.sqrt(one), eyes & agree


def ground_lines(fz, flum, fseen, fine, fx, fy, stood):
    """КРАЯ НА ЗЕМЛЕ — граница сред, видна линией: мелкие клетки под горизонтом с ориентированной энергией (`|Σ E_θ·e^{2iθ}|`
    ≥ ½ 99-го перцентиля), вещь — соседи по оси той же оси, не под стоящим. Чтения (свидетелей добавит `cells_t`): светлота /
    медиана земли · энергия / сильнейшие · вдоль потока · различие сторон · светлее сторон. → (край ли, вправо · ниже фокуса,
    рад; чтения)."""
    torch, _dev = torch_device()
    th = torch.arange(fz.shape[-1], device=fz.device, dtype=torch.float64) * (np.pi / fz.shape[-1])
    en = (fz.real * fz.real + fz.imag * fz.imag).double()
    c, s = (en * torch.cos(2.0 * th)).sum(dim=2), (en * torch.sin(2.0 * th)).sum(dim=2)
    px, py = fine.px64, fine.py64
    n, ns = px.shape
    x, b = px - fx, fy - py
    keep = fseen & (b > 0.0) & ~_around(stood).reshape(-1)[fine.parent]
    e, phi = torch.hypot(c, s), 0.5 * torch.atan2(s, c)
    top = torch.nanquantile(torch.where(keep, e, torch.full_like(e, float("nan"))).reshape(-1), 0.99)
    line = keep & (e >= HALF_SATURATED * top)
    w = fine.width64[:, None]
    ax, ay = torch.sin(phi) * w, torch.cos(phi) * w
    edge = fine.edge64

    def cell(qx, qy):
        r = torch.searchsorted(edge, torch.hypot(qx, qy).contiguous(), right=True) - 1
        k = torch.remainder(torch.round(torch.remainder(torch.atan2(qy, qx), TWO_PI) * (ns / TWO_PI)).long(), ns)
        inside = (r >= 0) & (r < n)
        return torch.where(inside, r, torch.zeros_like(r)), k, inside
    whole = line.clone()
    for sgn in (1.0, -1.0):
        r, k, inside = cell(px + sgn * ax, py + sgn * ay)
        whole = whole & inside & line[r, k] & (torch.cos(2.0 * (phi - phi[r, k])) >= np.sqrt(HALF_SATURATED))
    lum = flum.double()
    sides = []
    for sgn in (1.0, -1.0):                                   # две стороны поперёк оси, на ширину кольца
        r, k, inside = cell(px + sgn * ay, py - sgn * ax)
        sides.append(torch.where(inside, lum[r, k], lum))
    both = 0.5 * (sides[0] + sides[1])
    med = torch.nanquantile(torch.where(keep & ~line, lum, torch.full_like(lum, float("nan"))).reshape(-1), 0.5)
    axis = torch.atan2(torch.cos(phi), torch.sin(phi))                    # ось линии на сетчатке
    flow = torch.atan2(py - fy, px - fx)                                  # от фокуса расширения
    readings = torch.stack([lum / med, e / top, torch.cos(2.0 * (axis - flow)),
                            (sides[0] - sides[1]).abs() / torch.clamp(sides[0] + sides[1], min=1e-9),
                            (lum - both) / torch.clamp(both, min=1e-9)], dim=-1)
    return whole, x, b, torch.nan_to_num(readings)


def cells_t(c, fine, q, mu, seen, disp, fuse, stood, fz, flum, fseen, foe, a, R: int):
    """ВСЁ, ЧТО ПУТЬ ЧИТАЕТ ИЗ КЛЕТОК ВЗГЛЯДА. `q` — доля пути до содержимого за шаг, `mu` — необъяснённое, `foe` — фокус
    расширения, `stood` — стоявшее прошлым шагом, уже перенесённое ходом; `a`: ход за шаг G (система хода) · шаг, с · узор пары
    D (0 — не прожит) · полуширина тела · поворот за шаг · горизонт · пара? · фовея · точности хода (R) и глаз (R). Судит
    объяснённое своим ходом (`mu` < ½); земля — что не стоит; ход — `q − G·sin γ` где у клетки рычаг (фокус дальше её ширины),
    глаза — `disp − D·sin γ` где слияние ≥ ½; стоит ниже горизонта ближе земли сверх двух точностей, не одной клеткой (свежее —
    стояло и прошлым шагом); призрак — по одному свидетелю вне фовеи, у пути; горизонт — верхний дециль дали краёв."""
    torch, _dev = torch_device()
    from body.path import FULL_LOCK, LANE_HALF
    G, step_s, D, half, turn, reach, paired, thf = (a[i] for i in range(8))
    sq_r, sd_r = a[8:8 + R], a[8 + R:8 + 2 * R]
    fx, fy = foe[0], foe[1]
    x, gam = c.px64 - fx, fy - c.py64
    sg = torch.sin(gam)
    nan = torch.full_like(x, float("nan"))
    known = seen & (mu < HALF_SATURATED)
    moves = known & torch.isfinite(q) & (torch.hypot(x, gam) >= c.width64[:, None])
    ground = (gam > 0.0) & ~stood
    flows = G > 0.0
    Gs = torch.where(flows, G, torch.ones_like(G))
    xq = torch.where(moves, q - G * sg, nan)
    eq = torch.where(flows, xq / Gs, nan)
    sq = torch.where(flows, sq_r / Gs, torch.full_like(sq_r, float("inf")))[:, None]
    flow_spread = torch.where(flows, _ring_spread(xq, moves & ground), torch.full_like(sq_r, float("nan")))
    fused = known & (fuse >= HALF_SATURATED) & torch.isfinite(disp) & (paired > 0.5)
    d0 = torch.nan_to_num(disp)
    seen_d, d_ok = ground_of(gam, d0, fused & ground, x.shape[1], c.area64[:, None])
    eyes_on = D > 0.0
    Ds = torch.where(eyes_on, D, torch.ones_like(D))
    xd = torch.where(fused & eyes_on, d0 - D * sg, nan)
    ed = xd / Ds
    sd = torch.where(eyes_on, sd_r / Ds, torch.full_like(sd_r, float("inf")))[:, None]
    eyes_spread = torch.where(flows & eyes_on, _ring_spread(xd, fused & ground), torch.full_like(sd_r, float("nan")))
    eps, sig, judged = nearer(ed, sd.expand_as(ed), eq, sq.expand_as(eq))
    stand = judged & (gam > 0.0) & (eps > 2.0 * sig)
    stand = stand & _neighbours(stand)
    fresh = stand & _around(stood)
    rc = 1.0 / torch.clamp(eps + sg, min=1e-9)
    points = torch.stack([rc * torch.cos(x), rc * torch.sin(x), rc * torch.sin(gam)], dim=-1)
    ahead = fresh & ((x.abs() < torch.atan(half / rc)) & torch.isfinite(q))
    loom = torch.nanquantile(torch.where(ahead, q, nan).reshape(-1), 0.5)
    am = c.area64[:, None] * moves
    scene = torch.where(am.sum() > 0.0, (am * torch.clamp(torch.nan_to_num(q), min=0.0)).sum() / torch.clamp(am.sum(), min=1e-12),
                        torch.full_like(G, float("nan"))) / step_s
    eyes = torch.isfinite(ed) & torch.isfinite(sd)
    saw_ground = (eyes & (ed <= sd)) | (~eyes & torch.isfinite(eq) & torch.isfinite(sq) & (eq <= sq))
    e = torch.where(torch.isfinite(eq) & torch.isfinite(sq) & (eq > 2.0 * sq), eq, nan)
    e = torch.where(torch.isfinite(ed) & torch.isfinite(sd) & (ed > 2.0 * sd), ed, e)
    cand = torch.isfinite(e) & (gam > 0.0) & ~stand & (torch.hypot(c.px64, c.py64) > thf)
    Rg = torch.where(cand, 1.0 / torch.clamp(torch.nan_to_num(e) + sg, min=1e-6), torch.zeros_like(e))
    k = torch.where(flows, torch.clamp(turn / Gs, -FULL_LOCK, FULL_LOCK), torch.zeros_like(G))
    gf, gs = Rg * torch.cos(x), Rg * torch.sin(x)
    ghost = cand & (gf > 0.0) & ((gs - 0.5 * k * gf * gf).abs() < LANE_HALF + half) & (Rg < reach)
    whole, lx, lb, lr = ground_lines(fz, flum, fseen, fine, fx, fy, stood)
    par = fine.parent

    def witness(v, s):
        """Свидетель крупной клетки под линией в его точности; нет — 0."""
        vv = v.reshape(-1)[par]
        pp = s.expand_as(v).reshape(-1)[par]
        return torch.nan_to_num(vv / torch.where(pp > 0.0, pp, torch.full_like(pp, float("nan"))))
    readings = torch.cat([lr[..., :3], witness(ed, sd)[..., None], witness(eq, sq)[..., None], lr[..., 3:]], dim=-1)
    lb_reach = torch.nanquantile(torch.where(whole, 1.0 / torch.tan(torch.clamp(lb, min=1e-6)),
                                             torch.full_like(lb, float("nan"))).reshape(-1), 0.9)
    return {"stand": stand, "fresh": fresh, "points": points, "saw_ground": saw_ground, "ghost": ghost,
            "loom": loom, "anyq": torch.isfinite(q).any(), "scene": scene, "flow_spread": flow_spread,
            "eyes_spread": eyes_spread, "D": seen_d, "D_ok": d_ok & flows,
            "lines": torch.cat([whole[..., None].double(), lx[..., None], lb[..., None], readings, par[..., None].double()],
                               dim=-1),
            "reach": lb_reach}
