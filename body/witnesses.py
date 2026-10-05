"""Свидетели ближнего — что взгляд говорит пространству тела, без метров: ДВА ГЛАЗА (диспаритет сверх узора земли) и ХОД
(набегание сверх узора земли) судят, насколько содержимое луча ближе земли на своём месте (`nearer`), каждый в своей точности,
прожитой по кольцам сетчатки (`Precision`); узор земли — медианой по клеткам под горизонтом (`ground_of`). Стоит то, что ближе
земли сверх двух точностей и держится как вещь; края на земле — ориентированная энергия мелких клеток, вещь, а не клетка
(`ground_lines`). Всё это — чтения КЛЕТОК, и они живут там же, где клетки, на устройстве, в той же записи, что шаг поля
(`cells_t`; MST и теменная кора читают карту, а не выгружают её): наружу едут стоящее, края и остатки земли по кольцам. Держит
прочтённое и читает путь — конус тела (`body.path`).
"""
from __future__ import annotations

import numpy as np

from house.device import torch_device
from house.laws import HALF_SATURATED, TWO_PI


class Precision:
    """ТОЧНОСТЬ СВИДЕТЕЛЯ — как далеко земля ложится от своего узора в каждом кольце сетчатки (клетки кольца — одного размера:
    у фовеи точность своя, у края поля своя; мерено 09-29: остаток диспаритета земли — 5…7% ширины клетки во всех кольцах, у
    фовеи сверх того — неровность дороги и кивок кузова; набегания — 0.005 доли пути за шаг и больше на ходу); прожита, пока
    мир течёт, за минуты тела (фовея, долго смотрящая на вещь, свою точность не теряет). → разброс кольца (1.4826·MAD) в
    единице канала; ∞ — кольцо не прожито (свидетель там молчит)."""

    def __init__(self, rings: int):
        from house.laws import BODY_WINDOW_S, Lived
        self._h = [Lived(BODY_WINDOW_S) for _ in range(int(rings))]

    def __len__(self) -> int:
        return len(self._h)

    def live(self, ring_spread, at: float) -> None:
        """Разброс земли этого шага по кольцам (`ring_spread` — 1.4826·медиана |остатка| клеток земли кольца, прочтённая на
        устройстве, `cells_t`; nan — земли в кольце не было) — в историю своего кольца."""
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
    """Свидетели пути, прожитые на камере `source` (`Sight.source`): точность хода и глаз по кольцам ⊕ узор земли пары."""
    from house.laws import BODY_WINDOW_S, Lived
    return {"source": source, "flow": Precision(rings), "eyes": Precision(rings), "D": Lived(BODY_WINDOW_S)}


# ── чтения клеток на устройстве ──────────────────────────────────────────────────────────────────────────────────────────
def _neighbours(m):
    """Соседи клеток сетчатки (кольца × спицы) — по кольцу и по спице (спицы замкнуты), без самих клеток."""
    torch, _dev = torch_device()
    z = torch.zeros_like(m[:1])
    return (torch.roll(m, 1, dims=1) | torch.roll(m, -1, dims=1) | torch.cat((z, m[:-1]), dim=0) | torch.cat((m[1:], z), dim=0))


def _around(m):
    """Клетки сетчатки ⊕ их соседи."""
    return m | _neighbours(m)


def _ring_spread(r, m):
    """По кольцам: 1.4826·медиана |r| клеток `m` (nan — клеток нет)."""
    torch, _dev = torch_device()
    v = torch.where(m, r.abs(), torch.full_like(r, float("nan")))
    return 1.4826 * torch.nanquantile(v, 0.5, dim=1)


def _wmedian(v, a, m):
    """Медиана `v` по весам `a` среди `m` (плоско): первая, у которой накопленный вес — не меньше половины."""
    torch, _dev = torch_device()
    vv = torch.where(m, v, torch.full_like(v, float("inf"))).reshape(-1)
    aa = torch.where(m, a, torch.zeros_like(a)).reshape(-1)
    o = torch.argsort(vv)
    c = torch.cumsum(aa[o], dim=0)
    i = torch.clamp(torch.searchsorted(c, (0.5 * c[-1]).reshape(1)), max=vv.numel() - 1)
    return vv[o][i][0]


def ground_of(gam, v, m, least: int, area):
    """УЗОР ЗЕМЛИ в канале `v`: земля лежит по `V·sin γ` (γ — ниже горизонта), и клетка `m` под горизонтом читает V как
    `v / sin γ`, КАКОГО УГОДНО ЗНАКА; медиана — по телесному углу (`area`: доля мира, не счёт клеток — у взгляда на вещь впереди
    мелкие клетки фовеи лежат на ней, а не на земле). Мир течёт (медиана дальше от нуля, чем две её ошибки,
    `√(π/2)·разброс/√n`) — то, что едет с телом (свой капот), земли не несёт: чтения ближе к нулю, чем половина медианы, уходят,
    и медиана читается снова. → (V, прочтён ли — клеток не меньше `least`)."""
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
    """НАСКОЛЬКО СОДЕРЖИМОЕ ЛУЧА БЛИЖЕ ЗЕМЛИ НА СВОЁМ МЕСТЕ — одно чтение двух свидетелей, 1/высота глаза (`1/R − sin γ`, у
    земли ноль): ДВА ГЛАЗА — диспаритет сверх узора земли в мере её узора (`ed`), ХОД — набегание сверх узора в мере хода
    (`eq`); у каждого — точность его кольца (`sd`, `sq`; ∞ — не прожита); nan — свидетель клетку не читает. СУДЯТ ГЛАЗА:
    клетка судится там, где они её видят и их точность прожита. Где читает и ход, свидетели обязаны согласиться в меру своих
    точностей (не согласны — один ошибся: ложное слияние на повторе узора, ложный ход), и чтение — их среднее, взвешенное
    точностями. → (чтение, его точность, судится ли клетка)."""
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
    """КРАЯ НА ЗЕМЛЕ, КОТОРЫЕ ГЛАЗ ВИДИТ СЕЙЧАС — мелкие клетки взгляда под горизонтом, чья энергия ОРИЕНТИРОВАНА: лежит
    вдоль одной оси, какой бы та ни была (вектор энергии по ориентациям, `|Σ E_θ·e^{2iθ}|`: у фактуры без оси он гасит себя
    сам; не ниже половины сильнейшего в кадре — 99-й перцентиль), и край — ВЕЩЬ, А НЕ КЛЕТКА (тот же закон, что у стоящего):
    он тянется вдоль себя дальше своей ширины — оба соседа по его собственной оси тоже ориентированы той же осью; зерно
    асфальта, пятно, блик оси не держат. Край дороги — граница сред, и на земле она видна линией (Игорь 09-29). Край лежит НА
    ЗЕМЛЕ: мелкая клетка, чья крупная стоит (`stood`, с соседями), земли не видит — грани стоящей вещи на землю не ложатся.
    ЧТЕНИЯ КРАЯ (без свидетелей — их добавит шаг мира): светлота клетки против медианы земли этого взгляда · энергия против
    сильнейших · вдоль ли потока ось (от фокуса расширения) · различие двух сторон поперёк оси · светлее ли она обеих сторон.
    `fine` — сетка мелких клеток поля (углы, ширины, родитель — крупная клетка под мелкой). → (край ли — вещь (кольца ×
    спицы), вправо · ниже фокуса, рад; чтения)."""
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
    for sgn in (1.0, -1.0):                                   # две стороны ПОПЕРЁК оси, на ширину своего кольца
        r, k, inside = cell(px + sgn * ay, py - sgn * ax)
        sides.append(torch.where(inside, lum[r, k], lum))
    both = 0.5 * (sides[0] + sides[1])
    med = torch.nanquantile(torch.where(keep & ~line, lum, torch.full_like(lum, float("nan"))).reshape(-1), 0.5)
    axis = torch.atan2(torch.cos(phi), torch.sin(phi))                    # ось линии на сетчатке
    flow = torch.atan2(py - fy, px - fx)                                  # куда течёт мир от фокуса расширения
    readings = torch.stack([lum / med, e / top, torch.cos(2.0 * (axis - flow)),
                            (sides[0] - sides[1]).abs() / torch.clamp(sides[0] + sides[1], min=1e-9),
                            (lum - both) / torch.clamp(both, min=1e-9)], dim=-1)
    return whole, x, b, torch.nan_to_num(readings)


def cells_t(c, fine, q, mu, seen, disp, fuse, stood, fz, flum, fseen, foe, a, R: int):
    """ВСЁ, ЧТО ПУТЬ ЧИТАЕТ ИЗ КЛЕТОК ЭТОГО ВЗГЛЯДА — на устройстве, в записи шага поля. Клетки — места от оси хода (`foe` —
    фокус расширения), доля пути до содержимого за шаг `q` (nan — не прочтено), необъяснённое `mu`, видит ли `seen`, диспаритет
    `disp` и слияние `fuse` пары (без пары — nan); `stood` — что стояло на прошлом шаге, уже перенесённое ходом этого шага.
    `a` — входы тела и прожитого (хост): ход за шаг G (в системе хода) · шаг, с · узор земли пары D (0 — не прожит) · полуширина
    тела · свой поворот за шаг · горизонт (прожитый) · есть ли пара · фовея · точность хода по кольцам (R) · точность глаз (R).
    КЛЕТКУ СУДИТ ТОТ, чьё содержимое поле объяснило своим ходом (`mu` < ½: едущее само — не мир моего хода). ЗЕМЛЯ — ТО, ЧТО НЕ
    СТОИТ. ХОД — набегание клеток сверх узора земли `G·sin γ` там, где у клетки есть рычаг (фокус расширения дальше её ширины);
    ДВА ГЛАЗА — диспаритет сверх своего узора `D·sin γ` там, где оба глаза видят одно (слияние не меньше половины). СТОИТ то, что
    ближе земли сверх двух своих точностей, ниже горизонта глаза, и только как вещь — накрывает не одну клетку и стояло прошлым
    шагом. ПРИЗРАКИ — что один свидетель видит ближе земли, а поле не судит стоящим (далеко от фовеи клетка груба): у пути тела
    впереди — рассмотреть. → тензоры: стоит (новое) · свежее (стояло и прошлым шагом) · точки стоящего (вперёд · вбок · ниже
    глаза, высот глаза) · земля, которую видит свидетель (её свежее стоящее не держит) · призрак · набегание стоящего впереди
    (медиана) и прочтён ли хоть кто-то · поток сцены · разброс земли хода и глаз по кольцам · узор земли пары этого шага и
    прочтён ли · края на земле (вещь · место · чтения ⊕ свидетели под ними) · горизонт этого взгляда (верхний дециль дали
    краёв)."""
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
        """Свидетель крупной клетки под клеткой линии — в своей точности; не читал — ноль (нет довода)."""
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
