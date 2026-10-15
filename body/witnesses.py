"""СВИДЕТЕЛИ БЛИЖНЕГО, без метров: ДВА ГЛАЗА (диспаритет) и ХОД (набегание) сверх узора земли судят, насколько луч ближе
земли (`nearer`), каждый в своей точности (`Precision`); края на земле — вещь из ориентированной энергии (`ground_lines`).
Чтения клеток — на устройстве, в записи шага поля (`cells_t`; MST и теменная кора читают карту, не выгружают её); держит их и
читает путь `body.path`.
"""
from __future__ import annotations

import math

import numpy as np

from house.device import torch_device
from house.laws import BODY_WINDOW_S, HALF_SATURATED, OUT_OF_ORDINARY, TWO_PI, Lived

#: ГОЛОС ОСТАТКА (M-оценка Хьюбера, Huber 1964): дальше бара дома (в σ) остаток голосует своим краем, не величиной
HUBER = OUT_OF_ORDINARY / 1.4826
#: РАЗБРОС БЛИЖНЕГО у независимых причин, 1/высота глаза: от земли (0) до своего роста (1) — что телу вообще близко
#:   (причинный вывод, Körding et al. 2007: два свидетеля одной причины или двух)
NEAR_SPREAD = 1.0
#: КАРТА ДАЛИ ЛИНИЙ — популяция по лог-дали, высот глаза: четверть октавы на клетку, от одной высоты глаза — одиннадцать
#:   октав (`Cone.horizon`)
PER_OCTAVE = 4
OCTAVES = 11


def dist_cells() -> np.ndarray:
    """Дали клеток карты линий, высот глаза (центры четвертей октав)."""
    return 2.0 ** ((np.arange(PER_OCTAVE * OCTAVES) + 0.5) / PER_OCTAVE)


class Precision:
    """ТОЧНОСТЬ СВИДЕТЕЛЯ по кольцам сетчатки (клетки кольца — одного размера) — среднеквадратичный остаток земли от узора в
    единице канала: суммы квадратов и счёт клеток, что забывают законом тела (`BODY_WINDOW_S`, как суммы мышцы); ∞ — не
    прожита (свидетель молчит). Через сон — счёт и сам разброс (не квадраты: связка держит шесть знаков), без возраста: сон
    не старит."""

    __slots__ = ("_n", "_ss", "_at")

    def __init__(self, rings: int):
        self._n = np.zeros(int(rings))
        self._ss = np.zeros(int(rings))
        self._at = None

    def __len__(self) -> int:
        return len(self._n)

    def live(self, ss, n, at: float) -> None:
        """Шаг: сумма квадратов остатка `ss` и счёт клеток `n` по кольцам (`cells_t`) на часах тела `at`."""
        a = 1.0 if self._at is None else math.exp(-max(0.0, float(at) - self._at) / BODY_WINDOW_S)
        self._at = float(at)
        self._n = a * self._n + np.nan_to_num(np.asarray(n, dtype=float))
        self._ss = a * self._ss + np.nan_to_num(np.asarray(ss, dtype=float))

    def of(self) -> np.ndarray:
        lived = self._n > 0.0
        return np.where(lived, np.sqrt(self._ss / np.where(lived, self._n, 1.0)), np.inf)

    def to_list(self) -> list:
        return [self._n.tolist(), np.where(self._n > 0.0, self.of(), 0.0).tolist()]

    def restore(self, d) -> None:
        self._n, rms = (np.asarray(v, dtype=float) for v in d)
        self._ss = self._n * rms * rms
        self._at = None


def lived(source, rings: int) -> dict:
    """Свидетели пути камеры `source`: точности хода и глаз ⊕ узор пары."""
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


def _ring_sq(r, w):
    """По кольцам: сумма квадратов `r` весом клеток `w` (0…1) и их вес."""
    w = w.double()
    v = r.nan_to_num()
    return (w * v * v).sum(dim=1), w.sum(dim=1)


def ground_of(gam, v, m, area, prior, s):
    """УЗОР ЗЕМЛИ `V` в канале `v` (земля — `V·sin γ`, γ — ниже горизонта): М-оценка Хьюбера по телесному углу (`area`: доля
    мира, не счёт клеток) — шаг релаксации от прожитого узора `prior` (0 — не прожит: от среднего): остаток дальше `HUBER`
    точностей клетки (`s` — в единице канала, ∞ — не прожита) голосует своим краем (Huber 1964); едущее с телом и стоящее не
    перетягивают. Медиан и баров нет. → (V, прочтено ли — клетки земли есть)."""
    torch, _dev = torch_device()
    cand = m & (gam > 0.0)
    sg = torch.where(cand, torch.sin(gam), torch.ones_like(gam))
    r = torch.where(cand, v / sg, torch.zeros_like(v))
    a = torch.where(cand, area.expand_as(gam).to(r.dtype), torch.zeros_like(r))
    tot = torch.clamp(a.sum(), min=1e-12)
    g0 = torch.where(prior > 0.0, prior, (a * r).sum() / tot)
    d = r - g0
    w = a * torch.clamp(HUBER * (s / sg) / torch.clamp(d.abs(), min=1e-12), max=1.0)
    return g0 + (w * d).sum() / torch.clamp(w.sum(), min=1e-12), cand.any()


def nearer(ed, sd, eq, sq):
    """НАСКОЛЬКО ЛУЧ БЛИЖЕ ЗЕМЛИ, 1/высота глаза (`1/R − sin γ`, у земли 0): глаза `ed` (в мере узора пары) и ход `eq` (в мере
    хода), nan — не читает; точности `sd`, `sq` (∞ — не прожита). Судят глаза; ход — ПРИЧИННЫМ ВЫВОДОМ (Körding et al. 2007):
    доля одной причины `pc` — правдоподобие их расхождения при одной причине против двух (`NEAR_SPREAD`), без вето и порога;
    чтение — смесь сведённого по точностям и глаз самих. → (чтение, точность, судится ли)."""
    torch, _dev = torch_device()
    eyes = torch.isfinite(ed) & torch.isfinite(sd)
    flow = eyes & torch.isfinite(eq) & torch.isfinite(sq)
    d0, q0 = torch.nan_to_num(ed), torch.nan_to_num(eq)
    vd = torch.where(eyes, sd * sd, torch.ones_like(ed))
    vq = torch.where(flow, sq * sq, torch.ones_like(ed))
    vf = vd * vq / (vd + vq)
    fused = (d0 * vq + q0 * vd) / (vd + vq)
    s2 = vd + vq
    delta2 = (d0 - q0) ** 2
    one = torch.exp(-0.5 * delta2 / s2) / torch.sqrt(s2)
    two = torch.exp(-0.5 * delta2 / (s2 + NEAR_SPREAD ** 2)) / torch.sqrt(s2 + NEAR_SPREAD ** 2)
    pc = torch.where(flow, one / torch.clamp(one + two, min=1e-300), torch.zeros_like(ed))
    eps = pc * fused + (1.0 - pc) * d0
    var = pc * vf + (1.0 - pc) * vd + pc * (1.0 - pc) * (fused - d0) ** 2
    return eps, torch.sqrt(var), eyes


def ground_lines(fz, flum, fseen, fine, fx, fy, stood):
    """КРАЯ НА ЗЕМЛЕ — граница сред, видна линией: мелкие клетки под горизонтом, не под стоящим; линейность — ориентированная
    энергия (`|Σ E_θ·e^{2iθ}|`) в ДЕЛИТЕЛЬНОЙ НОРМИРОВКЕ средней энергией земли (Heeger 1992; Carandini & Heeger 2012), вещь —
    ПОЛЕ АССОЦИАЦИЙ: линейность клетки × опора соседей по её оси той же оси (Field, Hayes & Hess 1993; Li 1998), градуированно,
    0…1. Чтения (свидетелей добавит `cells_t`): светлота / медиана земли · линейность · вдоль потока · различие сторон ·
    светлее сторон. → (линия 0…1, вправо · ниже фокуса, рад; чтения)."""
    torch, _dev = torch_device()
    th = torch.arange(fz.shape[-1], device=fz.device, dtype=torch.float64) * (np.pi / fz.shape[-1])
    en = (fz.real * fz.real + fz.imag * fz.imag).double()
    c, s = (en * torch.cos(2.0 * th)).sum(dim=2), (en * torch.sin(2.0 * th)).sum(dim=2)
    px, py = fine.px64, fine.py64
    n, ns = px.shape
    x, b = px - fx, fy - py
    keep = fseen & (b > 0.0) & ~_around(stood).reshape(-1)[fine.parent]
    e, phi = torch.hypot(c, s), 0.5 * torch.atan2(s, c)
    pool = (e * keep).sum() / torch.clamp(keep.sum(), min=1)
    lin = torch.where(keep, e / torch.clamp(e + pool, min=1e-12), torch.zeros_like(e))
    w = fine.width64[:, None]
    ax, ay = torch.sin(phi) * w, torch.cos(phi) * w
    edge = fine.edge64

    def cell(qx, qy):
        r = torch.searchsorted(edge, torch.hypot(qx, qy).contiguous(), right=True) - 1
        k = torch.remainder(torch.round(torch.remainder(torch.atan2(qy, qx), TWO_PI) * (ns / TWO_PI)).long(), ns)
        inside = (r >= 0) & (r < n)
        return torch.where(inside, r, torch.zeros_like(r)), k, inside
    support = torch.ones_like(lin)
    for sgn in (1.0, -1.0):
        r, k, inside = cell(px + sgn * ax, py + sgn * ay)
        support = support * inside * lin[r, k] * torch.clamp(torch.cos(2.0 * (phi - phi[r, k])), min=0.0)
    whole = lin * torch.sqrt(support)
    lum = flum.double()
    sides = []
    for sgn in (1.0, -1.0):                                   # две стороны поперёк оси, на ширину кольца
        r, k, inside = cell(px + sgn * ay, py - sgn * ax)
        sides.append(torch.where(inside, lum[r, k], lum))
    both = 0.5 * (sides[0] + sides[1])
    med = torch.nanquantile(torch.where(keep & (whole < HALF_SATURATED), lum, torch.full_like(lum, float("nan"))).reshape(-1),
                            0.5)
    axis = torch.atan2(torch.cos(phi), torch.sin(phi))                    # ось линии на сетчатке
    flow = torch.atan2(py - fy, px - fx)                                  # от фокуса расширения
    readings = torch.stack([lum / med, lin, torch.cos(2.0 * (axis - flow)),
                            (sides[0] - sides[1]).abs() / torch.clamp(sides[0] + sides[1], min=1e-9),
                            (lum - both) / torch.clamp(both, min=1e-9)], dim=-1)
    return whole, x, b, torch.nan_to_num(readings)


def cells_t(c, fine, q, mu, seen, disp, fuse, fz, flum, fseen, foe, g, a, R: int):
    """ВСЁ, ЧТО ПУТЬ ЧИТАЕТ ИЗ КЛЕТОК ВЗГЛЯДА. `q` — доля пути до содержимого за шаг, `mu` — необъяснённое, `foe` — фокус
    расширения, `g` — усиление магно шага (0…1: ход — чтение магно, его точность в доле `g`; свой скачок гасит чтение хода, а
    не глаз — Burr, Morrone & Ross 1994); `a`: ход за шаг G (система хода) · шаг, с · узор пары D (0 — не прожит) ·
    полуширина тела · пара? · дуга, по которой тело идёт · точности хода (R) и глаз (R) · стоявшее (R × спицы: вера точек
    тела, перенесённых на сетчатку этого кадра — `Cone.rider`). Судит объяснённое своим ходом (`mu` < ½); набегание — интеграл
    LGMD по полосе своей дуги (та же, что у ноги; Gabbiani et al. 2002); земля — что не стоит; ход — `q − G·sin γ` где у
    клетки рычаг (фокус дальше её ширины), глаза — `disp − D·sin γ` где слияние ≥ ½; стоит ниже горизонта ближе земли сверх
    бара дома в точностях, не одной клеткой и не одним мигом (свежее — стояло и прежде: точки тела); фовеа — диспаритет
    держимого (свидетель своего хода); карта дали линий — голоса линий по лог-дали, дальние громче (горизонт)."""
    torch, _dev = torch_device()
    G, step_s, D, half, paired, k = (a[i] for i in range(6))
    sq_r, sd_r = a[6:6 + R], a[6 + R:6 + 2 * R]
    stood = (a[6 + 2 * R:].reshape(R, -1) >= HALF_SATURATED)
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
    read = flows & (g > 0.0)                                   # ход читается в меру магно
    sq = torch.where(read, sq_r / (Gs * torch.where(read, g, torch.ones_like(g))), torch.full_like(sq_r, float("inf")))[:, None]
    flow_ss, flow_n = _ring_sq(xq, (moves & ground & flows) * g)
    fused = known & (fuse >= HALF_SATURATED) & torch.isfinite(disp) & (paired > 0.5)
    d0 = torch.nan_to_num(disp)
    seen_d, d_ok = ground_of(gam, d0, fused & ground, c.area64[:, None], D, sd_r[:, None].expand_as(gam))
    eyes_on = D > 0.0
    Ds = torch.where(eyes_on, D, torch.ones_like(D))
    xd = torch.where(fused & eyes_on, d0 - D * sg, nan)
    ed = xd / Ds
    sd = torch.where(eyes_on, sd_r / Ds, torch.full_like(sd_r, float("inf")))[:, None]
    eyes_ss, eyes_n = _ring_sq(xd, fused & ground & eyes_on & flows)
    eps, sig, judged = nearer(ed, sd.expand_as(ed), eq, sq.expand_as(eq))
    stand = judged & (gam > 0.0) & (eps > HUBER * sig)
    stand = stand & _neighbours(stand)
    fresh = stand & _around(stood)
    rc = 1.0 / torch.clamp(eps + sg, min=1e-9)
    points = torch.stack([rc * torch.cos(x), rc * torch.sin(x), rc * torch.sin(gam)], dim=-1)
    ahead = fresh & (((x - 0.5 * k * rc).abs() < torch.atan(half / rc)) & torch.isfinite(q))   # полоса дуги: бок k·r²/2
    al = c.area64[:, None] * ahead
    loom = torch.where(al.sum() > 0.0, (al * torch.nan_to_num(q)).sum() / torch.clamp(al.sum(), min=1e-12),
                       torch.full_like(G, float("nan")))
    am = c.area64[:, None] * moves
    scene = torch.where(am.sum() > 0.0, (am * torch.clamp(torch.nan_to_num(q), min=0.0)).sum() / torch.clamp(am.sum(), min=1e-12),
                        torch.full_like(G, float("nan"))) / step_s
    fov = torch.zeros_like(fused)
    fov[0] = True
    fv = fov & fused
    fovea = torch.where(fv.any(), (d0 * fv).sum() / torch.clamp(fv.sum(), min=1), torch.full_like(G, float("nan")))
    eyes = torch.isfinite(ed) & torch.isfinite(sd)
    saw_ground = (eyes & (ed <= sd)) | (~eyes & torch.isfinite(eq) & torch.isfinite(sq) & (eq <= sq))
    whole, lx, lb, lr = ground_lines(fz, flum, fseen, fine, fx, fy, stood)
    par = fine.parent

    def witness(v, s):
        """Свидетель крупной клетки под линией в его точности; нет — 0."""
        vv = v.reshape(-1)[par]
        pp = s.expand_as(v).reshape(-1)[par]
        return torch.nan_to_num(vv / torch.where(pp > 0.0, pp, torch.full_like(pp, float("nan"))))
    readings = torch.cat([lr[..., :3], witness(ed, sd)[..., None], witness(eq, sq)[..., None], lr[..., 3:]], dim=-1)
    far = 1.0 / torch.tan(torch.clamp(lb, min=1e-6))
    lw = torch.where((lb > 0.0) & (far >= 1.0), whole * far, torch.zeros_like(far)).reshape(-1)
    bins = torch.clamp((PER_OCTAVE * torch.log2(torch.clamp(far, min=1.0))).long(), max=PER_OCTAVE * OCTAVES - 1).reshape(-1)
    votes = torch.zeros(PER_OCTAVE * OCTAVES, dtype=torch.float64, device=lw.device).index_add_(0, bins, lw.double())
    return {"fresh": fresh, "stand": stand, "points": points, "saw_ground": saw_ground,
            "loom": loom, "anyq": torch.isfinite(q).any(), "scene": scene, "flow_ss": flow_ss, "flow_n": flow_n,
            "eyes_ss": eyes_ss, "eyes_n": eyes_n, "D": seen_d, "D_ok": d_ok & flows, "fovea": fovea, "votes": votes,
            "lines": torch.cat([whole[..., None].double(), lx[..., None], lb[..., None], readings], dim=-1)}
