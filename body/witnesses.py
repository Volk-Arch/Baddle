"""Свидетели ближнего — что взгляд говорит пространству тела, без метров: ДВА ГЛАЗА (диспаритет сверх узора земли) и ХОД
(набегание сверх узора земли) судят, насколько содержимое луча ближе земли на своём месте (`nearer`), каждый в своей точности,
прожитой по кольцам сетчатки (`Precision`); узор земли — медианой по клеткам под горизонтом (`ground_of`). Стоит то, что ближе
земли сверх двух точностей и держится как вещь (`way_of`); края на земле — ориентированная энергия мелких клеток, вещь, а не
клетка (`ground_lines`). Держит прочтённое и читает путь — конус тела (`body.path`).
"""
from __future__ import annotations

import numpy as np

from house.device import torch_device
from house.laws import HALF_SATURATED, TWO_PI

def _wmedian(v, a) -> float:
    """Медиана по весам `a`."""
    o = np.argsort(v)
    c = np.cumsum(a[o])
    return float(v[o][np.searchsorted(c, 0.5 * c[-1])])


def ground_of(gam, v, m, least: int, area=None) -> "float | None":
    """УЗОР ЗЕМЛИ в канале `v`: земля лежит по `V·sin γ` (γ — ниже горизонта), и клетка `m` под горизонтом читает V как
    `v / sin γ`, КАКОГО УГОДНО ЗНАКА. Медиана — по клеткам или по телесному углу (`area`: доля мира, не счёт клеток — у взгляда
    на вещь впереди мелкие клетки фовеи лежат на ней, а не на земле). Ход: у стоящего тела ноль — земля не набегает, то, что
    едет само, — меньшинство; мир течёт (медиана дальше от нуля, чем две её ошибки, `√(π/2)·разброс/√n`) — то, что едет с
    телом (свой капот), земли не несёт: чтения ближе к нулю, чем половина медианы, уходят, и медиана читается снова. → V;
    None — клеток меньше `least` (глаз не видит земли)."""
    cand = m & (gam > 0.0)
    n = int(cand.sum())
    if n < least:
        return None
    r = v[cand] / np.sin(gam[cand])
    a = np.ones(n) if area is None else np.broadcast_to(area, gam.shape)[cand]
    g = _wmedian(r, a)
    if abs(g) > 2.0 * np.sqrt(0.5 * np.pi) * 1.4826 * _wmedian(np.abs(r - g), a) * np.sqrt((a * a).sum()) / a.sum():
        keep = r * np.sign(g) >= HALF_SATURATED * abs(g)
        g = _wmedian(r[keep], a[keep])
    return g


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

    def live(self, resid, ground, at: float) -> None:
        """Остаток земли этого шага (`resid` — чтение минус узор, `ground` — клетки земли) — в историю своего кольца."""
        for h, r, m in zip(self._h, resid, ground):
            if m.any():
                h.add(1.4826 * float(np.median(np.abs(r[m]))), at)

    def of(self) -> np.ndarray:
        c = [h.center() for h in self._h]
        return np.array([np.inf if v is None else v for v in c])[:, None]

    def to_list(self) -> list:
        return [h.to_list() for h in self._h]

    def restore(self, rings) -> None:
        for h, r in zip(self._h, rings):
            h.restore(r)


def _witnesses(source, rings: int) -> dict:
    """Свидетели пути, прожитые на камере `source` (`Sight.source`): точность хода и глаз по кольцам ⊕ узор земли пары."""
    from house.laws import BODY_WINDOW_S, Lived
    return {"source": source, "flow": Precision(rings), "eyes": Precision(rings), "D": Lived(BODY_WINDOW_S)}


def nearer(ed, sd, eq, sq, shape) -> tuple:
    """НАСКОЛЬКО СОДЕРЖИМОЕ ЛУЧА БЛИЖЕ ЗЕМЛИ НА СВОЁМ МЕСТЕ — одно чтение двух свидетелей, 1/высота глаза (`1/R − sin γ`, у
    земли ноль): ДВА ГЛАЗА — диспаритет сверх узора земли в мере её узора (`ed`), ХОД — набегание сверх узора в мере хода
    (`eq`); у каждого — точность его кольца (`sd`, `sq`; ∞ — не прожита); nan — свидетель клетку не читает, None — не
    читает ничего. СУДЯТ ГЛАЗА: клетка судится там, где они её видят и их точность прожита. Где читает и ход, свидетели обязаны
    согласиться в меру своих точностей (не согласны — один ошибся: ложное слияние на повторе узора, ложный ход), и чтение —
    их среднее, взвешенное точностями. → (чтение, его точность, судится ли клетка)."""
    if ed is None:
        return np.zeros(shape), np.ones(shape), np.zeros(shape, dtype=bool)   # без двух глаз стоящего нет
    eyes = np.isfinite(ed) & np.isfinite(sd)
    if eq is None:
        eq, sq = np.full(shape, np.nan), np.full((shape[0], 1), np.inf)
    flow = eyes & np.isfinite(eq) & np.isfinite(sq)
    wd = np.where(eyes, 1.0 / (sd * sd), 0.0)
    wq = np.where(flow, 1.0 / (sq * sq), 0.0)
    one = np.where(eyes, wd + wq, 1.0)
    eps = (np.nan_to_num(ed) * wd + np.nan_to_num(eq) * wq) / one
    agree = ~flow | (np.abs(np.nan_to_num(ed) - np.nan_to_num(eq)) <= 2.0 * np.sqrt(sd * sd + sq * sq))
    return eps, 1.0 / np.sqrt(one), eyes & agree


def neighbours(m):
    """Соседи клеток сетчатки (кольца × спицы) — по кольцу и по спице (спицы замкнуты), без самих клеток."""
    return (np.roll(m, 1, axis=1) | np.roll(m, -1, axis=1) | np.pad(m, ((1, 0), (0, 0)))[:-1]
            | np.pad(m, ((0, 1), (0, 0)))[1:])


def around(m):
    """Клетки сетчатки ⊕ их соседи."""
    return m | neighbours(m)


def way_of(G, x, gam, q, near, step_s, half, area=None, stood=None) -> dict:
    """ЧТО ВЗГЛЯД ДАЁТ ПУТИ — без метров (09-28: «человек не считает дальность, он смотрит скорость набегания»). Клетки: места от
    оси хода (`x` — вправо, `gam` — ниже, рад), доля пути до содержимого за шаг `q`; `near` — насколько содержимое клеток ближе
    земли на своём месте, его точность и судится ли клетка (`nearer`); ход тела `G` (доля высоты глаза за шаг); `half` —
    полуширина тела, высот глаза (`body.path.body_half`); `area` —
    телесный угол клеток, читающих набегание (поток сцены); `stood` — что стояло на прошлом шаге (его держит перенос поля).
    СТОИТ то, что ближе земли на своём месте сверх двух своих точностей, на росте тела (ниже горизонта глаза), и только как вещь —
    накрывает не одну клетку и стояло прошлым шагом; лежит оно в `1/(чтение + sin γ)` высот глаза вдоль луча (то же чтение двух
    свидетелей — глаза читают его и стоя). Сам путь — открытость над направлениями, выбор, своя линия, спрос — читает КОНУС тела
    (`body.path`) из того, что тело знает о своём пространстве, на каждом тонком такте. → {`loom` — набегание того, что стоит
    на ходу, 1/с (None — глаз не читал, 0 — ничего не набегает), `flow` — поток сцены, 1/с (как быстро мир течёт мимо глаза:
    наплыв клеток, читающих ход, в мере их телесного угла; ногам — уставка хода), `ground` (1/с), `stood` (клетки), `points` — стоящее
    этого взгляда (вперёд · вбок · ниже глаза, высот глаза), `fresh` — его клетки, ключи пути — их пишет конус}. Хода глаз не
    читал вовсе (саккада: магно молчит) — набегания и потока сцены он не знает."""
    out = {"loom": None, "open": None, "away": None, "behind": None, "flow": None, "ground": float("nan"), "way": None,
           "ways": [], "ghost": None, "ask": None, "shut": float("nan"), "stood": None, "points": None, "fresh": None}
    if q is None:
        return out
    if area is not None and area.sum() > 0.0:
        out["flow"] = float((area * np.maximum(np.nan_to_num(q), 0.0)).sum() / float(area.sum())) / step_s
    out["loom"] = 0.0 if np.isfinite(q).any() else None          # ничего не набегает; открыто ли — читает конус
    flows = G > 0.0
    if flows:
        out["ground"] = G / step_s
    eps, sig, judged = near
    stand = judged & (gam > 0.0) & (eps > 2.0 * sig)
    # стоящее — вещь: накрывает не одну клетку (стоит и соседняя по сетчатке) и держится во времени (стояло и на прошлом шаге —
    #   здесь или по соседству). Одиночная клетка одного мига — шум чтения
    stand &= neighbours(stand)
    out["stood"] = stand.copy()
    stand &= around(stood) if stood is not None else np.zeros_like(stand)
    out["fresh"] = stand
    reach = (1.0 / np.maximum(eps + np.sin(gam), 1e-9))[stand]
    xs, qs = x[stand], q[stand]
    out["points"] = np.stack([reach * np.cos(xs), reach * np.sin(xs), reach * np.sin(gam[stand])], axis=1)
    ahead = (np.abs(xs) < np.arctan(half / reach)) & np.isfinite(qs)
    if flows and ahead.any():
        out["loom"] = max(0.0, float(np.median(qs[ahead]))) / step_s
    return out


def ground_lines(sight, foe, parent, stood=None) -> tuple:
    """КРАЯ НА ЗЕМЛЕ, КОТОРЫЕ ГЛАЗ ВИДИТ СЕЙЧАС — мелкие клетки взгляда под горизонтом, чья энергия ОРИЕНТИРОВАНА: лежит
    вдоль одной оси, какой бы та ни была (вектор энергии по ориентациям, `|Σ E_θ·e^{2iθ}|`: у фактуры без оси он гасит себя
    сам; не ниже половины сильнейшего в кадре — 99-й перцентиль), и край — ВЕЩЬ, А НЕ КЛЕТКА (тот же закон, что у стоящего):
    он тянется вдоль себя дальше своей ширины — оба соседа по его собственной оси тоже ориентированы той же осью; зерно
    асфальта, пятно, блик оси не держат. Край дороги — граница сред, и на земле она видна линией (Игорь 09-29). Край лежит НА
    ЗЕМЛЕ: мелкая клетка, чья крупная стояла прошлым шагом (`stood`, с соседями), земли не видит — грани стоящей вещи на
    землю не ложатся. ЧТЕНИЯ КРАЯ (`READINGS`, без свидетелей — их добавит шаг мира): светлота клетки против медианы земли
    этого взгляда · энергия против сильнейших · вдоль ли потока ось (от фокуса расширения) · различие двух сторон поперёк оси
    · светлее ли она обеих сторон. → (вправо · ниже фокуса, рад; чтения (light · energy · align · asym · bar); крупная клетка
    под клеткой линии) у каждого края. `parent` — крупная клетка под каждой мелкой (`InnerEye`)."""
    from vision.eye import default_eye
    torch, dev = torch_device()
    form = sight.fine
    g = form.geo
    n = int(form.z.shape[0])
    th2 = torch.as_tensor(2.0 * np.asarray(default_eye()._theta, dtype=float), dtype=torch.float64, device=dev)
    z = form.z
    en = (z.real * z.real + z.imag * z.imag).double()
    c, s = (en * torch.cos(th2)).sum(dim=2).cpu().numpy(), (en * torch.sin(th2)).sum(dim=2).cpu().numpy()
    ecc, edge = g.ecc[:n].cpu().numpy(), g.edge.cpu().numpy()
    ca, sa = g.ca.cpu().numpy(), g.sa.cpu().numpy()
    px, py = ecc[:, None] * ca[None, :], ecc[:, None] * sa[None, :]
    x, b = px - float(foe[0]), float(foe[1]) - py
    keep = form.seen.cpu().numpy() & (b > 0.0)
    par = parent[:n].cpu().numpy()
    if stood is not None:
        keep &= ~around(stood).reshape(-1)[par]
    e, phi = np.hypot(c, s), 0.5 * np.arctan2(s, c)
    top = float(np.percentile(e[keep], 99)) if keep.any() else np.inf
    line = keep & (e >= HALF_SATURATED * top) if keep.any() else keep
    # ось края в клетках сетчатки (вправо · вверх) и оба соседа вдоль неё — на ширину своего кольца
    w = np.diff(edge)[:n, None]
    ax, ay = np.sin(phi) * w, np.cos(phi) * w
    whole = line.copy()
    for sgn in (1.0, -1.0):
        qx, qy = px + sgn * ax, py + sgn * ay
        r = np.searchsorted(edge, np.hypot(qx, qy), side="right") - 1
        k = np.rint((np.arctan2(qy, qx) % TWO_PI) * (ca.size / TWO_PI)).astype(int) % ca.size
        inside = (r >= 0) & (r < n)
        r = np.where(inside, r, 0)
        whole &= inside & line[r, k] & (np.cos(2.0 * (phi - phi[r, k])) >= np.sqrt(HALF_SATURATED))
    lum = form.lum.cpu().numpy() if form.lum is not None else np.zeros_like(e)
    sides = []
    for sgn in (1.0, -1.0):                                   # две стороны ПОПЕРЁК оси, на ширину своего кольца
        qx, qy = px + sgn * ay, py - sgn * ax
        r = np.searchsorted(edge, np.hypot(qx, qy), side="right") - 1
        k = np.rint((np.arctan2(qy, qx) % TWO_PI) * (ca.size / TWO_PI)).astype(int) % ca.size
        inside = (r >= 0) & (r < n)
        sides.append(np.where(inside, lum[np.where(inside, r, 0), k], lum))
    both = 0.5 * (sides[0] + sides[1])
    ground = keep & ~line
    med = float(np.median(lum[ground])) if ground.any() else np.nan
    axis = np.arctan2(np.cos(phi), np.sin(phi))                       # ось линии на сетчатке
    flow = np.arctan2(py - float(foe[1]), px - float(foe[0]))          # куда течёт мир от фокуса расширения
    readings = np.stack([lum / med, e / top, np.cos(2.0 * (axis - flow)),
                         np.abs(sides[0] - sides[1]) / np.maximum(sides[0] + sides[1], 1e-9),
                         (lum - both) / np.maximum(both, 1e-9)], axis=-1)
    return x[whole], b[whole], np.nan_to_num(readings[whole]), par[whole]
