"""Зрение — орган одного дома (`rt.vision`): кадр раскладывается один раз, ОДИН ВЗГЛЯД НА МИГ (`look`: сетчатка там, куда
смотрит глаз, оба класса клеток одним чтением), стоячее поле шагает ходом мира этим взглядом, миг смотрит (`look_moment`) и
узнаётся (`recognise_moment`). Дому остаётся дверь пикселей (`feed_video_frame`), поток мигов и тело; этажи вещи и места,
взгляд, эпизоды — соседние органы (`process/`).

ПУТЬ — ЧТЕНИЕ ПОЛЯ, БЕЗ МЕТРОВ (Игорь 09-28: «человек не считает дальность, он смотрит скорость набегания»; `_way`). Один
принцип: СТОИТ ТО, ЧТО БЛИЖЕ ЗЕМЛИ НА СВОЁМ МЕСТЕ (земля — чем ниже под горизонтом, тем ближе: её узор). Это одно чтение
читают два свидетеля (Игорь 09-29: «с 2 глаз брать больше, чем дальность»): ДВА ГЛАЗА — её диспаритет больше земного, ХОД —
клетка набегает быстрее земли на своём месте; каждый в точности своего кольца сетчатки. Судят глаза, ход их проверяет, где сам
читает; земля — то, что не стоит. КРАЙ на земле — граница сред: ориентированная энергия мелких клеток, тянущаяся вдоль себя
(`_lines`). И одно чтение на все звенья — ДОКУДА ПУТЬ ОТКРЫТ (поле безопасного хода — Gibson & Crooks 1938: популяция путей,
которые закрывает стоящее, а каждый пересечённый край открывает дальнейшее наполовину): рукам и взгляду — куда открыто, ногам —
докуда открыт путь самого тела, закрыты ли все пути и что набегает на своей дуге (`way_of`). Едущее само (поле не объяснило
его своим ходом) пути не закрывает: его зовёт взгляд, и там, где глаза не видят парой (периферия), стоящего нет.

Что орган держит: разложение текущего кадра (по тождеству объекта), взгляд мига, стоячее поле, прожитое последнего шага мира
(`world`), событие мира и памятность кадра (`event` · `memorable`), истории неожиданности и заряда (`Lived`), свидетелей пути
(точность хода и глаз по кольцам, узор земли глаз).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from core.suppression_posterior import HALF_SATURATED

#: окно прожитого глаза, секунд мира: история неожиданности шага мира (событие мира) и заряда момента (памятный кадр) —
#: одно окно, живьём и на записи одно
EVENT_WINDOW_S = 6.0
#: СКОЛЬКО ДЕРЖИТСЯ КАРТИНА того, на что глаз не смотрит, мигов (`Runtime.MOMENT_S`): пока её вес не устал вполовину тем же
#:   законом, что пройденное у мысли (`core.belief_core.FATIGUE_KEEP` за миг) — ~69 мигов, ~14 с; дальше её надо проверить
#:   взглядом
from core.belief_core import FATIGUE_KEEP as _KEEP  # noqa: E402
HOLD_MOMENTS = float(np.log(HALF_SATURATED) / np.log(_KEEP))


def ordinary():
    """ОДНО «ИЗ РЯДА ВОН» глаза — событию мира и заряду памятного кадра: своя история в окне глаза, медиана ⊕ два робастных
    разброса (`Lived.out_of_ordinary`; кадр-разрыв в окне не поднимает бар); пока история не прожита, «из ряда вон» сказать
    не о чем."""
    from core.primitives import Lived
    return Lived(EVENT_WINDOW_S, 30, 2.0 * 1.4826, robust=True)


#: ТЕЛО на своём ходу — ±½ высоты глаза вбок: что стоит в этой полосе своей дуги, в то тело придёт (ногам), и линия под ним
#:   закрывает его дугу наполовину; что стоит в ±1 — у пути (рукам: дуга держит зазор). Ростом тело — до своего глаза: что выше
#:   горизонта глаза, проходит над ним
BODY_HALF, LANE_HALF = 0.5, 1.0
#: БЛИЖНЯЯ ТОЧКА — откуда глаз видит землю перед телом, высот глаза (Land & Horwood 1995): ближе — капот и то, что под телом
NEAR_POINT = 2.0
#: ПУТИ ХОДА — популяция поля безопасного хода: дуга кривизны k (1/высота глаза) до курса θ, дальше прямо — поворот кончается,
#:   когда путь выпрямился в открытое (Wann & Swapp 2000; Fajen & Warren 2003), и «повернуть в улицу, потом прямо» — один путь.
#:   Кривизна — не круче радиуса 8 высот глаза: какая полоса — дорога, поле пока не читает (роадмап 57), и крутой путь в тротуар
#:   для него так же возможен, как дорога (⊗ до полного поворота руля, 0.3, живьём 09-30 live13w: на малом ходу по прямой крутая
#:   просьба в 27…50% шагов, своя дуга ног заворачивала в припаркованный ряд — все три ноги встали в первых 22…53 м); густо у
#:   прямой, реже к краю (квадрат равномерной сетки): путь — нейрон популяции, голос у каждого один, и густота у прямой — её приор (главное движение —
#:   прямо; ⊗ вес — ширина клетки по кривизне: редкие крутые пути голосовали за десятки прямых, крутая просьба на прямых
#:   кольца 1.2% → 0.1% без него, 09-30); курс, где путь выпрямляется, — восьмая, четверть, половина оборота и разворот. Какую крутизну тело возьмёт на своём ходу, решают ноги (строка «надо повернуть» — спрос на ходу против прожитого
#:   поворота): поле видит все пути, ход падает, пока нужный поворот не станет посильным.
FULL_LOCK = 0.12
_U = np.linspace(-1.0, 1.0, 49)
ARCS = FULL_LOCK * np.sign(_U) * _U * _U
TURNS = np.pi * np.array([0.125, 0.25, 0.5, 1.0])
_K = np.broadcast_to(ARCS[:, None], (ARCS.size, TURNS.size))       # (кривизна × курс)
_TH = np.sign(_K) * TURNS[None, :]                                  # курс — в сторону своей дуги; у прямой ноль
_CURVED = _K != 0.0
_R = np.where(_CURVED, 1.0 / np.where(_CURVED, _K, 1.0), 1.0)       # радиус со знаком (у прямой не читается)
_S_END = np.where(_CURVED, np.abs(_TH * _R), 0.0)                  # длина дуги до выпрямления, высот глаза
_E = np.stack([np.where(_CURVED, _R * np.sin(_TH), 0.0),           # где путь выпрямляется: вперёд · вбок
               np.where(_CURVED, _R * (1.0 - np.cos(_TH)), 0.0)])
_UD = np.stack([np.cos(_TH), np.sin(_TH)])                          # и куда дальше прямо


def along_paths(fwd, side, half) -> np.ndarray:
    """ГДЕ ПУТИ ВСТРЕЧАЮТ ТОЧКИ ЗЕМЛИ (вперёд `fwd` · вбок `side`, высот глаза): (кривизна × курс × точка) — длина пути до
    места, где точка лежит в его полосе ±`half`, высот глаза; ∞ — путь мимо. Путь — дуга до своего курса, дальше прямо."""
    f, s = np.asarray(fwd, dtype=float)[None, None, :], np.asarray(side, dtype=float)[None, None, :]
    R = _R[..., None]
    # дуга: где точка лежит по ходу дуги (угол у центра поворота) и как далеко от неё поперёк
    phi = np.arctan2(f / R, (R - s) / R)
    s_arc = phi * R
    on_arc = (_CURVED[..., None] & (s_arc >= 0.0) & (np.abs(phi) <= np.abs(_TH)[..., None])
              & (np.abs(np.hypot(f, s - R) - np.abs(R)) < half))
    # прямая после выпрямления
    dx, dy = f - _E[0][..., None], s - _E[1][..., None]
    t = dx * _UD[0][..., None] + dy * _UD[1][..., None]
    on_line = (t >= 0.0) & (np.abs(dy * _UD[0][..., None] - dx * _UD[1][..., None]) < half)
    return np.minimum(np.where(on_arc, s_arc, np.inf), np.where(on_line, _S_END[..., None] + t, np.inf))


def path_in_view(hor: float) -> np.ndarray:
    """(кривизна × курс) — длина пути, пока он не ушёл дальше горизонта `hor` (высот глаза): дальше открытость не судится."""
    R = np.abs(_R)
    phi = 2.0 * np.arcsin(np.minimum(1.0, hor / (2.0 * R)))           # дуга уходит за горизонт на этом угле у центра
    ex, eu = _E[0] * _UD[0] + _E[1] * _UD[1], _E[0] ** 2 + _E[1] ** 2
    t = -ex + np.sqrt(np.maximum(0.0, ex * ex - eu + hor * hor))    # прямая после выпрямления — до горизонта
    arc_out = _CURVED & (hor < 2.0 * R) & (phi <= np.abs(_TH))
    return np.where(arc_out, phi * R, _S_END + t)


def path_point(i: int, j: int, s: float) -> tuple:
    """Точка пути (кривизна `i`, курс `j`) на длине `s`: (вперёд, вбок), высот глаза."""
    r = float(_R[i, j])
    if not _CURVED[i, j]:
        return float(s), 0.0
    if s <= float(_S_END[i, j]):
        a = s / r
        return r * np.sin(a), r * (1.0 - np.cos(a))
    d = s - float(_S_END[i, j])
    return float(_E[0][i, j] + d * _UD[0][i, j]), float(_E[1][i, j] + d * _UD[1][i, j])
#: меньше клеток земли, чем спиц в кольце сетчатки, — поток земли не читается (мир не течёт: тело стоит)
from adapters.eye import SPOKES as SPOKES_LEAST  # noqa: E402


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
        from core.primitives import BODY_WINDOW_S, Lived
        self._h = [Lived(BODY_WINDOW_S) for _ in range(int(rings))]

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


def around(m):
    """Клетки сетчатки (кольца × спицы) ⊕ их соседи — кольцо и спица (спицы замкнуты)."""
    return (m | np.roll(m, 1, axis=1) | np.roll(m, -1, axis=1) | np.pad(m, ((1, 0), (0, 0)))[:-1]
            | np.pad(m, ((0, 1), (0, 0)))[1:])


def way_of(G, x, gam, q, near, lines, turn, step_s, norm, area=None, stood=None, held=None, carried=None, hor=None,
           looked=None, tired=0.0, recent=None) -> dict:
    """ПУТЬ — ЗАКОН ЧТЕНИЯ, без метров (Игорь 09-28: «человек не считает дальность, он смотрит скорость набегания»). Клетки:
    места от оси тела (`x` — вправо, `gam` — ниже, рад), доля пути до содержимого за шаг `q`; `near` — насколько содержимое
    клеток ближе земли на своём месте, его точность и судится ли клетка (`nearer`); края на земле `lines` (вперёд · вбок,
    высот глаза: видимые и те, что едут с моим ходом); свой поворот за шаг `turn` (рад, вправо — плюс); ход тела `G` (доля
    высоты глаза за шаг); прожитая настойчивость поля `norm`; `area` — телесный угол клеток, читающих набегание (поток сцены);
    `stood` — что стояло на прошлом шаге; `held` — просвет, который поле держало прошлым шагом (кривизны); `carried` —
    стоявшее прежде, увезённое моим ходом туда, где оно теперь (вперёд · вбок · ниже глаза, высот глаза; `Vision._carry`):
    стоит, пока свидетель не увидит там землю; `hor` — докуда глаз видит края на земле, высот глаза (прожитое, `Vision._way`;
    не дано — верхний дециль краёв этого шага); `looked(рад)` — смотрел ли глаз недавно в это направление, 0…1 (метки
    осмотра); `tired` — насколько устало ожидание тела (0…1, `Wheel.tired`); `recent` — какие из увезённых глаза видели
    недавно (картина той стороны, куда не смотришь, держится, пока свежа, — потом её надо проверить взглядом). Всё — в системе ХОДА: вперёд — туда, куда тело
    идёт (глядя назад — назад).

    СТОИТ то, что ближе земли на своём месте сверх двух своих точностей, на росте тела (ниже горизонта глаза: что выше,
    проходит над ним), и только как вещь — накрывает не одну клетку и держится во времени. Как далеко — `1/(чтение + sin γ)`,
    высот глаза. ОДНО ЧТЕНИЕ — ДОКУДА ПУТЬ ОТКРЫТ, и его читают все звенья (поле безопасного хода — Gibson & Crooks 1938):
    популяция путей (`ARCS` × `TURNS` — дуга до курса, дальше прямо), каждый закрывает стоящее в его полосе, за краем,
    который тело на нём пересечёт, он открыт наполовину, а дальше горизонта открытость не судится; открытость пути — докуда
    он открыт, в мере того, сколько его в виду; каждая кривизна выпрямляется туда, где открыта сильнее. РУКАМ И ВЗГЛЯДУ —
    куда открыто: просветы — холмы популяции (подряд открытые сверх обычного кривизны), между ними ЛАТЕРАЛЬНОЕ ТОРМОЖЕНИЕ —
    холм, чья опора сильнее (вход ⊕ то, что поле держало прошлым шагом), гасит прочие (Ottes, Van Gisbergen & Eggermont 1984;
    Trappenberg et al. 2001), куда открыто — популяционный вектор выбранного холма (Lee, Rohrer & Sparks 1988), настойчивость
    — доля открытого сверх обычного. НОГАМ — три грани того же чтения на пути САМОГО ТЕЛА (полоса ±½ высоты глаза: мир,
    текущий мимо, внимания не стоит — Игорь 09-29): ОТКРЫТО — докуда открыт путь, которым тело идёт (своя дуга — поворот на
    ход; стоящее тело пойдёт туда, куда поле открыто на ЭТОМ шаге), в мере горизонта; ПРОЧЬ — насколько закрыты ВСЕ пути: ни
    один не уводит тело мимо того, что стоит впереди; НАБЕГАНИЕ — того, что стоит на своей дуге, 1/с (медиана набегания его клеток).
    ПОЗАДИ (`behind`) — то же «прочь» в обратную сторону, по тому, что тело знает о ней (околотелесное пространство): куда
    отходить и куда смотреть. ПРОСВЕТ, КУДА ГЛАЗ НЕ СМОТРЕЛ, ПРИЗРАЧЕН (Игорь 10-01: «пока я на него не смотрю, я его почти не
    оцениваю… хочу понять — смотрю»): курс берёт его вполсилы, взгляд он зовёт в полную.
    → {`loom` (None — глаз не читал, 0 — ничего не набегает), `open` · `away` · `behind` (доли 0…1), `flow`, `ground` (1/с), `stood`
    (клетки), `ask` — куда открыто, 1/высота глаза: идущему — в мере прожитой настойчивости, стоящему — как есть (None — не прожито
    или краёв не видно),
    `way` — направление дальней открытой точки выбранного пути в той же мере, рад от оси тела (глазу), `ways` — дальние
    точки прочих просветов с их опорой в доле выбранного [(рад, доля), …], `insist`, `held` — выбранный просвет (кривизны),
    `points` — стоящее этого шага (вперёд · вбок · ниже глаза, высот глаза)}."""
    out = {"loom": None, "open": None, "away": None, "behind": None, "flow": float("nan"), "ground": float("nan"), "way": None,
           "ways": [], "ghost": None,
           "ask": None, "insist": float("nan"), "stood": None, "held": None, "points": None}
    if q is None:
        return out
    if area is not None:
        out["flow"] = float((area * np.maximum(np.nan_to_num(q), 0.0)).sum() / max(float(area.sum()), 1e-12)) / step_s
    out["loom"], out["open"], out["away"], out["behind"] = 0.0, 1.0, 0.0, 0.0   # ничего не набегает, путь открыт
    flows = G > 0.0
    if flows:
        out["ground"] = G / step_s
    eps, sig, judged = near
    stand = judged & (gam > 0.0) & (eps > 2.0 * sig)
    # стоящее — вещь: накрывает не одну клетку (стоит и соседняя по сетчатке) и держится во времени (стояло и на прошлом шаге —
    #   здесь или по соседству: за шаг вещь уходит не дальше соседней клетки). Одиночная клетка одного мига — шум чтения
    stand &= (np.roll(stand, 1, axis=1) | np.roll(stand, -1, axis=1) | np.pad(stand, ((1, 0), (0, 0)))[:-1]
              | np.pad(stand, ((0, 1), (0, 0)))[1:])
    out["stood"] = stand.copy()
    stand &= around(stood) if stood is not None else np.zeros_like(stand)
    R = 1.0 / (eps[stand] + np.sin(gam[stand]))                       # высот глаза вдоль луча
    fwd, side = R * np.cos(x[stand]), R * np.sin(x[stand])
    out["points"] = np.stack([fwd, side, R * np.sin(gam[stand])], axis=1)
    fresh = fwd.size
    fresh_now = np.ones(fresh, dtype=bool)
    if carried is not None and len(carried):
        # стоявшее прежде стоит там, куда его увёз мой ход: у бока тела, где глаза не видят парой, — тоже (околотелесное)
        fwd, side = np.r_[fwd, carried[:, 0]], np.r_[side, carried[:, 1]]
        fresh_now = np.r_[fresh_now, np.ones(len(carried), dtype=bool) if recent is None else np.asarray(recent, dtype=bool)]
    lines = np.zeros((0, 2)) if lines is None else np.asarray(lines, dtype=float)
    toward = 0.0
    hor = float(hor) if hor else (float(np.percentile(lines[:, 0], 90)) if len(lines) else None)

    def own(k) -> np.ndarray:
        """Что стоит в полосе самого тела на дуге `k`."""
        return (np.abs(side - 0.5 * k * fwd * fwd) < BODY_HALF) & (fwd > 0.0)

    def opened_to(m) -> float:
        """Докуда открыт путь тела в мере горизонта: до ближайшего из стоящего в его полосе (`m`)."""
        return 1.0 if not m.any() else (min(1.0, float(fwd[m].min()) / hor) if hor else 0.0)
    # ПУТЬ САМОГО ТЕЛА: своя дуга — поворот на ход, не круче путей поля
    ahead = own(max(-FULL_LOCK, min(FULL_LOCK, float(turn) / G))) if flows else None
    if hor:
        # горизонт — докуда глаз видит края на земле: дальше открытость не судится. Путь вдоль дороги пересекает края позже
        #   всех — он и открыт сильнее: дорога тянет
        far = np.hypot(lines[:, 0], lines[:, 1]) >= NEAR_POINT            # ближе ближней точки — капот и то, что под телом
        view = path_in_view(hor)
        s_st = along_paths(fwd, side, LANE_HALF)                          # стоящее закрывает путь с зазором
        stop = np.minimum(s_st.min(axis=2, initial=np.inf), view)
        # ПРОЧЬ: докуда открыт самый открытый из путей — ни один не уводит мимо того, что стоит ВПЕРЕДИ (дальше ближней точки:
        #   что ближе, то у бока тела — его тело уже минует, и пути оно не закрывает)
        out["away"] = 1.0 - float((np.minimum(np.where(s_st >= NEAR_POINT, s_st, np.inf).min(axis=2, initial=np.inf), view)
                                   / view).max())
        # то же в обратную сторону — по тому, что тело знает о ней и видело недавно: картина стороны, куда не смотришь, держится,
        #   пока свежа (Игорь 10-01: «повернул голову — держишь картину… и периодически смотришь, меняется ли»)
        s_bk = along_paths(-fwd[fresh_now], -side[fresh_now], LANE_HALF)
        out["behind"] = 1.0 - float((np.minimum(np.where(s_bk >= NEAR_POINT, s_bk, np.inf).min(axis=2, initial=np.inf), view)
                                     / view).max())
        # докуда путь открыт, в мере того, сколько его в виду: КАЖДЫЙ край, который тело на нём пересечёт, открывает то, что
        #   за ним, наполовину (открытость множится вдоль пути; пересечения считаются четвертями октавы длины пути — так
        #   сетчатка мерит даль). Одинокий край у тела режет все пути поровну и курса не меняет; иная среда — плитка, разметка,
        #   трава — вся в краях и закрыта; гладкая дорога открыта: край дороги есть граница сред (Игорь 09-29)
        s_ln = along_paths(lines[far, 0], lines[far, 1], BODY_HALF)
        nb = max(1, int(np.ceil(4.0 * np.log2(max(float(view.max()), NEAR_POINT) / NEAR_POINT))))
        met = np.isfinite(s_ln)
        b = np.floor(4.0 * np.log2(np.where(met, np.maximum(s_ln, NEAR_POINT), NEAR_POINT) / NEAR_POINT)).astype(int)
        met &= b < nb
        crossed = np.zeros(view.shape + (nb,), dtype=bool)
        ki, ti, _ni = np.nonzero(met)
        crossed[ki, ti, b[met]] = True
        lo = NEAR_POINT * 2.0 ** (0.25 * np.arange(nb))
        seg = np.clip(np.minimum(lo * 2.0 ** 0.25, stop[..., None]) - lo, 0.0, None)
        opens = (np.minimum(stop, NEAR_POINT) + (HALF_SATURATED ** np.cumsum(crossed, axis=2) * seg).sum(axis=2)) / view
        j = opens.argmax(axis=1)                                          # каждая кривизна выпрямляется туда, где открыта сильнее
        rows = np.arange(ARCS.size)
        opened, reach = opens[rows, j], stop[rows, j]
        over = np.clip(opened - float(opened.mean()), 0.0, None)
        tot, whole = float(over.sum()), float(opened.sum())
        out["insist"] = tot / whole if whole > 0.0 else 0.0

        def aim(w) -> float:
            """Направление дальней открытой точки просвета — популяцией его путей, рад от оси тела."""
            a = np.array([np.arctan2(*path_point(i, int(j[i]), float(reach[i]))[::-1]) for i in np.flatnonzero(w > 0.0)])
            return float((w[w > 0.0] * a).sum() / w[w > 0.0].sum())
        # холмы популяции — подряд открытые сверх обычного кривизны; опора холма — его вход (в мере того, смотрел ли туда глаз:
        #   непосмотренный — вполсилы) ⊕ то, что поле держало там прошлым шагом
        on = over > 0.0
        hill = np.where(on, np.cumsum(on & ~np.r_[False, on[:-1]]), 0)
        nh = int(hill.max())
        raw = np.bincount(hill, weights=over, minlength=nh + 1)
        seen_h = np.ones(nh + 1)
        if looked is not None and nh:
            seen_h[1:] = [looked(aim(over * (hill == h))) for h in range(1, nh + 1)]
        support = raw * (HALF_SATURATED + HALF_SATURATED * seen_h) + np.bincount(
            hill, weights=held if held is not None else np.zeros_like(over), minlength=nh + 1)
        support[0] = 0.0
        best = int(np.argmax(support))
        chosen = over * (hill == best) if tot > 0.0 else over
        out["held"] = chosen
        toward = float((chosen * ARCS).sum() / chosen.sum()) if chosen.sum() > 0.0 else 0.0
        if norm:
            # спрос — в мере прожитой настойчивости поля ⊕ того, насколько закрыт путь самого тела, В МЕРЕ УСТАЛОСТИ ОЖИДАНИЯ:
            #   закрытое впереди тело сперва ждёт — за машиной едут, и это нормально (Игорь 10-01: «главное — стартовать, если
            #   поехала другая»), — и лишь ожидание, которому мир не ответил, отдаёт курс обходу (live15f E1: обход сразу увёл
            #   тело на встречку, 13 касаний); стоящее тело ставит колесо туда, куда пойдёт, в той же мере
            scale = min(1.0, out["insist"] / float(norm) + (1.0 - opened_to(ahead)) * float(tired)) if flows else float(tired)
            out["ask"] = toward * scale
            out["way"] = aim(chosen) * scale if chosen.sum() > 0.0 else 0.0
            # прочие просветы зовут взгляд своей силой в доле выбранного — непосмотренный в полную, посмотренный вполовину
            out["ways"] = [(aim(over * (hill == h)), min(1.0, float(raw[h] / raw[best])) * (1.0 - HALF_SATURATED * seen_h[h]))
                           for h in range(1, nh + 1) if h != best and raw[h] > 0.0]
    if not flows:
        ahead = own(out["ask"] if out["ask"] is not None else 0.0)   # стоящее тело пойдёт туда, куда поставит колесо
    out["open"] = opened_to(ahead)
    qs = q[stand][ahead[:fresh]]
    qs = qs[np.isfinite(qs)]
    if flows and qs.size:
        out["loom"] = max(0.0, float(np.median(qs))) / step_s
    return out


class Vision:
    """От света до снимка мига и его узнавания. Состояния между кадрами — стоячее поле и прожитое шага."""

    def __init__(self, rt):
        self.rt = rt
        self._memo = None                # разложение кадра — по тождеству кадра (`eye_frame`)
        self._look = None                # (разложение, взгляд мига) — прошлый даёт сведение следующему (`look`)
        self._inner = None               # стоячее поле (`adapters/inner_eye`), рождается первым кадром
        from process.saccade import Marks
        self.marks = Marks()             # метки осмотра — память актов взгляда (`process.saccade.Marks`)
        self.frame = None                # разложение кадра, которым поле шагнуло последним (`world_step` раз на кадр)
        self.when = 0.0                  # часы этого кадра, с мира: время источника, иначе часы тела; без обоих часов нет
        self._when_prev = None           # часы прошлого шага — их разность есть время шага для стоячего поля
        self._neck_prev = None           # где голова стояла на теле на прошлом шаге мира, рад
        self._back = None                # смотрит ли голова назад (тело идёт туда, куда смотрит); None — ещё не смотрела
        self._neck_now = 0.0             # где голова стоит на теле на этом шаге, рад
        self.world = None                # прожитое последнего шага мира: shift · surprise · explained · путь
        self._stood = None               # что стояло на прошлом шаге (клетки взгляда): вещь держится во времени
        self._held = None                # просвет, который поле дуг выбрало прошлым шагом: выбор держится, пока открыт
        self._carried = None             # стоявшее прежде: вперёд · вбок · ниже глаза, высот глаза — едет с моим ходом
        self._lines_held = None          # линии на земле, что глаз видел: вперёд · вбок · след клетки, высот глаза — едут с ходом
        self._reach = None               # докуда глаз видит линии вдоль хода — прожитое глаза (`Lived`, окно глаза)
        self._witness = None             # свидетели пути: точность хода и глаз по кольцам ⊕ узор земли глаз (`_way`)
        self.event = False               # событие мира на последнем шаге — неожиданность из ряда вон над своей историей
        self.memorable = False           # памятен ли кадр: событие мира ⊕ заряд разбора (`_appraise_frame`)
        self._appraised = None           # кадр, разобранный аппрайзалом (раз на кадр)
        self._surprise_hist = None       # прожитая неожиданность шага мира (`Lived`)
        self._charge_hist = None         # прожитый заряд момента (`Lived`)

    # ── кадр ─────────────────────────────────────────────────────────────────────────────────────
    def eye_frame(self, image, right=None, fov_deg=None, toe_deg=None, planes=None):
        """Кадр раскладывается один раз на кадр → (arr, frames); память — по тождеству кадров. `fov_deg` · `toe_deg` · `planes`
        — оптика источника (поле глаза, разворот глаз наружу) и порядок плоскостей его кадра из его закона; без закона — глаз
        тела `CAM`, глаза параллельны, плоскости дома (RGB)."""
        from adapters.eye import CAM, default_eye
        # спрошенный без пары берёт снятый с парой: моды левого глаза от пары не зависят, только биение
        memo = self._memo
        if memo is not None and memo[0] is image and (right is None or memo[3] is right):
            return memo[1], memo[2]
        # глаз читает источник как есть: сетка размечена в углах (`docs/eye.md` §4)
        arr = np.asarray(image)
        fr = default_eye().frames(arr, None if right is None else np.asarray(right),
                                  fov_deg=CAM[1] if fov_deg is None else float(fov_deg),
                                  toe_deg=0.0 if toe_deg is None else float(toe_deg),
                                  planes="RGB" if planes is None else str(planes))
        self._memo = (image, arr, fr, right)
        return arr, fr

    def look(self, fr, gaze):
        """ВЗГЛЯД МИГА — одно чтение кадра на миг, как у человека: сетчатка стоит там, куда смотрит глаз (`gaze`, рад в системе
        головы), крупные и мелкие клетки одним чтением (`Eye.look`, `fine=parvo_eye()`). Сведение — от прошлого взгляда: его
        диспаритет там, куда глаз пришёл (грубая ступень лестницы — у зверя вергенция программируется с саккадой из
        предсаккадного сигнала; фовея следующего взгляда меряет малый остаток). Раз на разложение. """
        from adapters.eye import default_eye, parvo_eye
        if self._look is not None and self._look[0] is fr:
            return self._look[1]
        prev = None if self._look is None else self._look[1]
        g = (float(gaze[0]), float(gaze[1]))
        sight = default_eye().look(fr, gaze=g, verge=prev.verge_for(g) if prev is not None else 0.0, fine=parvo_eye())
        self._look = (fr, sight)
        return sight

    def field(self):
        """Стоячее поле — одно на дом, в системе головы (`adapters/inner_eye`)."""
        inner = self._inner
        if inner is None:
            from adapters.inner_eye import InnerEye
            inner = self._inner = InnerEye()
        return inner

    # ── своё движение ⊕ шаг мира ──────────────────────────────────────────────────────────────────
    def feel(self, body=None, at=None, neck=None) -> dict:
        """СВОЁ ДВИЖЕНИЕ ЗА ШАГ — раз на кадр, прежде чем глаз двинется (им глаз и поворачивается навстречу, VOR): часы кадра,
        интегралы тела (`Body.take`: поворот ⊕ тангаж каналов, время) ⊕ поворот шеи — вместе поворот головы за кадр. `at` — время
        мира кадра: на нём тело отдаёт интегралы (одни часы с глазом); None — всё накопленное (запись, камера). `neck` — где
        голова стоит на теле, рад (проприоцепция шеи): голова, обернувшаяся дальше четверти оборота, смотрит НАЗАД, и тело идёт
        туда, куда смотрит (передача — у мира, `carla_host`). → {step_s, took, turn, at, back — голова смотрит назад, flip —
        только что обернулась или вернулась: глаза смотрят с другого конца тела, поле берёт взгляд заново} (без тела — поворота
        нет)."""
        rt = self.rt
        # часы кадра — ими стареет прожитое глаза: время мира источника; без него — часы тела (сумма его тиков); у
        #   источника без тела и без времени (карточка) часов нет — история не стареет
        self.when = float(at) if at is not None else (float(body.t_sum) if body is not None else 0.0)
        step_s = 0.0 if self._when_prev is None else max(0.0, self.when - self._when_prev)   # секунд мира за шаг
        self._when_prev = self.when
        took = turn = None
        if body is not None:
            # одно чтение интегралов тела на шаг, на кадре глаза: поворот — приор поля, время — масштаб хода и шаг
            # пути; доложенное каналами, пока шаг идёт, достанется следующему
            took = body.take(at)
            turn = took[:2]
            if neck is not None:
                # голова на шее: каналы чувствуют поворот ТЕЛА, а поле стоит в системе ГОЛОВЫ — его приор есть поворот
                #   тела ⊕ поворот шеи за тот же шаг (путь и курс тела шея не трогает: `body.advance` берёт одни каналы)
                turn = (turn[0] + (0.0 if self._neck_prev is None else float(neck) - self._neck_prev), turn[1])
                self._neck_prev = float(neck)
        back = neck is not None and abs(float(neck)) > 0.5 * np.pi
        flip = self._back is not None and back != self._back
        return {"step_s": step_s, "took": took, "turn": turn, "at": at, "back": back, "flip": flip}

    def witness_to_dict(self) -> "dict | None":
        """Свидетели пути — прожитая анатомия глаз тела (точность хода и глаз по кольцам ⊕ узор земли пары) и геометрия
        источника, на которой они прожиты (`Sight.source`); переживают сон, как нормы мозжечка."""
        w = self._witness
        if w is None:
            return None
        return {"source": list(w["source"]), "flow": w["flow"].to_list(), "eyes": w["eyes"].to_list(), "D": w["D"].to_list()}

    def witness_from_dict(self, d: dict) -> None:
        from core.primitives import BODY_WINDOW_S, Lived
        n = len(d["flow"])
        # связка прежнего ключа (одна острота, до 10-01): ключ без геометрии не совпадёт ни с одним источником — свидетели
        #   проживутся заново (внешние кольца прожиты широкой камерой, а её нет)
        key = tuple(d["source"]) if "source" in d else (float(d["acuity"]),)
        w = {"source": key, "flow": Precision(n), "eyes": Precision(n), "D": Lived(BODY_WINDOW_S)}
        w["flow"].restore(d["flow"])
        w["eyes"].restore(d["eyes"])
        w["D"].restore(d["D"])
        self._witness = w

    def world_step(self, fr, sight, own, body=None, eye=(0.0, 0.0), saccade: bool = False, neck=None) -> dict:
        """Шаг мира — раз на кадр (узнаётся по разложению `fr`): стоячее поле переносится ходом мира и впитывает ВЗГЛЯД МИГА
        (`sight`). `own` — своё движение за шаг (`feel`): поворот головы — приор чтения хода (от своего поворота поле не
        пугается), охват тела — диапазон ландшафта хода; `eye` — поворот глаза в голове за шаг, рад (копия команды); `saccade`
        — глаз прыгнул: магно молчит (`InnerEye.step`). Прочитанный ход судит мозжечок, и тело делает шаг пути — здесь и больше
        нигде. `neck` — где голова стоит на теле: куда идёт тело в системе головы (фокус расширения). Наружу — прожитое кадра:
        shift · surprise · explained · путь (`_way`) · suppressed."""
        if self.frame is fr:
            return self.world
        rt = self.rt
        step_s, took, turn = own["step_s"], own["took"], own["turn"]
        # куда идёт тело — в системе головы (`body.on_head`): вперёд тела лежит против поворота шеи; голова смотрит назад — тело
        #   идёт назад, и ход течёт оттуда, куда она смотрит. Обернулась — всё, что тело знает о своём пространстве, в системе хода
        #   разворачивается кругом; края и стоявшее на сетчатке — прежнего взгляда
        from process.body import on_head
        back = bool(own["back"])
        if own["flip"] and self._carried is not None:
            self._carried = self._carried * np.array([-1.0, -1.0, 1.0, 1.0])
        if own["flip"]:
            self._lines_held = self._stood = self._held = None
        self._back, self._neck_now = back, 0.0 if neck is None else float(neck)
        forward = on_head(np.pi if back else 0.0, 0.0, self._neck_now)
        # набегает только на тело, которое идёт: у источника без отолитов (стол, доска) тела нет — закон руля и взгляда
        vs = rt._video_stream
        goes = vs is not None and vs._depth_law is not None and "g_lat" in vs._depth_law
        w = self.field().step(sight, turn=turn, eye=eye, saccade=saccade, forward=forward if goes else None)
        fld = self.field()
        self.marks.carry(fld.shift_at, fld.unexplained_at, step_s)   # метки осмотра едут с миром этого шага и тают его остатком
        self.frame = fr
        # прожитое кадра — одним присвоением: тонкий тик тела читает его из своего потока, и словаря без ключей пути он видеть
        #   не должен
        self.world = {"shift": (float(w["shift"][0]), float(w["shift"][1])),
                      "surprise": float(w["surprise"]), "explained": float(w["explained"]),
                      "suppressed": bool(w["suppressed"]),   # магно молчало (саккада): хода мира этот шаг не читали
                      **self._way(sight, took, step_s, body)}
        if body is not None:
            body.advance(took[0], took[2])        # шаг пути — ходом тела, здесь и больше нигде
        # событие кадра — неожиданность шага мира из ряда вон своей истории (`ordinary`); смотреть ≠ запоминать. Шаг, на котором
        #   магно молчало (саккада), неожиданности не знает — и в её историю не входит
        hist = self._surprise_hist
        if hist is None:
            hist = self._surprise_hist = ordinary()
        sp = float(self.world["surprise"])
        # два вопроса — два имени: событие мира кончает место; памятный кадр (событие ⊕ заряд разбора,
        # `_appraise_frame`) кладёт эпизод — место не кончается от того, что тело взволновалось
        self.event = bool(not w["suppressed"] and hist.out_of_ordinary(sp))
        self.memorable = self.event
        if not w["suppressed"]:
            hist.add(sp, self.when)
        t = rt.thing._things                  # объектные файлы едут с миром и гаснут его остатком
        if t is not None:
            # …кроме того, за которым следил взгляд потока (`Stream._select_gaze` держит его яму)
            fld = self.field()
            t.step(fld.shift_at, fld.unexplained_at, attended=rt._gaze_hold["well"])
        return self.world

    def _way(self, sight, took, step_s: float, body=None) -> dict:
        """ПУТЬ — ЧТЕНИЕ ПОЛЯ (`way_of`). Клетку судит тот, чьё содержимое поле объяснило своим ходом (`InnerEye._mu0`: едущее
        само — не мир моего хода). ЗЕМЛЯ — ТО, ЧТО НЕ СТОИТ: стоявшее на прошлом шаге ни в одно чтение земли не входит (вплотную
        к вещи её клетки накрыли бы землю). Два свидетеля одного чтения — насколько содержимое луча ближе земли (`nearer`). ХОД —
        набегание клеток (`InnerEye._q0`, доля пути до содержимого за шаг) сверх узора земли `G·sin γ`, где у клетки есть рычаг
        (фокус расширения `_foe` дальше её ширины); узор — ХОД ТЕЛА (`Body.flow`): глаз тянет его к своему чтению этого шага
        (`ground_of` по клеткам, `Body.see`), между взглядами его несут отолиты; без тела — чтение глаза как есть. ДВА ГЛАЗА —
        диспаритет сверх своего узора `D·sin γ` там, где оба глаза видят одно (слияние не меньше половины); D — анатомия пары
        (разнос глаз на высоту глаза, в масштабе, каким пара читает), прожитая за минуты тела по телесному углу, пока мир течёт:
        вещь у самого тела узора не сдвигает (мерено 09-29 на фургоне: медиана по клеткам с 16 м уходит к фургону, по
        телесному углу держится до 5 м, прожитая — и у бампера). Точность обоих — по кольцам (`Precision`), прожитая, пока мир
        течёт. Места клеток от оси тела, линии мелких клеток (`_lines`), свой поворот за шаг (`took`). Глаз не читал — пути
        нет; `ground` — ход тела и тогда."""
        from adapters.eye import cell_dirs
        from core.primitives import BODY_WINDOW_S, Lived
        fld, cb = self.field(), self.rt._cerebellum
        q, mu = fld._q0, fld._mu0
        if self._stood is not None:
            # ЧТО СТОЯЛО ПРОШЛЫМ ШАГОМ — там, куда его унёс ход поля (на саккаде — переназначение на скачок глаза), а не в клетках
            #   прошлого взгляда: после скачка номера клеток значат другое направление (мерено 10-01 на фургоне: шаг саккады стоял
            #   5.9 клетки против 18.6 следующим шагом того же взгляда; прочтённое картой — 25.4 против 24.4)
            self._stood = fld.carry_cells(self._stood) >= HALF_SATURATED
        if q is None or mu is None or not step_s > 0.0:
            out = way_of(float("nan"), None, None, None, None, None, 0.0, step_s, None)
            if body is not None:
                out["ground"] = float(body.flow)
            return out
        q = np.asarray(q, dtype=float)
        fx, fy = fld._foe
        px, py = cell_dirs(fld._ecc, fld._alpha)
        x, gam = px - fx, fy - py                                     # вправо от оси тела · ниже неё, рад
        sg = np.sin(gam)
        known = np.asarray(sight.seen, dtype=bool) & (np.asarray(mu, dtype=float) < HALF_SATURATED)
        # набегание знает клетка, чей ландшафт его знает и от которой фокус расширения дальше её ширины (у самого фокуса
        #   рычага нет — `InnerEye._looming`)
        moves = known & np.isfinite(q) & (np.hypot(x, gam) >= fld._width[:, None])
        ground = (gam > 0.0) & ~(self._stood if self._stood is not None else np.zeros(gam.shape, dtype=bool))
        seen_g = ground_of(gam, q, moves & ground, SPOKES_LEAST)
        gear = -1.0 if self._back else 1.0                            # ход в системе хода: глядя назад, пятясь — вперёд
        if seen_g is not None and body is not None:
            body.see(gear * seen_g / step_s, step_s)
        G = gear * float(body.flow) * step_s if body is not None else (float("nan") if seen_g is None else seen_g)
        flows = G > 0.0
        # свидетели прожиты на СВОЕЙ камере: геометрия источника — их ключ (`Sight.source`: острота ⊕ полукадр ⊕ разворот глаз;
        #   глаз сменил камеру — точность и узор пары заново)
        wit = self._witness
        if wit is None or wit["source"] != sight.source:
            wit = self._witness = {"source": sight.source, "flow": Precision(gam.shape[0]), "eyes": Precision(gam.shape[0]),
                                   "D": Lived(BODY_WINDOW_S)}
        eq = sq = ed = sd = None
        if flows:
            xq = np.where(moves, q - G * sg, np.nan)                  # ход: набегание сверх земли, доля пути за шаг
            wit["flow"].live(xq, moves & ground, self.when)
            eq, sq = xq / G, wit["flow"].of() / G
        if sight.paired and sight.fuse is not None:
            d = np.asarray(sight.disparity, dtype=float)
            fused = known & (np.asarray(sight.fuse, dtype=float) >= HALF_SATURATED) & np.isfinite(d)
            if flows:
                seen_d = ground_of(gam, d, fused & ground, SPOKES_LEAST, fld._area[:, None])
                if seen_d is not None:
                    wit["D"].add(seen_d, self.when)
            D = wit["D"].center()
            if D is not None and D > 0.0:
                xd = np.where(fused, d - D * sg, np.nan)              # два глаза: диспаритет сверх земли, рад
                if flows:
                    wit["eyes"].live(xd, fused & ground, self.when)
                ed, sd = xd / D, wit["eyes"].of() / D
        now = self._lines(sight, (fx, fy), self._stood)
        # ГОРИЗОНТ — докуда глаз видит линии вдоль хода: верхний дециль их дальности (самая дальняя лежит у точки схода — сотни и
        #   тысячи высот глаза, и при ней всякая дуга, пересекающая линию, открыта одинаково: дорога не тянет, мерено 09-29),
        #   прожитый за окно глаза: вещь, заслонившая дорогу на миг, горизонта не сжимает (у фургона вплотную дальние линии
        #   прячутся за ним, и горизонт этого шага ложился на сам фургон — поле замолкало)
        if self._reach is None:
            self._reach = Lived(EVENT_WINDOW_S)
        if now.b.size:
            self._reach.add(float(np.percentile(1.0 / np.tan(now.b), 90)), self.when)
        turn = float(took[0]) if took is not None else 0.0
        step = gear * float(body.flow) * step_s if body is not None else (G if flows else 0.0)
        pts = self._carry_lines(step, turn, now, (fx, fy))
        carried, cells = self._carry(step, turn, x, gam, fld._width, ed, sd, eq, sq)
        from adapters.eye import default_eye
        fovea = float(default_eye().thf)
        head_of = (np.pi if self._back else 0.0) - self._neck_now      # направление хода → система головы

        def looked(a) -> float:
            """Смотрел ли глаз недавно в направление `a` (рад от оси хода): след метки осмотра не дальше фовеи (0…1)."""
            if not self.marks.acts:
                return 0.0
            m = np.asarray(self.marks.acts, dtype=float)
            near = np.abs(np.remainder(m[:, 0] - (float(a) + head_of) + np.pi, 2.0 * np.pi) - np.pi) <= fovea
            return float(min(1.0, m[near, 2].max())) if near.any() else 0.0
        out = way_of(G, x, gam, q, nearer(ed, sd, eq, sq, gam.shape), pts[:, :2], turn, step_s,
                     cb.limit("insist") if cb is not None else None, fld._area[:, None] * moves, self._stood, self._held,
                     None if carried is None else carried[:, :3], self._reach.center(), looked, self.rt.wheel.tired(),
                     None if carried is None else carried[:, 3] >= self.when - HOLD_MOMENTS * float(self.rt.MOMENT_S))
        self._stood, self._held = out["stood"], out["held"]
        # ПРИЗРАКИ — что один свидетель видит ближе земли, а поле не судит стоящим (далеко от фовеи клетка груба, едущее само
        #   свидетели не согласуют): тело знает, что там что-то есть, но не оценивает, пока не посмотрит (Игорь 10-01: «фургон
        #   сбоку, пока я на него не смотрю, призрачен… хочу понять, как он себя ведёт, — смотрю»). Взгляд зовёт призрак, если
        #   он у пути тела (с зазором) впереди: что заходит в траекторию, то и надо рассмотреть
        e = np.full(gam.shape, np.nan)
        if eq is not None:
            e = np.where(np.isfinite(eq) & np.isfinite(np.broadcast_to(sq, gam.shape)) & (eq > 2.0 * sq), eq, e)
        if ed is not None:
            e = np.where(np.isfinite(ed) & np.isfinite(np.broadcast_to(sd, gam.shape)) & (ed > 2.0 * sd), ed, e)
        cand = np.isfinite(e) & (gam > 0.0) & ~out["stood"] & (np.hypot(px, py) > fovea)
        R = np.where(cand, 1.0 / np.maximum(np.nan_to_num(e) + sg, 1e-6), 0.0)
        k = max(-FULL_LOCK, min(FULL_LOCK, turn / G)) if flows else 0.0
        gf, gs = R * np.cos(x), R * np.sin(x)
        out["ghost"] = cand & (gf > 0.0) & (np.abs(gs - 0.5 * k * gf * gf) < LANE_HALF + BODY_HALF) & (
            R < (self._reach.center() or np.inf))
        # что глаза видят стоящим теперь, едет дальше свежим, а прежнее — там, где свежего нет
        kept = None if carried is None else carried[~(cells[2] & out["stood"][cells[0], cells[1]])]
        fresh = None if out["points"] is None else np.c_[out["points"], np.full(len(out["points"]), self.when)]
        self._carried = fresh if kept is None or not len(kept) else (kept if fresh is None else np.r_[fresh, kept])
        if body is not None:
            out["ground"] = float(body.flow)       # ход тела, 1/с — и стоящего, и пятящегося
        return out

    def _carry(self, step, turn, x, gam, width, ed, sd, eq, sq) -> tuple:
        """СТОЯЩЕЕ ЕДЕТ С МОИМ ХОДОМ (пространственное обновление; околотелесное пространство — Graziano & Gross 1994…98: что
        увидено впереди, держится и у бока тела, где двух глаз уже нет): стоявшее прежде сдвигается на шаг тела `step` (высот
        глаза, пятясь — назад) и поворот каналов `turn` (вправо — плюс) и стоит, пока свидетель не увидит на его месте землю —
        глаза, где видят парой (чтение не дальше своей точности от узора), ход — где глаз нет; минованное (позади глаза дальше
        его высоты) уходит. → (увезённое: вперёд · вбок · ниже глаза; (кольцо, спица, легло ли во взгляд) каждого) или
        (None, None)."""
        c = self._carried
        if c is None or not len(c):
            return None, None
        f, s = c[:, 0] - step, c[:, 1]
        ct, st = np.cos(turn), np.sin(turn)
        c = np.stack([f * ct + s * st, -f * st + s * ct, c[:, 2], c[:, 3]], axis=1)
        # минованное и то, на что глаз сейчас не смотрит, остаётся знанием тела о своём пространстве (Игорь 10-01: «повернул
        #   голову — в голове держишь картину, что было перед тобой»): пока лежит в пространстве, где тело может развернуться, —
        #   ближе длины самого крутого пути до разворота (`π / FULL_LOCK`) или горизонта, если тот дальше. Не горизонт этого
        #   взгляда: обернувшись, тело видит назад короче и забывало фургон впереди раньше, чем от него отошло (live15e E2:
        #   голова оборачивалась четырежды, стоянка 58 с)
        hor = self._reach.center() if self._reach is not None else None
        c = c[np.hypot(c[:, 0], c[:, 1]) < max(float(hor or 0.0), np.pi / FULL_LOCK)]
        if not len(c):
            return None, None
        cx = np.arctan2(c[:, 1], c[:, 0])
        cg = np.arctan2(c[:, 2], np.hypot(c[:, 0], c[:, 1]))              # (4-й столбец — когда глаза видели его)
        d = np.hypot(x[None] - cx[:, None, None], gam[None] - cg[:, None, None]).reshape(len(c), -1)
        flat = d.argmin(axis=1)
        r, k = np.unravel_index(flat, x.shape)
        seen = d[np.arange(len(c)), flat] <= width[r]               # легло в клетку взгляда
        ground = np.zeros(x.shape, dtype=bool)
        eyes = np.zeros(x.shape, dtype=bool)
        if ed is not None:
            eyes = np.isfinite(ed) & np.isfinite(sd)
            ground |= eyes & (ed <= sd)
        if eq is not None:
            ground |= ~eyes & np.isfinite(eq) & np.isfinite(sq) & (eq <= sq)
        keep = ~(seen & ground[r, k])
        c, r, k, seen = c[keep], r[keep], k[keep], seen[keep]
        if not len(c):
            return None, None
        return c, (r, k, seen)                                       # вне взгляда оно держится памятью хода

    def _carry_lines(self, step, turn, now, foe) -> np.ndarray:
        """ЛИНИИ ЕДУТ С МОИМ ХОДОМ (Игорь 09-29: «в следующий миг это кусок того же самого + сдвиг + новое»): прежние точки
        линий лежат на земле и сдвигаются на шаг тела `step` и поворот каналов `turn` — на земле скачок глаза масштаба не
        меняет, и то же остаётся тем же (на сетчатке тот же кусок после скачка ложится на клетки другого размера и звучит
        иначе: плотный слой мелких клеток переставлял линии на шаге саккады, как и мгновенный взгляд, — 97 клеток против 18,
        мерено 09-29); новое — линии, что глаз видит сейчас (`now`), — встаёт на их место, а прежнюю точку снимает лишь
        свидетель не грубее: клетка этого взгляда, чей след на земле не шире её следа, видит там не линию (склейка через саккаду
        по надёжности — Wolf & Schütz 2015; Ganmor, Landy & Simoncelli 2015); минованное (позади глаза) уходит. → (вперёд ·
        вбок · след клетки, высот глаза) — держимые и свежие."""
        from adapters.eye import TWO_PI, parvo_eye
        fr = 1.0 / np.tan(now.b)
        fresh = np.stack([fr, fr * np.tan(now.x), now.foot], axis=1)
        c = self._lines_held
        if c is not None and len(c):
            f, s = c[:, 0] - step, c[:, 1]
            ct, st = np.cos(turn), np.sin(turn)
            c = np.stack([f * ct + s * st, -f * st + s * ct, c[:, 2]], axis=1)
            c = c[c[:, 0] > 0.0]
            # где каждая держимая точка лежит на мелкой сетке этого взгляда
            gx, gy = np.arctan2(c[:, 1], c[:, 0]) + float(foe[0]), float(foe[1]) - np.arctan2(1.0, c[:, 0])
            edge = np.asarray(parvo_eye()._ang[1], dtype=float)
            r = np.searchsorted(edge, np.hypot(gx, gy), side="right") - 1
            step_a = TWO_PI / float(now.line.shape[1])
            k = (np.floor((np.arctan2(gy, gx) % TWO_PI + 0.5 * step_a) / step_a).astype(int)) % now.line.shape[1]
            inside = (r >= 0) & (r < now.line.shape[0])
            ri, ki = np.where(inside, r, 0), np.where(inside, k, 0)
            witness = inside & now.seen[ri, ki] & (now.line[ri, ki] | (now.foot_all[ri, ki] <= c[:, 2]))
            c, cell = c[~witness], np.where(inside, ri * now.line.shape[1] + ki, -1)[~witness]
            # держимое одной клетки — одно: самое резкое
            o = np.lexsort((c[:, 2], cell))
            c, cell = c[o], cell[o]
            first = (cell < 0) | np.r_[True, cell[1:] != cell[:-1]]
            fresh = np.r_[fresh, c[first]]
        self._lines_held = fresh
        return fresh

    def _lines(self, sight, foe, stood=None) -> SimpleNamespace:
        """КРАЯ НА ЗЕМЛЕ, КОТОРЫЕ ГЛАЗ ВИДИТ СЕЙЧАС — мелкие клетки взгляда под горизонтом, чья энергия ОРИЕНТИРОВАНА: лежит
        вдоль одной оси, какой бы та ни была (вектор энергии по ориентациям, `|Σ E_θ·e^{2iθ}|`: у фактуры без оси он гасит себя
        сам; не ниже половины сильнейшего в кадре — 99-й перцентиль), и край — ВЕЩЬ, А НЕ КЛЕТКА (тот же закон, что у стоящего):
        он тянется вдоль себя дальше своей ширины — оба соседа по его собственной оси тоже ориентированы той же осью; зерно
        асфальта, пятно, блик оси не держат. Край дороги — граница сред, и на земле она видна линией (Игорь 09-29); вдоль хода
        края держат тело на дороге (Lee & Lishman 1977; Beall & Loomis 1996), а изгиб виден краем ПОПЕРЁК хода — кромкой,
        пересекающей путь (точка касания — Land & Lee 1994). Край лежит НА ЗЕМЛЕ: мелкая клетка, чья крупная стояла прошлым
        шагом (`stood`, с соседями), земли не видит — грани стоящей вещи на землю не ложатся (у фургона они расходились веером
        за него и закрывали обход). След клетки на земле — её ширина на дальности её луча, высот глаза. → (вправо · ниже фокуса краёв `x` · `b`, рад; их след `foot`; мелкая сетка этого взгляда — видит ли клетка землю
        `seen`, край ли она `line`, её след `foot_all`)."""
        from adapters.eye import TWO_PI, _torch, default_eye
        torch, dev = _torch()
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
        if stood is not None:
            keep &= ~around(stood).reshape(-1)[self.field()._dev().fine.parent[:n].cpu().numpy()]
        e, phi = np.hypot(c, s), 0.5 * np.arctan2(s, c)
        line = keep & (e >= HALF_SATURATED * float(np.percentile(e[keep], 99))) if keep.any() else keep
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
        foot = w / np.sin(np.clip(b, 1e-6, None))
        return SimpleNamespace(x=x[whole], b=b[whole], foot=foot[whole], seen=keep, line=whole, foot_all=foot)

    # ── фиксация ─────────────────────────────────────────────────────────────────────────────────
    def _appraise_frame(self, sight) -> None:
        """Кадр разбирается один раз — остатком шага мира: своё движение вычло само поле, остаётся «что изменилось
        в мире», и оно двигает химию тем же разбором, что текст и звук, — ВХОДОМ, если это событие мира (неожиданность из ряда
        вон своей истории): поток кадров не есть поток реплик, и обычный кадр, толкая химию, как реплика, пять раз в секунду
        загонял её в углы коридора (роадмап 77). Здесь же решается, памятен ли кадр. Пустой (плоский) кадр — молчащий канал,
        разбирать в нём нечего; шаг, на котором магно молчало (саккада), остатка не мерил."""
        if not bool(sight.fine.z.abs().any()) or self.world["suppressed"]:   # плоский взгляд — канал молчит
            return
        wf = self.frame
        if wf is None or wf is self._appraised:
            return
        self._appraised = wf
        if self.event:
            self.rt._appraise_and_apply(float(self.world["surprise"]))
        # …и заряд момента делает кадр памятным сверх события мира (`world_step`): всплеск валентности из ряда вон своей
        #   истории — тем же правилом (`ordinary`)
        c_hist = self._charge_hist
        if c_hist is None:
            c_hist = self._charge_hist = ordinary()
        val = abs(float(self.rt.loop.state.valence))
        if c_hist.out_of_ordinary(val):
            self.memorable = True
        c_hist.add(val, self.when)

    # ── два пути мига ────────────────────────────────────────────────────────────────────────────
    def look_moment(self, frame, label=None, frame_right=None, gaze=(0.0, 0.0), body=None,
                    extent: float = 0.0, at=None, own=None, eye=(0.0, 0.0), saccade: bool = False,
                    neck=None, fov_deg=None, toe_deg=None, planes=None) -> dict:
        """Миг мира — ОДИН ВЗГЛЯД: кадр раскладывается, глаз читает его там, куда смотрит (`gaze`, рад в системе головы; куда
        смотреть, решил зовущий — `Stream`), поле шагает этим взглядом, вид мига идёт в яму вещи по непрерывности, раскладка
        места — картой головы. Наружу — снимок мига: всё, что нужно узнаванию (`recognise_moment`), не заглядывая в живые органы.

        `own` — своё движение за шаг (`feel`; не дано — чувствуется здесь); `eye` — поворот глаза в голове за шаг; `saccade` —
        глаз прыгнул. `extent` — протяжённость того, на что взгляд сел (рад); `body` — тело с одометрией (его каналы — поворот
        головы, шаг мира читает его ход и двигает его, его положение — файл места); `label` — слово учителя об этом миге (оно
        цепляется к тому, что осело, `_dig_thing`); `at` — время мира кадра. `fov_deg` · `toe_deg` · `planes` — закон
        источника."""
        arr, fr = self.eye_frame(frame, frame_right, fov_deg, toe_deg, planes)
        own = own if own is not None else self.feel(body, at, neck)
        sight = self.look(fr, gaze)
        world = self.world_step(fr, sight, own, body, eye, saccade, neck)
        self.marks.inspect(sight.gaze)
        # ЛИЧНОСТЬ ВЕЩИ — с ПОЛЯ: плотный слой мелких клеток у взгляда, всем его полем (`InnerEye.view`; вентральный путь —
        #   парво): слова учителя — места и вещи сцены, и узнаются они всем видом (мерено 09-27: фовея 2.5° — своё 1 · чужое 10 из
        #   284; всё поле — 39 · 3 из 239); вид мира, каким его держит поле, узнаёт лучше вида мига (10-01: 114 · 21 против 75 · 85)
        view = self.field().view()
        self._appraise_frame(sight)
        act = (float(sight.gaze[0]), float(sight.gaze[1]))
        # вид мига идёт в яму вещи: «та же вещь» — по непрерывности взгляда, а не по имени; часы ямы — часы кадра
        dug = self.rt.thing._dig_thing([view], label=label, at=act, extent=float(extent))
        from adapters.eye import head_view
        fld = self.field()                         # карта головы — с поля: громкость его мод ⊕ цвет его поверхности
        head = head_view(sight, np.abs(fld.V.detach().cpu().numpy()), fld.coarse_col())
        layout = self.rt.place._scene_layout(head)
        # матрицы проекций узнавания (вид вещи и раскладка места — в ядро и гиппокамп) строятся здесь, вне замка ядра: узнавание
        #   под замком их только читает
        bc = self.rt.substrate.belief_core
        for p in ([bc._projector] if bc is not None else []) + [self.rt.place._place_proj()]:
            p.prepare(int(view.numel()) if hasattr(view, "numel") else int(np.asarray(view).size))
            p.prepare(int(layout.size))
        # снимок мига: событие и памятность — этого кадра. «Есть ли пара» (`paired`) спрашивается у глаза, а не у того, кто
        # передал кадры: правый кадр может прийти и не дать биения. Без пары дальность — nan, сведение — ноль
        return {"layout": layout,                 # раскладка места — периферия карты головы
                "head": head,            # карта головы этого взгляда — ожидание места ему (`Stream`)
                "world": world,          # прожитое кадра: шаг мира взглядом мига
                "event": bool(self.event),
                "cut_since": float(world["surprise"]) >= 1.0, "memorable": bool(self.memorable),
                "view": view, "dug": dug, "label": label,
                "paired": bool(sight.paired),
                "pose": None if body is None else (float(body.x), float(body.y), float(body.heading)),
                "body": body,
                # взгляд этого мига наружу: куда смотрел (рад), сведение и сам взгляд — им пробы спрашивают дальность
                "look": {"act": act, "verge": sight.verge_norm, "sight": sight}}

    def recognise_moment(self, m: dict) -> dict:
        """Узнавание и память мига по его снимку (`look_moment`), под замком ядра: что это (`_read_dug` — ядро вещей,
        каким оно было до рытья), вещь — узлом общего ядра, где я (`_place_moment` — по раскладке и позе того мига; поправку
        позы место кладёт телу, вносит её хозяин), эпизод место ⊗ вещь. В такте глаза, подряд: миг узнаётся ~0.4 мс (мерено
        09-27 на записи кольца)."""
        if m["label"]:
            self.rt.ear.hearing.code(m["label"])   # незнакомое слово учителя рот произносит секундами — до замка ядра
        with self.rt._core:                         # одна сессия записи ядра и гиппокампа
            return self._recognise(m)

    def _recognise(self, m: dict) -> dict:
        from process.body import Pose
        rt = self.rt
        pose = m["pose"]
        snap = Pose(*pose) if pose is not None else None
        # два чтения одного кадра, два органа: осмотр фовеи отвечает «что это», раскладка всего поля — «какое это
        # место» (раз на кадр, не на фиксацию)
        laid = rt.thing._read_dug(m["dug"])
        # наверх идёт только осевшее: вещь входит узлом в общее ядро ПО ПРАВУ — названа учителем, узнана как
        # названная или кадр памятен (событие мира ⊕ заряд разбора, из снимка мига); безымянный взгляд живёт на
        # своём этаже и мысль не толкает. Вещь — прежде места: конец толчка мысли — последний вошедший в окно узел, и
        # им должна быть самая крупная единица мига (место содержит вещь), иначе мысль по карте не начинается
        if m["label"] or laid["name"] or m["memorable"]:
            rt.thing.publish_thing(laid["key"], word=m["label"], seen=laid["name"], view=m["view"])
        place = rt.place._place_moment(m["layout"], snap, m["event"], m["cut_since"])
        if snap is not None and (snap.x, snap.y, snap.heading) != tuple(pose):
            m["body"].post_fix(pose, (snap.x, snap.y, snap.heading))
        # где я ⊗ что здесь стоит — один эпизод
        rt.episodes._lay_episode(place, m["view"], event=m["event"], memorable=m["memorable"])
        return {"paired": m["paired"],
                "world": m["world"],     # прожитое кадра: шаг мира прямым взглядом
                "place": place,          # какое это место — «я это видел» или только что положенный вид
                "thing": laid["key"]}    # яма, в которую лёг осмотр (`t{n}`) — её файл держит взгляд потока
