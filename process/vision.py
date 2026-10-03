"""Зрение — орган одного дома (`rt.vision`): кадр раскладывается один раз, ОДИН ВЗГЛЯД НА МИГ (`look`: сетчатка там, куда
смотрит глаз, оба класса клеток одним чтением), стоячее поле шагает ходом мира этим взглядом, миг смотрит (`look_moment`) и
узнаётся (`recognise_moment`). Дому остаётся дверь пикселей (`feed_video_frame`), поток мигов и тело; этажи вещи и места,
взгляд, эпизоды — соседние органы (`process/`).

ПУТЬ — ЧТЕНИЕ ПОЛЯ, БЕЗ МЕТРОВ (Игорь 09-28: «человек не считает дальность, он смотрит скорость набегания»; `_way`). Один
принцип: СТОИТ ТО, ЧТО БЛИЖЕ ЗЕМЛИ НА СВОЁМ МЕСТЕ (земля — чем ниже под горизонтом, тем ближе: её узор). Это одно чтение
читают два свидетеля (Игорь 09-29: «с 2 глаз брать больше, чем дальность»): ДВА ГЛАЗА — её диспаритет больше земного, ХОД —
клетка набегает быстрее земли на своём месте; каждый в точности своего кольца сетчатки. Судят глаза, ход их проверяет, где сам
читает; земля — то, что не стоит. КРАЙ на земле — граница сред: ориентированная энергия мелких клеток, тянущаяся вдоль себя
(`_lines`): докуда они видны вдоль хода, дотуда глаз видит землю. И одно чтение на все звенья — ОДНО ПОЛЕ НАД НАПРАВЛЕНИЯМИ
(поле безопасного хода — Gibson & Crooks 1938): сколько ходу до встречи в каждом направлении, по набеганию того, что стоит;
рукам и взгляду — куда открыто, ногам — открыто ли вдоль хода, закрыты ли все направления и что набегает на ходу (`way_of`). Едущее само (поле не объяснило
его своим ходом) пути не закрывает: его зовёт взгляд, и там, где глаза не видят парой (периферия), стоящего нет.

Что орган держит: разложение текущего кадра (по тождеству объекта), взгляд мига, стоячее поле, прожитое последнего шага мира
(`world`), событие мира и памятность кадра (`event` · `memorable`), истории неожиданности и заряда (`Lived`), свидетелей пути
(точность хода и глаз по кольцам, узор земли глаз).
"""
from __future__ import annotations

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


#: ТЕЛО на своём ходу — ±½ высоты глаза вбок: стоящее закрывает те направления, в которых тело его заденет; что в ±1 — у пути
#:   (призрак у пути зовёт взгляд). Ростом тело — до своего глаза: что выше горизонта глаза, проходит над ним
BODY_HALF, LANE_HALF = 0.5, 1.0
#: БЛИЖНЯЯ ТОЧКА — откуда глаз видит землю перед телом, высот глаза (Land & Horwood 1995): ближе — капот и то, что под телом
NEAR_POINT = 2.0
#: ПРЕДЕЛ РУЛЯ — кривизна не круче радиуса 8 высот глаза (1/высота глаза): какая полоса — дорога, поле пока не читает
#:   (роадмап 57), и крутой путь в тротуар для него так же возможен, как дорога (⊗ полный поворот руля 0.3, живьём 09-30 live13w:
#:   своя дуга ног заворачивала в припаркованный ряд)
FULL_LOCK = 0.12
#: НАПРАВЛЕНИЯ ПУТИ — от хода тела, туда, куда глаз дотягивается со своим диапазоном (орбита ⊕ свой ход глаза), шагом фовеи:
#:   поле безопасного хода — над направлениями, не над дугами в метрах (Gibson & Crooks 1938; Игорь 09-28: «человек не считает
#:   дальность, он смотрит скорость набегания»)
from adapters.eye import EYE_ORBIT_DEG, EYE_RANGE_DEG, EYE_REST_DEG, FOVEA_HALF_DEG  # noqa: E402
PATH_DIRS = np.radians(np.arange(-(EYE_ORBIT_DEG + EYE_RANGE_DEG), EYE_ORBIT_DEG + EYE_RANGE_DEG + 1e-9, FOVEA_HALF_DEG))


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


def way_of(G, x, gam, q, near, turn, step_s, norm, area=None, stood=None, held=None, hor=None, tired=0.0, carried=None,
           edges=None, far=None) -> dict:
    """ПУТЬ — ОДНО ПОЛЕ НАД НАПРАВЛЕНИЯМИ (Игорь 10-02: «пять механизмов… должны эмерджентно выводиться»), без метров (09-28:
    «человек не считает дальность, он смотрит скорость набегания»). Клетки: места от оси тела (`x` — вправо, `gam` — ниже,
    рад), доля пути до содержимого за шаг `q`; `near` — насколько содержимое клеток ближе земли на своём месте, его точность и
    судится ли клетка (`nearer`); свой поворот за шаг `turn` (рад, вправо — плюс); ход тела `G` (доля высоты глаза за шаг);
    прожитая настойчивость поля `norm`; `area` — телесный угол клеток, читающих набегание (поток сцены); `stood` — что стояло на
    прошлом шаге (его держит перенос поля); `held` — состояние карты направлений прошлого шага; `hor` — докуда глаз видит землю
    вдоль хода, высот глаза (прожитое, `Vision._way`); `tired` — насколько устало ожидание тела (`Wheel.tired`); `carried` — стоявшее прежде, увезённое моим ходом туда, где оно теперь
    (вперёд · вбок · ниже глаза, высот глаза; `Vision._carry`): стоит, пока свидетель не увидит там землю; `edges` — края на
    земле этого взгляда (вправо · ниже фокуса, рад; `Vision._lines`); `far` — дальняя точка своей линии прошлого шага, увезённая
    моим ходом (вперёд · вбок, высот глаза). Всё — в системе
    ХОДА: вперёд — туда, куда тело идёт (глядя назад — назад).

    СТОИТ то, что ближе земли на своём месте сверх двух своих точностей, на росте тела (ниже горизонта глаза), и только как вещь —
    накрывает не одну клетку и стояло прошлым шагом. ОТКРЫТОСТЬ НАПРАВЛЕНИЯ — сколько пути до встречи в нём, в мере горизонта:
    стоящая клетка лежит в `1/(чтение + sin γ)` высот глаза (то же чтение двух свидетелей — глаза читают его и стоя) и закрывает
    направления, которые тело на пути к ней заденет, — в угле его полуширины на той дали (близкое закрывает больше направлений
    само), до доли своей дали в горизонте. Выбор — холм открытого сверх обычного: ЛАТЕРАЛЬНОЕ ТОРМОЖЕНИЕ (Ottes, Van Gisbergen & Eggermont 1984;
    Trappenberg et al. 2001), опора холма — его вход ⊕ прошлое состояние той же карты, повёрнутое моим поворотом (карта держит
    себя сама); куда открыто — популяционный вектор холма (Lee, Rohrer & Sparks 1988). НОГАМ — грани того же поля: ОТКРЫТО —
    туда, куда тело пойдёт (идущему — вдоль хода, стоящему — куда его ставят руки), ПРОЧЬ — насколько закрыты все направления,
    НАБЕГАНИЕ — того, что стоит на ходу, 1/с. О заде поле не знает:
    ПОЗАДИ — ноль. → {`loom`, `open` · `away` · `behind` (доли 0…1), `flow`, `ground` (1/с), `stood` (клетки), `ask` — дуга к
    хорде выбранного направления, 1/высота глаза, в мере настойчивости (None — не прожито или горизонта нет), `way` — выбранное
    направление в той же мере, рад от оси тела (глазу), `ways` — прочие холмы [(рад, доля), …], `insist`, `held` — карта
    выбранного, `points` — None}."""
    out = {"loom": None, "open": None, "away": None, "behind": None, "flow": float("nan"), "ground": float("nan"), "way": None,
           "ways": [], "ghost": None, "ask": None, "insist": float("nan"), "stood": None, "held": None, "points": None,
           "far": far}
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
    #   здесь или по соседству). Одиночная клетка одного мига — шум чтения
    stand &= (np.roll(stand, 1, axis=1) | np.roll(stand, -1, axis=1) | np.pad(stand, ((1, 0), (0, 0)))[:-1]
              | np.pad(stand, ((0, 1), (0, 0)))[1:])
    out["stood"] = stand.copy()
    stand &= around(stood) if stood is not None else np.zeros_like(stand)
    if not hor:
        return out
    # ДАЛЬ СТОЯЩЕГО — то же одно чтение двух свидетелей, «насколько ближе земли»: `1/(чтение + sin γ)` высот глаза вдоль луча;
    #   глаза читают его и у стоящего тела (набегания стоя нет: дальность из одного набегания делала путь стоящему всегда
    #   открытым — live18: у фургона тело трогалось 90…124 раза в минуту и стояло до 112 с)
    reach = (1.0 / np.maximum(eps + np.sin(gam), 1e-9))[stand]
    xs, qs = x[stand], q[stand]
    # СТОЯЩЕЕ ЕДЕТ С МОИМ ХОДОМ: что глаза видели стоящим, лежит там, куда его увёз мой ход, и закрывает направления так же,
    #   как стоящее этого взгляда (вплотную к вещи глаз её не читает — live19: тело давило в фургон при «открыто 1.0»)
    out["points"] = np.stack([reach * np.cos(xs), reach * np.sin(xs), reach * np.sin(gam[stand])], axis=1)
    if carried is not None and len(carried):
        ahead_c = carried[:, 0] > 0.0
        cf, cs = carried[ahead_c, 0], carried[ahead_c, 1]
        reach = np.r_[reach, np.hypot(cf, cs)]
        xs = np.r_[xs, np.arctan2(cs, cf)]
        qs = np.r_[qs, np.full(cf.size, np.nan)]
    half = np.arctan(BODY_HALF / reach)                           # полуширина тела на той дали
    # ПУТЬ К НАПРАВЛЕНИЮ — СВОЯ ДУГА ТЕЛА: к θ на горизонте, κ = 2 sin θ / горизонт, не круче предела руля — у тела все пути почти
    #   прямы (вбок сразу оно не может), вдали это луч; что стоит в полосе этой дуги, закрывает направление (лучом ближняя
    #   фактура закрывала одно «прямо», и бока казались открытыми — на прямых спрос уходил на встречку)
    hor = float(hor)
    kap = np.clip(2.0 * np.sin(PATH_DIRS) / hor, -FULL_LOCK, FULL_LOCK)

    def on_arc(f, sd) -> np.ndarray:
        """(точки × направления) — лежит ли точка (вперёд `f` · вбок `sd`, высот глаза) в полосе тела на дуге направления."""
        return (np.abs(sd[:, None] - 0.5 * kap[None, :] * f[:, None] ** 2) < BODY_HALF) & (f[:, None] > 0.0)
    shut = on_arc(reach * np.cos(xs), reach * np.sin(xs))
    stop = np.where(shut, np.minimum(reach, hor)[:, None], hor).min(axis=0, initial=hor)
    # КРАЙ НА ЗЕМЛЕ — граница сред, видная линией (Игорь 09-29): путь открыт целиком до первого края, который тело на нём
    #   пересечёт, и каждый следующий открывает дальнейшее наполовину (пересечения — четвертями октавы дали от ближней точки),
    #   до стоящего или горизонта: дорога, гладкая между своими краями, открыта дальше всего, и изгиб виден краем поперёк хода
    nb = max(1, int(np.ceil(4.0 * np.log2(max(hor, NEAR_POINT) / NEAR_POINT))))
    crossed = np.zeros((PATH_DIRS.size, nb), dtype=bool)
    if edges is not None and len(edges[0]):
        er = 1.0 / np.tan(np.clip(edges[1], 1e-6, None))
        far = er >= NEAR_POINT
        er, ex = er[far], edges[0][far]
        bins = np.floor(4.0 * np.log2(er / NEAR_POINT)).astype(int)
        hit = on_arc(er, er * np.tan(ex)) & (bins[:, None] < nb)
        pi, di = np.nonzero(hit)
        crossed[di, bins[pi]] = True
    lo = NEAR_POINT * 2.0 ** (0.25 * np.arange(nb))
    seg = np.clip(np.minimum(lo * 2.0 ** 0.25, stop[:, None]) - lo, 0.0, None)
    opened = (np.minimum(stop, NEAR_POINT) + (HALF_SATURATED ** np.cumsum(crossed, axis=1) * seg).sum(axis=1)) / hor
    # НОГАМ — только то, обо что тело ударится: о край не тормозят (live22: край, режущий открытость всех направлений, держал
    #   «прочь» 0.8 за 20 м до фургона, и тело простояло 104 с); край ведёт выбор — руки и взгляд
    bump = stop / hor
    over = np.clip(opened - float(opened.mean()), 0.0, None)
    tot, whole = float(over.sum()), float(opened.sum())
    out["insist"] = tot / whole if whole > 0.0 else 0.0
    # холмы — подряд открытые сверх обычного направления; опора — вход ⊕ прошлое состояние карты, повёрнутое моим поворотом
    prev = (np.interp(PATH_DIRS + float(turn), PATH_DIRS, held, left=0.0, right=0.0)
            if held is not None else np.zeros_like(opened))
    on = over > 0.0
    hill = np.where(on, np.cumsum(on & ~np.r_[False, on[:-1]]), 0)
    nh = int(hill.max())
    raw = np.bincount(hill, weights=over, minlength=nh + 1)
    support = raw + np.bincount(hill, weights=prev, minlength=nh + 1)
    support[0] = 0.0
    best = int(np.argmax(support))
    chosen = over * (hill == best) if tot > 0.0 else over
    out["held"] = chosen

    def aim(w) -> float:
        """Популяционный вектор холма — направление, рад от оси тела."""
        return float((w * PATH_DIRS).sum() / w.sum()) if w.sum() > 0.0 else 0.0
    # ВНУТРИ ПРОСВЕТА ТЕЛО ИДЁТ, КАК ШЛО: главное движение — прямо (Игорь 09-24), звено у базы — выбор весит базой «прямо»
    #   шириной полутела на ближней точке; на ровной открытости тело продолжает свой ход
    base = np.exp(-0.5 * (PATH_DIRS / np.arctan(BODY_HALF / NEAR_POINT)) ** 2)
    th = aim(chosen * base) if float((chosen * base).sum()) > 1e-12 else aim(chosen)
    own = float(np.interp(0.0, PATH_DIRS, opened))                # открыто вдоль хода (с краем — спросу)
    # СВОЯ МИРОВАЯ ЛИНИЯ (Игорь 10-03: «линия, которая исходит мысленно из тела… тело делает всё, чтобы соответствовать ей»):
    #   дальняя точка — на ДОРОГЕ (одни края, без стоящего: куда дорога идёт, той же базой «прямо»), там, куда ложится взгляд
    #   в покое (Salvucci & Gray 2004; Tuhkanen et al. 2019: взгляд на будущем пути); её везёт мой ход, свежее чтение дороги
    #   подправляет за самый долгий лаг тела, достигнутая (ближе половины своей дали) ставится заново
    from process.muscle import LAGS
    seg_r = np.clip(np.minimum(lo * 2.0 ** 0.25, hor) - lo, 0.0, None)
    road = (NEAR_POINT + (HALF_SATURATED ** np.cumsum(crossed, axis=1) * seg_r[None, :]).sum(axis=1)) / hor
    ro = np.clip(road - float(road.mean()), 0.0, None) * base
    th_road = aim(ro) if float(ro.sum()) > 1e-12 else 0.0
    reach_far = 1.0 / np.tan(np.radians(EYE_REST_DEG))
    fresh = np.array([reach_far * np.cos(th_road), reach_far * np.sin(th_road)])
    keep = float(np.exp(-step_s / float(LAGS[-1])))
    far = fresh if far is None or far[0] < HALF_SATURATED * reach_far else keep * np.asarray(far, dtype=float) + (1.0 - keep) * fresh
    out["far"] = far
    # ДВЕ ВОЛНЫ: продолжение — руки ведут к дальней точке; цель — пока на пути к ней стоит вещь (в полосе тела на дуге к точке,
    #   ближе неё), ведёт обход; путь к точке открылся — опять продолжение: обход возвращается на дорогу сам
    k_far = 2.0 * float(far[1]) / max(float(far @ far), 1e-9)
    pf_all, ps_all = reach * np.cos(xs), reach * np.sin(xs)
    blocked = bool(((np.abs(ps_all - 0.5 * k_far * pf_all ** 2) < BODY_HALF) & (pf_all > 0.0) & (pf_all < float(far[0]))).any())
    if norm:
        # спрос — та же своя дуга, которой путь к выбранному направлению закрывался (к нему на горизонте), в мере прожитой
        #   настойчивости поля ⊕ того, насколько закрыт путь самого тела, В МЕРЕ УСТАЛОСТИ ОЖИДАНИЯ: закрытое впереди тело
        #   сперва ждёт (Игорь 10-01)
        scale = min(1.0, out["insist"] / float(norm) + (1.0 - own) * float(tired))
        if blocked:
            out["ask"] = max(-FULL_LOCK, min(FULL_LOCK, 2.0 * np.sin(th) / hor)) * scale
            out["way"] = th * scale
        else:
            out["ask"] = max(-FULL_LOCK, min(FULL_LOCK, k_far))
            out["way"] = float(np.arctan2(far[1], far[0]))
        out["ways"] = [(aim(over * (hill == h)), min(1.0, float(raw[h] / raw[best])) * HALF_SATURATED)
                       for h in range(1, nh + 1) if h != best and raw[h] > 0.0]
    # НОГАМ ОТКРЫТО — туда, куда тело пойдёт: идущему — вдоль хода, стоящему — куда его ставят руки (колесо встаёт туда, куда
    #   просит путь): усталое ожидание отдаёт курс обходу, и ноги везут туда, куда повернуло колесо
    out["open"] = float(np.interp(0.0 if flows or out["way"] is None else out["way"], PATH_DIRS, bump))
    out["away"] = 1.0 - float(bump.max())
    ahead = (np.abs(xs) < half) & np.isfinite(qs)
    if flows and ahead.any():
        out["loom"] = max(0.0, float(np.median(qs[ahead]))) / step_s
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
        self._held = None                # карта направлений, выбранная прошлым шагом: выбор держится, пока открыт
        self._carried = None             # стоявшее прежде: вперёд · вбок · ниже глаза, высот глаза, когда видели — едет с моим ходом
        self._far = None                 # дальняя точка своей линии: вперёд · вбок, высот глаза — едет с моим ходом
        self._reach = None               # докуда глаз видит линии вдоль хода — прожитое глаза (`Lived`, окно глаза)
        self._witness = None             # свидетели пути: точность хода и глаз по кольцам ⊕ узор земли глаз (`_way`)
        self.event = False               # событие мира на последнем шаге — неожиданность из ряда вон над своей историей
        self.memorable = False           # памятен ли кадр: событие мира ⊕ заряд разбора (`_appraise_frame`)
        self._appraised = None           # кадр, разобранный аппрайзалом (раз на кадр)
        self._surprise_hist = None       # прожитая неожиданность шага мира (`Lived`)
        self._charge_hist = None         # прожитый заряд момента (`Lived`)

    # ── кадр ─────────────────────────────────────────────────────────────────────────────────────
    def eye_frame(self, image, right=None, optics=None):
        """Кадр раскладывается один раз на кадр → (arr, frames); память — по тождеству кадров. `optics` — оптика источника из его
        закона (`adapters.eye.optics_of`: поле глаза, разворот, наклон и крен пары, объектив, порядок плоскостей кадра); без
        закона — глаз тела `CAM`, ровная дырочная пара, плоскости дома (RGB)."""
        from adapters.eye import default_eye, optics_of
        # спрошенный без пары берёт снятый с парой: глаз смотрит обоими, когда пара есть
        memo = self._memo
        if memo is not None and memo[0] is image and (right is None or memo[3] is right):
            return memo[1], memo[2]
        # глаз читает источник как есть: сетка размечена в углах (`docs/eye.md` §4)
        arr = np.asarray(image)
        fr = default_eye().frames(arr, None if right is None else np.asarray(right),
                                  **(optics_of({}) if optics is None else optics))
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
        if own["flip"]:
            self._stood = self._held = None
            if self._carried is not None:
                self._carried = self._carried * np.array([-1.0, -1.0, 1.0, 1.0])    # обернулся: ход — назад
            self._far = None                                                        # своя линия — заново, туда, куда иду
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
            out = way_of(float("nan"), None, None, None, None, 0.0, step_s, None)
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
        if now[1].size:
            self._reach.add(float(np.percentile(1.0 / np.tan(now[1]), 90)), self.when)
        turn = float(took[0]) if took is not None else 0.0
        step = gear * float(body.flow) * step_s if body is not None else (G if flows else 0.0)
        carried, cells = self._carry(step, turn, x, gam, fld._width, ed, sd, eq, sq)
        far = self._far
        if far is not None:
            f0, s0 = float(far[0]) - step, float(far[1])
            far = np.array([f0 * np.cos(turn) + s0 * np.sin(turn), -f0 * np.sin(turn) + s0 * np.cos(turn)])
        from adapters.eye import default_eye
        fovea = float(default_eye().thf)

        out = way_of(G, x, gam, q, nearer(ed, sd, eq, sq, gam.shape), turn, step_s,
                     cb.limit("insist") if cb is not None else None, fld._area[:, None] * moves, self._stood, self._held,
                     self._reach.center(), self.rt.wheel.tired(), carried, now, far)
        self._stood, self._held, self._far = out["stood"], out["held"], out["far"]
        # что глаза видят стоящим теперь, едет дальше свежим, а прежнее — там, где свежего нет
        kept = None if carried is None else carried[~(cells[2] & out["stood"][cells[0], cells[1]])]
        fresh = None if out["points"] is None else np.c_[out["points"], np.full(len(out["points"]), self.when)]
        self._carried = fresh if kept is None or not len(kept) else (kept if fresh is None else np.r_[fresh, kept])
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

    def _lines(self, sight, foe, stood=None) -> tuple:
        """КРАЯ НА ЗЕМЛЕ, КОТОРЫЕ ГЛАЗ ВИДИТ СЕЙЧАС — мелкие клетки взгляда под горизонтом, чья энергия ОРИЕНТИРОВАНА: лежит
        вдоль одной оси, какой бы та ни была (вектор энергии по ориентациям, `|Σ E_θ·e^{2iθ}|`: у фактуры без оси он гасит себя
        сам; не ниже половины сильнейшего в кадре — 99-й перцентиль), и край — ВЕЩЬ, А НЕ КЛЕТКА (тот же закон, что у стоящего):
        он тянется вдоль себя дальше своей ширины — оба соседа по его собственной оси тоже ориентированы той же осью; зерно
        асфальта, пятно, блик оси не держат. Край дороги — граница сред, и на земле она видна линией (Игорь 09-29). Край лежит НА
        ЗЕМЛЕ: мелкая клетка, чья крупная стояла прошлым шагом (`stood`, с соседями), земли не видит — грани стоящей вещи на
        землю не ложатся. → (вправо · ниже фокуса), рад, у каждого края."""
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
        return x[whole], b[whole]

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
                    neck=None, optics=None) -> dict:
        """Миг мира — ОДИН ВЗГЛЯД: кадр раскладывается, глаз читает его там, куда смотрит (`gaze`, рад в системе головы; куда
        смотреть, решил зовущий — `Stream`), поле шагает этим взглядом, вид мига идёт в яму вещи по непрерывности, раскладка
        места — картой головы. Наружу — снимок мига: всё, что нужно узнаванию (`recognise_moment`), не заглядывая в живые органы.

        `own` — своё движение за шаг (`feel`; не дано — чувствуется здесь); `eye` — поворот глаза в голове за шаг; `saccade` —
        глаз прыгнул. `extent` — протяжённость того, на что взгляд сел (рад); `body` — тело с одометрией (его каналы — поворот
        головы, шаг мира читает его ход и двигает его, его положение — файл места); `label` — слово учителя об этом миге (оно
        цепляется к тому, что осело, `_dig_thing`); `at` — время мира кадра. `optics` — оптика закона источника
        (`adapters.eye.optics_of`)."""
        arr, fr = self.eye_frame(frame, frame_right, optics)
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
        from process.place_floor import head_view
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
