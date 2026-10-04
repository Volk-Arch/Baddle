"""СВОЙ КОНУС — пространство тела, которое живёт само (Игорь 10-03: «светвой конус… чтобы не пересчитывался, а жил отдельно,
даже с закрытыми глазами»; «стоячее поле… больше, чем видишь сейчас»; «линия, которая исходит мысленно из тела… тело делает всё,
чтобы соответствовать ей»; «выявить конструкцию… не через алгоритмы, а через физику и биологию»).

Что тело знает о пространстве вокруг себя, лежит в его собственной одометрии (`Body.now`: ход — отолиты и поток, поворот —
каналы) — стоящее и края на земле. Тело идёт — и всё это само оказывается там, где должно, с открытыми глазами и с закрытыми
(пространственное обновление: Duhamel, Colby & Goldberg 1992; препятствие держится, пока своё движение его везёт — McVea & Pearson
2006). Глаз ДОПИСЫВАЕТ: что видит стоящим — встаёт свежим, прежнее снимает свидетель, увидевший на его месте землю, а невиданное
ТАЕТ ВРЕМЕНЕМ законом картины, на которую не смотрят (`core.belief_core.FATIGUE_KEEP` за миг: вполовину за ~69 мигов, ~14 с — дальше её надо проверить
взглядом), как стекает удержание у мысли; края — последнего взгляда.

СВОЙ КУРС — КРИВИЗНА СВОЕЙ ДУГИ И ФИКСАЦИЯ ТЕЛА (Игорь 10-03: «всё, что строим, — следствие строения»; «делай по кривизнам»):
пути — сами степени свободы тела, дуги от прямой до полного руля; курс держит свой бассейн тем же законом, что взгляд (тектум — одна
карта глазу и телу: держимое, накопление сверх держимого, перевод в популяционный вектор), и принятое решение держится само, пока
его бассейн открыт («если принял решение — это дорожка в поле — не пересчитываешь»). Ни аргмакса, ни правил решения.

ИСХОД АКТА — ПОЛЮ СВОИХ ДУГ, обоими знаками (Игорь 10-03): каждый взгляд предсказывает, что лежит на каждой своей дуге в каждой
доле дали; тело идёт — его одометрия знает, по какой дуге и как далеко, — и мир отвечает: больно или нет. Прочтённое на пройденном
узнаёт, чего оно стоит: прошёл без боли — закрывало меньше, чем думалось, больно — больше. Так живёт СМЫСЛ ПРОЧТЁННОГО — стоящего
и края на земле — без учителя; показ (руль в чужих руках) учит тем же законом, что своя езда (Gandhi, Pinto & Gupta 2017;
Kahn и др. 2018, 2021; ближнее учит дальнее — Dahlkamp и др. 2006).
"""
from __future__ import annotations

import numpy as np

from core.suppression_posterior import HALF_SATURATED


#: ТЕЛО на своём ходу — ±½ высоты глаза вбок, пока источник не объявил своего кузова (`body_half`): стоящее закрывает те
#:   направления, в которых тело его заденет; что в ±1 — у пути (призрак у пути зовёт взгляд). Ростом тело — до своего глаза: что
#:   выше горизонта глаза, проходит над ним
BODY_HALF, LANE_HALF = 0.5, 1.0


def body_half(law) -> float:
    """ПОЛУШИРИНА ТЕЛА, высот глаза — закон источника (кузов, `half`, м, на высоту глаза), как высота глаза: поле, считавшее себя
    у́же машины, пропускало угол фургона, а машина его задевала (числа 10-03: ±0.75 м поля против ±0.95 м кузова — касания угла;
    кузов уже поля — объезд чистый). Источник кузова не объявил — тело шириной своего роста по глазу (`BODY_HALF`)."""
    return float(law["half"]) / float(law["eye_h"]) if law is not None and "half" in law else BODY_HALF


def body_length(law) -> float:
    """ТЕЛО МЕЖДУ СВОИМИ ГЛАЗАМИ, высот глаза — на сколько глаза обернувшейся головы (у зада кузова) за глазами вперёд, закон
    источника (`rear`, м, на высоту глаза): ход начинается там, откуда смотрят, а позади тела — за его другим концом. Источник
    не объявил — тело точкой у глаз."""
    return float(law["rear"]) / float(law["eye_h"]) if law is not None and "rear" in law else 0.0


def body_front(law) -> float:
    """ТЕЛО ВПЕРЕДИ СВОИХ ГЛАЗ, высот глаза — от глаз вперёд до переднего края кузова, закон источника (`front`, м, на высоту
    глаза): удар спереди приходит туда. Источник не объявил — перёд у глаз."""
    return float(law["front"]) / float(law["eye_h"]) if law is not None and "front" in law else 0.0
#: ДАЛЬ ПОЛЯ ДУГ — четвертями октавы от ближней точки: доля дали вдвое дальше ближней — четыре доли
QUARTERS = 4

#: ЧТЕНИЯ КРАЯ — что глаз уже читает в клетке линии на земле (`Cone._lines` ⊕ свидетели её крупной клетки): светлота против
#:   земли этого взгляда · энергия линии против сильнейших взгляда · вдоль ли потока она лежит · насколько ближе земли по паре и
#:   по ходу (в своих точностях) · различаются ли её две стороны (граница сред) · светлее ли она обеих сторон (линия на одной
#:   земле). Какое из них значит боль, не назначено: его находит исход (`Cone.outcome`)
READINGS = ("light", "energy", "align", "pair", "motion", "asym", "bar")
#: ВРОЖДЁННЫЙ СМЫСЛ КРАЯ — Рескорла–Вагнер по многим признакам (1972) в своём пределе: ожидание боли у края есть взвешенная
#:   сумма его чтений, веса — наименьшие квадраты боли на чтения, прожитые исходом. Врождённо — одно наблюдение на признак:
#:   ни одно чтение боли не предсказывает, край закрывает путь наполовину. Стоящее в полосе тела — удар по физике, его смысл не
#:   учится: настоящее ли оно, судят свидетели (`nearer`)
INNATE = (np.eye(len(READINGS) + 1), np.r_[HALF_SATURATED, np.zeros(len(READINGS))])

#: БЛИЖНЯЯ ТОЧКА — откуда глаз видит землю перед телом, высот глаза (Land & Horwood 1995): ближе — капот и то, что под телом
NEAR_POINT = 2.0
#: ПРЕДЕЛ РУЛЯ — кривизна не круче радиуса 8 высот глаза (1/высота глаза): какая полоса — дорога, поле пока не читает
#:   (роадмап 57), и крутой путь в тротуар для него так же возможен, как дорога (⊗ полный поворот руля 0.3, живьём 09-30 live13w:
#:   своя дуга ног заворачивала в припаркованный ряд)
FULL_LOCK = 0.12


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
    from core.primitives import BODY_WINDOW_S, Lived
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


def way_of(G, x, gam, q, near, step_s, area=None, stood=None, half=BODY_HALF) -> dict:
    """ЧТО ВЗГЛЯД ДАЁТ ПУТИ — без метров (09-28: «человек не считает дальность, он смотрит скорость набегания»). Клетки: места от
    оси хода (`x` — вправо, `gam` — ниже, рад), доля пути до содержимого за шаг `q`; `near` — насколько содержимое клеток ближе
    земли на своём месте, его точность и судится ли клетка (`nearer`); ход тела `G` (доля высоты глаза за шаг); `area` —
    телесный угол клеток, читающих набегание (поток сцены); `stood` — что стояло на прошлом шаге (его держит перенос поля).
    СТОИТ то, что ближе земли на своём месте сверх двух своих точностей, на росте тела (ниже горизонта глаза), и только как вещь —
    накрывает не одну клетку и стояло прошлым шагом; лежит оно в `1/(чтение + sin γ)` высот глаза вдоль луча (то же чтение двух
    свидетелей — глаза читают его и стоя). Сам путь — открытость над направлениями, выбор, своя линия, спрос — читает КОНУС тела
    (`process.cone`) из того, что тело знает о своём пространстве, на каждом тонком такте. → {`loom` — набегание того, что стоит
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



#: СВОИ ДУГИ ТЕЛА — степени свободы, которыми тело идёт: кривизна от −полного руля до +полного руля, 1/высота глаза, шагом,
#:   при котором соседние дуги расходятся на горизонте в ~30 высот глаза не больше чем на полуширину тела (`FULL_LOCK` · 0.0025)
ARCS = np.linspace(-FULL_LOCK, FULL_LOCK, 2 * int(round(FULL_LOCK / 0.0025)) + 1)


def _along(f, s, k, half) -> tuple:
    """Точки (вперёд `f` · вбок `s`, высот глаза) на дуге кривизны `k` (1/высота глаза): длина дуги до каждой и лежит ли она в
    полосе тела (`half`) — тот же закон, что `path_of.on_arc`, для одной дуги (исход: пройденная дуга)."""
    f, s = np.asarray(f, dtype=float), np.asarray(s, dtype=float)
    if abs(k) < 1e-9:
        return f, (np.abs(s) < half) & (f > 0.0)
    R = 1.0 / k
    L = abs(R) * np.arctan2(f, np.sign(R) * (R - s))
    return L, (np.abs(np.hypot(f, s - R) - abs(R)) < half) & (L > 0.0)


def path_of(stand, edges, course, build, relax, hor, half, length, close) -> dict:
    """ОДНО ПОЛЕ НАД СВОИМИ ДУГАМИ — путь из того, что тело знает о своём пространстве, в системе ХОДА (вперёд · вбок, высот
    глаза): `stand` — стоящее (k × 3: вперёд · вбок · насколько оно ещё там, 0…1; и позади тела), `edges` — края на земле
    (вперёд · вбок · чтения `READINGS`),
    `course` — свой курс прошлого такта: КРИВИЗНА своей дуги, 1/высота глаза, `build` — накопленное побуждение по дугам, `relax`
    — доля мига поля в этом такте, `hor` — докуда глаз видит землю, `half` — полуширина тела, высот глаза (`cone.body_half`),
    `close` — веса смысла края по его чтениям (свободный член первым), как их прожил исход (`Cone.weights`).

    ПУТИ — САМИ ДУГИ ТЕЛА (Игорь 10-03: «делай по кривизнам»): всё, что тело может проехать, от прямой до полного руля, — окружность
    своей кривизны, длиной не дальше горизонта и полуоборота (дальше дуга возвращается на себя). Стоящее закрывает дугу, если лежит
    в полосе своей полуширины на ней; даль — длиной дуги, четвертями октавы от ближней точки: за стоящим путь открыт в той мере, в
    какой оно там уже может не стоять и в какой стоящее, по прожитому, не бьёт; за каждым краем на земле — в меру того, насколько
    край, по прожитому, закрывал путь. Вблизи объезд — просто крутая дуга, которая открыта
    (числа 10-03: дуги к точке горизонта, κ ≤ 2/горизонт, вблизи фургона все почти прямы — принятый обход закрывался углом того,
    что обходит). НОГАМ — только то, обо что тело ударится: открыто по своей дуге (в мере горизонта); «прочь» — нигде нет места
    своему развороту (свободного пути не больше радиуса полного руля); ПОЗАДИ — то же позади тела, за его другим концом (`length`
    за глазами).
    → {open · away · behind · ask · way · ways · shut · course · build · lies — что лежит на каждой дуге в каждой доле дали,
    стоящее и край: предсказание этого такта, которое помечает исход}."""
    from adapters.eye import EYE_REST_DEG
    hor = float(hor)
    out = {"open": 1.0, "away": 0.0, "behind": 0.0, "ask": None, "way": None, "ways": [], "shut": float("nan"),
           "course": float(course), "build": build}
    nb = max(1, int(np.ceil(QUARTERS * np.log2(max(hor, NEAR_POINT) / NEAR_POINT))))
    lo = NEAR_POINT * 2.0 ** (np.arange(nb) / QUARTERS)
    radius = 1.0 / np.where(np.abs(ARCS) > 1e-9, ARCS, 1e-9)
    reach = np.minimum(hor, np.pi * np.abs(radius))                    # своя дуга — не дальше горизонта и полуоборота
    seg = np.clip(np.minimum(lo[None, :] * 2.0 ** (1.0 / QUARTERS), reach[:, None]) - lo[None, :], 0.0, None)   # дуги × доли дали

    def on_arc(f, sd) -> tuple:
        """(точки × дуги) — лежит ли точка (вперёд `f` · вбок `sd`, высот глаза) в полосе тела на своей дуге, и длина дуги до неё."""
        F, S, R = f[:, None], sd[:, None], radius[None, :]
        flat = np.abs(ARCS)[None, :] < 1e-9
        ang = np.arctan2(F, np.sign(R) * (R - S))
        L = np.where(flat, F, np.abs(R) * ang)
        band = np.where(flat, np.abs(S) < half, np.abs(np.hypot(F, S - R) - np.abs(R)) < half)
        return band & (L > 0.0) & (L <= reach[None, :]), L

    def lies(f, sd, w) -> np.ndarray:
        """(дуги × ближняя ⊕ доли дали) — насколько верно в каждой доле дали на дуге лежит прочтённое: вера `w` самой верной
        точки той доли (одна вещь — одно присутствие)."""
        m = np.zeros((ARCS.size, nb + 1))
        if len(f):
            hit, L = on_arc(f, sd)
            b = np.where(L < NEAR_POINT, 0, 1 + np.floor(QUARTERS * np.log2(np.maximum(L, NEAR_POINT) / NEAR_POINT))).astype(int)
            pi, ai = np.nonzero(hit & (b <= nb))
            np.maximum.at(m, (ai, b[pi, ai]), w[pi])
        return m

    def kept(m, c) -> np.ndarray:
        """Какая доля пути остаётся открытой: в каждой доле дали, где на дуге лежит прочтённое, путь дальше теряет `c` его веры."""
        return np.cumprod(1.0 - c * m, axis=1)

    def free_of(k) -> np.ndarray:
        """Сколько своей дуги свободно, высот глаза."""
        return np.minimum(NEAR_POINT, reach) * k[:, 0] + (k[:, 1:] * seg).sum(axis=1)
    sf, ss, sw = stand[:, 0], stand[:, 1], stand[:, 2]
    ms = lies(sf, ss, sw)
    ks = kept(ms, 1.0)
    er = edges[:, 0]
    near = er >= NEAR_POINT
    hurts = np.clip(np.c_[np.ones(len(edges)), edges[:, 2:]] @ close, 0.0, 1.0)     # ожидание боли у каждого края
    ke = kept(lies(edges[near, 0], edges[near, 1], hurts[near]), 1.0)
    opened = (np.minimum(NEAR_POINT, reach) * ks[:, 0] + (ks[:, 1:] * ke[:, 1:] * seg).sum(axis=1)) / hor
    free = free_of(ks)
    bump = free / hor

    def aim(w) -> float:
        """Популяционный вектор — кривизна, 1/высота глаза."""
        return float((w * ARCS).sum() / w.sum()) if w.sum() > 0.0 else 0.0

    def toward(k) -> float:
        """Куда смотрит своя дуга кривизны `k` — направление её точки там, куда ложится взгляд в покое, рад от оси хода."""
        if abs(k) < 1e-9:
            return 0.0
        L = min(1.0 / np.tan(np.radians(EYE_REST_DEG)), 0.5 * np.pi / abs(k))
        return float(np.arctan2((1.0 - np.cos(L * k)) / k, np.sin(L * k) / k))
    # СВОЙ КУРС — ФИКСАЦИЯ ТЕЛА тем же законом, что у взгляда (`saccade.gaze_process`; тектум — одна карта глазу и телу): курс
    #   держит свой бассейн (дуги, расходящиеся со своей на горизонте не больше полуширины тела у ближней точки) и скользит за
    #   открытым сверх обычного — пока бассейн свободен от стоящего, за всем полем (дорога тянет), закрытый — внутри себя; вне
    #   бассейна копится, насколько поле открыто сверх того, что держит курс; накопленное сверх обычного побуждения поля переводит курс
    #   в свой популяционный вектор — это и есть решение: принятое, оно держится, пока его бассейн открыт (Игорь 10-03: «если принял
    #   решение — это дорожка в поле — не пересчитываешь»). «Прямо» несёт покой рук, а не путь
    over = np.clip(opened - float(opened.mean()), 0.0, None)
    c = float(course)
    wide = 2.0 * np.sin(np.arctan(half / NEAR_POINT)) / hor
    near_c = np.exp(-0.5 * ((ARCS - c) / wide) ** 2)
    hold = float((over * near_c).sum() / near_c.sum())
    excess = np.clip(over - hold, 0.0, None) * (1.0 - near_c)
    build = build + float(relax) * (excess - build)
    fire = np.clip(build - float(over.mean()), 0.0, None)
    shut = 1.0 - float((bump * near_c).sum() / near_c.sum())
    track = over * near_c ** shut
    if float(fire.sum()) > 0.0:
        c, build = aim(fire), np.zeros_like(build)
    elif float(track.sum()) > 1e-12:
        c = c + float(relax) * (aim(track) - c)
    out["course"], out["build"], out["shut"] = c, build, shut
    near_c = np.exp(-0.5 * ((ARCS - c) / wide) ** 2)
    out["ask"] = c                                              # кривизна своей дуги — уже в своих пределах
    out["way"] = toward(c)
    # ПРОЧИЕ ПРОСВЕТЫ — взгляду: открытое сверх обычного по обе стороны вне своего бассейна, в доле всего открытого
    tot = float(over.sum())
    for side in (ARCS < c, ARCS > c):
        w = over * (1.0 - near_c) * side
        if tot > 0.0 and float(w.sum()) > 0.0:
            out["ways"].append((toward(aim(w)), HALF_SATURATED * float(w.sum()) / tot))
    out["open"] = float(np.interp(c, ARCS, bump))                # ноги — по дуге, которую держит свой курс
    out["away"] = 1.0 - min(1.0, float(free.max()) * FULL_LOCK)
    out["behind"] = 1.0 - min(1.0, float(free_of(kept(lies(-(sf + length), -ss, sw), 1.0)).max()) * FULL_LOCK)   # позади
    out["lies"] = ms
    return out


class Cone:
    """Пространство тела в его одометрии: стоящее (X · Y · ниже глаза · когда видели), края последнего взгляда (X · Y), свой
    курс (кривизна своей дуги ⊕ накопленное по дугам ⊕ часы тела), что стояло на сетчатке, горизонт, свидетели пути, смысл
    прочтённого (сколько боли на сколько пройденного у края) и взгляды, ждущие своего исхода."""

    def __init__(self, rt):
        import threading
        self.rt = rt
        self._lock = threading.RLock()  # тонкий такт и взгляд — два потока над одним пространством (аудит 10-03: гонка)
        self.stand = np.zeros((0, 4))
        self.edges = np.zeros((0, 2 + len(READINGS)))
        self._course = None              # (кривизна своей дуги, 1/высота глаза; накопленное по дугам; часы тела)
        self._stood = None               # что стояло на прошлом шаге (клетки взгляда): вещь держится во времени
        self._reach = None               # докуда глаз видит линии вдоль хода — прожитое глаза (`Lived`, окно глаза)
        self._witness = None             # свидетели пути: точность хода и глаз по кольцам ⊕ узор земли глаз (`read`)
        self._meaning = tuple(a.copy() for a in INNATE)   # смысл края: (Σ чтений чтения, Σ боли чтения) — прожит исходом
        self._lies = None                # предсказание последнего такта: (поза, часы, стоящее и край по дугам и долям дали)
        self._pending = []               # предсказания взглядов, ждущие исхода

    def _pose(self) -> "tuple | None":
        """Где глаза тела и куда оно идёт (система ХОДА: голова смотрит назад — ход назад, и глаза у зада кузова, на `rear` за
        глазами вперёд — закон источника) → (x, y, курс хода) или None — тела нет."""
        vs = self.rt._video_stream
        if vs is None or vs.body is None:
            return None
        x, y, h = vs.body.now()
        if not self.rt.vision._back:
            return x, y, h
        r = body_length(vs._depth_law)
        h = h + np.pi
        return x + r * np.cos(h), y + r * np.sin(h), h

    def _clock(self) -> float:
        """ОДНИ ЧАСЫ ПРОСТРАНСТВА ТЕЛА — часы тела (у источника без тела — часы кадра): штампы стоящего, его вера, горизонт,
        свидетели и свой курс стареют одним временем (аудит 10-03: время мира начинается заново с каждым хозяином, и стоящее,
        штампованное прежним миром, не таяло)."""
        vs = self.rt._video_stream
        return float(vs.body.t_sum) if vs is not None and vs.body is not None else float(self.rt.vision.when)

    @staticmethod
    def _to_travel(X, Y, pose) -> tuple:
        x, y, h = pose
        dx, dy = np.asarray(X, dtype=float) - x, np.asarray(Y, dtype=float) - y
        return dx * np.cos(h) + dy * np.sin(h), -dx * np.sin(h) + dy * np.cos(h)

    @staticmethod
    def _to_world(f, s, pose) -> tuple:
        x, y, h = pose
        f, s = np.asarray(f, dtype=float), np.asarray(s, dtype=float)
        return x + f * np.cos(h) - s * np.sin(h), y + f * np.sin(h) + s * np.cos(h)

    def carried(self) -> np.ndarray:
        """Стоящее, которое тело знает, в системе хода: (вперёд · вбок · ниже глаза · когда видели)."""
        pose = self._pose()
        if pose is None or not len(self.stand):
            return np.zeros((0, 4))
        f, s = self._to_travel(self.stand[:, 0], self.stand[:, 1], pose)
        return np.stack([f, s, self.stand[:, 2], self.stand[:, 3]], axis=1)

    def keep(self, stand, edges) -> None:
        """Взгляд дописал: стоящее (система хода: вперёд · вбок · ниже глаза · когда) и края этого взгляда (вперёд · вбок). Что
        ближе ближней точки, взгляд проверить не может (капот и то, что у самого тела): оно держится свежим, пока тело его не
        минует — у бампера фургон не тает (live19: давило в него 50 с, «открыто 1.0»)."""
        with self._lock:
            pose = self._pose()
            if pose is None:
                return
            stand = stand.copy()
            stand[np.hypot(stand[:, 0], stand[:, 1]) < NEAR_POINT, 3] = self._clock()
            X, Y = self._to_world(stand[:, 0], stand[:, 1], pose)
            self.stand = np.stack([X, Y, stand[:, 2], stand[:, 3]], axis=1) if len(stand) else np.zeros((0, 4))
            Xe, Ye = self._to_world(edges[:, 0], edges[:, 1], pose)
            self.edges = np.c_[Xe, Ye, edges[:, 2:]] if len(edges) else np.zeros((0, 2 + len(READINGS)))

    def follow(self, body) -> None:
        """Узнанное место поправило позу тела (`Body.take_fix`, под тем же замком: поза и пространство тела сдвигаются разом) —
        то, что тело знает о своём пространстве, переносится той же поправкой жёстко: стоящее у тела остаётся у тела (live27 E1:
        поправки двигали позу на 15–25 высот глаза туда и обратно, и фургон в конусе «переезжал», а закрывшее путь оказывалось
        то впереди, то позади)."""
        with self._lock:
            moves = body.take_fix()
            if moves:
                self._follow(moves)

    def _follow(self, moves) -> None:
        from process.body import rigid
        self._pending = []               # позы предсказаний — до поправки: исход их не найдёт
        for before, after in moves:
            S, E = self.stand.copy(), self.edges.copy()
            if len(S):
                S[:, 0], S[:, 1] = rigid(S[:, 0], S[:, 1], before, after)
            if len(E):
                E[:, 0], E[:, 1] = rigid(E[:, 0], E[:, 1], before, after)
            self.stand, self.edges = S, E

    def turned(self) -> None:
        """Голова обернулась: свой курс — заново, туда, куда тело теперь идёт; стоявшее на сетчатке и предсказанное — прежнего
        взгляда (зовущий держит замок пространства, пока меняет и систему хода — `Vision.world_step`)."""
        with self._lock:
            self._course = self._stood = None
            self._pending = []

    def weights(self) -> np.ndarray:
        """Веса смысла края по его чтениям (свободный член первым) — наименьшие квадраты боли на чтения, как их прожил исход
        (`outcome`)."""
        A, z = self._meaning
        return np.linalg.solve(A, z)

    def outcome(self, hurt: bool, below: bool, still: bool) -> float:
        """ИСХОД АКТА — тонкий такт (`Wheel.live_frame`): `hurt` — больно ли телу сейчас (удар, бордюр под колёсами), `below` —
        боль СНИЗУ (толчок колёс о край земли; у боли есть место), `still` — стояло ли оно весь самый долгий лаг. Взгляд, чьё тело с тех пор прошло ближнюю долю его дали ВСЕМ СОБОЙ (до глаз и ещё своей длиной позади,
        `body_length`) без боли, помечен «прошёл» — всё, что лежало в ближней доле; больно — каждый ждущий взгляд, у которого
        тело ушло вперёд, помечен «больно» тем, что лежало ПОД телом сейчас (от его переда до зада, `body_front` ⊕ `body_length`).
        Дуга — та, по которой тело прошло от позы взгляда (своя одометрия). Одна боль — на всё, что лежало под телом: что
        стоящее её уже объясняет (оно бьёт всегда), то с края не спрашивается (Rescorla & Wagner 1972). Стоящее тело исхода не
        получает: его путь не шёл (толкнули сзади, прижало — не его акт), и ждавшие взгляды отпускаются. → насколько верно под
        телом в миг боли стояло стоящее (урок тормозу, `Wheel.live_frame`). Край земли спрашивает только боль снизу: удар о тело
        объясняет то, обо что тело ударилось (машина, столб, фургон), а не край под ним — проехавшее по краю колесо его прошло.
        Урок краю — его чтениями: края взгляда, лежавшие на пройденной дуге в тех долях дали, делят одно событие поровну, и боль
        (1) или пройдено (0) ложится на их чтения (Рескорла–Вагнер по многим признакам). Толчок снизу спрашивает то, что лежало
        ПОД КОЛЁСАМИ — у концов тела (своя доля дали взгляда у переда и у зада), а не под всем телом: перейдённая перед бордюром
        линия не виновна. Урок весит, насколько исход удивил (ассоциативность — Pearce & Hall 1980): |исход − ожидание боли
        того, что там лежало| — редкая боль там, где её не ждали, учит целиком, тысячное «прошёл» там, где боли не ждали, — едва."""
        from process.vision import EVENT_WINDOW_S
        with self._lock:
            pose = self._pose()
            if pose is None or not self._pending:
                return 0.0
            if hurt and still:
                self._pending = []
                return 0.0
            law = self.rt._video_stream._depth_law
            front, body = body_front(law), body_length(law)
            ahead, behind = (0.0, body + front) if self.rt.vision._back else (front, body)   # глядя назад, глаза у зада кузова
            t, keep, struck = self._clock(), [], 0.0
            near = NEAR_POINT * 2.0 ** (1.0 / QUARTERS)        # ближняя доля дали взгляда
            w = self.weights()                                  # смысл края до этого исхода — им меряется удивление
            for look in self._pending:
                p0, t0, ms = look[:3]
                f, s = self._to_travel(pose[0], pose[1], p0)
                d = float(np.hypot(f, s))
                if not hurt and d < near + behind:
                    if t - t0 < float(EVENT_WINDOW_S):
                        keep.append(look)
                    continue
                if not f > 0.0:
                    continue                                       # тело ушло не туда, куда смотрел взгляд
                k = float(2.0 * s / (f * f + s * s))              # кривизна пройденного от позы взгляда
                ends = NEAR_POINT * 2.0 ** (np.arange(ms.shape[1]) / QUARTERS)
                starts = np.r_[0.0, ends[:-1]]
                on = np.flatnonzero((starts < d + ahead) & (ends > d - behind) if hurt else starts < near)
                ps = max((float(np.interp(k, ARCS, ms[:, b])) for b in on), default=0.0)
                if hurt:
                    struck = max(struck, ps)
                if hurt and not below:
                    continue                                       # удар о тело — не урок краю
                if hurt:                                           # под колёсами — доли дали у переда и у зада тела
                    on = np.flatnonzero(np.any((starts[:, None] <= np.array([d + ahead, d - behind])[None, :])
                                               & (ends[:, None] > np.array([d + ahead, d - behind])[None, :]), axis=1))
                pts = look[3]
                L, band = _along(pts[:, 0], pts[:, 1], k, body_half(law))
                lay = band & np.any((L[:, None] >= starts[on][None, :]) & (L[:, None] < ends[on][None, :]), axis=1)
                if lay.any():
                    r = np.c_[np.ones(int(lay.sum())), pts[lay, 2:]]
                    y = 1.0 if hurt else 0.0
                    surprise = abs(y - float(np.clip(r @ w, 0.0, 1.0).mean()))
                    wt = surprise * ((1.0 - ps) if hurt else 1.0) / float(lay.sum())
                    A, z = self._meaning
                    self._meaning = (A + wt * (r.T @ r), z + wt * y * r.sum(axis=0))
            self._pending = keep
            return struck

    def meaning_to_dict(self) -> dict:
        """Смысл края — прожитое исходом по его чтениям (Σ чтений чтения, Σ боли чтения); переживает сон."""
        A, z = self._meaning
        return {"readings": list(READINGS), "A": A.tolist(), "z": z.tolist()}

    def meaning_from_dict(self, d: dict) -> None:
        if list(d["readings"]) != list(READINGS):
            raise ValueError(f"смысл края прожит другими чтениями: {d['readings']} против {list(READINGS)}")
        self._meaning = (np.asarray(d["A"], dtype=float), np.asarray(d["z"], dtype=float))

    def tick(self, hor) -> "dict | None":
        """Путь этого такта (`path_of`) из того, что тело знает, — с открытыми глазами и с закрытыми. Свой курс оседает по ЧАСАМ
        ТЕЛА за миг поля: сколько бы раз его ни читали, за секунду он проходит путь секунды; часы пошли назад (другой мир) — курс
        читается заново."""
        from core.belief_core import FATIGUE_KEEP
        with self._lock:
            pose = self._pose()
            if pose is None or not hor:
                return None
            rt = self.rt
            t = self._clock()
            cs = self.carried()
            there = FATIGUE_KEEP ** (np.clip(t - cs[:, 3], 0.0, None) / float(rt.MOMENT_S))
            f, s = self._to_travel(self.edges[:, 0], self.edges[:, 1], pose)
            course, relax, build = 0.0, 1.0, np.zeros(ARCS.size)
            if self._course is not None and t >= self._course[2]:
                course, build, t0 = self._course                 # кривизна своей дуги — телу своя, её не везут
                relax = min(1.0, (t - t0) / float(rt.MOMENT_S))
            law = rt._video_stream._depth_law
            edges = np.c_[f, s, self.edges[:, 2:]]
            out = path_of(np.c_[cs[:, :2], there], edges, course, build, relax, hor, body_half(law), body_length(law),
                          self.weights())
            self._course = (out["course"], out["build"], t)
            self._lies = (pose, t, out.pop("lies"), edges)
            return out

    def witness_to_dict(self) -> "dict | None":
        """Свидетели пути — прожитая анатомия глаз тела (точность хода и глаз по кольцам ⊕ узор земли пары) и геометрия
        источника, на которой они прожиты (`Sight.source`); переживают сон, как мышцы и порог мозжечка."""
        w = self._witness
        if w is None:
            return None
        return {"source": list(w["source"]), "flow": w["flow"].to_list(), "eyes": w["eyes"].to_list(), "D": w["D"].to_list()}

    def witness_from_dict(self, d: dict) -> None:
        # связка прежнего ключа (одна острота, до 10-01): ключ без геометрии не совпадёт ни с одним источником — свидетели
        #   проживутся заново (внешние кольца прожиты широкой камерой, а её нет)
        key = tuple(d["source"]) if "source" in d else (float(d["acuity"]),)
        w = _witnesses(key, len(d["flow"]))
        w["flow"].restore(d["flow"])
        w["eyes"].restore(d["eyes"])
        w["D"].restore(d["D"])
        self._witness = w

    def read(self, sight, took, step_s: float, body) -> dict:
        with self._lock:
            return self._read(sight, took, step_s, body)

    def _read(self, sight, took, step_s: float, body) -> dict:
        """ПУТЬ — ЧТЕНИЕ ПОЛЯ (`way_of`). Клетку судит тот, чьё содержимое поле объяснило своим ходом (`InnerEye._mu0`: едущее
        само — не мир моего хода). ЗЕМЛЯ — ТО, ЧТО НЕ СТОИТ: стоявшее на прошлом шаге ни в одно чтение земли не входит (вплотную
        к вещи её клетки накрыли бы землю). Два свидетеля одного чтения — насколько содержимое луча ближе земли (`nearer`). ХОД —
        набегание клеток (`InnerEye._q0`, доля пути до содержимого за шаг) сверх узора земли `G·sin γ`, где у клетки есть рычаг
        (фокус расширения `_foe` дальше её ширины); узор — ХОД ТЕЛА (`Body.flow`: несут отолиты за вычетом тяжести). ДВА ГЛАЗА —
        диспаритет сверх своего узора `D·sin γ` там, где оба глаза видят одно (слияние не меньше половины); D — анатомия пары
        (разнос глаз на высоту глаза, в масштабе, каким пара читает), прожитая за минуты тела по телесному углу, пока мир течёт:
        вещь у самого тела узора не сдвигает (мерено 09-29 на фургоне: медиана по клеткам с 16 м уходит к фургону, по
        телесному углу держится до 5 м, прожитая — и у бампера). Точность обоих — по кольцам (`Precision`), прожитая, пока мир
        течёт. Места клеток от оси тела, линии мелких клеток (`_lines`), свой поворот за шаг (`took`). Глаз не читал — пути
        нет; `ground` — ход тела и тогда."""
        from adapters.eye import cell_dirs
        from core.primitives import Lived
        from process.vision import EVENT_WINDOW_S
        fld = self.rt.vision.field()
        q, mu = fld._q0, fld._mu0
        if self._stood is not None:
            # ЧТО СТОЯЛО ПРОШЛЫМ ШАГОМ — там, куда его унёс ход поля (на саккаде — переназначение на скачок глаза), а не в клетках
            #   прошлого взгляда: после скачка номера клеток значат другое направление (мерено 10-01 на фургоне: шаг саккады стоял
            #   5.9 клетки против 18.6 следующим шагом того же взгляда; прочтённое картой — 25.4 против 24.4)
            self._stood = fld.carry_cells(self._stood) >= HALF_SATURATED
        if q is None or mu is None or not step_s > 0.0:
            out = way_of(float("nan"), None, None, None, None, step_s)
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
        gear = -1.0 if self.rt.vision._back else 1.0                            # ход в системе хода: глядя назад, пятясь — вперёд
        G = gear * float(body.flow) * step_s
        flows = G > 0.0
        # свидетели прожиты на СВОЕЙ камере: геометрия источника — их ключ (`Sight.source`: острота ⊕ полукадр ⊕ разворот глаз;
        #   глаз сменил камеру или сетчатку — точность и узор пары заново)
        wit = self._witness
        if wit is None or wit["source"] != sight.source or len(wit["flow"]) != gam.shape[0]:
            wit = self._witness = _witnesses(sight.source, gam.shape[0])
        eq = sq = ed = sd = None
        if flows:
            xq = np.where(moves, q - G * sg, np.nan)                  # ход: набегание сверх земли, доля пути за шаг
            wit["flow"].live(xq, moves & ground, self._clock())
            eq, sq = xq / G, wit["flow"].of() / G
        if sight.paired and sight.fuse is not None:
            d = np.asarray(sight.disparity, dtype=float)
            fused = known & (np.asarray(sight.fuse, dtype=float) >= HALF_SATURATED) & np.isfinite(d)
            if flows:
                seen_d = ground_of(gam, d, fused & ground, SPOKES_LEAST, fld._area[:, None])
                if seen_d is not None:
                    wit["D"].add(seen_d, self._clock())
            D = wit["D"].center()
            if D is not None and D > 0.0:
                xd = np.where(fused, d - D * sg, np.nan)              # два глаза: диспаритет сверх земли, рад
                if flows:
                    wit["eyes"].live(xd, fused & ground, self._clock())
                ed, sd = xd / D, wit["eyes"].of() / D
        now = self._lines(sight, (fx, fy), self._stood)
        par = now[3]

        def witness(e, s):
            """Свидетель крупной клетки под клеткой линии — в своей точности; не читал — ноль (нет довода)."""
            if e is None:
                return np.zeros(par.size)
            v = np.broadcast_to(np.asarray(e, dtype=float), gam.shape).reshape(-1)[par]
            p = np.broadcast_to(np.asarray(s, dtype=float), gam.shape).reshape(-1)[par]
            return np.nan_to_num(v / np.where(p > 0.0, p, np.nan))
        readings = np.c_[now[2][:, :3], witness(ed, sd), witness(eq, sq), now[2][:, 3:]]
        # ГОРИЗОНТ — докуда глаз видит линии вдоль хода: верхний дециль их дальности (самая дальняя лежит у точки схода — сотни и
        #   тысячи высот глаза, и при ней всякая дуга, пересекающая линию, открыта одинаково: дорога не тянет, мерено 09-29),
        #   прожитый за окно глаза: вещь, заслонившая дорогу на миг, горизонта не сжимает (у фургона вплотную дальние линии
        #   прячутся за ним, и горизонт этого шага ложился на сам фургон — поле замолкало)
        if self._reach is None:
            self._reach = Lived(EVENT_WINDOW_S, 1)                  # медиана горизонта — с первого взгляда (аудит 10-03: ждала 30)
        if now[1].size:
            self._reach.add(float(np.percentile(1.0 / np.tan(now[1]), 90)), self._clock())
        turn = float(took[0]) if took is not None else 0.0
        carried, cells = self._carry(x, gam, fld._width, ed, sd, eq, sq)
        from adapters.eye import default_eye
        fovea = float(default_eye().thf)

        half = body_half(self.rt._video_stream._depth_law if self.rt._video_stream is not None else None)
        out = way_of(G, x, gam, q, nearer(ed, sd, eq, sq, gam.shape), step_s, fld._area[:, None] * moves, self._stood, half)
        self._stood = out["stood"]
        # ВЗГЛЯД ДОПИСЫВАЕТ КОНУС: что глаза видят стоящим теперь, встаёт свежим, а прежнее — там, где свежего нет; края — этого
        #   взгляда, на земле (вперёд · вбок, высот глаза)
        kept = np.zeros((0, 4)) if carried is None else carried[~(cells[2] & out["fresh"][cells[0], cells[1]])]
        fresh = np.zeros((0, 4)) if out["points"] is None else np.c_[out["points"], np.full(len(out["points"]), self._clock())]
        er = 1.0 / np.tan(np.clip(now[1], 1e-6, None))
        self.keep(np.r_[fresh, kept], np.c_[er, er * np.tan(now[0]), readings])
        # и сразу читает путь из того, что тело теперь знает: взгляд этого мига решает, куда смотреть дальше, ещё до такта рук
        path = self.tick(self._reach.center())
        if path is not None:
            out.update(path)
            # предсказание этого взгляда ждёт исхода; не дождавшиеся за окно глаза отпускаются (без тела, которое идёт, исхода нет)
            t = self._lies[1]
            self._pending = [p for p in self._pending if t - p[1] < float(EVENT_WINDOW_S)] + [self._lies]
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
        out["ghost"] = cand & (gf > 0.0) & (np.abs(gs - 0.5 * k * gf * gf) < LANE_HALF + half) & (
            R < (self._reach.center() or np.inf))
        out["ground"] = float(body.flow)           # ход тела, 1/с — и стоящего, и пятящегося
        return out

    def _carry(self, x, gam, width, ed, sd, eq, sq) -> tuple:
        """СТОЯЩЕЕ ЕДЕТ С МОИМ ХОДОМ (пространственное обновление; околотелесное пространство — Graziano & Gross 1994…98: что
        увидено впереди, держится и у бока тела, где двух глаз уже нет): стоявшее прежде сдвигается на шаг тела `step` (высот
        глаза, пятясь — назад) и поворот каналов `turn` (вправо — плюс) и стоит, пока свидетель не увидит на его месте землю —
        глаза, где видят парой (чтение не дальше своей точности от узора), ход — где глаз нет; минованное (позади глаза дальше
        его высоты) уходит. → (увезённое: вперёд · вбок · ниже глаза; (кольцо, спица, легло ли во взгляд) каждого) или
        (None, None)."""
        c = self.carried()                                      # там, куда его увёз мой ход (`Cone`: поза тела)
        if not len(c):
            return None, None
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

    def thin(self) -> None:
        """ПУТЬ ЭТОГО ТАКТА — из конуса тела (`process.cone`), на каждом тонком такте, с открытыми глазами и с закрытыми: звенья
        читают то, что тело знает о своём пространстве сейчас, а не миг последнего взгляда."""
        with self._lock:
            if self.rt.vision.world is None or self._reach is None:
                return
            hor = self._reach.center()
        path = self.tick(hor)
        if path is not None:
            self.rt.vision.world.update(path)

    def _lines(self, sight, foe, stood=None) -> tuple:
        """КРАЯ НА ЗЕМЛЕ, КОТОРЫЕ ГЛАЗ ВИДИТ СЕЙЧАС — мелкие клетки взгляда под горизонтом, чья энергия ОРИЕНТИРОВАНА: лежит
        вдоль одной оси, какой бы та ни была (вектор энергии по ориентациям, `|Σ E_θ·e^{2iθ}|`: у фактуры без оси он гасит себя
        сам; не ниже половины сильнейшего в кадре — 99-й перцентиль), и край — ВЕЩЬ, А НЕ КЛЕТКА (тот же закон, что у стоящего):
        он тянется вдоль себя дальше своей ширины — оба соседа по его собственной оси тоже ориентированы той же осью; зерно
        асфальта, пятно, блик оси не держат. Край дороги — граница сред, и на земле она видна линией (Игорь 09-29). Край лежит НА
        ЗЕМЛЕ: мелкая клетка, чья крупная стояла прошлым шагом (`stood`, с соседями), земли не видит — грани стоящей вещи на
        землю не ложатся. ЧТЕНИЯ КРАЯ (`READINGS`, без свидетелей — их добавит шаг мира): светлота клетки против медианы земли
        этого взгляда · энергия против сильнейших · вдоль ли потока ось (от фокуса расширения) · различие двух сторон поперёк оси
        · светлее ли она обеих сторон. → (вправо · ниже фокуса, рад; чтения (light · energy · align · asym · bar); крупная клетка
        под клеткой линии) у каждого края."""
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
        par = self.rt.vision.field()._dev().fine.parent[:n].cpu().numpy()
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
