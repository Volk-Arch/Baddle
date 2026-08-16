"""Affordance field — «чувство степеней свободы» (Igor, 2026-07-03): the drivable world as a
continuous medium the substrate's wave relaxes through, instead of corridor/severity/evade FORMULAS.

Since 2026-07-04 the medium IS a top-down grid (Igor: «сим считал траекторию в 3D — волны в
ОБЪЁМЕ»). The image was never the world — it was the sensor. The field now lives where the world
lives, and the three axes Igor asked for are the grid's own structure, not features:

  SPACE     (NZ×NX) cells ahead-of-bumper × across-the-road, each free / occupied / UNKNOWN.
            Unknown is what this representation buys: the shadow BEHIND a mass is fog at a cost,
            not a wall — «здание кончается — за ним поворот». Occlusion isn't computed; it falls
            out of the projection (a mass interrupts its image column; the z-range behind it is
            simply never filled).
  TIME      the eikonal's arrival time τ(z,x) IS «что будет дальше, если катиться»: movers are
            raced against MY arrival — their bump sits where they WILL be when I get there, with
            a mass-conserving uncertainty cone. Brake = the fastest candidate pace that still
            FLOWS (v_open/shed), not a distance threshold. The axis closes on MY OWN body too:
            the wheel reads the descent from the point where I WILL be when the command bites
            (field age + the body's lived lag — see time_index/escape_dir), not from the car
            cell — the streamline is its own forward model, no body simulator.
  DECISIONS solved FROM the goal, φ is a value surface over EVERY position at once: «если сейчас
            перестроюсь — модель станет такой» = read the descent from the neighbour lane, one
            solve, no re-simulation. side = the best lateral start (minus the lane-change cost);
            lane_reads keeps the alternatives for the viewer's ghost paths.

The projection is the SENSOR ADAPTER: the depth source declares its nearness law (rectification-
grade knowledge a real rig has) — the sim's GT channel is linear-in-distance (arcade render), a
real camera's disparity is ~1/d. Beyond that everything is substrate-relative: ground plane =
the scene's own row-median, mass gate = the excess field's own mean+2σ, lateral ruler = the
road's own pixel half-width (per-row for ground, at the mass's OWN nearness for standing things —
row-scaled, a near trunk smears past the grid edge and vanishes).

Composable impedance layers: geometry (occupied cells) + dynamics (movers raced in time) + the
ROAD layer, which the eye earns from the retina (the sandbox teacher for it really does die —
maturity 0.635, the field reads the learned layer on 98% of frames).
⊗ The teacher's HAZARD layer (красный = стена во всю ширину, пешеход = personal-space bubble) was
removed 07-28: it was fed ground truth forever, and the learned layer could not have replaced it —
a patch takes the MODE of its 8×8 cell and a red light is ~1% of the frame, so its prototype is
never even created. A declared stop is not a recognised one.

Solver: fast-sweeping eikonal (Godunov upwind, exact in-row prefix-min lateral propagation) —
pure numpy. ~2-3ms per solve at 32×64; the whole build with the race ≈ 12ms (the image-space
build was ~10× that on 72×256).
"""
from __future__ import annotations

import numpy as np

BIG = 1e9
_GATE_K = 2.0          # own-distribution outlier gate (same shape the vision episodes use)
NZ, NX = 32, 64        # cells: forward (world u) × lateral (road half-widths)
NB = 8                 # the HELD picture's TAIL behind the bumper (2u): the world slides backward
#                        through the grid as I advance — «часть уходит назад, настолько
#                        достраивается» (Igor). Memory/viewer rows; decisions run on the forward NZ.
NZH = NZ + NB

# ⊙⊙⊙⊙ ЕДИНИЦА ОБЕИХ ОСЕЙ — ВЫСОТА ГЛАЗА, И ОНА НЕ ВЫБРАНА, А ВЫВЕДЕНА (08-04, указание Игоря
# «избавиться от множества переопределений»). Для пикселя земли `(x, y)` при горизонте `y₀`:
#
#       Z/h = f / (y − y₀)              X/h = (x − x₀) / (y − y₀)
#
# То есть ОБЕ координаты суть чистая геометрия изображения: высота глаза сокращается, метров нет,
# ширины полосы нет, канала глубины нет. И знаменатель у них ОДИН — поэтому дальность и поперечная
# линейка физически не могут разъехаться. Ровно этим был весь класс ошибок, найденный за 08-04:
# фокус, объявленный в пикселях источника и применённый к карте поля (вчетверо) · `_hw_px`,
# получавший от одного вызывающего дальность, а от трёх других близость · `_z_of`, объявленный для
# t ∈ [0,1] и кормленный 0…16. Ни одна из трёх не могла упасть — величина без объявленной системы
# отсчёта проходит границу и на той стороне читается как другая.
# ⊙ И у единицы есть следствие, которого нет ни у метра, ни у «полуширины дороги»: **земля стоит
# на 1.0 ПО ПОСТРОЕНИЮ**. Её положение больше не константа, которую можно записать неверно (у
# вокселя оно было объявлено как 0.3 u = 2.25 м при камере на 1.5 м — третье расхождение того же дня).
# ⚠ Метров в поле больше нет НИ ОДНОГО. Числа ниже переведены из своего ФИЗИЧЕСКОГО смысла, а не из
# прежнего численного значения: прежнее считалось линейкой, которая, как теперь мерено, врала.
Z_MAX = 40.0           # горизонт сетки, высот глаза (≈60 м при камере 1.5 м — тот же, что у канала)
X_MAX = 5.5            # боковое окно: проезжая часть (три полосы ≈ 10.5 м) ⊕ обочина по 3 м с каждой
#                        стороны. ⚠ Прежние ±3.2 «полуширины» = ±5.6 м вычислялись ПОДОГНАННОЙ
#                        линейкой и обочины не вмещали вовсе — поле не могло возразить против съезда,
#                        потому что всё, что оно видело, было проезжим. Величина ждёт замера.
_CZ, _CX = Z_MAX / NZ, 2.0 * X_MAX / NX
# ⊗⊗ ЗДЕСЬ ЖИЛИ `A_LAT = 1.17` И `BODY_HALF = 0.60` — ВТОРЫЕ ОБЪЯВЛЕНИЯ ТЕХ ЖЕ ДВУХ ВЕЛИЧИН, что
# у `eye_field`, и обоих не звал НИКТО: они держались только собственными комментариями. Снято
# 08-13 вместе с переводом тела в МЕТРЫ — величина в высотах глаза есть перевод, а не свойство, и
# копия перевода расходится молча при первом же движении камеры (мерено: подъём до 3 м удвоил
# тело). Боковая власть и полуширина живут в `eye_field` (`A_LAT_MS`, `BODY_HALF_M`) в метрах, и
# переводятся объявленной высотой глаза одним местом.
R_MIN = 6.0            # the body's minimum turning radius in EYE-HEIGHTS (≈9 м) — the NONHOLONOMIC bound: a
#                        car cannot move sideways, its lateral reach over a short path is the arc
#                        x = R − √(R²−z²) (quadratic near the nose, free past a quarter turn). The
#                        time-only cone (A_LAT·z/v) opened to the WHOLE world at a crawl («вбок
#                        можно сразу») — exactly how the CARLA ego walked itself into arcades. A
#                        linear wedge was probed and rejected on paper: it walls the honest 90°
#                        arc (x=z=R) and the city gate would collapse again.
G_CLIMB = 6.0          # цена ПОДЪЁМА на единицу высоты — одна на все три высоты карты (плато
#                        обочины · гребень разметки · рельеф). ⊙ Якорь выведен: съезд с проезжей
#                        части обязан стоить столько же, сколько выезд на встречную; прежде это были
#                        три независимых усиления (обочина 1.2 · разметка 6.0 · рельеф 4.0), и трава
#                        выходила ВПЯТЕРО дешевле двойной сплошной. Число — бывший `_LINE_COST`,
#                        ставший общим, потому что он единственный из трёх был назван из физики.


# ⊗⊗⊗⊗ `ground_domain` СНЕСЁН 08-14 — ЗАВЕРШЕНИЕ ПЕРЕЕЗДА, НАЧАТОГО 08-13. Он отвечал на «что тут
# ПОЛ» двухпроходной МЕДИАНОЙ СТРОКИ ⊕ глобальным баром `mean + k·σ`, то есть опорой из того же шума,
# который по ней и судился. Ночью 08-13 вопрос сменился на «что не ХОДИТ так, как ходил бы пол»
# (`figure_ground.figure`): ожидаемый ход есть ГЕОМЕТРИЯ ИСТОЧНИКА, а не выборка, и величина
# безразмерна. Из поля старое основание вынесли тогда же, а жило оно ещё в ДВУХ местах:
#   · `video._field_movers` — искал им движителей (снесён вместе с органом движителей, 08-14);
#   · `video._earned_disparity` — брал маску «где пол», чтобы там считался голос плоскости.
# Второе и было последним: замена лежала строкой выше вызова (`d_pl` — ожидаемый пол в каждой
# строке, ровно профиль для `figure`), и переезд закончен без единой новой величины.
# ⊙ Мораль, уже записанная и подтверждённая третий раз за день: **переезд не закончен, пока кто-то
# зовёт старое**, и найти это можно только СПИСКОМ ПОТРЕБИТЕЛЕЙ, а не чтением органа.

# ⊙⊙⊙⊙ ОДНА ОПЕРАЦИЯ, ОДИН ПАРАМЕТР, ТРИ ФИЗИКИ. `min` есть тропическая алгебра `(min,+)`, и она
# ВЫБРАСЫВАЕТ все пути, кроме одного; линейная `(+,×)` их СКЛАДЫВАЕТ. Между ними не пропасть, а
# ручка: `softmin_ε(a,b) = −ε·ln(e^{−a/ε} + e^{−b/ε})` даёт `min` при `ε → 0` ТОЖДЕСТВЕННО, сумму по
# путям с весом `e^{−S/ε}` при вещественном ε и волну с фазами при мнимом. Физика, замеры и пределы —
# `docs/affordance-field.md` §«целевая физика»; здесь только операция.
# ⊙ ε ЖИВЁТ ВО ВРЕМЕНИ, потому что φ есть время прибытия, и потому не назначается: пути, чьи времена
# отличаются меньше, чем МОЯ СОБСТВЕННАЯ задержка акта, для меня неразличимы. Значение приходит
# снаружи (`eye_field` берёт его у тела), а по умолчанию ноль — прежнее поле.
def _softmin(a, b, eps):
    """`min(a,b)` при eps ≤ 0 и −ε·ln(e^{−a/ε}+e^{−b/ε}) иначе. Устойчиво: вынесен минимум."""
    if eps <= 0.0:
        return np.minimum(a, b)
    m = np.minimum(a, b)
    return m - eps * np.log1p(np.exp(-np.abs(a - b) / eps))


def _lateral(v, c, eps=0.0):
    """РАСПРОСТРАНЕНИЕ ВДОЛЬ СТРОКИ — одно выражение на обе алгебры, точное, одной векторной операцией.

    candidate(x) = ⊕ по x' от v(x') ⊗ цена(x'..x), где `p` — cumsum боковых шагов:

        тропическая   `minimum.accumulate(v − p) + p`
        линейная      `p − ε·logaddexp.accumulate((p − v)/ε)`

    ⚠ Накопление берётся СТРОГО с одной стороны (сдвиг на отсчёт), а сама клетка добавляется один
    раз в конце: у `min` это безразлично (идемпотентность), у суммы тройной учёт сместил бы поле на
    `ε·ln 3`. Метрика манхэттен-анизотропна (без диагонального квадрата) — равномерная мягкая
    переоценка, сокращающаяся в отношении потоков.

    ⊗⊗ И ЭТОТ СДВИГ ВСКРЫЛ ОКРУГЛЕНИЕ, ЖИВШЕЕ В ПРЕЖНЕЙ ФОРМЕ. Она считала свой член как
    `(v − p) + p`, а `p` набирает `MASS_COST`: одна непроезжая клетка в строке поднимает `p` до ~1e6
    для ВСЕХ столбцов правее, и `(v − p) + p` теряет младшие разряды — при φ порядка 20 расхождение
    выходит **6e-9 (3e-10 относительной), и живёт оно в ПРОЕЗЖЕЙ части**, а не только за массой.
    Строгая запись этот член не считает вовсе и берёт `v` как есть."""
    fw = v.shape[0]
    p = np.concatenate(([0.0], np.cumsum(0.5 * (c[:-1] + c[1:]))))
    l2r = np.empty(fw); l2r[0] = BIG
    r2l = np.empty(fw); r2l[-1] = BIG
    if eps <= 0.0:
        l2r[1:] = np.minimum.accumulate(v - p)[:-1] + p[1:]
        _r = np.minimum.accumulate((v + p)[::-1])[::-1]
        r2l[:-1] = _r[1:] - p[:-1]
        return _softmin(v, _softmin(l2r, r2l, eps), eps)
    _f = np.logaddexp.accumulate((p - v) / eps)
    l2r[1:] = p[1:] - eps * _f[:-1]
    _b = np.logaddexp.accumulate(((-p - v) / eps)[::-1])[::-1]
    r2l[:-1] = -p[:-1] - eps * _b[1:]
    out = _softmin(v, _softmin(l2r, r2l, eps), eps)
    # ⊗⊗⊗⊗ РАСТЕКАНИЕ ПЕРЕРАСПРЕДЕЛЯЕТ ФРОНТ, А НЕ СОЗДАЁТ ЕГО. Без этой строки боковой проход
    # ПРИБАВЛЯЛ амплитуду: у суммы по 256 столбцам набегает `ε·ln(число достижимых)` на строку, за 78
    # строк это ~73 — и φ у бампера уходила в **−60**, то есть время становилось отрицательным. Ровно
    # та же болезнь, что у развёртки с её петлями, только по другой оси.
    # ⊙ Норма выведена, а не подобрана: полная амплитуда строки ПОСЛЕ растекания равна её же ДО.
    # ⊙⊙ И в тропической алгебре поправка ТОЖДЕСТВЕННО НОЛЬ (`logsumexp → min`, а минимум строки
    # растеканием не понижается) ⇒ зажим `eps = 0` она не трогает.
    _t0 = -eps * np.log(np.sum(np.exp(-(v - v.min()) / eps)) + 1e-300) + v.min()
    _t1 = -eps * np.log(np.sum(np.exp(-(out - out.min()) / eps)) + 1e-300) + out.min()
    return out + (_t0 - _t1)


def _lateral_wave(v, c):
    """РАСТЕКАНИЕ ВДОЛЬ СТРОКИ ДЛЯ КОМПЛЕКСНОГО НОСИТЕЛЯ — примитив ④ `superpose`, буквально.

    ⊙⊙⊙⊙ ЗАМЕНА РОВНО ОДНА. У `_lateral` тот же кандидат `Σ по x' от v(x')⊗цена(x'..x)`, и все три
    алгебры отличаются только тем, чем взято `⊗` и чем `Σ`:

        тропическая   `min`      · `+`   ⇒ `minimum.accumulate`
        линейная      `logsumexp`· `+`   ⇒ `logaddexp.accumulate`
        ВОЛНА         `+`        · `×`   ⇒ `cumsum` комплексных амплитуд

    ⇒ у волны накопление есть обычная СУММА, а цена — комплексный показатель: вещественная часть
    есть натов ПОГЛОЩЕНИЯ (модуль), мнимая — набег ФАЗЫ. Деструктивный узел появляется сам, потому
    что складываются комплексные числа, а не положительные веса. У `logaddexp` его быть не может.

    ⚠ НАКОПЛЕНИЕ ИДЁТ РЕКУРРЕНТНО, А НЕ ЧЕРЕЗ `exp(+p)`. Прямая форма `exp(−p)·cumsum(v·exp(+p))`
    алгебраически та же, но `p` копит поглощение, и `exp(+p)` ПЕРЕПОЛНЯЕТСЯ уже на десятке
    непроезжих клеток. В рекуррентной форме каждый шаг умножается на `exp(−Δp)`, чей модуль ≤ 1,
    и переполниться нечему. Та же болезнь, что `(v−p)+p` у тропической формы, только злее.
    ⊙ Сдвиг на отсчёт и однократный учёт самой клетки — как у `_lateral`: тройной учёт у суммы
    сместил бы поле, и у комплексной суммы он сместил бы ещё и фазу."""
    fw = v.shape[0]
    step = np.exp(-0.5 * (c[:-1] + c[1:]))          # пропускание перехода между соседями
    l2r = np.zeros(fw, complex)
    for x in range(1, fw):
        l2r[x] = (l2r[x - 1] + v[x - 1]) * step[x - 1]
    r2l = np.zeros(fw, complex)
    for x in range(fw - 2, -1, -1):
        r2l[x] = (r2l[x + 1] + v[x + 1]) * step[x]
    return v + l2r + r2l


def wave_field(cost_v, cost_h, src_mask, src_amp=None, down=True):
    """ТОТ ЖЕ ОДНОСТОРОННИЙ МАРШ, НО НОСИТЕЛЬ КОМПЛЕКСНЫЙ. Сестра `march_field`, не замена ей.

    ⊙⊙⊙⊙ ЗАЧЕМ. `softmin_ε` с ВЕЩЕСТВЕННЫМ ε есть Больцман — сумма по путям БЕЗ ФАЗ, где всякий
    вес положителен, значит два пути умеют только складываться и никогда гасить. Интерференции у
    неё нет ПО ПОСТРОЕНИЮ. Мерено (`field_interference_probe`): за препятствием сегодняшнее поле
    даёт амплитуду, РАВНУЮ максимуму строки — 1.000 на двух, четырёх и восьми λ, то есть **тени
    не отбрасывает вовсе**, потому что оба обхода приходят в центр и суммируются. У волны тень
    есть и затягивается с расстоянием: 0.167 · 0.264 · 0.428 · 0.553.

    ⊙ И это ровно примитив ④ мышления на пространственной связности: `belief_core` держит
    `z = e^{iξ}` и складывает комплексные амплитуды; здесь то же самое, только «что рядом» дано
    геометрией, а не выучено. Носитель один — комплексная амплитуда, операция одна — суперпозиция.

    ЦЕНА КОМПЛЕКСНАЯ, и это не украшение, а единственный способ не заводить второй параметр:
        `Re c` — натов ПОГЛОЩЕНИЯ на шаг (модуль: `|t| = e^{−Re c}`);
        `Im c` — набег ФАЗЫ на шаг (`2π·время/ε`, где ε = λ/v есть период — время прохода МОЕЙ
                 ширины, выведенное из тела 08-15).
    ⇒ прежняя цена `φ` восстанавливается как `arg(ψ)`, приведённый к времени, а «насколько сюда
    вообще доходит» — как `|ψ|`, чего у φ не было отдельной величиной НИКОГДА.

    ⚠ ЧТО ЭТОТ РЕШАТЕЛЬ НЕ УМЕЕТ, названо заранее, как и у марша: обратного рассеяния. Волна,
    отражённая назад, здесь не живёт — марш идёт по строкам в одну сторону. Для «возвращается ко
    мне всё быстрее» это придётся заводить отдельно, и молча оно не появится.
    ⚠ ЧИТАТЬ `|ψ|` ПОКЛЕТОЧНО НЕЛЬЗЯ: узлы стоя́т мельче λ, а λ есть ширина тела ⇒ тело их не
    разрешает. Апертура приёма есть само тело, и чтение обязано быть свёрткой с окном λ (мерено:
    17 узлов → 1, и уцелевший есть сама тень). Окно не подбирается — другого взять неоткуда."""
    fh, fw = cost_v.shape
    psi = np.zeros((fh, fw), dtype=complex)
    seed = (np.ones((fh, fw), dtype=complex) if src_amp is None
            else np.asarray(src_amp, dtype=complex))
    psi[src_mask] = seed[src_mask]
    rows = range(fh) if down else range(fh - 1, -1, -1)
    prev = None
    for y in rows:
        if prev is not None:
            psi[y, :] = psi[y, :] + psi[prev, :] * np.exp(-cost_v[y, :])
        psi[y, :] = _lateral_wave(psi[y, :], cost_h[y, :])
        if src_mask[y].any():                 # источник держит своё, а не растекается в себя
            psi[y, src_mask[y]] = seed[y, src_mask[y]]
        prev = y
    return psi


def _sweep(phi, cv, ch, eps=0.0):
    """One full fast-sweeping cycle: down and up passes, sequential along the sweep axis (Gauss-
    Seidel vertically), with EXACT in-row lateral propagation as one vector op.

    ⊗⊗⊗⊗ ИДЕМПОТЕНТНА ТОЛЬКО У `min`, И ЭТО НЕ ДЕТАЛЬ, А ГРАНИЦА ПРИМЕНИМОСТИ. Развёртка есть
    итерация до неподвижной точки оператора Беллмана: у `min` лишний проход ничего не меняет (три
    против десяти — бит в бит). У суммы неподвижной точки в этом смысле нет — каждый проход ДОБАВЛЯЕТ
    пути, и в их числе петли «вперёд-назад», маршрутом не являющиеся. Мерено, φ у бампера против числа
    циклов при ε=0.5: **60.497 · 55.163 · 41.250 · 12.518** (1 · 3 · 10 · 30) и ползёт дальше; при
    ε=0 — 69.241 четырежды. ⇒ при `eps > 0` этой функцией пользоваться НЕЛЬЗЯ, есть `march_field`."""
    fh, _fw = phi.shape
    for down in (False, True):
        rows = range(fh) if down else range(fh - 1, -1, -1)
        for y in rows:
            a = _softmin(phi[y - 1, :] if y > 0 else BIG,
                         phi[y + 1, :] if y < fh - 1 else BIG, eps)
            phi[y, :] = _lateral(_softmin(phi[y, :], a + cv[y, :], eps), ch[y, :], eps)
    return phi


def march_field(cost_v, cost_h, src_mask, eps=0.0, src_phi=None, down=True):
    """ОДНОСТОРОННИЙ МАРШ ФРОНТА — параболическая (лучевая) форма вместо развёртки.

    ⊙⊙⊙⊙ ЗАЧЕМ ОН, ЕСЛИ РАЗВЁРТКА УЖЕ ЕСТЬ: у суммы множество путей обязано быть ОПРЕДЕЛЕНО, а
    двунаправленная развёртка его не определяет — она накапливает пути с каждым проходом, и `cycles`
    из параметра точности превращается в параметр ОТВЕТА (см. `_sweep`). Марш идёт по строкам в одну
    сторону, каждая строка считается ОДИН раз:

        φ[r] = боковое(φ[r−1] + cv[r])

    и петель по строкам нет по построению. Число проходов из ответа исчезает вместе с произволом.
    ⊙ Это ровно то, чем физика описывает бегущий ВПЕРЁД фронт: путь «назад, потом вперёд» не есть
    маршрут. Цена — два прохода по строке вместо четырёх.
    ⚠ Чего марш НЕ умеет и что названо заранее: обратного рассеяния. Сегодня это ничего не стоит —
    задний ход не включается никогда (`block` требует `tau ≥ BIG/2`, а клетка сквозь массу стоит
    `MASS_COST`, то есть нужно ~500 подряд).
    ⊙ `down=True` — фронт идёт от малых строк к большим (от дальней цели к машине); `False` — обратно
    (от машины вдаль), и этим считается вторая половина плотности путей."""
    fh, fw = cost_v.shape
    phi = np.full((fh, fw), BIG)
    seed = np.zeros((fh, fw)) if src_phi is None else np.asarray(src_phi, dtype=float)
    phi[src_mask] = seed[src_mask]
    rows = range(fh) if down else range(fh - 1, -1, -1)
    prev = None
    for y in rows:
        if prev is not None:
            phi[y, :] = _softmin(phi[y, :], phi[prev, :] + cost_v[y, :], eps)
        phi[y, :] = _lateral(phi[y, :], cost_h[y, :], eps)
        if src_mask[y].any():                 # источник держит своё значение, а не растекается в себя
            phi[y, src_mask[y]] = seed[y, src_mask[y]]
        prev = y
    return phi


def solve_field(cost_v, cost_h, goal_mask, cycles=3, goal_phi=None, eps=0.0):
    """Arrival-time field from the goal band through an anisotropic cost medium. goal_phi (fh,fw)
    seeds the goal cells with a NON-uniform start — how the known-but-unseen road continuation
    (навигатор/знаки) leans the far goal toward the turn side.

    ⊙ `eps` — та самая ручка (см. `_softmin`). При `eps = 0` поле ТОЖДЕСТВЕННО прежнему, и это
    зажим, которым судится весь переход: разошлось ⇒ дефект переписывания, а не физика."""
    phi = np.full(cost_v.shape, BIG)
    seed = 0.0 if goal_phi is None else goal_phi[goal_mask]
    phi[goal_mask] = seed
    for _ in range(cycles):
        prev = np.minimum(phi, 1e6)
        phi = _sweep(phi, cost_v, cost_h, eps)
        phi[goal_mask] = seed
        if np.allclose(np.minimum(phi, 1e6), prev, atol=1e-3):
            break
    return phi


# ⊗⊗⊗⊗ КЛАСС `AffordanceField` УДАЛЁН 08-06. Поле переехало в координаты глаза 08-04
# (`process/eye_field.py`), но старый орган пережил переезд и продолжал жить: им судил
# задний ход (`drive_runner._look_behind`) и пять проб, а в тике стоял псевдоним
# `EyeField as AffordanceField`, из-за которого имя снесённого органа ходило по коду.
# Два поля отвечали на ОДИН вопрос разной геометрией и разошлись бы молча — оба говорят
# строкой `block`. ⊙ Модуль остаётся: из него живут `BIG`, `_GATE_K`,
# `solve_field`, `_sweep` и константы старой сетки (их читают вьюер, воксель и тик).
