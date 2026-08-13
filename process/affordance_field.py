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


def ground_domain(depth, floor=None):
    """The drivable field of view. Rows where the depth map actually sees FLOOR: row-median nearness
    above the map's own noise floor (sky rows sit at ~0 for GT and for far disparity alike).

    TWO-PASS ground plane: pass 1 (plain row median) finds the standing masses; pass 2 re-takes the
    median over GROUND cells only. A building filling half the view otherwise DRAGS the row median to
    its own constant depth and everything reads as wall — the debug caught the car SEALED off
    nose-to-a-house forever. A true full-width wall leaves no ground cells — the fallback keeps it
    impassable. Returns (y0, lower, excess, gate, row_med_ground).

    ⊗⊗⊗⊗ `floor` — ПРОФИЛЬ ПОЛА В ЕДИНИЦАХ КАНАЛА, и когда он подан, вся статистика ниже НЕ НУЖНА.
    Пол в направлении строки обязан лежать на `Z = f·h/dy` — это ГЕОМЕТРИЯ, а не выборка, и знает
    её тот, кто объявил оптику и закон близости. Тогда «масса» перестаёт быть выбросом над медианой
    СВОЕЙ СТРОКИ (опора шумит, бар один на кадр) и становится физикой: **вещество БЛИЖЕ, ЧЕМ ПОЛ В
    ЭТОМ НАПРАВЛЕНИИ**. Дорога даёт ноль САМА — на неё не надо обращать внимания (рамка Игоря 08-13).
    ⊙ Медиана остаётся ЗАПАСНЫМ путём — для тех, кто профиля не имеет (пробы, синтетика, чужие
    харнессы). Это не второе представление: это отсутствие источника, названное вслух.
    """
    d = np.asarray(depth, dtype=float)
    if floor is not None:
        f = np.asarray(floor, dtype=float).reshape(-1)
        if f.size == d.shape[0]:
            # ⊗⊗⊗⊗ ОБЛАСТЬ — ВЕСЬ КАДР, А НЕ ПОЛОСКА ПОД ГОРИЗОНТОМ. Прежде она начиналась с первой
            # строки, где пол КОНЕЧЕН, и всё выше выпадало из поля вовсе — здание, борт машины, стена
            # там просто не существовали. Но профиль пола выражает и это: выше горизонта пол лежит на
            # БЕСКОНЕЧНОСТИ, то есть близость пола там РОВНО НОЛЬ, и любое видимое вещество ближе
            # него ПО ПОСТРОЕНИЮ. Отдельного правила для «выше горизонта» не нужно — нужен ноль.
            # ⊗ y0 = 0 (вся карта) пробовано и откачено вместе с сеткой-кадром: расширение области
            # без найденного третьего потребителя «верх = горизонт» дало удары 0.0 → 21.0.
            gi = np.flatnonzero(f > 1e-6)
            y0 = int(gi[0]) if gi.size else int(0.5 * d.shape[0])
            if y0 >= d.shape[0] - 5:
                y0 = int(0.5 * d.shape[0])
            lower = d[y0:, :]
            med = f[y0:]
            excess = np.clip(lower - med[:, None], 0.0, None)
            gate = float(excess.mean()) + _GATE_K * float(excess.std())
            return y0, lower, excess, max(gate, 1e-6), med
    row_med = np.median(d, axis=1)
    # THE FLOOR IS WHAT KEEPS COMING CLOSER — the contiguous bumper-touching run of rows whose
    # median ADVANCES row to row. The old cutoff (row_med > 2% of max) assumed SKY above the
    # horizon; a city fills the frame to the top with honestly-near facades, the domain swallowed
    # them and their flat median block built a full-width phantom wall (CARLA probe 2026-07-05:
    # y0=0, shed=1 on an open street). Growth is the floor's own signature — sky (flat ~0) and
    # facades (flat at their distance) BOTH fail it; the sandbox horizon lands on the same row
    # the old rule found. Single-row stalls pass (a marking band, a light's arm); two in a row =
    # the horizon.
    adv = row_med[1:] - row_med[:-1]                    # nearness rising toward the bumper
    # WALL IN THE FACE — a structure filling the view point-blank leaves NO floor to find:
    # the advance scan below then rides pure depth noise and y0 OSCILLATED (112↔0↔34 in the
    # colonnade clinch, the field flapping between a midget domain and full-frame garbage).
    # The floor's own signature is its depth SPAN (bumper-near … horizon-far); when the row
    # medians span less than ~5% of the map's own scale there is no floor in view — pin the
    # domain to the lower half (stable) and let the stall detector paint the wall: an honest,
    # steady BLOCKED read instead of noise.
    if float(row_med.max() - row_med.min()) < 0.05 * (float(d.max()) + 1e-9):
        y0 = int(0.5 * d.shape[0])
    else:
        pos = adv[adv > 1e-9]
        adv_med = float(np.median(pos)) if pos.size else 1e-9
        grow = adv > 0.05 * adv_med
        # THE HORIZON IS WHERE THE FLOOR STARTS COMING CLOSER — scan from the TOP for the
        # first SUSTAINED growth (two rows in a row). The old bottom-up first-stall scan took
        # a median-OWNING near structure (a colonnade band) for the horizon and cut the far
        # road off — the clinch y0 flailed 86↔132 and the picture shrank to a midget. A
        # mid-domain stall is the vert/canopy detector's business, not the horizon's: the
        # pillar band now lives INSIDE the domain and paints as the wall it is. Sky and
        # city facades stay excluded exactly as before — neither grows.
        for r in range(len(adv) - 1):
            if grow[r] and grow[r + 1]:
                y0 = r
                break
        else:
            y0 = int(0.5 * d.shape[0])             # nothing grows anywhere — wall-in-face kin
        if y0 >= d.shape[0] - 5:
            y0 = int(0.5 * d.shape[0])
    lower = d[y0:, :]
    med1 = row_med[y0:]
    exc1 = np.clip(lower - med1[:, None], 0.0, None)
    gate1 = max(float(exc1.mean()) + _GATE_K * float(exc1.std()), 1e-6)
    ground = exc1 <= gate1
    n_g = ground.sum(axis=1)
    # ⚠ MEDIAN OVER A MASK WITHOUT NaN. `np.nanmedian(..., axis=1)` looks vectorised and is not:
    # numpy walks the rows one Python call at a time (558 of them at 1024×576) to strip the NaNs,
    # and that single line was the depth organ's largest single cost — 24 ms of a 181 ms frame.
    # Sorting with the masked-out cells pushed to +inf puts the valid values first, and then the
    # median is two index lookups. Same value bit for bit (max|Δ| = 0.000e+00), 24 → 4.6 ms.
    xs = np.sort(np.where(ground, lower, np.inf), axis=1)
    _lo = np.maximum((n_g - 1) // 2, 0)[:, None]
    _hi = np.maximum(n_g // 2, 0)[:, None]
    med = np.where(n_g >= lower.shape[1] // 4,
                   0.5 * (np.take_along_axis(xs, _lo, 1)[:, 0]
                          + np.take_along_axis(xs, _hi, 1)[:, 0]),
                   med1)                                   # too little ground in the row → pass-1 (wall)
    excess = np.clip(lower - med[:, None], 0.0, None)
    gate = float(excess.mean()) + _GATE_K * float(excess.std())
    return y0, lower, excess, max(gate, 1e-6), med


def _sweep(phi, cv, ch):
    """One full fast-sweeping cycle: down and up passes, sequential along the sweep axis (Gauss-
    Seidel vertically), with EXACT in-row lateral propagation as one vector op — the prefix-min
    trick: candidate(x) = min over x' of v(x') + pathcost(x'..x) computes L→R as
    minimum.accumulate(v − p) + p and R→L as reversed-accumulate(v + p) − p, where p = cumsum of
    horizontal step costs. The metric is Manhattan-anisotropic (no diagonal quadratic) — a uniform
    mild overestimate that cancels in the flow ratio."""
    fh, fw = phi.shape
    for down in (False, True):
        rows = range(fh) if down else range(fh - 1, -1, -1)
        for y in rows:
            a = np.minimum(phi[y - 1, :] if y > 0 else BIG,
                           phi[y + 1, :] if y < fh - 1 else BIG)
            v = np.minimum(phi[y, :], a + cv[y, :])
            c = ch[y, :]
            p = np.concatenate(([0.0], np.cumsum(0.5 * (c[:-1] + c[1:]))))
            l2r = np.minimum.accumulate(v - p) + p
            r2l = np.minimum.accumulate((v + p)[::-1])[::-1] - p
            phi[y, :] = np.minimum(v, np.minimum(l2r, r2l))
    return phi


def solve_field(cost_v, cost_h, goal_mask, cycles=3, goal_phi=None):
    """Arrival-time field from the goal band through an anisotropic cost medium. goal_phi (fh,fw)
    seeds the goal cells with a NON-uniform start — how the known-but-unseen road continuation
    (навигатор/знаки) leans the far goal toward the turn side."""
    phi = np.full(cost_v.shape, BIG)
    seed = 0.0 if goal_phi is None else goal_phi[goal_mask]
    phi[goal_mask] = seed
    for _ in range(cycles):
        prev = np.minimum(phi, 1e6)
        phi = _sweep(phi, cost_v, cost_h)
        phi[goal_mask] = seed
        if np.allclose(np.minimum(phi, 1e6), prev, atol=1e-3):
            break
    return phi


# ⊗⊗⊗⊗ КЛАСС `AffordanceField` УДАЛЁН 08-06. Поле переехало в координаты глаза 08-04
# (`process/eye_field.py`), но старый орган пережил переезд и продолжал жить: им судил
# задний ход (`drive_runner._look_behind`) и пять проб, а в тике стоял псевдоним
# `EyeField as AffordanceField`, из-за которого имя снесённого органа ходило по коду.
# Два поля отвечали на ОДИН вопрос разной геометрией и разошлись бы молча — оба говорят
# строкой `block`. ⊙ Модуль остаётся: из него живут `BIG`, `_GATE_K`, `ground_domain`,
# `solve_field`, `_sweep` и константы старой сетки (их читают вьюер, воксель и тик).
