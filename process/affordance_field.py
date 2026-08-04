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
A_LAT = 1.17           # my lateral authority, EYE-HEIGHTS/s (≈1.75 m/s) — CONSTANT in speed (the
#                        sim's own steering physics: heading decays ∝ speed, so equilibrium lateral
#                        rate is speed-free). It prices the lateral step in TIME and draws the
#                        per-pace REACHABILITY CONE — перегрузка is geometry, not a multiplier: at
#                        pace v a side exit beyond |x| = A_LAT·z/v is not dearer, it is UNREACHABLE.
BODY_HALF = 0.60       # my half-width in eye-heights (≈0.9 м — половина легковой). ONE body
#                        constant, two duties: occupied dilates by it (configuration space) and the
#                        reachability cone carries it as near-slack. ⚠ Прежние 0.35 «полуширины
#                        дороги» = 0.61 м, то есть машина шириной 1.22 м — линейка занижала тело.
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


def ground_domain(depth):
    """The drivable field of view. Rows where the depth map actually sees FLOOR: row-median nearness
    above the map's own noise floor (sky rows sit at ~0 for GT and for far disparity alike).

    TWO-PASS ground plane: pass 1 (plain row median) finds the standing masses; pass 2 re-takes the
    median over GROUND cells only. A building filling half the view otherwise DRAGS the row median to
    its own constant depth and everything reads as wall — the debug caught the car SEALED off
    nose-to-a-house forever. A true full-width wall leaves no ground cells — the fallback keeps it
    impassable. Returns (y0, lower, excess, gate, row_med_ground)."""
    d = np.asarray(depth, dtype=float)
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


class AffordanceField:
    """The held BEV field + its car-side readouts. Build on the thick tick (the race already
    carries time, so the held field stays honest between ticks); read on every thin tick.
    The car sits at cell (1, NX//2); z grows AWAY from the bumper; x in road half-widths."""

    def __init__(self):
        self.phi = None            # arrival time to the far edge (s), BEV (NZ, NX)
        self.state = None          # 0 unknown · 1 free · 2 occupied — the space axis itself
        self.y0 = 0                # field's first image row in retina coords
        self.tau_car = None        # time-to-far at the car, chosen candidate
        self.tau_free = None       # same on an EMPTY medium (the scene's own pace baseline)
        self.flow = 1.0            # tau_free/tau_car ∈ (0..1] — 1 = flows freely, →0 = blocked
        self.v_open = 1.0          # fastest candidate fraction that still flows (the brake law)
        self.shed = 0.0            # 1 − chosen candidate: how much of MY pace the medium says to shed
        self.side = 0.0            # best lateral START ∈ [-1..1] hw (+ = right) — the decision axis
        self.lane_reads = []       # [(off_h, tau_s|None, move_cost_s)] — «если перестроюсь» readings
        self.lane_gain = 0.0       # how much the best alternative beats staying put (÷ tau_free)
        self.pressure = 0.0        # how much the medium resists vs its own free pace (0 = масло)
        self.block = "none"        # WHY forward is closed: "geometry" (a wall → reverse) · "none"
        #                            (open) — the reverse manoeuvre's gate
        self.squeeze = 0.0         # peripersonal margin: near mass BESIDE the car (0 = просторно)
        self.shy = 0.0             # the direction AWAY from the heavier side ∈ [-1..1] (+ = right)
        self.movers = []           # BEV [(z_u, x_hw, rad_h, vz_u_s, vx_hw_s)] — viewer draws futures
        self._pix = None           # (iz, ix, ok) per-pixel maps → phi_image() for the POV overlay
        self._law = ("recip", 1.0, 1.0)
        self._fw = 0
        # ⊙ ВСЯ система отсчёта — эти два числа, и оба выводятся в build из объявленного УГЛА и
        # формы пришедшей карты. Прежде здесь лежал ещё профиль близости по строкам (`_t_row`),
        # которым обратная проекция искала строку поиском; он снят вместе с законом канала.
        self._fpx = 1.0            # фокус в пикселях СВОЕЙ карты
        self._yhor = 0.0           # строка горизонта той же карты
        self._held = None          # THE HELD PICTURE: (cells 0/1 verge/2 occ/3 road, age), NZH×NX —
        #                            the persistent ego-frame world the eye keeps extending; rows
        #                            [0:NB) trail BEHIND the bumper
        self.intent = None         # THE HELD INTENTION [(z,x)…]: the previous line carried by my
        #                            own motion, corrected toward the fresh descent — not rebuilt
        #                            from zero. Display + gaze; the wheel reads the fresh descent.

    # ── sensor adapter — ОДНА проекция, и она вся здесь ──────────────────────
    def _zx(self, rows, cols_c):
        """Строка карты и столбец ОТ ЦЕНТРА → (Z, X) в ВЫСОТАХ ГЛАЗА. ЕДИНСТВЕННЫЙ перевод в органе.

            Z = f/(y−y₀)        X = (x−x₀)/(y−y₀)

        Высота глаза сокращается в обеих, а знаменатель у них ОДИН — поэтому дальность и поперечная
        линейка перестают быть двумя числами, которые надо согласовывать, и становятся одним.
        ⊗ Здесь стояли ТРИ переводчика: `_z_of` (близость → дальность по объявленному закону),
        `_t_of` (обратно) и `_hw_px` (полуширина дороги в пикселях по ПОДОГНАННОМУ профилю). Все три
        сняты. Канал глубины больше не отвечает «как далеко» — он отвечает только «что торчит над
        полом», а это ОТНОШЕНИЕ, у которого единиц нет вовсе. Мерено 08-04, почему так: подогнанный
        профиль линеен по близости, а перспектива есть 1/Z, и они совпадали только у бампера —
        на 30 м профиль давал полуширину 49 px против геометрических 7.5."""
        dy = np.maximum(np.asarray(rows, dtype=float) - self._yhor, 1e-3)
        return self._fpx / dy, np.asarray(cols_c, dtype=float) / dy

    def _rowcol(self, z, x):
        """Обратно: (Z, X) → (строка, столбец) карты. ЗАМКНУТАЯ формула — прежде обратной проекции
        приходилось искать строку двоичным поиском по профилю близости (`searchsorted` в `_t_row`),
        потому что прямая шла через канал. Профиль вместе с поиском снят."""
        dy = self._fpx / max(float(z), 1e-6)
        return self._yhor + dy, (self._fw - 1) / 2.0 + float(x) * dy

    # ── build ────────────────────────────────────────────────────────────────
    def build(self, depth, movers=(), speed_frac=1.0,
              semantic=None, nav=0.0, law=None, ego_dx_px=0.0, dt_s=0.18,
              voxel=None, fog_prior=0.0):
        """depth: retina-size nearness map — он отвечает ТОЛЬКО «что торчит над полом».
        movers: [(col_px, foot_row_px, rad_px, vcol_px_s, vrow_px_s)] — прослеженные пятна В
        ИЗОБРАЖЕНИИ: столбец, строка ОПОРЫ и их скорости. Проекция сама переводит их в мир, потому
        что она одна на орган. speed_frac: my pace sense ∈ (0..1] of design.
        law: контракт источника — оптика ⊕ объявленный темп. ego_dx_px/dt_s: my own image shift and
        the interval — they re-warp the held short-term memory (reuse ONE instance across ticks)."""
        # ⊙⊙⊙⊙ КОНТРАКТ ИСТОЧНИКА СТАЛ ИМЕНОВАННЫМ И СЖАЛСЯ ДО ДВУХ ВЕЛИЧИН. Здесь лежал
        # ПОЗИЦИОННЫЙ кортеж из шести разнородных членов: `law[1]` масштаб закона, `law[3]`
        # подогнанный профиль линейки (и третьим членом в нём — ширина МОЕГО тела), `law[5]` оптика.
        # Ни у одного не было имени в точке потребления, и читались они через `len(law) > N` — то
        # есть отсутствие члена было неотличимо от его значения по умолчанию. Осталось ровно то,
        # чего поле не может знать само: УГОЛ камеры и ОБЪЯВЛЕННЫЙ ТЕМП мира.
        # ⚠ Умолчания нет намеренно: источник, не объявивший оптику, падает громко. Прежний
        # `("recip", 1.0, 1.0)` молча строил поле по закону, которого никто не объявлял.
        self._law = law
        self._sf = float(speed_frac)
        v_design = float(law["v_design"])
        # ⊗ ТЕЛО БОЛЬШЕ НЕ ПРИЕЗЖАЕТ В ЗАКОНЕ ГЛУБИНЫ. Его половина ширины лежала в `law[3][2]` —
        # третьим членом «профиля линейки дороги», то есть размер МОЕГО тела объявлял тот, кто
        # описывает дорогу. Это и есть переопределение: у величины был чужой владелец. Тело своё
        # знает само, и знает в той же единице, что и всё поле.
        self._body_hw = body_hw = BODY_HALF
        y0, lower, excess, gate, med = ground_domain(depth)
        self.y0 = y0
        fh, fw = lower.shape
        self._fw = fw
        if fh < 6:
            self.phi = None
            return self
        mass = excess > gate
        cols = np.arange(fw)[None, :] - (fw - 1) / 2.0
        # ⊗ СНЯТА ПЛАВАЮЩАЯ НОРМИРОВКА `t = lower/max(depth)`. Она делила канал на МАКСИМУМ КАДРА,
        # то есть шкала ездила вместе со сценой, и объявленный закон применялся к плавучей доле
        # (узел ① в roadmap). Дальность её больше не спрашивает, а сегментация — отношение внутри
        # строки, ей нормировка не нужна.
        # ⊙⊙⊙⊙ ДАЛЬНОСТЬ ЧИТАЕТСЯ ПО СТРОКЕ, А НЕ ПО ПИКСЕЛЮ ГЛУБИНЫ (рамка Игоря 08-03, вечер:
        # «высота неба и высота земли не меняются… смотришь на землю в ста метрах — и именно ОТТУДА
        # начинается ноль высоты от земли»). Это угловое понижение, а не параллакс: высота глаза
        # постоянна, поэтому строка кадра ОДНОЗНАЧНО задаёт дальность до земли `Z = h·f/(y − y_гор)`.
        # ⊙ Что это чинит разом:
        #   · дальность перестаёт зависеть от попиксельной глубины — а та у стерео вырождается вдали;
        #   · НЕБО НЕДОСТИЖИМО ПО ПОСТРОЕНИЮ: выше горизонта `y − y_гор → 0` и дальность уходит в
        #     бесконечность, поэтому небо не может лечь стеной на краю сетки;
        #   · вещь получает дальность СВОЕЙ ТОЧКИ КОНТАКТА с землёй, как её и получает человек, а не
        #     дальность своей поверхности.
        # ⚠ Оптику ОБЪЯВЛЯЕТ ИСТОЧНИК (`law[5] = (угол°,)`), и объявляет УГОЛ, а не длину: угол
        # безразмерен и переживает передискретизацию, длина — нет. Фокус выводится из ширины ЭТОЙ
        # карты (`_sample_field` понижает кадр до опорной сетчатки, и источник не знает, в какой
        # плотности карта до поля дойдёт). Мерено 08-04: принятый готовым `f` был 512 против 128,
        # которые подразумевала сама карта, — дальность вчетверо, и ничего не падало.
        # ⊗ Ветки «нет объявления ⇒ прежний путь» больше НЕТ. Два закона на одну величину — это и
        # есть та болезнь, от которой лечим; источник, не объявивший оптику, поле не строит.
        self._fpx = _fpx = 0.5 * fw / np.tan(np.radians(float(law["fov_deg"])) / 2.0)
        self._yhor = 0.5 * float(depth.shape[0])             # камера смотрит горизонтально
        _dy = np.maximum((np.arange(fh, dtype=float) + y0) - self._yhor, 1e-3)[:, None]
        z_g = np.clip((_fpx / _dy)[:, 0], 0.0, Z_MAX - 1e-6)     # дальность СТРОКИ земли
        # вещь стоит на земле: её дальность и поперечная берутся у НИЖНЕЙ точки её колонки — той,
        # которой она касается пола. Так её берёт и человек: не дальность поверхности, а место опоры.
        _idx = np.where(mass.any(axis=0), (fh - 1) - np.argmax(mass[::-1], axis=0), fh - 1)
        _dy_foot = _dy[_idx, 0][None, :]
        z_m = np.clip((_fpx / _dy_foot) * np.ones((fh, 1)), 0.0, Z_MAX - 1e-6)
        # ⊙ И ПОПЕРЕЧНАЯ — ТОТ ЖЕ ЗНАМЕНАТЕЛЬ, что у дальности. Прежде здесь стояли две линейки
        # (`hw_row`/`hw_own`), считавшиеся отдельно и способные разъехаться с дальностью; теперь
        # разъехаться нечему.
        xs = cols / np.where(mass, _dy_foot, _dy)
        inx = np.abs(xs) < X_MAX
        ix = np.clip(((xs + X_MAX) / (2 * X_MAX) * NX).astype(int), 0, NX - 1)
        izg = np.clip((z_g / Z_MAX * NZ).astype(int), 0, NZ - 1)
        izm = np.clip((z_m / Z_MAX * NZ).astype(int), 0, NZ - 1)
        # VERTICAL SURFACES the excess gate is BLIND to: a full-width wall OWNS its rows' median,
        # so excess≈0 and it reads as «ground». Its signature is the projection's own: the ground
        # z STOPS ADVANCING between rows (the image-space metric read the same Δrow_med; here it
        # is geometry, not a cost hack). Vertical rows become OCCUPIED at their z and never
        # pair-fill — the far side stays fog until actually seen.
        # ⚠⚠ ЗАСТОЙ ИЩЕТСЯ В ИЗМЕРЕННОЙ ГЛУБИНЕ, А НЕ В ГЕОМЕТРИИ ЗЕМЛИ. Дальность по строке монотонна
        # ПО ПОСТРОЕНИЮ, поэтому «строка перестала приближаться» на ней не случается никогда — и
        # вертикальные поверхности, которые ловятся именно застоем, перестали ловиться вовсе:
        # мерено, машина погнала (скорость 4.26 → 10.25, съездов 0 → 111). Геометрия отвечает «как
        # далеко эта строка ЗЕМЛИ», а «стоит ли тут стена» — вопрос к тому, что реально измерено.
        # ⊙ И ТЕСТ ЗАСТОЯ СТАЛ БЕЗРАЗМЕРНЫМ. Прежде он переводил близость в дальность объявленным
        # законом только чтобы спросить, растёт ли она; но «растёт ли» — вопрос к ОТНОШЕНИЮ хода
        # строки к типичному ходу, и единиц у него нет. Перевод снят вместе с законом.
        adv = med[1:] - med[:-1]                             # близость РАСТЁТ к бамперу
        pos = adv[adv > 1e-9]
        adv_med = float(np.median(pos)) if pos.size else 1e-9
        vert = np.zeros(fh, bool)
        vert[:-1] = adv < 0.05 * adv_med
        # CANOPY, not wall — the VOLUME's read (Town10 probe 2026-07-09: an overpass spanning
        # the street read as a full-width wall and the car parked at a phantom). Height is
        # gone from this 2.5D projection, so the old code GUESSED overhead by the occlusion
        # gap (the far side resuming contiguously past the band); the voxel volume simply
        # KNOWS height — a stalled band whose mass hangs with clear passage under it (per
        # column, so a pole at the verge stays a pole) is overhead. That heuristic dissolved
        # into voxel.passage_under. No voxel riding along (bare probes, a mono eye) → a
        # stalled band honestly stays a wall: 2.5D alone cannot tell.
        if voxel is not None:
            r0 = 0
            while r0 < fh - 1:
                if not vert[r0]:
                    r0 += 1
                    continue
                r1 = r0
                while r1 + 1 < fh - 1 and vert[r1 + 1]:
                    r1 += 1
                z_lo = float(min(z_g[r0], z_g[r1])); z_hi = float(max(z_g[r0], z_g[r1]))
                try:
                    ok_p, _ = voxel.passage_under(z_lo - _CZ, z_hi + _CZ, -2.0, 2.0)
                except Exception:
                    ok_p = False
                if ok_p:
                    vert[r0:r1 + 1] = False
                r0 = r1 + 1
        # the wall itself = the median-owning pixels of a vertical row; a road visible BESIDE the
        # median-owner must keep filling (per-PIXEL break, not per-row — a building owning a run of
        # row medians otherwise severed the whole row's floor and fogged the open road next to it)
        ground = ~mass & inx
        wallpx = (vert[:, None] & ground & (lower >= (med[:, None] - gate)))
        # GROUND: range-fill. A ground pixel covers the z-interval down to its nearer row-neighbour
        # (adjacent visible floor). A mass BREAKS the column's adjacency → the bins behind it are
        # never filled: occlusion IS the projection's honesty, not a shadow pass.
        pair = ground[:-1, :] & ground[1:, :] & ~(wallpx[:-1, :] | wallpx[1:, :])
        lo = np.minimum(izg[1:], izg[:-1])[:, None] * np.ones((1, fw), int)
        hi = np.maximum(izg[1:], izg[:-1])[:, None] * np.ones((1, fw), int)
        cxp = ix[:-1, :]
        # ⊗ `np.add.at` — 17 мс на вызов при 1024 (86 мс тика на ПЯТЬ вызовов). Он медленный не по
        # размеру, а по устройству: буферизованный scatter, идущий по индексам поштучно ради
        # повторов. Но здесь складываются ЕДИНИЦЫ, а сумма единиц по индексу — это `bincount`,
        # и порядок ей безразличен. Плоский индекс `строка·NX + столбец` даёт ту же сетку.
        _n = (NZ + 1) * NX
        diff = (np.bincount(lo[pair] * NX + cxp[pair], minlength=_n)
                - np.bincount((hi[pair] + 1) * NX + cxp[pair], minlength=_n)
                ).reshape(NZ + 1, NX).astype(np.int32)
        state = np.zeros((NZ, NX), np.uint8)
        state[np.cumsum(diff, axis=0)[:NZ, :] > 0] = 1
        mm = mass & inx
        state[izm[mm], ix[mm]] = 2                           # mass at its OWN nearness, footprint-true
        if wallpx.any():
            state[izg[np.where(wallpx)[0]], ix[wallpx]] = 2
        road = np.zeros((NZ, NX), bool)
        # ⊗ THE TEACHER'S HAZARDS ARE GONE FROM THE FIELD (Igor 07-28: «семантический блок — это
        # скорее хардкод на этапе разработки, а не настоящий механизм узнавания светофора»).
        # A red used to paint `state = 2` ACROSS THE WHOLE ROW («стоп не объезжают по газону») and a
        # pedestrian got a personal-space bubble, both keyed on the sim's ground-truth channel — and
        # both were fed the GT FOREVER, bypassing the learned layer no matter how mature it got.
        # ⊙⊙⊙ What the probe found is worse than «not learned yet»: the learned layer CANNOT learn
        # them. A patch's label is the MODE of its 8×8 cell, and a red light covers ~1.1% of the
        # frame — it is never the majority anywhere, so no prototype is ever created (2 categories
        # learned out of 4, red recalled on 0% of its pixels, at maturity 0.635 with the gate open
        # on 98% of frames). The stop was not the substrate's own machinery; it was the world
        # telling the field where to stop. Now the only red that can reach behaviour is the one that
        # is LIVED — a hit stamps the place with harm and memory prices the fog there.
        # Road (class 1) stays: that one the eye DOES earn, and the teacher for it really dies.
        if semantic is not None:
            sm = np.asarray(semantic)[y0:, :]
            if sm.shape == (fh, fw):
                rd = (sm == 1) & ground                      # asphalt, range-filled like the floor
                pr_ = rd[:-1, :] & rd[1:, :]
                _n2 = (NZ + 1) * NX                       # тот же счёт единиц, что этажом выше
                dr = (np.bincount(lo[pr_] * NX + cxp[pr_], minlength=_n2)
                      - np.bincount((hi[pr_] + 1) * NX + cxp[pr_], minlength=_n2)
                      ).reshape(NZ + 1, NX).astype(np.int32)
                road = np.cumsum(dr, axis=0)[:NZ, :] > 0
        # ── THE HELD PICTURE — «мозг строит картинку, которая ПЛАВНО ДОПОЛНЯЕТСЯ» (Igor
        # 2026-07-09): the grid is a PERSISTENT world picture, warped by my own motion each
        # build and UPDATED where the eye sees. What the frame observes overwrites; what it
        # can't see LIVES — static ground until contradicted or carried off the grid,
        # standing masses ~2.5s (they may move), the teacher's paint (red/ped) not at all
        # (the light changes NOW, a memory of red would haunt the green). The grid carries a
        # TAIL behind the bumper: the world slides backward through it as I advance —
        # «часть уходит назад, настолько достраивается». Subsumes the old _mem patch (its
        # unknown-fill + 2.5s decay was this picture's special case). Not a map — the
        # lap-scale allocentric organ still waits for loop closure.
        # (A two-look hold on VANISHING masses was probed and rejected — 2026-07-05: traj
        # jitter 0.79→1.01. The flat valley's ±1 cell indifference is honest; don't re-probe.)
        obs = state.astype(np.uint8).copy()
        obs[road & (state == 1)] = 3                         # 0 unk · 1 verge · 2 occ · 3 road
        v_ego = max(0.05, float(speed_frac)) * (float(law[2]) if len(law) > 2 else 1.0)
        if self._held is not None and self._held[0].shape == (NZH, NX):
            h_s, h_a = self._held
            zz_i, xx_i = np.mgrid[0:NZH, 0:NX]
            ds_c = v_ego * float(dt_s) / _CZ                 # cells I advanced since the last build
            yaw = -float(ego_dx_px) / max(fw, 1)             # my own turn, small-angle per tick
            src_z = zz_i + ds_c
            src_x = xx_i + yaw * (zz_i - NB + 0.5) * (_CZ / _CX)
            from scipy.ndimage import map_coordinates as _mco
            h_s = _mco(h_s, [src_z, src_x], order=0, mode="constant", cval=0)
            h_a = (_mco(h_a, [src_z, src_x], order=1, mode="constant", cval=1e6)
                   + float(dt_s)).astype(np.float32)
            self._warp = (float(ds_c), float(yaw))
        else:
            h_s = np.zeros((NZH, NX), np.uint8)
            h_a = np.full((NZH, NX), 1e6, np.float32)
            self._warp = (0.0, 0.0)
        seen = obs > 0
        fwd_s = h_s[NB:]; fwd_a = h_a[NB:]
        fwd_s[seen] = obs[seen]                              # the eye overwrites where it sees
        fwd_a[seen] = 0.0
        stale = (h_s == 2) & (h_a > 2.5)                     # a standing mass may have moved on
        h_s[stale] = 0
        self._held = (h_s, h_a)
        state = np.where(fwd_s == 3, 1, fwd_s).astype(np.uint8)
        road = fwd_s == 3
        self.state = state
        self.road = road
        self._pix = (np.where(mass, izm, izg[:, None] * np.ones((1, fw), int)).astype(int), ix, inx)
        # GROUND RELIEF — the sub-mass residual of the excess gate, per BEV cell (max of its
        # pixels: a kerb LINE must not dilute in the cell's road pixels). The mass gate is for
        # standing things; a step is not a mass, but the depth CARRIES it — the wave should
        # feel it as viscosity, not read it as free (город: плитка была бесплатной — и волна
        # резала диагонали через площадь).
        rel_px = np.clip(excess / gate, 0.0, 1.0)
        gsel = ground & ~wallpx
        relief = np.zeros((NZ, NX))
        if gsel.any():
            izg_full = izg[:, None] * np.ones((1, fw), int)
            np.maximum.at(relief, (izg_full[gsel], ix[gsel]), rel_px[gsel])
        self._relief = relief
        # ── peripersonal clearance — «стена, рядом с которой иду, буквально давит» (Igor): near
        # occupied cells BESIDE the car, weighted by closeness. In world units at last — the image
        # version needed the mass's own nearness as a proxy weight; here beside-ness IS the grid.
        zz_u = (np.arange(NZ, dtype=float) + 0.5) * _CZ
        xx_h = (np.arange(NX, dtype=float) + 0.5) * _CX - X_MAX
        # ⚠ Пороги переведены в высоты глаза из своего ФИЗИЧЕСКОГО смысла: околотелесное — это
        # «рядом со мной», а рядом = порядка десятка метров вперёд и пары метров вбок.
        _SQ_Z, _SQ_X = 7.5, 1.9                              # ≈11 м вперёд · ≈3 м вбок
        win = (state == 2) & (zz_u[:, None] < _SQ_Z) & (np.abs(xx_h)[None, :] < _SQ_X)
        wcl = np.clip(1.0 - zz_u[:, None] / _SQ_Z, 0.0, 1.0) * np.ones((1, NX))
        nrm = 1.25 * float((zz_u < _SQ_Z).sum())             # a solid wall LINE alongside ≈ 0.3
        pl = float((wcl * win * (xx_h[None, :] < 0)).sum()) / nrm
        pr2 = float((wcl * win * (xx_h[None, :] >= 0)).sum()) / nrm
        m_sq = 0.5 * (pl + pr2)
        self.squeeze = float(m_sq / (1.0 + m_sq))
        self.shy = float(-(pr2 - pl) / (pl + pr2 + 1e-9)) * min(1.0, m_sq)
        # ── movers → world velocities. Apparent d(z)/dt minus nothing: z is ego-relative, so my own
        # approach shows as vz ≈ −v_ego on EVERYTHING; add v_ego back to get the mover's own motion
        # in the frozen now-frame the race runs in (a static mass comes out ~0 and was gated
        # upstream anyway).
        # ⊙⊙ ДВИЖИТЕЛЬ ПРОЕЦИРУЕТСЯ ТОЙ ЖЕ ПАРОЙ, ЧТО И ЗЕМЛЯ, а скорости суть её ПРОИЗВОДНЫЕ —
        # не второй перевод. Прежде он приезжал со своей БЛИЗОСТЬЮ и её скоростью, и они шли через
        # `_z_of`/`_hw_px`, каждый со своим законом: мерено 08-04, что близость t ∈ [0,1] попадала
        # в геометрическую ветку как ДАЛЬНОСТЬ, отчего всякий дальний движитель садился к центру
        # полосы с крошечным радиусом. Теперь он приезжает тем, что реально измерено в кадре, —
        # столбцом и строкой ОПОРЫ, — а мир из них выводит проекция.
        #     Z = f/dy   ⇒  dZ/dt = −f·v_row/dy²        X = c/dy  ⇒  dX/dt = v_col/dy − c·v_row/dy²
        v_ego = max(0.05, float(speed_frac)) * v_design
        self.movers = []
        for (col, row, rad_px, vcol, vrow) in movers:
            dy = max(float(row) - self._yhor, 1e-3)
            c = float(col) - (fw - 1) / 2.0
            vz = -self._fpx * float(vrow) / (dy * dy) + v_ego
            vx = float(vcol) / dy - c * float(vrow) / (dy * dy)
            self.movers.append((self._fpx / dy, c / dy,
                                max(float(rad_px) / dy, 0.15), vz, vx))
        # ── the medium: impedance per cell. Teacher gains are the TEACHER's, not the substrate's:
        # verge passable but pricier (road preference — the pace lever); occupied = wall; a
        # person's personal-space bubble is wide and strong (пешехода не объезжают впритирку) and
        # RIDES the race below. UNKNOWN = fog whose price grows with PACE (braking-distance-like:
        # at a crawl it is the clinch-breaker's validated ~2.5 — exploration; at design pace it is
        # dear — you don't dive into the unseen at speed), so a wall can't be «skirted» through
        # the fog beyond the camera's cone except by slowing into it.
        # ⊙⊙⊙⊙ СМЕНА СРЕДЫ ЕСТЬ НЕОПРЕДЕЛЁННОСТЬ, а не отдельная цена (рамка Игоря 08-04). Здесь
        # стояло `np.where(road, 0.0, 1.2)` — обочина как «чуть дороже дороги», и собственный
        # комментарий называл 1.2 «рычагом ТЕМПА». Границы проезжей части в поле не было вовсе:
        # трава стоила ВПЯТЕРО дешевле пересечения двойной сплошной (6.0) и в 250 раз дешевле
        # стены. Мерено, к чему это ведёт: цель-дорога есть в 79% съехавших кадров, и машина всё
        # равно уходит МОНОТОННО — возвращающей силы нет, потому что по траве ехать не дороже.
        # ⇒ Незнакомая поверхность не заводит своей стоимости: она поднимает то самое НЕЗНАНИЕ,
        # которое поле уже ценит и уже умеет умножать на темп. Одна величина вместо двух, и
        # константа 1.2 удалена, а не заменена другой.
        # ⊙ Отсчёт от СЕБЯ: `surface` — расстояние по цвету до поверхности ПОДО МНОЙ, не класс.
        # Мерено до стройки (`surface_look`): цвет 0.881 против 0.653 у чистой геометрии, эталон
        # с обочины переворачивает величину в 0.417. ⊗ Фактура разбавляет (0.837) — не мешать.
        # ⊗⊗ И ЗДЕСЬ ЖЕ ОТВЕРГНУТО ЗАМЕРОМ, ТРИЖДЫ (08-04). Смена среды подавалась в ЭТОТ САМЫЙ
        # член — `unk` переставал быть флагом «не видел» и становился степенью «поверхность не моя».
        # Носитель у величины ЕСТЬ и он мерен (цвет отделяет дорогу от обочины в 0.881 пар против
        # 0.653 у геометрии, эталон с обочины переворачивает её в 0.417), и на клетках она тоже
        # различает (+0.130). Но темп душится в КАЖДОЙ редакции шкалы, и причина структурная, а не
        # в подгонке: `flow = tau_ref/tau_car` сравнивает со СВОБОДНОЙ средой, поэтому цена, лежащая
        # на большинстве клеток, неотличима от перегороженного. Арифметика: при среднем незнании
        # 0.25 и цене `1.5+5·vf²` среда дорожает в 2.6 раза, flow ≈ 0.38 при баре 0.55.
        # ⇒ Правка не в шкале, а в ТОМ, КУДА член входит: либо `tau_ref` обязан нести ту же
        # поверхностную цену (тогда течение мерит только перегороженное), либо поверхность правит
        # ЦЕЛЬЮ, а не средой. Мерено: v_open 0.223…0.234 и скорость 0.08…0.24 против 3.44.
        # ⊙⊙⊙⊙ СРЕДА РАСПАЛАСЬ НА ВЫСОТУ И ВЯЗКОСТЬ (рамка Игоря 08-04: «есть области, которые
        # ПРИПОДНИМАЮТ поле; приподнятость требует ЭНЕРГИИ, чтобы её преодолеть»). Прежде всё было
        # одним скаляром медленности, и это была не мелочь имени: **у медленности нет градиента в
        # покое**. Стоять на траве бесплатно, поэтому машину с неё ничто не тянуло — мерено, уход
        # монотонный, 0.06 полуширины за кадр, при том что дорога есть целью в 79% таких кадров.
        # Высота градиент в покое имеет; ею и должно держаться «дорога — моя среда».
        # ⊗ Здесь стояло `np.where(road, 0.0, 1.2)` — обочина как ПЛОСКАЯ надбавка, и собственный
        # комментарий звал 1.2 «рычагом ТЕМПА». Трава выходила ВПЯТЕРО дешевле пересечения двойной
        # сплошной (6.0) и в 250 раз дешевле стены: границы проезжей части в поле не было вовсе.
        # ⚠ Уровнем остаётся только НЕПРЕОДОЛИМОЕ (масса): стену нельзя перелезть, и её цена не
        # может жить на кромке — иначе волна прошла бы сквозь толстую стену по бесплатной середине.
        imp0 = np.where(state == 2, 300.0, 0.0)
        unk = (state == 0)
        fog_mem = float(np.clip(fog_prior, 0.0, 1.0))         # memory's word on the unseen (see medium)
        # I HAVE A BODY (Igor: «у самого здания сильнее, чем дальше — тем меньше»): the grid held
        # my centre as a POINT, so the descent could graze a wall at one cell's width. The hard
        # core = my own half-width dilated onto every occupied cell (configuration space — pure
        # geometry); the soft tail = control uncertainty that GROWS WITH PACE (fast past a wall →
        # a wider berth, the same physics as the speed-priced fog). The pedestrian's bubble is
        # this same primitive with a SOCIAL core — persons stay wider than bodies.
        occ_m = (state == 2)
        if occ_m.any():
            from scipy.ndimage import binary_dilation as _bd, gaussian_filter as _gf2
            body_x = max(1, int(round(body_hw / _CX / 2 + 0.5)))
            core = _bd(occ_m, structure=np.ones((1, 2 * body_x + 1), bool)) & ~occ_m
            imp0 = imp0 + 300.0 * core
            halo = _gf2((occ_m | core).astype(float), 1.2)
            halo = halo / (float(halo.max()) + 1e-9)
            self._halo = halo                                # pace-scaled in medium() below
        else:
            self._halo = None
        # GROUND RELIEF joins the medium OUTSIDE the halo's support: the sub-gate depth skirt
        # around a standing mass is the mass's own transition — the halo already prices it, and
        # double-charging made the sandbox wave shy off the racing line (smoke: best +1.2s).
        # Relief owns the ground's OWN steps — kerb lines, raised plazas, speed bumps — which
        # live away from masses.
        rel_eff = relief * (state == 1)
        if self._halo is not None:
            rel_eff = rel_eff * (self._halo < 0.05)
        # ⊘ A pedestrian's personal-space bubble lived here and went with the teacher channel: it was
        # keyed on `sm == 3`, so on a real camera it never existed at all. A person still enters the
        # field as MASS through depth — just without the extra room a person deserves. It comes back
        # when a person is RECOGNISED rather than declared (the bubble is then built on the
        # recognition, and works outside the sandbox).
        # CENTRE double-solid = a VISCOUS ridge at the road's own midline — crossing into the oncoming
        # lane costs (finite, yieldable), so the wave holds its lane instead of wandering across. No
        # teacher channel: the divider IS the midpoint of each row's asphalt span (the car rides offset
        # in its lane, so the ridge sits to its side and pins the descent to the right of it).
        self._line_bev = None
        ridge = np.zeros((NZ, NX), float)
        if road.any():
            _xs = np.arange(NX, dtype=float)
            for _z in range(NZ):
                _cols = np.where(road[_z])[0]
                if len(_cols) >= 6:                          # a genuine two-lane span, not a sliver
                    ridge[_z] = np.exp(-0.5 * ((_xs - float(_cols.mean())) / 1.6) ** 2)
            self._line_bev = ridge > 0.35                    # for the viewer to draw the divider
        # ── КАРТА ВЫСОТ: одна величина там, где было три отдельных стоимости ──────────────────
        # Обочина — ПЛАТО (единица высоты), разметка — ГРЕБЕНЬ, рельеф — буквально высота, он и
        # назван так с самого начала («бордюр ВЫСТУПАЕТ от дороги»). Все трое теперь в одной шкале
        # и сравнимы между собой, а не три независимых усиления (1.2 · 6.0 · 4.0), про которые
        # нельзя было сказать, что из них выше.
        # ⚠⚠ ПОВЕРХНОСТЬ И НОРМА — РАЗНЫЕ ВЕЩИ, и складывать их в одну карту нельзя. Двойная
        # сплошная не уменьшает СЦЕПЛЕНИЕ: это правило, а не свойство покрытия. Смешав их, я получил
        # машину, буксующую на краске — гребень стоит по середине проезжей части, то есть ровно там,
        # где она едет, и физика прочитала его как скользкое место (мерено: сцепление под колесом
        # 0.999 по патчу против 0.63 в самой клетке, темп прибит вдвое).
        # ⊙ `_surface_h` — то, по чему я физически еду (плато ⊕ рельеф). `_height` — она же ⊕ норма,
        # для тех, кто цену нормы и спрашивает.
        self._surface_h = 1.0 * ((state == 1) & ~road).astype(float) + rel_eff
        height = self._surface_h + ridge
        self._height = height
        # ⊙⊙ ПЛАТИТ ПОДЪЁМ, А НЕ ПРЕБЫВАНИЕ. Ровно этим высота отличается от вязкости, и ровно это
        # чинит два дефекта разом: (а) появляется барьер на кромке, которого не было; (б) `flow` не
        # ломается — склон живёт на МЕНЬШИНСТВЕ клеток по построению, а равномерная цена, как
        # мерено сегодня трижды, неотличима от перегороженного (течение есть отношение к СВОБОДНОЙ
        # среде, и добавка на всех клетках роняет его, ничего не закрыв: v_open 0.22, скорость 0.08).
        # ⚠ Склон СИММЕТРИЧЕН — решатель берёт цену на клетку, направления в нём нет. Значит это
        # барьер, а не потенциал: он мешает УЙТИ, но не возвращает. Для нашей болезни этого хватает
        # (уходов 1.3 за прогон — предотвращать, а не спасать); полный потенциал требует
        # направленной цены в `_sweep` и стоит своей арки.
        slope = np.maximum(np.abs(np.diff(height, axis=0, prepend=height[:1])),
                           np.abs(np.diff(height, axis=1, prepend=height[:, :1])))
        # ⊙ Якорь для G_CLIMB выведен, а не подобран: съезд с проезжей части должен стоить столько
        # же, сколько выезд на встречную, — прежде он стоил ВПЯТЕРО меньше. Отсюда и число: это
        # бывший `_LINE_COST`, ставший общей ценой подъёма для всех трёх высот.
        imp0 = imp0 + G_CLIMB * slope
        return self._decide(imp0, unk, float(nav), fog_mem, v_design)

    # ── decision ─────────────────────────────────────────────────────────────
    def _decide(self, imp0, unk, nav, fog_mem, v_design):
        """РЕШЕНИЕ, отделённое от ВОСПРИЯТИЯ (08-04). Всё выше — проекция, держимая картина,
        движители, поверхность: они отвечают «что там». Отсюда и ниже — «куда ехать и как быстро»,
        и это ДРУГОЙ вопрос, у которого может быть другая физика.
        ⊙ Разделение сделано затем, чтобы физику решения можно было заменить целиком, не переписывая
        перцепцию: наследник переопределяет один этот метод. Прежде и то и другое жило в одном
        `build`, и всякая замена физики означала копию всего органа."""
        state, road = self.state, self.road
        body_hw, speed_frac = self._body_hw, self._sf
        zz_u = (np.arange(NZ, dtype=float) + 0.5) * _CZ
        xx_h = (np.arange(NX, dtype=float) + 0.5) * _CX - X_MAX
        # GOAL = the FRONTIER: where the ROAD leaves the observed grid — the far edge OR the sides
        # (at a 90° corner the road exits the cone SIDEWAYS; a far-z-only goal left the corner
        # roadless, every bend read as a clinch and the city gate collapsed to blocked=75%). The
        # side exit doubles as the corner-speed law: reaching it prices the lateral work, and the
        # fastest candidate whose lateral work still flows IS the corner pace. Road running into
        # occlusion mid-grid is NOT a goal — the fog stays passable at its speed-priced cost, so
        # easing toward an occluded continuation emerges from pricing, not from a myopic target.
        zmin = NZ // 5
        goal = np.zeros((NZ, NX), bool)
        goal[-3:, :] = road[-3:, :]
        goal[zmin:, 0:2] |= road[zmin:, 0:2]
        goal[zmin:, -2:] |= road[zmin:, -2:]
        if not goal.any():
            goal[-3:, :] = state[-3:, :] != 2                # no road in sight: far band, fog included
        if not goal.any():
            goal[-3:, :] = True
        cz, cx = 1, NX // 2
        # НАВИГАТОР/знаки: the road continues where the eye can't see — the goal band leans toward
        # the known continuation so the trajectory PRE-POSITIONS. A bias scaled by the scene's own
        # free pace, never a wall.
        self._goal_phi = None
        tau_free_full = Z_MAX / max(1e-2, float(speed_frac) * v_design)
        if abs(float(nav)) > 1e-3:
            xg = np.arange(NX, dtype=float) / (NX - 1)
            lean = xg if float(nav) > 0 else (1.0 - xg)
            self._goal_phi = np.tile((1.0 - lean) * min(1.0, abs(float(nav))) * 0.35 * tau_free_full,
                                     (NZ, 1))
        yy, xx2 = np.mgrid[0:NZ, 0:NX]
        zz_cell = (yy + 0.5) * _CZ
        xx_cell = (xx2 + 0.5) * _CX - X_MAX

        def medium(zdyn, v_u, vf):
            # the reachability CONE at this pace: lateral rate is A_LAT regardless of speed, so
            # cells beyond |x| = A_LAT·z/v cannot be reached without shedding — walls FOR THIS
            # CANDIDATE (corner speed emerges here: braking widens the cone until the road's side
            # exit falls inside it). AND the nonholonomic ARC |x| ≤ R−√(R²−z²): sideways reach is
            # bounded by the path's own geometry as well as by time — at a crawl the time cone
            # alone opened everywhere, licensing lateral walks a car cannot make; past a quarter
            # turn (z ≥ R) the arc frees everything, so honest 90° corners stay reachable.
            arc = np.where(zz_cell < R_MIN,
                           R_MIN - np.sqrt(np.maximum(R_MIN ** 2 - zz_cell ** 2, 0.0)),
                           X_MAX)
            reach = np.minimum(A_LAT * zz_cell / v_u, arc)
            cone = np.abs(xx_cell) > (reach + body_hw)
            # MEMORY prices the fog too. `fog_prior` ∈ [0, 1] is what the substrate remembers about
            # the unseen ahead — an unfamiliar lap, a danger lived past this turn, a thing whose
            # consequence says «объехать» — and it can at most DOUBLE what the unseen already costs.
            # It cannot make the seen dearer and cannot make anything a wall: memory only ever speaks
            # where sight does not reach, and that is structural here rather than gated. Replaces
            # three multipliers that sat on the pedal downstream (runtime_sensors).
            m = (1.0 + imp0 + zdyn
                 + unk * (1.5 + 5.0 * vf * vf) * (1.0 + fog_mem) + 300.0 * cone)
            if self._halo is not None:
                m = m + 6.0 * vf * self._halo                # берегись стены тем шире, чем быстрее
            cv = (_CZ / v_u) * m
            chh = (_CX / A_LAT) * m
            return cv, chh

        # a full-pace pass gives the arrival-time ESTIMATE the race places movers with (the exact
        # per-candidate field is solved below; the estimate only positions the bumps — the image
        # version used the same approximation)
        vf_full = max(1e-2, float(speed_frac))
        cv1, ch1 = medium(0.0, vf_full * v_design, vf_full)
        tau1_full = solve_field(cv1, ch1, goal, goal_phi=self._goal_phi)
        tau1_capped = np.where(tau1_full >= BIG / 2, 3.0 * tau_free_full, tau1_full)
        # the flow REFERENCE carries the goal's own geometry: the free Manhattan time to the
        # nearest goal cell — straight road → the old Z_MAX/v; a corner's side exit → its honest
        # forward+lateral work. Without this every bend read as blocked: the lateral trek is real
        # WORK the straight ideal never contained.
        _gz, _gx = np.where(goal)
        _gz_u = _gz * _CZ + _CZ
        _glat_t = np.abs((_gx + 0.5) * _CX - X_MAX) / A_LAT

        def tau_ref(v_u):
            if not _gz_u.size:
                return Z_MAX / v_u
            return float(np.min(_gz_u / v_u + _glat_t))

        def race(vf):
            v_u = max(1e-2, vf) * v_design
            zdyn = 0.0
            if self.movers:
                t = tau1_capped * (vf_full / max(vf, 1e-2))  # my arrival time at each cell
                zdyn = np.zeros((NZ, NX))
                for (z0, x0, rad_h, vz, vx_hw) in self.movers:  # the mover at MY arrival time; its
                    zc = z0 / _CZ; xc = (x0 + X_MAX) / _CX   # future spreads with time — a cone of
                    vzc = vz / _CZ; vxc = vx_hw / _CX        # uncertainty scaled by ITS OWN speed,
                    dy = yy - (zc + vzc * t)                 # MASS-CONSERVING: the probability of
                    dx = xx2 - (xc + vxc * t)                # the mover spreads over the cone, so
                    #                                          its density FALLS — far fog is fog,
                    #                                          not a wall (the blanket deadlocked
                    #                                          the car at near-zero own speed).
                    # cone growth capped in WORLD units (the image cap 24 px/s ≈ 0.35 hw/s at the
                    # mid-scene ruler): uncapped, a brisk crosser's cone dilutes a CERTAIN
                    # co-arrival into fog and the race prices a collision at nothing
                    spd_c = min(float(np.hypot(vzc, vxc)), 3.5)
                    rad0 = max(rad_h / _CX, 2.0)
                    amp0 = 12.0
                    iz0 = int(np.clip(zc, 0, NZ - 1)); ix0 = int(np.clip(xc, 0, NX - 1))
                    # ANISOTROPIC uncertainty: a tracked mover's future smears ALONG its own
                    # velocity (the speed's magnitude is the noisy read), barely ACROSS it (the
                    # heading holds — a car keeps its lane, a walker his line). The old isotropic
                    # cone bled the oncoming car's probability sideways and its own-lane density
                    # thinned to fog — the field only reacted when nearly touching (Igor: «на
                    # встречку реагирует очень поздно»). Mass-conserving in 2D: amp ∝ rad0²/(σa·σb).
                    s_a = rad0 + 0.5 * spd_c * t             # along the path — as before
                    s_b = rad0 + 0.1 * spd_c * t             # across — direction is the stable read
                    if spd_c > 1e-6:
                        uz, ux = vzc / spd_c, vxc / spd_c
                        a_ = dy * uz + dx * ux
                        b_ = -dy * ux + dx * uz
                    else:
                        a_, b_ = dy, dx                      # static-ish: isotropic, as before
                    amp = amp0 * (rad0 * rad0) / (s_a * s_b)
                    zdyn = zdyn + amp * np.exp(-(a_ ** 2 / (2 * s_a ** 2)
                                                 + b_ ** 2 / (2 * s_b ** 2)))
            cv, chh = medium(zdyn, v_u, vf)
            return solve_field(cv, chh, goal, goal_phi=self._goal_phi)

        # THE PACE IS CONTINUOUS: «самый быстрый темп, при котором поле ещё течёт» is by
        # definition a continuous quantity — the old candidate LADDER (1.3/1.0/0.55/0.2) was its
        # discretisation and the wheel felt it as QUANTUM jumps of throttle (Igor). Bisect the
        # pace instead: the top probe is the UP license (1.3× of current — «русло само задаёт темп
        # воды», the race honestly re-verifies: narrower cone, dearer fog, movers at the earlier
        # arrival); flowing there = one solve, same budget as the ladder's happy path.
        def probe_pace(vf):
            phi = race(vf)
            tau = float(phi[cz, cx])
            flow = tau_ref(vf * v_design) / max(tau, 1e-9)
            return phi, tau, flow, (flow > 0.55 and tau < BIG / 2)

        sf = max(1e-2, float(speed_frac))
        hi = 1.3 * sf
        lo = max(1e-2, 0.15 * sf)
        best = probe_pace(hi)
        if best[3]:                                          # the UP pace flows — license it
            vf = hi
        else:
            fastest = best                                   # keep the fastest solve for readouts
            low = probe_pace(lo)
            if not low[3]:                                   # not even a crawl flows: blocked
                vf = lo
                best = fastest
            else:
                vf_lo, vf_hi = lo, hi
                best = low
                for _ in range(3):                           # ~0.14·sf resolution — под шаг физики
                    mid = 0.5 * (vf_lo + vf_hi)
                    pm = probe_pace(mid)
                    if pm[3]:
                        vf_lo, best = mid, pm
                    else:
                        vf_hi = mid
                vf = vf_lo
        phi, tau, flow, ok = best
        self.v_open = vf if ok else 0.0
        self.shed = float(np.clip(1.0 - vf / sf, 0.0, 1.0)) if ok else 1.0
        self.phi = phi
        self.tau_car = tau
        self.tau_free = tau_ref(max(1e-2, vf * v_design))
        self.flow = float(np.clip(flow, 0.0, 1.0))
        self.pressure = float(np.clip(1.0 - self.flow, 0.0, 1.0))
        # WHY forward is closed. There used to be two answers — geometry (a wall → back OUT) against
        # the teacher's stop (red/ped → WAIT), decided by comparing painted areas. The teacher's half
        # is gone with its channel, and `"semantic"` was read by NOBODY anyway (both consumers ask
        # for `geometry`, to reverse). What closes the lane now is mass, and there is nothing else it
        # could be: a wall is a wall.
        corridor = np.abs(xx_h) < body_hw * 2.0            # the car's own lane width
        near = zz_u < 9.0                                  # «прямо передо мной» ≈ 13 м, высот глаза
        occ_ahead = (self.state == 2) & near[:, None] & corridor[None, :]
        self.block = ("geometry" if (self.v_open < 0.12 * sf and bool(occ_ahead.any()))
                      else "none")
        # how far ahead the corridor's nearest mass sits (world-u; None = clear) — the reverse
        # manoeuvre's own ruler: «отступай, пока дуге тела не хватит разгона», not a stopwatch
        _occ_corr = (self.state == 2) & corridor[None, :]
        _rows = np.where(_occ_corr.any(axis=1))[0]
        self.block_z = (float((_rows.min() + 0.5) * _CZ) if _rows.size else None)
        # ── DECISIONS: the solved φ is a value surface over every position — read the neighbour
        # lanes as counterfactual STARTS, priced by the lane-change itself (same lateral authority
        # the solver uses). «Если я сейчас перестроюсь, модель станет такой — и это лучший вариант».
        v_u = vf * v_design
        self._v_u = v_u
        self.lane_reads = []
        best_off, best_val = 0.0, None
        tau_here = tau if tau < BIG / 2 else None
        for off in (-1.0, -0.5, 0.0, 0.5, 1.0):
            mc = abs(off) / A_LAT                            # the same lateral authority, in time
            # read the counterfactual where the lane change COMPLETES (z = v·mc) — at the cone's
            # apex every lateral cell is honestly walled (you can't BE one lane over instantly),
            # the offset start only exists downstream
            zbk = int(np.clip(cz + (v_u * mc) / _CZ, 0, NZ - 1))
            cxk = int(np.clip(cx + round(off / _CX), 0, NX - 1))
            tk = float(phi[zbk, cxk])
            tk = tk if tk < BIG / 2 else None
            self.lane_reads.append((off, tk, mc))
            if tk is not None and (best_val is None or tk + mc < best_val):
                best_off, best_val = off, tk + mc
        self.side = float(np.clip(best_off, -1.0, 1.0))
        self.lane_gain = (float(np.clip((tau_here - best_val) / max(self.tau_free, 1e-9), 0.0, 1.0))
                          if (tau_here is not None and best_val is not None) else
                          (0.5 if best_val is not None else 0.0))
        # THE INTENTION HOLDS (Igor: «траектория стабильная, не перестраивается с нуля»): the
        # line is the PREVIOUS one carried by my own motion, pulled toward the fresh descent —
        # it settles in a few builds yet still follows a genuine re-route. Display + gaze read
        # it; the wheel's escape lean keeps reading the fresh descent (no added control lag).
        fresh = self.trajectory(max_steps=96)
        blended = False
        if self.intent is not None and len(self.intent) > 3 and len(fresh) > 3:
            ds_c, yaw = getattr(self, "_warp", (0.0, 0.0))
            old = np.asarray(self.intent, dtype=float)
            old[:, 0] -= ds_c                                  # the world slid back past me
            old[:, 1] -= yaw * (old[:, 0] + 0.5) * (_CZ / _CX)
            old = old[old[:, 0] >= 0.5]                        # the passed part left the line
            if len(old) > 3:
                ti = np.linspace(0.0, 1.0, 48)

                def _rs(p):
                    t = np.linspace(0.0, 1.0, len(p))
                    return np.stack([np.interp(ti, t, p[:, 0]), np.interp(ti, t, p[:, 1])], 1)

                mix = 0.65 * _rs(old) + 0.35 * _rs(np.asarray(fresh, dtype=float))
                self.intent = [(float(z), float(x)) for z, x in mix]
                blended = True
        if not blended:
            self.intent = [(float(z), float(x)) for z, x in fresh]
        return self

    # ── readouts ─────────────────────────────────────────────────────────────
    def _phi_at(self, fy: float, fx: float) -> float:
        """Bilinear φ at float BEV coords (blocked cells capped so the surface stays finite)."""
        p = self._phi_capped
        iy = int(np.clip(fy, 0, NZ - 2)); ix2 = int(np.clip(fx, 0, NX - 2))
        ty, tx = fy - iy, fx - ix2
        return float((p[iy, ix2] * (1 - tx) + p[iy, ix2 + 1] * tx) * (1 - ty)
                     + (p[iy + 1, ix2] * (1 - tx) + p[iy + 1, ix2 + 1] * tx) * ty)

    def trajectory(self, max_steps=64, start=None, max_time_s=None):
        """The wave's own STREAMLINE — descend the bilinear ∇φ in float BEV coords, half-cell
        steps, from the car (or any counterfactual START). A wave has a continuous gradient: the
        old integer neighbour-argmin sawtoothed across the flat valley (dx sign-flipping tick to
        tick) and could exit through a pure 90° side-step — a discretisation artifact the physics
        never had (Igor: «это же волна, она не может резко так скатываться»). [(z, x)] floats;
        max_steps keeps its old meaning — path length in CELLS.

        max_time_s — the INTENTION HORIZON: stop where the path's own elapsed time (φ_start −
        φ_here) exceeds it. The viewer draws «куда доеду за ~3с», not the descent's full run to
        the goal — the full line ended at the horizon rows where perspective flattens any lateral
        move into a fake 90° shelf, and its length flickered with goal distance (Igor's пп. 1, 4)."""
        if self.phi is None:
            return []
        # cap blocked cells to a finite ceiling: the gradient then points smoothly AWAY from
        # walls instead of exploding across the BIG boundary
        self._phi_capped = np.minimum(self.phi, 3.0 * float(np.max(np.where(self.phi < BIG / 2,
                                                                            self.phi, 0.0))) + 1.0)
        y0s, x0s = start if start is not None else (1, NX // 2)
        fy, fx = float(y0s), float(x0s)
        path = [(fy, fx)]
        step = 0.5
        cur = self._phi_at(fy, fx)
        phi0 = cur
        for _ in range(int(max_steps / step)):
            if max_time_s is not None and (phi0 - cur) >= max_time_s:
                break
            iy = int(np.clip(fy, 0, NZ - 2)); ix2 = int(np.clip(fx, 0, NX - 2))
            ty, tx = fy - iy, fx - ix2
            p = self._phi_capped
            gz = ((p[iy + 1, ix2] - p[iy, ix2]) * (1 - tx)
                  + (p[iy + 1, ix2 + 1] - p[iy, ix2 + 1]) * tx)
            gx = ((p[iy, ix2 + 1] - p[iy, ix2]) * (1 - ty)
                  + (p[iy + 1, ix2 + 1] - p[iy + 1, ix2]) * ty)
            n = float(np.hypot(gz, gx))
            if n < 1e-9:
                break
            ny2 = float(np.clip(fy - step * gz / n, 0.0, NZ - 1.0))
            nx3 = float(np.clip(fx - step * gx / n, 0.0, NX - 1.0))
            nxt = self._phi_at(ny2, nx3)
            if nxt >= cur - 1e-9:                 # reached the goal plateau / a basin floor
                break
            fy, fx, cur = ny2, nx3, nxt
            path.append((fy, fx))
        # SMOOTH the descent into a gentle least-action CURVE (Igor: «слегка изогнутая кривая, не ёлочка;
        # волновая система — это система кривых»). The per-cell descent zig-zags on the Manhattan-anisotropic
        # φ — a discretisation herringbone the wave never had. Fit a low-order parametric curve (z(t), x(t)):
        # degree 2 = one gentle bend (one anchor point on the line), degree 3 = an S (two anchors — его
        # «синусоида»). Least-squares averages the zig-zag into the curve the field means; escape_dir (the
        # steer) then reads a clean lateral drift instead of sawing. The endpoints (car, horizon) are honoured
        # by the fit, so it can't wander off the descent — it just stops threading the grid's teeth.
        if len(path) >= 6:
            pa = np.asarray(path, dtype=float)
            t = np.linspace(0.0, 1.0, len(pa))
            deg = 3 if len(pa) >= 9 else 2
            cz = np.polyfit(t, pa[:, 0], deg); cx = np.polyfit(t, pa[:, 1], deg)
            path = [(float(z), float(x))
                    for z, x in zip(np.polyval(cz, t), np.polyval(cx, t))]
        return path

    def lane_paths(self, max_steps=24, max_time_s=None):
        """Ghost descents from the counterfactual lane-change COMPLETION cells — «если перестроюсь,
        модель станет такой» made visible. [(off_h, [(z_bin, x_bin), ...])] for readable offsets."""
        out = []
        v_u = float(getattr(self, "_v_u", 1.0))
        for off, tk, mc in self.lane_reads:
            if tk is None or abs(off) < 1e-9:
                continue
            sz = int(np.clip(1 + (v_u * mc) / _CZ, 0, NZ - 1))
            sx = int(np.clip(NX // 2 + round(off / _CX), 0, NX - 1))
            out.append((off, self.trajectory(max_steps=max_steps, start=(sz, sx),
                                             max_time_s=max_time_s)))
        return out

    def time_index(self, tr, t_s: float) -> int:
        """First streamline point whose elapsed φ-time reaches t_s — «где буду через t_s, если
        следовать полю». φ IS arrival time, so the descent is its own forward model: no body
        simulator, the prediction was already solved. Reads that steer the body start THERE —
        the segment before it is committed (field age + actuation lag), no command issued now
        can change it."""
        if t_s <= 1e-6 or len(tr) < 4:
            return 0
        phi0 = self._phi_at(tr[0][0], tr[0][1])
        for j, (fy, fx) in enumerate(tr):
            if (phi0 - self._phi_at(fy, fx)) >= t_s:
                return min(j, len(tr) - 3)
        return len(tr) - 3

    def escape_dir(self, steps=12, from_time_s=0.0):
        """Lateral lean of the field's own way out ∈ [−1..1] (+ = right), read at clinches. The
        medium is top-down: the shadow BEHIND a mass is UNKNOWN — fog at a cost, not a wall — so
        the plain descent already threads «за зданием» (the separate BEV rescue pass dissolved
        into the medium, 2026-07-04). from_time_s starts the read at the streamline point that
        far ahead in the field's OWN time — the committed-path subtraction (probe 2026-07-09:
        the advance buys the wheel a lighter filter; offroad/contacts −20% at equal saw)."""
        tr = self.trajectory(max_steps=steps + 2 + (8 if from_time_s > 1e-6 else 0))
        if len(tr) < 4:
            return 0.0
        i0 = self.time_index(tr, from_time_s)
        k = min(i0 + steps, len(tr) - 1)
        return float(np.clip((tr[k][1] - tr[i0][1]) * _CX, -1.0, 1.0))

    def mover_ghosts(self):
        """Each mover's raced FUTURE for the viewer overlay: [(row, col, r_px)] retina coords —
        «где он будет, когда я туда доеду» (the ghost ring the viewer draws)."""
        if self.phi is None:
            return []
        out = []
        for (z0, x0, rad_h, vz, vx) in self.movers:
            zb = int(np.clip(z0 / _CZ, 0, NZ - 1)); xb = int(np.clip((x0 + X_MAX) / _CX, 0, NX - 1))
            tloc = float(np.clip(self.phi[zb, xb], 0.0, 6.0))
            zg, xg = z0 + vz * tloc, x0 + vx * tloc
            if not (0.0 <= zg < Z_MAX and -X_MAX < xg < X_MAX):
                continue
            row, col = self._rowcol(zg, xg)
            # радиус в пикселях — тот же знаменатель: протяжённость rad_h на дальности zg занимает
            # `rad_h·dy` пикселей, где dy = f/zg. Отдельной линейки для него больше нет.
            r_px = max(3.0, rad_h * (self._fpx / max(zg, 1e-6)) * (1.0 + 0.4 * tloc))
            out.append((row, float(np.clip(col, 0, self._fw - 1)), r_px))
        return out

    def to_image(self, pts):
        """Inverse projection: BEV points [(z_bin, x_bin)] → retina [(row, col)] for the POV
        overlay (the viewer draws ON what the eye sees; the substrate never sees the overlay).
        ⊙ Замкнутая формула `_rowcol`. Прежде здесь стоял двоичный поиск по профилю близости плюс
        отдельная линейка ширины — два перевода на одну точку, и оба могли разъехаться с прямой
        проекцией. Теперь обратная есть буквально обратная к той же паре."""
        if self._fw <= 0:
            return []
        out = []
        for (zb, xb) in pts:
            row, col = self._rowcol((zb + 0.5) * _CZ, (xb + 0.5) * _CX - X_MAX)
            out.append((row, float(np.clip(col, 0, self._fw - 1))))
        return out

    def phi_image(self):
        """The BEV field painted back onto the pixels that fed it — isochrones/veil on the POV.
        Returns (phi_px with BIG where unreached, ok_mask), field coords (add y0 for retina)."""
        if self.phi is None or self._pix is None:
            return None, None
        iz, ix, ok = self._pix
        return self.phi[iz, ix], ok
