"""Взгляд — верхние бугорки: состояние (фиксация `hold`, прошлый взгляд `eye`, метки осмотра `marks`), ландшафт саккадного
поля и взгляд как процесс. Миг взгляда две половины: куда глаз смотрит сейчас (`now`: навстречу голове — VOR — или намеченная
саккада) и куда смотреть дальше (`next`: блуждание ⊕ разрыв ⊕ тяги сверху ⊕ покой → накопление). ВАЖНОЕ — то, что держит
мысль, и то, где продолжение порвалось: сверху место ПРЕДСКАЗЫВАЕТ раскладку (`want_cells`), вещь, которую держит мысль, ЦЕЛИТ
(`ThingFloor.where`), идущее тело тянет к пути (`_going`), просветы зовут (`_openings`), акт держит свою цель (`Acts.wanted`).
Всё это взгляду ДАНО домом (`house/moment`): сам он читает лишь снимок мига. Тело идёт за головой, голова — за взглядом
(цепь звеньев, `body.acts`)."""
from __future__ import annotations

import numpy as np

from house.laws import out_of_ordinary
from vision.standing_field import TORN


#: таяние торможения возврата, с мира — названо биологией: IOR сходит за ~3 с (Posner & Cohen 1984; Klein 2000;
#: Samuel & Kat 2003)
IOR_TAU_S = 1.0


class Marks:
    """Метки осмотра — торможение возврата: направление акта в системе головы шириной фовеи; едет с миром, тает удивлением
    и временем."""

    def __init__(self):
        self.acts: list = []          # [x, y, след]

    def inspect(self, gaze) -> None:
        """Фиксация метит своё направление осмотренным."""
        self.acts.append([float(gaze[0]), float(gaze[1]), 1.0])

    def carry(self, shift_at, unexplained_at, dt: float) -> None:
        """Метки едут местным ходом, тают необъяснённым и временем (`dt`, с)."""
        if not self.acts:
            return
        a = np.asarray(self.acts, dtype=float)
        a[:, :2] += shift_at(a[:, :2])
        a[:, 2] *= (1.0 - unexplained_at(a[:, :2])) * float(np.exp(-max(0.0, float(dt)) / IOR_TAU_S))
        for m, row in zip(self.acts, a.tolist()):            # едет и тает на месте
            m[:] = row
        self.acts = [m for m in self.acts if m[2] > 1e-2]     # учёт, не физика: истаявшее не хранится

    def covered(self, sight, spare=None) -> np.ndarray:
        """(RINGS, SPOKES) — доля клетки, накрытая фовеями актов, ≤ 1; метки в фовее идущей фиксации (`spare`, рад) не в
        счёт: тормозится возврат, не взгляд, который ещё стоит."""
        from vision.eye import cell_dirs, default_eye
        ecc, alpha = np.asarray(sight.ecc, dtype=float), np.asarray(sight.alpha, dtype=float)
        if not self.acts:
            return np.zeros((ecc.size, alpha.size), dtype=np.float32)
        fovea = float(default_eye().thf)
        a = np.asarray(self.acts, dtype=float)
        if spare is not None:
            a = a[np.hypot(a[:, 0] - float(spare[0]), a[:, 1] - float(spare[1])) > fovea]
            if a.shape[0] == 0:
                return np.zeros((ecc.size, alpha.size), dtype=np.float32)
        cx, cy = cell_dirs(ecc, alpha, sight.gaze)
        d = np.hypot(cx[..., None] - a[None, None, :, 0], cy[..., None] - a[None, None, :, 1])
        f = (a[None, None, :, 2] * (d <= fovea)).sum(axis=2)
        return np.minimum(f, 1.0).astype(np.float32)


def saccade_field(sight, field, marks: Marks, spare=None, mem=None) -> tuple:
    """→ (блуждание, разрыв), (RINGS, SPOKES), без осмотренного. Блуждание — энергия формы у фовеи ⊕ остаток против памяти
    места (`mem`), долями средних по видимым клеткам. Разрыв — остаток поля сверх обычного этого шага (медиана ⊕ два
    робастных разброса), долей среднего — делительная нормировка: на ходу вспышка тонет в течении мира (Rensink, O'Regan &
    Clark 1997); свой канал: держимое им не держится, тяги покоя с ним не растут."""
    z = np.asarray(sight.z)
    seen = np.asarray(sight.seen, dtype=bool)
    zz = np.abs(z).sum(axis=2)
    # форма зовёт лишь у фовеи: E₂/(E₂ + e), как чистота цвета (Lennie, Haake & Williams 1991); периферия — переменой
    from vision.eye import default_eye
    thf = float(default_eye().thf)
    near = thf / (thf + np.asarray(sight.ecc, dtype=float))[:, None]
    form = zz * near
    # форма — долей своего среднего, остаток памяти — долей энергии, в которой его мерили
    e = float(form[seen].mean()) if seen.any() else 0.0
    er = float(zz[seen].mean()) if seen.any() else 0.0
    if e <= 1e-12:
        return np.zeros_like(zz), np.zeros_like(zz)
    sal = np.where(seen, form / e, 0.0)                             # невидимое не манит
    if mem is not None:
        sal = sal + np.where(seen, mem / er, 0.0)
    free = 1.0 - marks.covered(sight, spare)
    r = np.where(seen, field.residual(), 0.0)
    v = r[seen]
    bar = out_of_ordinary(v)
    m = float(v.mean())
    return sal * free, (np.clip(r - bar, 0.0, None) / m * free if m > 1e-12 else np.zeros_like(r))


def found_extent(prio: np.ndarray, at, ecc, alpha, edge, sig: float) -> float:
    """Протяжённость найденного, рад — ср.-кв. радиус ландшафта вокруг `at` (рад, в системе его взгляда) в гауссовом окне
    `sig`, вес — якобиан сетки; 0 — нечего мерить; на шуме → √2·sig — мера окна, не вещи."""
    from vision.eye import cell_dirs
    ecc = np.asarray(ecc, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    edge = np.asarray(edge, dtype=float)
    if sig <= 0.0:
        return 0.0
    cx, cy = cell_dirs(ecc, alpha)
    area = (np.diff(edge) * ecc * (2.0 * np.pi / len(alpha)))[:, None] * np.ones((1, len(alpha)))
    r2 = (cx - float(at[0])) ** 2 + (cy - float(at[1])) ** 2
    w = np.clip(np.asarray(prio, dtype=float), 0.0, None) * area * np.exp(-r2 / (2.0 * sig * sig))
    t = float(w.sum())
    return float(np.sqrt((w * r2).sum() / t)) if t > 1e-12 else 0.0


def spot(sight, at) -> np.ndarray:
    """(RINGS, SPOKES) — пятно цели `at` (рад, система головы) на лог-полярной карте шириной её клетки, не уже фовеи:
    далёкая цель зовёт столько же нейронов, сколько близкая."""
    from vision.eye import cell_dirs, default_eye
    ecc = np.asarray(sight.ecc, dtype=float)
    edge = np.asarray(sight.edge, dtype=float)
    cx, cy = cell_dirs(ecc, np.asarray(sight.alpha, dtype=float), sight.gaze)
    far = float(np.hypot(float(at[0]) - float(sight.gaze[0]), float(at[1]) - float(sight.gaze[1])))
    r = int(np.clip(np.searchsorted(edge, far, side="right") - 1, 0, ecc.size - 1))
    sig = max(float(default_eye().thf), float(edge[r + 1] - edge[r]))
    return np.exp(-((cx - float(at[0])) ** 2 + (cy - float(at[1])) ** 2) / (2.0 * sig * sig))


def bias_field(prio: np.ndarray, pulls, sight) -> np.ndarray:
    """Тяги `pulls` = [(x, y рад, сила), …] пятнами (`spot`): ландшафт × (1 ⊕ сумма)."""
    pulls = [(float(p[0]), float(p[1]), max(0.0, float(p[2]))) for p in pulls]
    if not any(p[2] > 0.0 for p in pulls):
        return prio
    pull = sum(s * spot(sight, (bx, by)) for bx, by, s in pulls)
    return prio * (1.0 + pull)


def _mode(over: np.ndarray, dirs, width) -> np.ndarray:
    """УСТОЯВШАЯСЯ МОДА КАРТЫ: активность сверх порога, связанная локальным возбуждением (ядро — пятно цели шириной своей
    клетки, не уже фовеи: та же мера, что у `spot`), под общим торможением, нормирующим карту, сходится к своей главной моде
    (нейронное поле — Amari 1977; Trappenberg и др. 2001): раздельные области не усредняются — побеждает та, что больше своей
    связанной массой, близкие — да (глобальный эффект); ни аргмакса, ни порога связности. → активность моды (кольца × спицы)."""
    idx = np.flatnonzero(over.ravel() > 0.0)
    if idx.size < 2:
        return over
    x, y = np.asarray(dirs[0], dtype=float).ravel()[idx], np.asarray(dirs[1], dtype=float).ravel()[idx]
    s = np.broadcast_to(np.asarray(width, dtype=float), over.shape).ravel()[idx]
    K = np.exp(-((x[:, None] - x[None, :]) ** 2 + (y[:, None] - y[None, :]) ** 2) / (2.0 * s[:, None] * s[None, :]))
    o = np.sqrt(over.ravel()[idx])
    v = np.abs(np.linalg.eigh(o[:, None] * K * o[None, :])[1][:, -1])     # главная мода связанной активности
    out = np.zeros(over.size)
    out[idx] = o * v
    return out.reshape(over.shape)


def gaze_process(drive: np.ndarray, rest, state: dict, region, dirs, *, dt: float, moment: float,
                 taken, broke, neck: "float | None" = None, width=None) -> "tuple | None":
    """Взгляд — процесс, не выбор (никаких аргмаксов): место копит за миг `moment` превышение побуждения (`drive`, (RINGS,
    SPOKES)) над держимым в меру `taken` (0…1 — сколько вида поле впитало; держимое держит лишь невзятое — усвоенный вид
    глаз отпускает; накопление до порога: Carpenter & Williams 1995;
    Trappenberg и др. 2001); накопленное сверх обычного побуждения поля зажигает саккаду в популяционный вектор устоявшейся
    моды карты (`_mode`; `width` — ширина пятна клетки), — среднее популяции, не победитель (Lee, Rohrer & Sparks 1988). Держимое (`region`; None — фиксации нет) держит, бодрость 1 → ½ с τ
    `IOR_TAU_S`; покой (`rest`) не устаёт; разрыв (`broke`) копится, но не держит. Глаз в орбите — пружина: держать его
    в стороне стоит энергии ∝ θ² (пассивная упругость глазодвигательной системы — Robinson 1964), в единицах обычного
    побуждения поля и шириной в свой ход (`EYE_RANGE_DEG`): прямо смотреть даром, в сторону — дорого, и побуждение места —
    выигрыш за вычетом цены держать там глаз; фиксацию в стороне держит меньше (Игорь 10-08: «прямо смотреть ненапряжно, в
    сторону — напряжно, и тело стремится вернуться»; ⊗ без цены — взгляд стоял у края орбиты, p50 42° при 45°). С шеей (`neck`,
    рад, голова на теле) держать взгляд стоит напряжения всей цепи: наименьшее по разделу меж глазом и головой —
    (шея ⊕ глаз)² / (EYE_RANGE² + HEAD_REACH²) по азимуту, глаз — по наклону: прямо вдоль тела даром, и повёрнутую голову
    взгляд не тянет дальше (⊗ цена в одной голове: голова ползла за взглядом и уводила тело в задний ход). `dirs` — (x, y)
    клеток в голове, рад. `state` мутируется: `build` — накопленное, `held_s` — с мира фиксации. → (x, y) рад или None —
    взгляд держит."""
    from house.laws import HALF_SATURATED
    r = np.clip(np.asarray(rest, dtype=float), 0.0, None)
    d = np.clip(np.asarray(drive, dtype=float), 0.0, None)
    b = np.clip(np.asarray(broke, dtype=float), 0.0, None)
    a = (d > 0.0).astype(float)                                   # видящие клетки — нейроны карты
    if not a.sum() > 0.0:
        state["build"] = None
        return None
    ordinary = float(((d + b) * a).sum() / a.sum())              # обычное побуждение поля
    ax, ay = np.asarray(dirs[0], dtype=float), np.asarray(dirs[1], dtype=float)
    from body.acts import EYE_RANGE, HEAD_REACH
    cost = ordinary * ((np.hypot(ax, ay) / EYE_RANGE) ** 2 if neck is None else           # держать глаз там
                       (ax + float(neck)) ** 2 / (EYE_RANGE ** 2 + HEAD_REACH ** 2) + (ay / EYE_RANGE) ** 2)
    if region is None:
        # держать нечего
        w = np.clip(d + b + r - cost - ordinary, 0.0, None) * a
        state["build"], state["held_s"] = None, 0.0
        if not w.sum() > 0.0:
            return None
        w = _mode(w, dirs, width)
        return float((w * ax).sum() / w.sum()), float((w * ay).sum() / w.sum())
    held = np.asarray(region, dtype=bool)
    awake = HALF_SATURATED + (1.0 - HALF_SATURATED) * float(np.exp(-float(state["held_s"]) / IOR_TAU_S))
    ha = a[held].sum()
    # фиксацию держит то, чего поле ещё не взяло (взятое не держит — глаз уходит, когда вид усвоен)
    took = float(np.broadcast_to(np.asarray(taken, dtype=float), d.shape)[held].mean()) if ha > 0.0 else 0.0
    hold = ((1.0 - took) * awake * float((d[held] * a[held]).sum() / ha)
            + float(((r - cost)[held] * a[held]).sum() / ha) if ha > 0.0 else 0.0)
    excess = np.where(held, 0.0, np.clip(d + b + r - cost - hold, 0.0, None))
    build = state["build"] if state["build"] is not None and state["build"].shape == d.shape else np.zeros_like(d)
    build = build + (excess - build) * min(1.0, float(dt) / float(moment)) * np.asarray(taken, dtype=float)
    over = np.clip(build - ordinary, 0.0, None) * a
    if not over.sum() > 0.0:
        state["build"], state["held_s"] = build, float(state["held_s"]) + float(dt)
        return None
    state["build"], state["held_s"] = None, 0.0                  # вспышка тратит накопленное
    over = _mode(over, dirs, width)
    return float((over * ax).sum() / over.sum()), float((over * ay).sum() / over.sum())


class Gaze:
    """Состояние взгляда: фиксация (`hold`), прошлый взгляд (`eye`), метки осмотра (`marks`)."""

    def __init__(self):
        # фиксация — процесс (`colliculus.gaze_process`): build — накопленное · held_s — с мира · dir — рад · well — яма ·
        #   extent — рад · view — вид вещи слову вслед (`ThingFloor.name_attended`) · jump — прыжок на следующий миг (дальше
        #   фовеи — саккада) · taken — сколько вида поле взяло
        self.hold: dict = {"build": None, "held_s": 0.0, "dir": None, "well": None, "extent": 0.0, "view": None,
                           "jump": 0.0, "taken": 0.0}
        self.eye = None                  # рад, система головы; None — ещё не смотрел
        self.marks = Marks()

    def let_go(self) -> None:
        """Взгляд отпускает держимое."""
        st = self.hold
        st["dir"] = st["well"] = st["build"] = None
        st["held_s"], st["extent"], st["taken"] = 0.0, 0.0, 0.0

    def now(self, turn, flip: bool) -> tuple:
        """Куда глаз смотрит в этот миг → (взгляд, рад, система головы; поворот глаза за миг; саккада ли). Держимая точка —
        навстречу голове (VOR: `turn` — её поворот за шаг, рад); держать нечего — глаз стоит (сначала — в покое
        `EYE_REST_DEG`); голова обернулась или вернулась (`flip`) — взгляд заново; за орбитой глаза (`EYE_ORBIT_DEG`: тела, не
        кадра) — отпускает."""
        from vision.eye import EYE_ORBIT_DEG, EYE_REST_DEG, default_eye
        st = self.hold
        orb = float(np.radians(EYE_ORBIT_DEG))
        if st["dir"] is not None:
            st["dir"] = (st["dir"][0] - float(turn[0]), st["dir"][1] - float(turn[1]))     # глаз навстречу голове
            g = st["dir"]
        else:
            g = self.eye if self.eye is not None else (0.0, -float(np.radians(EYE_REST_DEG)))
        jump = float(st["jump"])
        st["jump"] = 0.0
        if flip:
            # голова обернулась или вернулась: держать нечего, взгляд заново, как на саккаде
            self.let_go()
            g = (0.0, -float(np.radians(EYE_REST_DEG)))
        c = (float(np.clip(g[0], -orb, orb)), float(np.clip(g[1], -orb, orb)))
        if c != (float(g[0]), float(g[1])) and st["dir"] is not None:   # за орбитой — держать нечем
            self.let_go()
        prev = self.eye
        eye = (0.0, 0.0) if prev is None else (c[0] - prev[0], c[1] - prev[1])
        # прыжок дальше фовеи, первый взгляд или оборот — магно молчит
        saccade = prev is None or jump > float(default_eye().thf) or bool(flip)
        self.eye = c
        return self.eye, eye, saccade

    def attend(self, w, view) -> None:
        """Файл вещи под глазом (`w`, миг вещи; None — нет) держит внимание; её вид — слову учителя вслед
        (`ThingFloor.name_attended`)."""
        st = self.hold
        st["well"], st["view"] = (w, view) if w is not None else (None, None)

    def next(self, m, want, pulls, reading, going, wanted, own, dt) -> None:
        """Куда смотреть дальше — процесс по снимку мига `m` и тому, что дано сверху. Метки едут с миром и метят этот взгляд;
        слежение — держимая точка едет со сдвигом куска под фовеей (`InnerEye.held_shift`), разрыв мира (неожиданность ≥ 1)
        отпускает; побуждение — `saccade_field` ⊕ расхождение с местом, которое ждётся (`want` — его раскладка), ⊕ тяги мысли
        (`pulls` — где вещи, которые она держит); покой — путь идущего (`going` — темп, None — тела нет; `reading` — показание
        пути), просветы, акт (`wanted` — его целевая волна); к базе — пружина орбиты, с шеей — всей цепи (`own["neck"]`).
        Держит, пока накопление не зажжёт саккаду; промах поправит следующее накопление; идущую фиксацию торможение возврата
        не гасит (`spare`)."""
        from house.laws import MOMENT_S
        from vision.eye import cell_dirs, default_eye
        st = self.hold
        fld, sight = m["field"], m["sight"]
        self.marks.carry(fld.shift_at, fld.unexplained_at, own["step_s"])   # метки едут с миром и тают его остатком
        self.marks.inspect(sight.gaze)                                       # фиксация метит своё направление
        eye = default_eye()
        d0 = st["dir"]
        if d0 is not None and float(m["world"]["surprise"]) < TORN:
            s = fld.held_shift(d0)
            turn = own["turn"]
            d0 = st["dir"] = (float(d0[0] + s[0] + turn[0]), float(d0[1] + s[1] + turn[1]))
        else:
            self.let_go()
            d0 = None
        mem = self.want_cells(m["head"], want)
        prio, broke = saccade_field(sight, fld, self.marks, spare=d0, mem=mem)
        if pulls:
            prio = bias_field(prio, pulls, sight)
        cx, cy = cell_dirs(sight.ecc, sight.alpha, sight.gaze)
        go = self._going(going, reading, own)
        if go is not None:
            # путь идущего — слагаемым, на полном ходу весом самого заметного: гладкая дорога пуста, множить нечего
            rest = float(go[2]) * float(prio.max()) * spot(sight, go)
        else:
            rest = np.zeros_like(prio)
        # просветы зовут взгляд все
        for ox, oy, share in self._openings(going, reading, own):
            rest = rest + share * float(prio.max()) * spot(sight, (ox, oy))
        # акт зовёт взгляд весом самого заметного; к базе глаз тянет пружина орбиты (`gaze_process`)
        if wanted is not None:
            top = float(wanted.max())
            rest = rest + float(prio.max()) * (wanted / top if top > 0.0 else 0.0)
        region = None
        if d0 is not None:
            # держимое — фовея ⊕ протяжённость; на пути едет с дорогой, назад — саккадой: пила водителя (Lappi & Lehtonen
            #   2013; Authié & Mestre 2011)
            reach = max(float(eye.thf), float(st["extent"]))
            region = np.hypot(cx - float(d0[0]), cy - float(d0[1])) <= reach
            # взятое полем: 1 − Π(1 − μ) (`A = P + μE`); саккада (μ = 0) не берёт
            held = region & np.asarray(sight.seen, dtype=bool)
            if bool(held.any()):
                st["taken"] = 1.0 - (1.0 - float(st["taken"])) * (1.0 - float(np.asarray(fld.unexplained)[held].mean()))
        # копит в меру взятого полем; где мир порвал продолжение — сразу, мерой необъяснённого
        tore = np.asarray(fld.unexplained, dtype=float) * (np.asarray(broke) > 0.0)
        target = gaze_process(prio, rest, st, region, (cx, cy), dt=dt, moment=MOMENT_S, broke=broke,
                              taken=1.0 - (1.0 - float(st["taken"])) * (1.0 - tore), neck=own["neck"],
                              width=np.maximum(float(eye.thf), np.diff(np.asarray(sight.edge, dtype=float)))[:, None])
        g0 = (float(sight.gaze[0]), float(sight.gaze[1]))
        if target is not None:
            # протяжённость — в масштабе клетки под целью
            at = (float(target[0]) - g0[0], float(target[1]) - g0[1])
            r = int(np.clip(np.searchsorted(sight.edge, float(np.hypot(*at)), side="right") - 1, 0, len(sight.ecc) - 1))
            base = d0 if d0 is not None else g0
            st["jump"] = float(np.hypot(float(target[0]) - base[0], float(target[1]) - base[1]))
            st["dir"] = (float(target[0]), float(target[1]))
            st["taken"] = 0.0
            st["extent"] = found_extent(prio + broke + rest, at, sight.ecc, sight.alpha, sight.edge,
                                        float(sight.edge[r + 1] - sight.edge[r]))

    @staticmethod
    def want_cells(hv, want) -> "np.ndarray | None":
        """Расхождение раскладки (`hv`: внешняя треть колец карты головы, громкость мод единичным вектором) с раскладкой места,
        которое ждётся (`want`, `PlaceFloor.next_layout`), назад на клетки взгляда: там мир меняется в место; в ландшафт —
        слагаемым. None — ничего не ждётся."""
        from vision.eye import _BAND_EDGES
        if want is None:
            return None
        lo = _BAND_EDGES[2]
        a = hv.amp[lo:].ravel()
        w = np.asarray(want, dtype=float).ravel()[:a.size]
        na, nw = float(np.linalg.norm(a)), float(np.linalg.norm(w))
        if not (na > 1e-9 and nw > 1e-9 and w.size == a.size):
            return None
        mem = np.zeros(hv.amp.shape[:2])
        mem[lo:] = (na * np.abs(a / na - w / nw)).reshape(hv.amp[lo:].shape).sum(axis=2)
        return np.where(hv.back >= 0, mem.reshape(-1)[np.maximum(hv.back, 0)], 0.0)

    @staticmethod
    def _going(going, reading, own) -> "tuple | None":
        """Идущее тело смотрит в фокус расширения (Gibson 1950; Ebrahimpour и др. 2016) — туда, куда идёт (`way` показания пути:
        дуга, по которой тело идёт), на высоте покоя глаза, в меру темпа (`going`, `Acts.going`) и открытости своего пути
        (`open`; не прочитан — «не знаю», ½): закрытый путь просветы не перезывает; просветы зовут взгляд отдельно
        (`_openings`), тело идёт за взглядом. → (x, y рад, сила) или None; в ландшафт — слагаемым, не множителем."""
        from math import pi

        from body.self_motion import at_rest
        from house.laws import HALF_SATURATED
        if going is None or not going > 0.0:
            return None
        way = None if reading is None else reading["way"]
        opened = HALF_SATURATED if reading is None or reading["open"] is None else float(reading["open"])
        # голова назад — путь позади тела
        travel = pi if own["back"] else 0.0
        x, y = at_rest(travel + (0.0 if way is None else float(way)), 0.0 if own["neck"] is None else own["neck"])
        return (float(x), float(y), float(going) * opened)

    @staticmethod
    def _openings(going, reading, own) -> list:
        """Невыбранные просветы (`ways` показания пути) зовут взгляд на высоте покоя глаза силой в доле выбранного; спад хода их
        не ослабляет; тела в мире нет (`going` None) — путей нет. → [(x, y рад, доля), …]."""
        from math import pi

        from body.self_motion import at_rest
        if going is None or reading is None:
            return []
        neck = 0.0 if own["neck"] is None else own["neck"]
        travel = pi if own["back"] else 0.0
        return [(*at_rest(travel + float(a), neck), float(s)) for a, s in reading["ways"]]
