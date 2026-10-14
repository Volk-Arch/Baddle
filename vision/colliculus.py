"""Взгляд — верхние бугорки: состояние (фиксация `hold`, прошлый взгляд `eye`, метки осмотра `marks`), ландшафт саккадного
поля и взгляд как процесс. Миг взгляда две половины: куда глаз смотрит сейчас (`now`: навстречу голове — VOR — или намеченная
саккада) и куда смотреть дальше (`next`: блуждание ⊕ разрыв ⊕ тяги сверху ⊕ покой → накопление). ВАЖНОЕ — то, что держит
мысль, и то, где продолжение порвалось: сверху место ПРЕДСКАЗЫВАЕТ раскладку (`want_cells`), вещь, которую держит мысль, ЦЕЛИТ
(`ThingFloor.where`), открытость пути зовёт одним профилем лучей (`path_rest`), акт держит свою цель (`Acts.wanted`). Всё это
взгляду ДАНО домом (`house/moment`): сам он читает лишь снимок мига. Взгляд держит саму цель; глаз — её зажатый носитель в
орбите: за орбитой глаз ждёт у упора, цель доносит голова (Guitton & Volle 1987). Тело идёт за головой, голова — за
взглядом (цепь звеньев, `body.acts`)."""
from __future__ import annotations

import numpy as np

from house.laws import TORN, out_of_ordinary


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


def spot(sight, at) -> np.ndarray:
    """(RINGS, SPOKES) — пятно цели `at` (рад, система головы) на лог-полярной карте шириной её клетки, не уже фовеи:
    далёкая цель зовёт столько же нейронов, сколько близкая."""
    from vision.eye import cell_dirs, cell_of, default_eye
    ecc = np.asarray(sight.ecc, dtype=float)
    edge = np.asarray(sight.edge, dtype=float)
    cx, cy = cell_dirs(ecc, np.asarray(sight.alpha, dtype=float), sight.gaze)
    r = int(cell_of(default_eye(), float(at[0]) - float(sight.gaze[0]), float(at[1]) - float(sight.gaze[1]))[0])
    sig = max(float(default_eye().thf), float(edge[r + 1] - edge[r]))
    return np.exp(-((cx - float(at[0])) ** 2 + (cy - float(at[1])) ** 2) / (2.0 * sig * sig))


def bias_field(prio: np.ndarray, pulls, sight) -> np.ndarray:
    """Тяги `pulls` = [(x, y рад, сила), …] пятнами (`spot`): ландшафт × (1 ⊕ сумма)."""
    pulls = [(float(p[0]), float(p[1]), max(0.0, float(p[2]))) for p in pulls]
    if not any(p[2] > 0.0 for p in pulls):
        return prio
    pull = sum(s * spot(sight, (bx, by)) for bx, by, s in pulls)
    return prio * (1.0 + pull)


def path_rest(sight, reading, going, ahead: float, width) -> np.ndarray:
    """ПУТЬ ЗОВЁТ ВЗГЛЯД ОДНИМ ПРОФИЛЕМ (поле безопасного хода — Gibson & Crooks 1938; смотрят туда, куда идут — Wilkie &
    Wann 2003, Lappi 2014): открытость лучей хода (`rays` · `opened` показания пути — стоящее ⊕ края в их прожитом смысле;
    лишь видимые лучи) зовёт сверх обычного видимых лучей, а луч, по которому тело идёт (`way`), — ещё темпом (`going`,
    `Acts.going`) × своей открытостью. Каждая клетка карты читает профиль в своём поле — шириной `width` (не уже фовеи,
    как пятно цели и решётка клетки) наибольшим откликом (Riesenhuber & Poggio 1999; Lampl и др. 2004), на высоте покоя
    глаза; раздельные просветы разводит мода карты (`_mode`; Amari 1977), не разрез пути. `ahead` — куда идёт тело в голове,
    рад (`Head.feel`): луч хода t лежит в голове на t + `ahead`. Тела нет (`going` None) или путь не прочитан — не зовёт.
    → (RINGS, SPOKES) в доле открытого."""
    from vision.eye import EYE_REST_DEG, cell_dirs, default_eye
    cx, cy = cell_dirs(np.asarray(sight.ecc, dtype=float), np.asarray(sight.alpha, dtype=float), sight.gaze)
    if going is None or reading is None or reading["rays"] is None:
        return np.zeros_like(cx)
    r, o, way = np.asarray(reading["rays"], dtype=float), np.asarray(reading["opened"], dtype=float), float(reading["way"])
    p = np.clip(o - float(o.mean()), 0.0, None) + float(going) * o * (np.abs(r - way) <= 0.5 * float(default_eye().thf))
    a = np.remainder(cx - float(ahead) + np.pi, 2.0 * np.pi) - np.pi                 # клетка в системе хода
    s = np.broadcast_to(np.asarray(width, dtype=float), cx.shape)
    h = (p[None, None, :] * np.exp(-(a[..., None] - r[None, None, :]) ** 2 / (2.0 * s[..., None] ** 2))).max(axis=-1)
    return h * np.exp(-(cy + np.radians(EYE_REST_DEG)) ** 2 / (2.0 * s * s))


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
    from body.self_motion import EYE_RANGE, HEAD_REACH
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
    """Состояние взгляда: фиксация (`hold`), прошлый взгляд (`eye`), метки осмотра (`marks`), счёт фиксаций (`fixation`:
    фиксация — промежуток между саккадами, каждая саккада начинает новую — Rayner 1998; Land & Tatler 2009; внимание к вещи
    держится, пока держится та же фиксация — `ThingFloor`)."""

    def __init__(self):
        # фиксация — процесс (`colliculus.gaze_process`): build — накопленное · held_s — с мира · dir — цель, рад (за орбитой —
        #   дальше глаза) · jump — прыжок глаза на следующий миг (дальше фовеи — саккада) · taken — сколько вида поле взяло
        self.hold: dict = {"build": None, "held_s": 0.0, "dir": None, "jump": 0.0, "taken": 0.0}
        self.eye = None                  # рад, система головы; None — ещё не смотрел
        self.marks = Marks()
        self.fixation = 0                # фиксаций: саккад с первого взгляда

    @property
    def held(self):
        """Куда взгляд держит, рад, система головы; None — не держит."""
        return self.hold["dir"]

    def let_go(self) -> None:
        """Взгляд отпускает держимую цель; глаз стоит, где стоял, — фиксацию кончит саккада."""
        st = self.hold
        st["dir"] = st["build"] = None
        st["held_s"], st["taken"] = 0.0, 0.0

    def now(self, turn, flip: bool) -> tuple:
        """Куда глаз смотрит в этот миг → (взгляд, рад, система головы; поворот глаза за миг; саккада ли). Держимая цель —
        навстречу голове (VOR: `turn` — её поворот за шаг, рад); держать нечего — глаз стоит (сначала — в покое
        `EYE_REST_DEG`); голова обернулась или вернулась (`flip`) — взгляд заново. Глаз — зажатый носитель цели в орбите
        (`EYE_ORBIT_DEG`: тела, не кадра): за орбитой глаз ждёт у упора, цель доносит голова — медленная часть сдвига взгляда
        головой (Guitton & Volle 1987; Freedman & Sparks 1997), и VOR возвращает глаз внутрь."""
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
        c = (float(np.clip(g[0], -orb, orb)), float(np.clip(g[1], -orb, orb)))   # глаз — у цели или у упора
        prev = self.eye
        eye = (0.0, 0.0) if prev is None else (c[0] - prev[0], c[1] - prev[1])
        # прыжок дальше фовеи, первый взгляд или оборот — магно молчит
        saccade = prev is None or jump > float(default_eye().thf) or bool(flip)
        self.fixation += int(saccade)
        self.eye = c
        return self.eye, eye, saccade

    def next(self, m, mem, pulls, reading, going, wanted, own, dt) -> None:
        """Куда смотреть дальше — процесс по снимку мига `m` и тому, что дано сверху. Метки едут с миром и метят этот взгляд;
        слежение — держимая цель едет со сдвигом куска под фовеей (`InnerEye.held_shift`), разрыв мира (неожиданность ≥ 1)
        отпускает; держимое — что сетчатка у цели покрывает: фовея у цели ⊕ клетка, что цель вмещает (`cell_of`); не покрывает
        видимого (цель ушла с кадра) — отпускает; побуждение — `saccade_field` ⊕ расхождение с местом, которое ждётся (`mem`,
        `PlaceFloor.mismatch`), ⊕ тяги мысли (`pulls` — где вещи, которые она держит); покой — путь одним профилем
        (`path_rest`: `going` — темп, None — тела нет; `reading` — показание пути), акт (`wanted` — его целевая волна); к базе —
        пружина орбиты, с шеей — всей цепи (`own["neck"]`). Держит, пока накопление не зажжёт саккаду; промах поправит
        следующее накопление; идущую фиксацию торможение возврата не гасит (`spare`)."""
        from house.laws import MOMENT_S
        from vision.eye import EYE_ORBIT_DEG, cell_dirs, cell_of, default_eye
        st = self.hold
        fld, sight = m["field"], m["sight"]
        g0 = (float(sight.gaze[0]), float(sight.gaze[1]))                    # где глаз
        self.marks.carry(fld.shift_at, fld.unexplained_at, own["step_s"])   # метки едут с миром и тают его остатком
        self.marks.inspect(sight.gaze)                                       # фиксация метит своё направление
        eye = default_eye()
        cx, cy = cell_dirs(sight.ecc, sight.alpha, sight.gaze)
        d0 = st["dir"]
        if d0 is not None and float(m["surprise"]) < TORN:
            s = fld.held_shift()
            turn = own["turn"]
            d0 = st["dir"] = (float(d0[0] + s[0] + turn[0]), float(d0[1] + s[1] + turn[1]))
        else:
            self.let_go()
            d0 = None
        region = held = None
        if d0 is not None:
            # держимое — что сетчатка у цели покрывает: фовея у цели ⊕ клетка, чьё поле цель вмещает (за орбитой фовея
            #   глаза до цели не достаёт); на пути едет с дорогой, назад — саккадой: пила водителя (Lappi & Lehtonen 2013;
            #   Authié & Mestre 2011)
            r, k, inside = cell_of(eye, d0[0] - g0[0], d0[1] - g0[1])
            region = np.hypot(cx - float(d0[0]), cy - float(d0[1])) <= float(eye.thf)
            if inside:
                region[r, k] = True
            held = region & np.asarray(sight.seen, dtype=bool)
            if not held.any():                                       # цель ушла с видимого — держать нечем
                self.let_go()
                d0 = region = held = None
        prio, broke = saccade_field(sight, fld, self.marks, spare=d0, mem=mem)
        if pulls:
            prio = bias_field(prio, pulls, sight)
        width = np.maximum(float(eye.thf), np.diff(np.asarray(sight.edge, dtype=float)))[:, None]   # пятно клетки
        # путь — слагаемым, весом самого заметного: гладкая дорога пуста, множить нечего; акт — тоже; к базе глаз тянет
        #   пружина орбиты (`gaze_process`)
        rest = float(prio.max()) * path_rest(sight, reading, going, own["ahead"], width)
        if wanted is not None:
            top = float(wanted.max())
            rest = rest + float(prio.max()) * (wanted / top if top > 0.0 else 0.0)
        if held is not None:
            # взятое полем: 1 − Π(1 − μ) (`A = P + μE`); саккада (μ = 0) не берёт
            st["taken"] = 1.0 - (1.0 - float(st["taken"])) * (1.0 - float(np.asarray(fld.unexplained)[held].mean()))
        # копит в меру взятого полем; где мир порвал продолжение — сразу, мерой необъяснённого
        tore = np.asarray(fld.unexplained, dtype=float) * (np.asarray(broke) > 0.0)
        target = gaze_process(prio, rest, st, region, (cx, cy), dt=dt, moment=MOMENT_S, broke=broke,
                              taken=1.0 - (1.0 - float(st["taken"])) * (1.0 - tore), neck=own["neck"], width=width)
        if target is not None:
            # прыжок — глаза, от того, где глаз, до того, куда он встанет (за орбитой — до упора; цель доносит голова)
            orb = float(np.radians(EYE_ORBIT_DEG))
            st["jump"] = float(np.hypot(float(np.clip(target[0], -orb, orb)) - g0[0],
                                        float(np.clip(target[1], -orb, orb)) - g0[1]))
            st["dir"] = (float(target[0]), float(target[1]))
            st["taken"] = 0.0
