"""ОРГАН АКТА — один на тело (`docs/acts.ru.md`). Поле несёт продолжение, акт — целевую волну; звено тянет их разницу, совпали
— приезд. Звено у базы даром (руки прямо, нога отпущена, голова прямо на теле, глаз прямо и чуть вниз); повёрнутую голову
держать — напряжение, и оно устаёт (`_tire`); руки и нога держат цель цепи без усталости (цель, устающая сама, устала бы и
нужной — `planning/rejected.md`). ЦЕПЬ ЗВЕНЬЕВ (Игорь 10-13): следующее звено снимает напряжение предыдущего — голова держит
взгляд вместо глаза, тело идёт туда, куда смотрит голова; взгляд стоит на важном — что держит мысль, где продолжение
порвалось, куда открыт путь (`vision.colliculus`). Нога — та же разница волн: открытое по дуге, по которой иду, против того,
чем набегание грозит, в доле хода самой ноги. Учит только мир: ответ звена на свою тягу — мышца по оси, своей тягой (Held &
Hein 1963); чем набегание грозит — смысл исхода своего акта (`Meaning`, тот же, что у края пути; руки не свои — `hands` —
не учат). Не приезжаю — устаю законом мысли, и звенья пробуют весь свой ход; приезд гасит пробы. Звенья называет закон
источника: ТОЛЧОК (`act`) меняет вид под взглядом, ТЯГА (`pull`) ведёт моё туда, куда смотрит глаз; у тела в мире — руль,
педаль, шея (`steer`, `throttle`, `neck`).
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np
from scipy.special import fdtri

from body.path import NEAR_POINT
from body.self_motion import HEAD_REACH, SHARE, hands, lives
from house.laws import (BODY_WINDOW_S, EVENT_WINDOW_S, FATIGUE_KEEP, HALF_SATURATED, MOMENT_S, OUT_OF_ORDINARY, TWO_PI,
                        Meaning, out_of_ordinary)
from vision.eye import view_at

#: МЫШЦА: память пар, с мира · задержки зернистого базиса, с (самая долгая — самый долгий лаг тела) · ответ на постоянную
#:   тягу — сумма весов задержек, без свободного члена · врождённое «соседние задержки отвечают одинаково» — одно наблюдение
#:   на пару соседей (постоянной тяги и уровня чувства не держит) · доверие дома — меж двух баров (`OUT_OF_ORDINARY` в σ)
TAU_S = BODY_WINDOW_S
LAGS = np.arange(0.0, 0.91, 0.06)
STEADY = np.r_[np.ones(LAGS.size), 0.0]
ALIKE = np.pad(np.diff(np.eye(LAGS.size), axis=0).T @ np.diff(np.eye(LAGS.size), axis=0), ((0, 1), (0, 1)))
TRUST = math.erf(OUT_OF_ORDINARY / 1.4826 / math.sqrt(2.0))

#: тело стоит ниже этого хода, 1/с (ниже — шум хода стоящего)
STILL = HALF_SATURATED * NEAR_POINT
#: чем набегание грозит — набегание в полосе тела и поток сцены в мере самого долгого лага тела (`_cue`)
CUES = ("loom", "flow")
#: врождённый страх — само чтение набегания в мере самого долгого лага (`_cue`): что дойдёт за лаг — наполовину страшно
DANGER_INNATE = (0.0, 1.0, 0.0)
#: звенья тела в мире — их называет закон источника (шея · руль · нога; тянет `motor`); поворачивающие (шея · руль),
#:   упёршись, пробуют свой ход; нога идёт от поля
BODY_LINKS = ("neck", "steer", "throttle")
TURNING = ("neck", "steer")



def _cue(v) -> float:
    """Чтение страха в мере самого долгого лага тела: `τ·v / (1 + τ·v)`, 0…1 (темп, как ход у взгляда): что дойдёт за лаг —
    половина; дальше насыщается — удар у касания не учит, что набегание не страшно. Не прочитано (None) — не набегает."""
    if v is None:
        return 0.0
    tv = float(LAGS[-1]) * max(0.0, float(v))
    return tv / (1.0 + tv)


def _forget(at, t: float) -> float:
    """Доля прожитого, что остаётся от `at` до `t` (память `TAU_S`); пары в этой жизни не было (`at` None — родилась или
    проснулась без возраста: сон не старит) — не забывает; часы назад (другой мир) не забывают и не раздувают."""
    return 1.0 if at is None else math.exp(-max(0.0, float(t) - float(at)) / TAU_S)


def _tire(acc: float, presence: float, moments: float) -> float:
    """Одна усталость акта — закон узлов мысли (`FATIGUE_KEEP` за миг): присутствие 0…1 копится мигами, без него накопленное
    отдыхает. → накопленное, мигов."""
    return acc * FATIGUE_KEEP ** moments + presence * moments


def _tiredness(acc: float) -> float:
    """Усталость 0…1 — доля предела `1 / (1 − FATIGUE_KEEP)` мигов."""
    return min(1.0, acc * (1.0 - FATIGUE_KEEP))


class Muscle:
    """Ответ звена на свою тягу — АДАПТИВНЫЙ ФИЛЬТР мозжечка (Fujita 1982; Dean & Porrill 2010): чувство = W·c, c — копии тяги
    на `LAGS` ⊕ свободный член, W — веса, выученные ошибкой чувства с первой пары полной линии (наименьшие квадраты с `ALIKE`,
    забывание `TAU_S`; удар пары не даёт). Усиление — `STEADY`·W, лаг — центр положительной части профиля вдоль усиления.
    Говорит усиление ИЗВЕСТНОЕ: полоса дома вдоль него (оба бара, Хотеллинг на остатке — Hotelling 1931) не шире его
    половины. Чувство — вектор: звено учит свой столбец, звенья — порознь («мышца — по оси»)."""
    __slots__ = ("_cmd", "_at", "_n", "_A", "_Z", "_YY", "lag", "_gain")

    def __init__(self, dims: int = 1) -> None:
        self._cmd: deque = deque()                   # (время, тяга) на самый долгий лаг
        self._at = None                              # последняя пара на часах звена; None — пар в этой жизни не было
        self._n = 0.0                                # вес пар
        self._A = np.zeros((STEADY.size, STEADY.size))  # Σ c·cᵀ
        self._Z = np.zeros((STEADY.size, dims))      # Σ c·чувствоᵀ
        self._YY = np.zeros((dims, dims))            # Σ чувство·чувствоᵀ
        self.lag = 0.0                               # τ, с
        self._gain = None                            # усиление (чувства); None — не известно

    def feel(self, pull: float, felt, t: float, pain: bool) -> None:
        """Пара «своя тяга → чувство»: `pull` — в единице, где ответ линеен (у руля — руль·ход), `t` — часы звена."""
        x, obs, t = float(pull), np.atleast_1d(np.asarray(felt, dtype=float)), float(t)
        if pain or x != x or not np.all(np.isfinite(obs)):
            return
        if self._cmd and not 0.0 <= t - self._cmd[-1][0] <= float(LAGS[-1]):
            self._cmd.clear()                        # через разрыв не интерполируют
        self._cmd.append((t, x))
        while len(self._cmd) > 1 and self._cmd[1][0] <= t - LAGS[-1]:
            self._cmd.popleft()
        if self._cmd[0][0] > t - LAGS[-1]:
            return                                   # линия не полна: за неё не экстраполируют
        h = np.asarray(self._cmd, dtype=float)
        c = np.append(np.interp(t - LAGS, h[:, 0], h[:, 1]), 1.0)   # тяга за каждую задержку ⊕ свободный член
        a = _forget(self._at, t)
        self._at = t
        self._n = a * self._n + 1.0
        self._A = a * self._A + np.outer(c, c)
        self._Z = a * self._Z + np.outer(c, obs)
        self._YY = a * self._YY + np.outer(obs, obs)
        self._read()

    def _read(self) -> None:
        """Веса, усиление, лаг и известность из сумм; степени свободы остатка — вес пар − след сглаживания."""
        P = np.linalg.pinv(ALIKE + self._A)
        W = P @ self._Z
        G = STEADY @ W                               # ответ на постоянную тягу
        on = np.clip(W[:-1] @ G, 0.0, None)          # профиль вдоль усиления, положительная часть
        if on.sum() > 0.0:
            self.lag = float(LAGS @ on) / float(on.sum())
        d, v, nu = G.size, float(STEADY @ P @ STEADY), self._n - float(np.trace(P @ self._A))
        self._gain = None                            # тяга, постоянная с рождения, не отделяет ответ от уровня чувства
        if nu > d - 1.0 and v > 0.0 and np.linalg.matrix_rank(ALIKE + self._A) == STEADY.size:
            R = self._YY - self._Z.T @ W - W.T @ ALIKE @ W
            t2 = nu * float(G @ np.linalg.lstsq(R, G, rcond=None)[0]) / v
            if t2 > (2.0 / HALF_SATURATED) ** 2 * nu * d / (nu - d + 1.0) * float(fdtri(d, nu - d + 1.0, TRUST)):
                self._gain = G

    def gain(self) -> "np.ndarray | None":
        return self._gain

    def to_dict(self, now) -> dict:
        """Через сон мышца несёт суммы и ВОЗРАСТ своей последней пары на часах звена `now` (часы тела: бодрствование старит,
        сон — нет); `now` None — часы, что сна не переживают (кадра мира): возраста нет. Хвост команд — рабочая память: через
        сон не интерполируют; усиление и лаг — чтения сумм."""
        return {"age": None if self._at is None or now is None else float(now) - self._at,
                "sums": {"n": self._n, "A": self._A.tolist(), "Z": self._Z.tolist(), "YY": self._YY.tolist()}}

    @classmethod
    def from_dict(cls, d: dict, now) -> "Muscle":
        """Мышца из связки: последняя пара — на возрасте `age` от часов звена `now`."""
        s = d["sums"]
        m = cls(len(s["YY"]))
        m._at = None if d["age"] is None else float(now) - float(d["age"])
        m._n = float(s["n"])
        m._A, m._Z, m._YY = (np.asarray(s[k], dtype=float) for k in ("A", "Z", "YY"))
        m._read()
        return m


class Acts:
    """Целевые волны звеньев против продолжения; своего в ядре мысли нет — прожитое: мышцы звеньев, отображения толчков,
    смысл набегания. Входы — снимок мига глаза, закон источника, ход тела, показание пути, горизонт, взгляд: что орган знает
    о мире, ему дано (`house/moment`)."""

    def __init__(self):
        self._muscles: dict = {}         # звено → мышца
        self._form: dict = {}            # толчок → [Σ x·xᵀ, Σ x·yᵀ, часы пары]: вид ⊕ 1 → вид после ⊕ удар ⊕ сладкое
        self._pulled: tuple = ()         # звенья тяг глаза (тянут моё к взгляду)
        self.mine = None                 # моё этого мига: доля хода клетки, что объясняет копия (кольца × спицы); None — нет
        self._try: dict = {}             # звено → проба, доля диапазона
        self._unarrived = 0.0            # «не приезжаю», мигов
        self._rng = np.random.default_rng(0)
        self._now = None                 # (вид, взгляд) этого мига; None — глаз прыгнул
        # тело в мире — тонкий такт
        self._dt = 0.0                   # шаг тонкого тика, с — быстрее ни одна петля тела не замыкается
        self.steer = 0.0                 # руль
        self.pedal = 0.0                 # педаль (газ +, тормоз −)
        self._head = 0.0                 # голова на теле этого такта, рад (проприоцепция шеи)
        self._turn = 0.0                 # усталость поворота головы, мигов
        self._tail: deque = deque()      # (часы, набегание, идёт ли) за самый долгий лаг
        self._cues: list = []            # (часы, набегание, поток, срок) своего хода своими ногами — ждут исхода
        # чем набегание грозит — условный ответ (McCormick & Thompson 1984); врождённо — само набегание в мере самого долгого
        #   лага тела: что дойдёт за лаг — наполовину страшно (Schiff 1962; Lee 1976); тихий ход его не стирает
        self._danger = Meaning(CUES, innate=DANGER_INNATE)

    # ── переживает сон: процедурная память, как мышцы ──
    def to_dict(self, clock: float) -> dict:
        """Прожитое через сон на часах тела `clock`: звенья тела живут на них, тяги глаза — на часах кадра мира, которые
        другой мир начинает заново (возраста нет)."""
        return {"form": {k: [f[0].tolist(), f[1].tolist()] for k, f in self._form.items()},
                "muscles": {k: m.to_dict(clock if k in BODY_LINKS else None) for k, m in self._muscles.items()},
                "danger": self._danger.to_dict()}

    def from_dict(self, d: dict, clock: float) -> None:
        """Пары звеньев тела просыпаются на своём возрасте от часов этого тела `clock` (сон возраста не прибавляет,
        бодрствование — да); пары звеньев глаза и толчки возраста не несут (часы кадра сна не переживают): первая пара после
        сна не забывает ничего, как `Lived`."""
        self._form = {k: [np.asarray(f[0], dtype=float), np.asarray(f[1], dtype=float), None] for k, f in d["form"].items()}
        self._muscles = {k: Muscle.from_dict(m, clock) for k, m in d["muscles"].items()}
        self._danger.restore(d["danger"])

    def _muscle(self, link: str, dims: int) -> Muscle:
        if link not in self._muscles:
            self._muscles[link] = Muscle(dims)
        return self._muscles[link]

    def _gain(self, link: str) -> "float | None":
        """Прожитый ответ одномерного звена; None — не прожит."""
        g = self._muscles[link].gain() if link in self._muscles else None
        return None if g is None else float(g[0])

    # ── не приезжаю — пробы ──
    def _trial(self, names, dt: float) -> None:
        """Пробы — гладкий ход на весь диапазон звена с самым долгим лагом тела."""
        a = float(np.exp(-dt / float(LAGS[-1])))
        z = self._rng.standard_normal(len(names))
        for k, zk in zip(sorted(names), z):
            was = self._try[k] if k in self._try else 0.0      # звено ещё не пробовало — пробы не было
            self._try[k] = a * was + math.sqrt(1.0 - a * a) * float(zk)

    def _trying(self, link: str) -> float:
        """Проба звена в мере усталости «не приезжаю» (закон усталости мысли)."""
        if link not in self._try:
            return 0.0                                          # звено не пробовало — пробы нет
        return _tiredness(self._unarrived) * self._try[link]

    def _not_arriving(self, going: float, dt: float) -> None:
        """Тело приезжает, идя: стою — не приезжаю (закон усталости), иду — приезд гасит пробы в меру хода (`going` 0…1)."""
        self._unarrived = (1.0 - going) * _tire(self._unarrived, 1.0 - going, dt / float(MOMENT_S))

    # ── миг глаза: толчки и тяги закона источника ──
    def moment(self, m, law: dict, when: float, dt: float, eye) -> dict:
        """Миг глаза (снимок `m`, часы кадра `when`) по закону источника: `act` — толчки, `pull` — тяги, `blow` · `sweet` —
        исходы мира; `eye` — куда смотрит глаз (рад, система головы). Пара толчка — вид до (прошлый миг, то же место) → вид
        после ⊕ исходы. → тяги звеньев, что назвал закон источника (`pulls`); звеньев нет — {}."""
        from vision.eye import default_eye
        self.mine = None                                                 # моё — лишь этого мига
        if not ("act" in law or "pull" in law):
            self._now = None
            return {}
        sight = m["sight"]
        g = (float(sight.gaze[0]), float(sight.gaze[1]))
        quiet = bool(m["saccade"])                                       # копия команды саккады: магно молчало
        c = None if quiet else view_at(sight, [g])
        prev, self._now = self._now, (None if c is None else (c[0], g))
        blow = float(law["blow"]) if "blow" in law else 0.0
        sweet = float(law["sweet"]) if "sweet" in law else 0.0
        t = float(when)
        if ("act" in law and prev is not None and self._now is not None
                and np.hypot(g[0] - prev[1][0], g[1] - prev[1][1]) <= float(default_eye().thf)):
            x = np.concatenate([prev[0], [1.0]])
            y = np.concatenate([self._now[0], [blow, sweet]])
            for k, v in law["act"].items():
                if float(v) != 0.0:
                    f = self._form.setdefault(k, [np.zeros((x.size, x.size)), np.zeros((x.size, y.size)), None])
                    a = _forget(f[2], t)
                    f[0], f[1], f[2] = a * f[0] + np.outer(x, x), a * f[1] + np.outer(x, y), t
        if "pull" in law and dt > 0.0:
            self._trial(law["pull"], dt)
            # приезд — сладкое мира — гасит пробы
            self._unarrived = 0.0 if sweet > 0.0 else _tire(self._unarrived, 1.0, dt / float(MOMENT_S))
            if not quiet:
                self._feel(sight, m["field"], law["pull"], blow > 0.0, dt, t)
        return self.pulls([*(law["act"] if "act" in law else ()), *(law["pull"] if "pull" in law else ())], eye)

    def dof(self) -> "tuple | None":
        """→ (звенья тяг, G (ход × звенья): ход держимого, рад/с на единицу тяги) или None, пока мышца хоть одного звена не
        прожита."""
        names = self._pulled
        gs = [self._muscles[k].gain() if k in self._muscles else None for k in names]
        if not names or any(g is None for g in gs):
            return None
        return names, np.stack(gs, axis=1)

    @staticmethod
    def _seen_moving(sight, fld, dt: float) -> tuple:
        """Два свидетеля хода в стоячем поле `fld`, рад/с (реафферентация, фон Хольст): держимое (`slip`) и поле — средний ход
        клеток со сдвигом меньше σ кольца (однозначность несущей), чьё необъяснённое из ряда вон. → (держимое, поле, клетки
        (dx, dy, w, x, y) или None)."""
        held = np.asarray(fld.slip, dtype=float) / dt
        mv = fld.moved(sight)
        if mv is None:
            return held, np.zeros(2), None
        dx, dy, w, cx, cy = mv
        w = w * (np.hypot(dx, dy) < np.asarray(fld.sigma, dtype=float)[:, None])
        v = w[w > 0.0]
        if v.size == 0:
            return held, np.zeros(2), None
        w = np.where(w > out_of_ordinary(v), w, 0.0)
        tot = float(w.sum())
        if not tot > 0.0:
            return held, np.zeros(2), None
        return held, np.array([(dx * w).sum(), (dy * w).sum()]) / tot / dt, (dx, dy, w, cx, cy)

    def _feel(self, sight, fld, pull: dict, pain: bool, dt: float, t: float) -> None:
        """Мои тяги → ход того, что движется: мышца звена — своей тягой (удар пары не даёт). Копия команды — ожидаемый ход
        моей вещи; моё — клетки поля, чей ход она объясняет (`_explained`)."""
        held, side, cells = self._seen_moving(sight, fld, dt)
        nh, ns = float(np.hypot(*held)), float(np.hypot(*side))
        f = (nh * held + ns * side) / (nh + ns) if nh + ns > 0.0 else held       # говорит тот, кто видит ход
        self._pulled = names = tuple(sorted(pull))
        x = np.array([float(pull[k]) for k in names])
        for k, xk in zip(names, x):
            self._muscle(k, f.size).feel(xk, f, t, pain)
        lived = self.dof()
        if lived is None or cells is None:
            return
        self.mine = self._explained(cells, (lived[1] @ x) * dt)                 # ожидаемый ход моей вещи за шаг

    @staticmethod
    def _explained(cells, e) -> np.ndarray:
        """МОЁ — доля хода клетки, которую объясняет копия моей команды (`e`, рад за шаг): 1 − |ход − e|²/|ход|², в [0, 1];
        клетка, чей ход не из ряда вон (`_seen_moving`), — 0. Копия гасит предсказанный ею разрыв в зове взгляда и ставит руке
        место моего (Sommer & Wurtz 2006; Blakemore, Wolpert & Frith 1998) — без указателя и правил согласия. → (RINGS,
        SPOKES)."""
        dx, dy, w = cells[0], cells[1], cells[2]
        m2 = dx * dx + dy * dy
        moving = (w > 0.0) & (m2 > 0.0)
        r2 = (dx - float(e[0])) ** 2 + (dy - float(e[1])) ** 2
        return np.where(moving, np.clip(1.0 - r2 / np.where(moving, m2, 1.0), 0.0, 1.0), 0.0)

    # ── две волны ──
    def _drive(self, C: np.ndarray, link: str) -> np.ndarray:
        """Тяга толчка у видов `C` (k, D): цель (вид через прожитое отображение) против продолжения (сам вид) — доля вида,
        которую толчок изменит, − удар + сладкое, 0…1; непрожитое звено ждёт пустоты — 1."""
        D = C.shape[1]
        f = self._form[link] if link in self._form else None
        T = (np.zeros((C.shape[0], D + 2)) if f is None else
             np.concatenate([C, np.ones((C.shape[0], 1))], axis=1) @ np.linalg.lstsq(f[0], f[1], rcond=None)[0])
        n = np.abs(C).sum(axis=1)
        share = np.where(n > 1e-12, np.abs(T[:, :D] - C).sum(axis=1) / np.maximum(n, 1e-12), 0.0)
        return np.clip(share - T[:, D] + T[:, D + 1], 0.0, 1.0)

    def pulls(self, links, eye) -> dict:
        """ТЯГИ ЗВЕНЬЕВ МИГА ГЛАЗА, что назвал закон источника → {звено: тяга}, одним законом звена (`_link`); `eye` — куда
        смотрит глаз (рад, система головы; None — не смотрел): тяга глаза — к обратной прямой мышц на промах моего
        (популяционный вектор `mine` на карте взгляда) до взгляда за миг (не прожито или моего не видно — к нулю: одни пробы);
        толчок — у вида под взглядом, глаз прыгнул — 0. Звенья тела тянет `motor`."""
        out = {}
        g = eye
        names = self._pulled
        lived = self.dof()
        to = np.zeros(len(names))
        k = self.mine
        if names and lived is not None and k is not None and g is not None and float(k.sum()) > 0.0:
            from vision.eye import cell_dirs, default_eye
            cx, cy = cell_dirs(default_eye().ecc_of(), default_eye().alpha, g)
            at = (float((k * cx).sum() / k.sum()), float((k * cy).sum() / k.sum()))
            want = np.array([float(g[0]) - at[0], float(g[1]) - at[1]]) / float(MOMENT_S)
            to = np.linalg.lstsq(lived[1], want, rcond=None)[0]
        for k in links:
            if k in names:
                out[k] = self._link(k, 0.0, float(to[names.index(k)]), 1.0, None)
            else:
                out[k] = 0.0 if self._now is None else float(self._drive(self._now[0][None], k)[0])
        return out

    def wanted(self, sight) -> "np.ndarray | None":
        """Внимание ради акта → целевая волна на карте взгляда (кольца × спицы), 0…1: что сделал бы толчок, смотри я туда;
        держит взгляд на цели, пока волны не сойдутся (Neggers & Bekkering 2000). None — толчков не было или вида нет."""
        if not self._form or self._now is None:
            return None
        from vision.eye import cell_dirs
        cx, cy = cell_dirs(np.asarray(sight.ecc, dtype=float), np.asarray(sight.alpha, dtype=float), sight.gaze)
        C = view_at(sight, np.stack([cx.ravel(), cy.ravel()], axis=1))
        if C is None:
            return None
        best = np.max([self._drive(C, k) for k in self._form], axis=0)
        return best.reshape(cx.shape) * np.asarray(sight.seen, dtype=float)

    # ── тело в мире: тонкий такт ──
    @staticmethod
    def _of(reading, key: str) -> "float | None":
        """Чтение пути `key` (`Cone.reading`); None — глаз не читал."""
        return None if reading is None or reading[key] is None else float(reading[key])

    def _held(self) -> "float | None":
        """Набегание, державшееся самый долгий лаг; None — глаз не читал весь лаг."""
        seen = [r[1] for r in self._tail if r[1] is not None]
        return max(seen) if seen else None

    @staticmethod
    def _standing(pace: float) -> bool:
        """Тело стоит: ход (`Body.flow`, 1/с) ниже шума хода стоящего."""
        return abs(float(pace)) < STILL

    def _gear(self) -> float:
        """Передача — закон источника: голова за четверть оборота смотрит с зада кузова, и мир едет назад на газ (шея этого
        такта, не кадра глаза). Тот же факт держат кадр пути и взгляд. → +1 вперёд, −1 назад."""
        from body.self_motion import looks_back
        return -1.0 if looks_back(self._head) else 1.0

    def _travel(self, pace: float) -> float:
        """Ход туда, куда смотрю, 1/с: глядя назад и пятясь — плюс."""
        return self._gear() * float(pace)

    @staticmethod
    def _horizon(hor) -> float:
        """Горизонт пути (`Cone.horizon`), высот глаза, не ближе ближней точки; не прожит — даль покоя взгляда."""
        from vision.eye import EYE_REST_DEG
        return max(NEAR_POINT, float(hor)) if hor else 1.0 / math.tan(math.radians(EYE_REST_DEG))

    def going(self, law, pace: float) -> "float | None":
        """Идёт ли тело или собралось (газ жмёт) → темп 0…1: ход / (ход + `STILL`) — на пороге «стоит» половина, дальше
        насыщается; газ сверх него; без отолитов тела нет — None."""
        if not lives(law):
            return None
        t = self._travel(pace)
        return max(t / (t + STILL) if t > 0.0 else 0.0, max(0.0, float(self.pedal)))

    def how_i_go(self, law, pace: float, reading) -> list:
        """«Как я еду» для рта: иду ли, куда, открыт ли путь (`reading` — показание пути); без отолитов тела нет — ответа
        нет."""
        if not lives(law):
            return []
        t = self._travel(pace)
        out = ["я стою" if self._standing(pace) else ("меня катит не туда, куда смотрю" if t < 0.0
                                                      else ("я еду задом" if self._gear() < 0.0 else "я еду"))]
        opened = self._of(reading, "open")
        if opened is not None and opened < HALF_SATURATED:
            out.append("мой путь впереди закрыт")
        return out

    def live(self, law, dt: float, hurt: bool, reading, pace: float, clock: float) -> bool:
        """Чем такт прожит (до каналов этого такта): исход акта — смыслу набегания (своими руками, `hands`: учитель прячет
        боль своего акта); стою — не приезжаю; пары звеньев — своей тягой. `hurt` — удар этого такта; `reading` — показание
        пути; `pace` — ход, 1/с; `law` — с отолитами (дом без них тело не живит); `clock` — часы тела до каналов этого такта
        (`Body.odometry`): закон закрывает такт, хвост, приметы и пара мышцы стоят на его конце. → стоял ли весь лаг не своим
        актом — исход пути (`Cone.outcome`)."""
        self._head = float(law["neck"]) if "neck" in law else 0.0
        self._dt, t = float(dt), float(clock) + float(dt)
        mine = hands(law)                                  # руки свои — исход мой; в чужих руках тело — пассажир
        # исход — пути: больно или прошёл; не мой акт — тело стоит весь лаг (удар гасит ход тиком позже) и не тянет вперёд
        #   (касание, к которому толкала своя нога, — мой акт)
        still = self._standing(pace) and not any(r[2] for r in self._tail) and not self.pedal > 0.0
        loom, flow = self._of(reading, "loom"), self._of(reading, "flow")
        self._tail.append((t, loom, not self._standing(pace)))
        while self._tail and self._tail[0][0] < t - float(LAGS[-1]):
            self._tail.popleft()
        # страх — условный ответ (как мигательный): набегание, удержанное за лаг (то же, что читает нога), ждёт своего исхода —
        #   своего времени до касания (не меньше самого долгого лага, не дольше окна события); удар — предвестие, срок прошёл —
        #   «не больно» в той доле, которую не объяснил свой тормоз (как стоящее объясняет боль краю)
        held = self._held()
        if hurt and mine and any(r[2] for r in self._tail):
            self._danger.learn([c[1:3] for c in self._cues], True)
            self._cues = []
        elif self._travel(pace) > 0.0 and mine and (held is not None or flow is not None):
            wait = min(float(EVENT_WINDOW_S), max(float(LAGS[-1]), 1.0 / held if held and held > 0.0 else 0.0))
            self._cues.append((t, _cue(held), _cue(flow), t + wait))
        gone = [c for c in self._cues if c[3] < t]
        if gone:
            self._cues = [c for c in self._cues if c[3] >= t]
            self._danger.learn([c[1:3] for c in gone], False, 1.0 - max(0.0, -self.pedal))
        if not mine:
            return still                           # пары и неприезд — только своей тягой (Held & Hein 1963)
        self._not_arriving(min(1.0, abs(float(pace)) / STILL), float(dt))
        if "steer" in law and float(pace) > 0.0:         # пары — хода вперёд
            self._muscle("steer", 1).feel(float(law["steer"]) * float(pace), float(law["yaw_rate"]), t, hurt)
        return still

    def _aim(self, eye, law, hor) -> "float | None":
        """ЦЕПЬ ЗВЕНЬЕВ: тело — последнее звено за глазом и головой, снимает напряжение головы — идёт дугой, что приводит его
        туда, куда голова смотрит, на горизонте — докуда глаз видит землю (кривизна 2·sin φ / D; фокус расширения пути стоит на
        той же дали, и петля «дуга → взгляд → голова → дуга» не раскачивает себя); без шеи тело снимает напряжение глаза.
        Взгляд, которого голова не взяла, тело не ведёт; наклон взгляда дали не меняет. → кривизна, 1/высота глаза; None —
        глаз не смотрел."""
        if eye is None:
            return None
        base = math.pi if self._gear() < 0.0 else 0.0    # пятясь, тело идёт туда, куда смотрит его зад
        held = self._head if "neck" in law else self._head + float(eye[0])
        return 2.0 * math.sin(math.remainder(held - base, TWO_PI)) / self._horizon(hor)

    def arc(self, felt, hor) -> float:
        """Дуга, по которой тело идёт, 1/высота глаза: идя вперёд — как её чувствуют каналы и отолиты (`felt`, `Body.arc`);
        стоя или пятясь — копия команды руля (руль × ответ руля на горизонте `hor`, `_steer_gain`; пятясь — зеркально)."""
        if self._gear() > 0.0 and felt is not None:
            return felt
        return self._gear() * self.steer * self._steer_gain(hor)[0]

    def _steer_gain(self, hor) -> "tuple[float, float]":
        """Ответ руля, 1/высота глаза на полный руль: прожитый мышцей — её; не прожит — ход в ход: самая крутая дуга, которой
        цепь просит (голова на четверть оборота, `2 / горизонт`), — полный руль; петля мира и мышца поправят. → (ответ, лаг
        звена, с)."""
        g = self._gain("steer")
        if g is not None and g > 0.0:
            return g, self._muscles["steer"].lag
        return 2.0 / self._horizon(hor), float(LAGS[-1])

    def _wheel(self, eye, law, hor) -> "tuple[float, float]":
        """ЦЕЛЬ РУК — колесо к дуге цепи (`_aim`) ответом руля (`_steer_gain`); глаз не смотрел — к базе; пятясь — зеркально;
        руки, не лежащие на руле, тянут впустую — колесо их не слышит. → (цель колеса −1…1, лаг звена, с)."""
        ask = self._aim(eye, law, hor)
        gain, lag = self._steer_gain(hor)
        return (0.0 if ask is None else self._gear() * ask / gain), lag

    def _foot(self, reading, pace: float) -> float:
        """ЦЕЛЬ НОГИ — разница двух волн: открытое по дуге, по которой тело идёт (`open`), против того, чем набегание грозит,
        в мере своего хода (темп `ход / (ход + STILL)`, как у взгляда: стоя набегать нечему), в доле её хода — газ сверх нуля,
        тормоз ниже; глаз не читал — нога отпущена."""
        opened = self._of(reading, "open")
        if opened is None:
            return 0.0
        held, flow = self._held(), self._of(reading, "flow")
        t = max(0.0, self._travel(pace))
        fear = (float(self._danger.of([(_cue(held), _cue(flow))])[0]) * t / (t + STILL)
                if held is not None or flow is not None else 0.0)
        return opened - fear

    def _head_target(self, law, held) -> float:
        """ЦЕЛЬ ГОЛОВЫ — снять напряжение глаза: держимое взглядом (`held`, рад, система головы; None — ничего) делится меж глазом
        и головой так, чтобы напряжение двух пружин было наименьшим (`SHARE`); держать голову повёрнутой — напряжение, оно
        устаёт (`_tire`), и голову в его меру снимает тело (`_aim`) или она уходит к базе; повёрнутую пробой назад голову держит
        взгляд вдоль своего хода, отпускает усталость; за четверть оборота голова уводит тело назад (закон источника). Угол —
        на ходе сустава, не по кругу. → цель головы на теле, рад."""
        neck = float(law["neck"])
        turned = min(1.0, abs(neck) / HEAD_REACH)        # присутствие акта шеи: поворот от покоя
        self._turn = _tire(self._turn, turned, self._dt / float(MOMENT_S))
        return (1.0 - _tiredness(self._turn)) * SHARE * (neck + (float(held[0]) if held is not None else 0.0))

    def _link(self, link: str, now: float, to: float, span: float, lag: "float | None") -> float:
        """ОДИН ЗАКОН ЗВЕНА: тяга — промах в мере своего хода (`span`) ⊕ проба в мере «не приезжаю». Звено-положение (руль,
        нога) идёт за тягой не быстрее `1/(e·τ)` своего лага; звено-скорость (шея) отдаёт тягу — скорость сустава у мира
        (`lag` None). Промах в своём ходе: беглый взгляд голову почти не двигает, долгий — переводит в неё."""
        pull = max(-1.0, min(1.0, (to - now) / span + self._trying(link)))
        if lag is None:
            return pull
        rate = self._dt / (math.e * max(lag, self._dt, 1e-3))
        return max(-1.0, min(1.0, now + max(-rate, min(rate, pull * span))))

    def motor(self, law, dt: float, reading, hor, eye, held, pace: float) -> dict:
        """Команда звеньев тела за шаг такта `dt` → {steer, throttle, neck}, одним законом звена (`_link`): руль — к дуге цепи
        по показанию пути (`reading`) на горизонте `hor` и взгляду `eye`, нога — к разнице волн своего хода (`pace`), шея — к
        доле держимого взглядом (`held`), когда закон её называет; зовёт его лишь дверь тела (`Runtime.thin`) — закон с
        отолитами."""
        self._dt = float(dt)
        if "steer" in law:
            self.steer = float(law["steer"])   # руль — состояние: где колесо стоит (закон источника)
        self._trial(TURNING, self._dt)
        to, lag = self._wheel(eye, law, hor)
        steer = self._link("steer", self.steer, to, 1.0, lag)
        pedal = self._link("throttle", self.pedal, self._foot(reading, pace), 1.0, self._dt)
        # шея не названа законом — тяги нет
        neck = self._link("neck", float(law["neck"]), self._head_target(law, held), HEAD_REACH, None) if "neck" in law else 0.0
        self.steer, self.pedal = steer, pedal
        return {"steer": round(self.steer, 3), "throttle": round(self.pedal, 3), "neck": round(neck, 3)}
