"""ОРГАН АКТА — один на тело (`docs/acts.ru.md`). Поле несёт продолжение, акт — целевую волну; звено тянет их разницу, совпали
— приезд. Звено у базы даром (руки прямо, нога отпущена, голова прямо на теле, глаз прямо и чуть вниз); повёрнутую голову
держать — напряжение, и оно устаёт (`_tire`); руки и нога держат цель цепи без усталости (цель, устающая сама, устала бы и
нужной — `planning/rejected.md`). ЦЕПЬ ЗВЕНЬЕВ (Игорь 10-13): следующее звено снимает напряжение предыдущего — голова держит
взгляд вместо глаза, тело идёт туда, куда смотрит голова; взгляд стоит на важном — что держит мысль, где продолжение
порвалось, куда открыт путь (`vision.colliculus`). Нога — та же разница волн: открытое по дуге, по которой иду, против того,
чем набегание грозит, в доле хода самой ноги. Звено — ПРУЖИНА со своим лагом (λ-модель, Feldman 1986). Учит только мир:
ответ звеньев — мышца их ЧУВСТВА, своими тягами (микрозона мозжечка; Held & Hein 1963); чем набегание грозит — смысл исхода
своего акта (`Meaning`, тот же, что у края пути, следом пригодности; руки не свои — `hands` — не учат). Не приезжаю — устаю
законом мысли, и звенья пробуют весь свой ход; приезд гасит пробы. Звенья называет закон источника: ТОЛЧОК (`act`) меняет вид
под взглядом, ТЯГА (`pull`) ведёт моё туда, куда смотрит глаз; у тела в мире — руль, педаль, шея (`steer`, `throttle`,
`neck`); передача — ключ мира (`gear`), множитель, не выбор носителя.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np
from scipy.linalg import block_diag

from body.path import NEAR_POINT, Eligible
from body.self_motion import HEAD_REACH, SHARE, gear, hands, lives
from house.laws import FATIGUE_KEEP, HALF_SATURATED, MOMENT_S, Meaning, forget
from vision.eye import EYE_REST_DEG, view_at

#: МЫШЦА: задержки зернистого базиса, с (самая долгая — самый долгий лаг тела) · врождённое «соседние
#:   задержки звена отвечают одинаково» — одно наблюдение на пару соседей (постоянной тяги и уровня чувства не держит)
LAGS = np.arange(0.0, 0.91, 0.06)
ALIKE = np.diff(np.eye(LAGS.size), axis=0).T @ np.diff(np.eye(LAGS.size), axis=0)
#: ВРОЖДЁННЫЙ ОТВЕТ ЧУВСТВА на постоянную тягу звена — одно наблюдение (Körding & Wolpert 2004): руль — «ход в ход», полный
#:   руль — самая крутая дуга цепи (голова на четверть оборота, `2·sin φ / D`) на дали покоя взгляда, 1/высота глаза; ход
#:   того, что движется, — неизвестен (мир называет звенья, не их стороны): ноль
INNATE = {"moved": 0.0, "yaw_rate": 2.0 * math.tan(math.radians(EYE_REST_DEG))}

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


def _tire(acc: float, presence: float, moments: float) -> float:
    """Одна усталость акта — закон узлов мысли (`FATIGUE_KEEP` за миг): присутствие 0…1 копится мигами, без него накопленное
    отдыхает. → накопленное, мигов."""
    return acc * FATIGUE_KEEP ** moments + presence * moments


def _tiredness(acc: float) -> float:
    """Усталость 0…1 — доля предела `1 / (1 − FATIGUE_KEEP)` мигов."""
    return min(1.0, acc * (1.0 - FATIGUE_KEEP))


class Muscle:
    """Ответы звеньев на свои тяги в ОДНОМ чувстве — АДАПТИВНЫЙ ФИЛЬТР мозжечка (Fujita 1982; Dean & Porrill 2010): клетка
    Пуркинье учится ошибкой одного чувства (лазающее волокно) по копиям ВСЕХ тяг, что до неё доходят (параллельные волокна;
    Porrill & Dean 2007): чувство = W·c, c — тяги звеньев на `LAGS` ⊕ свободный член, W — наименьшие квадраты с первой пары
    полной линии, забывание — законом тела (`forget`), удар пары не даёт. Врождённое — закон, не прожитое (в суммах его нет): у каждого звена
    `ALIKE` ⊕ ОДНО НАБЛЮДЕНИЕ постоянной тяги с врождённым ответом `innate`, неуверенное на свой размер; вес его тает, пока
    копятся пары (Körding & Wolpert 2004) — ответ определён всегда, без ворот «известно». Усиление звена — сумма весов его
    задержек; лаг — центр положительной части профиля звена вдоль его усиления; дисперсия усиления — остаток чувства (с
    врождённым) × полоса вдоль постоянной тяги звена."""
    __slots__ = ("links", "_g0", "_L0", "_Z0", "_cmd", "_at", "_n", "_A", "_Z", "_YY", "gain", "lag", "var", "noise")

    def __init__(self, links, dims: int, innate: float) -> None:
        self.links = tuple(links)
        k = len(self.links)
        one = np.ones(LAGS.size)
        self._g0 = float(innate)
        self._L0 = block_diag(*[ALIKE + np.outer(one, one)] * k, 0.0)   # врождённое звеньев порознь; свободный член — без него
        self._Z0 = np.zeros((self._L0.shape[0], int(dims)))
        self._Z0[:-1] = self._g0                               # постоянная тяга звена → врождённый ответ, по всем задержкам
        self._cmd: deque = deque()                   # (время, тяги) на самый долгий лаг
        self._at = None                              # последняя пара на часах звеньев; None — пар в этой жизни не было
        self._n = 0.0                                # вес пар
        self._A = np.zeros(self._L0.shape)           # Σ c·cᵀ
        self._Z = np.zeros(self._Z0.shape)           # Σ c·чувствоᵀ
        self._YY = np.zeros((int(dims), int(dims)))  # Σ чувство·чувствоᵀ
        self._read()

    def feel(self, pulls, felt, t: float, pain: bool) -> None:
        """Пара «свои тяги → чувство»: `pulls` — тяги `links` в единице, где ответ линеен (у руля — руль·ход), `t` — часы."""
        x, obs, t = np.ravel(pulls).astype(float), np.ravel(felt).astype(float), float(t)
        if pain or not np.all(np.isfinite(np.r_[x, obs])):
            return
        if self._cmd and not 0.0 <= t - self._cmd[-1][0] <= float(LAGS[-1]):
            self._cmd.clear()                        # через разрыв не интерполируют
        self._cmd.append((t, *x))
        while len(self._cmd) > 1 and self._cmd[1][0] <= t - LAGS[-1]:
            self._cmd.popleft()
        if self._cmd[0][0] > t - LAGS[-1]:
            return                                   # линия не полна: за неё не экстраполируют
        h = np.asarray(self._cmd, dtype=float)
        c = np.append([np.interp(t - LAGS, h[:, 0], p) for p in h[:, 1:].T], 1.0)   # тяги за каждую задержку ⊕ свободный член
        a = forget(self._at, t)
        self._at = t
        self._n = a * self._n + 1.0
        self._A = a * self._A + np.outer(c, c)
        self._Z = a * self._Z + np.outer(c, obs)
        self._YY = a * self._YY + np.outer(obs, obs)
        self._read()

    def _read(self) -> None:
        """Веса, усиления, лаги, шум чувства и дисперсии усилений из сумм и врождённого."""
        k = len(self.links)
        P = np.linalg.pinv(self._L0 + self._A)
        W = P @ (self._Z0 + self._Z)
        taps = W[:-1].reshape(k, LAGS.size, W.shape[1])         # звено × задержка × чувство
        G = taps.sum(axis=1)                                      # ответ звена на постоянную тягу
        on = np.clip(np.einsum("kld,kd->kl", taps, G), 0.0, None)   # профиль звена вдоль усиления, положительная часть
        s = on.sum(axis=1)
        self.gain = G.T                                           # чувство × звенья
        self.lag = np.where(s > 0.0, on @ LAGS / np.where(s > 0.0, s, 1.0), float(LAGS[-1]))
        R = self._YY - self._Z.T @ W - W.T @ self._Z + W.T @ self._A @ W
        self.noise = (np.clip(np.diag(R), 0.0, None) + k * self._g0 ** 2) / (self._n + 1.0)   # одно врождённое — на свой размер
        band = np.einsum("kakb->k", P[:-1, :-1].reshape(k, LAGS.size, k, LAGS.size))   # полоса вдоль постоянной тяги звена
        self.var = band * float(self.noise.sum())

    def toward(self, want) -> np.ndarray:
        """ОБРАТНОЕ ОСТОРОЖНОЕ — тяги звеньев к нужному чувству `want`: каждое звено тянет проекцией нужного на свой ответ,
        в меру своей уверенности (`gᵀ·want / (|g|² + var)`; популяционный вектор звеньев — Georgopoulos 1986; осторожное
        управление — Wittenmark 1995): непрожитое и неизвестное не тянет — одни пробы."""
        G = self.gain
        den = (G * G).sum(axis=0) + self.var
        return np.divide(G.T @ np.asarray(want, dtype=float), den, out=np.zeros(den.shape), where=den > 0.0)

    def to_dict(self, now) -> dict:
        """Через сон мышца несёт звенья, суммы и ВОЗРАСТ своей последней пары на часах звеньев `now` (часы тела: бодрствование
        старит, сон — нет); `now` None — часы, что сна не переживают (кадра мира): возраста нет. Хвост команд — рабочая память:
        через сон не интерполируют; врождённое — закон, не прожитое; усиления и лаги — чтения сумм."""
        return {"links": list(self.links), "age": None if self._at is None or now is None else float(now) - self._at,
                "sums": {"n": self._n, "A": self._A.tolist(), "Z": self._Z.tolist(), "YY": self._YY.tolist()}}

    @classmethod
    def from_dict(cls, d: dict, now, innate: float) -> "Muscle":
        """Мышца из связки: последняя пара — на возрасте `age` от часов звеньев `now`."""
        s = d["sums"]
        m = cls(d["links"], len(s["YY"]), innate)
        m._at = None if d["age"] is None else float(now) - float(d["age"])
        m._n = float(s["n"])
        m._A, m._Z, m._YY = (np.asarray(s[k], dtype=float) for k in ("A", "Z", "YY"))
        m._read()
        return m


class Acts:
    """Целевые волны звеньев против продолжения; своего в ядре мысли нет — прожитое: мышцы чувств, отображения толчков,
    смысл набегания. Входы — снимок мига глаза, закон источника, ход тела, показание пути, горизонт, взгляд: что орган знает
    о мире, ему дано (`house/moment`)."""

    def __init__(self):
        # чувство → мышца, микрозона врождённа: ход того, что движется (по двум осям; тяги глаза называет мир), и поворот тела
        #   (руль — звено тела)
        self._muscles: dict = {"moved": Muscle((), 2, INNATE["moved"]), "yaw_rate": Muscle(("steer",), 1, INNATE["yaw_rate"])}
        self._form: dict = {}            # толчок → W: вид ⊕ 1 → вид после ⊕ удар ⊕ сладкое (чтение сумм `_sums`)
        self._sums: dict = {}            # толчок → [Σ x·xᵀ, Σ x·yᵀ, час последней пары] — достаточные суммы формы
        self.mine = None                 # моё этого мига: доля хода клетки, что объясняет копия (кольца × спицы); None — нет
        self._mine_w = None              # та же карта активностью — объяснённый ход в шуме клетки: вес популяционного вектора
        self._mine_at = None             # внутренняя модель положения своего (рад, голова): обновляется зрением ⊕ копией команды
        self._try: dict = {}             # звено → проба, доля диапазона
        self._unarrived = 0.0            # «не приезжаю», мигов
        self._rng = np.random.default_rng(0)
        self._now = None                 # (вид, взгляд) этого мига; None — глаз прыгнул
        # тело в мире — тонкий такт
        self._dt = 0.0                   # шаг тонкого тика, с — быстрее ни одна петля тела не замыкается
        self.steer = 0.0                 # руль
        self.pedal = 0.0                 # педаль (газ +, тормоз −)
        self._gear = 1.0                 # передача мира этого такта (`gear`)
        self._pace = 0.0                 # ход тела этого такта, 1/с (`Body.flow`)
        self._turn = 0.0                 # усталость поворота головы, мигов
        self._lgmd = 0.0                 # мембрана LGMD: набегание, державшееся самый долгий лаг, 1/с (Gabbiani et al. 2002)
        self.tone = 0.0                  # тонус — страх ⊕ усилие ног этого такта (сердцу)
        # чем набегание грозит — условный ответ (McCormick & Thompson 1984); врождённо — само набегание в мере самого долгого
        #   лага тела: что дойдёт за лаг — наполовину страшно (Schiff 1962; Lee 1976); тихий ход его не стирает; приметы своего
        #   хода ждут исхода следом пригодности
        self._danger = Meaning(CUES, innate=DANGER_INNATE)
        self._omens = Eligible(len(CUES))

    # ── переживает сон: процедурная память, как мышцы ──
    def to_dict(self, clock: float) -> dict:
        """Прожитое через сон на часах тела `clock`: звенья тела живут на них, тяги глаза — на часах кадра мира, которые
        другой мир начинает заново (возраста нет)."""
        return {"form": {k: [S[0].tolist(), S[1].tolist()] for k, S in self._sums.items()},
                "muscles": {k: m.to_dict(clock if set(m.links) & set(BODY_LINKS) else None) for k, m in self._muscles.items()},
                "danger": self._danger.to_dict()}

    def from_dict(self, d: dict, clock: float) -> None:
        """Пары звеньев тела просыпаются на своём возрасте от часов этого тела `clock` (сон возраста не прибавляет,
        бодрствование — да); пары звеньев глаза возраста не несут (часы кадра сна не переживают): первая пара после сна не
        забывает ничего, как `Lived`."""
        self._sums = {k: [np.asarray(xx, dtype=float), np.asarray(xy, dtype=float), None] for k, (xx, xy) in d["form"].items()}
        self._form = {k: self._read_form(S) for k, S in self._sums.items()}
        self._muscles = {k: Muscle.from_dict(m, clock, INNATE[k]) for k, m in d["muscles"].items()}
        self._danger.restore(d["danger"])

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
    def moment(self, m, law, when: float, dt: float, eye) -> dict:
        """Миг глаза (снимок `m`, часы кадра `when`) по закону источника: `act` — толчки, `pull` — тяги, `blow` · `sweet` —
        исходы мира; `eye` — куда смотрит глаз (рад, система головы). Пара толчка — вид до (прошлый миг) → вид после ⊕ исходы,
        в мере, в какой два взгляда — одно место (перекрытие фовей, как у магно: Burr, Morrone & Ross 1994). → тяги звеньев,
        что назвал закон источника (`pulls`); звеньев нет — {}."""
        from vision.eye import default_eye
        self.mine = self._mine_w = None                                  # моё — лишь этого мига
        if not ("act" in law or "pull" in law):
            self._now = None
            return {}
        sight = m["sight"]
        g = (float(sight.gaze[0]), float(sight.gaze[1]))
        quiet = bool(m["saccade"])                                       # копия скачка глаза: вид сменился, пары ждут взгляда
        c = None if quiet else view_at(sight, [g], None, None, (1, 1))      # дело читает поверхность миг — одной частью
        prev, self._now = self._now, (None if c is None else (c[0], g))
        blow = float(law["blow"]) if "blow" in law else 0.0
        sweet = float(law["sweet"]) if "sweet" in law else 0.0
        if "act" in law and dt > 0.0:
            self._trial(law["act"], dt)
            fired = any(float(v) != 0.0 for v in law["act"].values())
            self._unarrived = 0.0 if fired else _tire(self._unarrived, 1.0, dt / float(MOMENT_S))
        if "act" in law and prev is not None and self._now is not None:
            x = np.concatenate([prev[0], [1.0]])
            y = np.concatenate([self._now[0], [blow, sweet]])
            j2 = (g[0] - prev[1][0]) ** 2 + (g[1] - prev[1][1]) ** 2
            same = math.exp(-j2 / (4.0 * float(default_eye().thf) ** 2))
            for k, v in law["act"].items():
                if float(v) != 0.0:
                    self._learn(k, x, y, same, float(when))
        if "pull" in law and dt > 0.0:
            self._trial(law["pull"], dt)
            # приезд — сладкое мира — гасит пробы в свою меру; пока рука видит своё — слепые пробы тоже тают
            self._unarrived = max(0.0, 1.0 - sweet) * _tire(self._unarrived, 1.0, dt / float(MOMENT_S))
            if not quiet:
                self._feel(sight, m["field"], law["pull"], blow > 0.0, dt, float(when))
            self._track_mine(sight, law["pull"], sweet, float(dt))
        return self.pulls([*(law["act"] if "act" in law else ()), *(law["pull"] if "pull" in law else ())], eye)

    def _track_mine(self, sight, pull: dict, sweet: float, dt: float) -> None:
        """Внутренняя модель положения своего (Wolpert, Ghahramani & Jordan 1995): обновляется популяционным вектором
        объяснённого движения `_mine_w`, а в слепые кадры саккады (когда магно погашено) или покоя — предсказывается копией
        команды `gain @ pull * dt`; проецирует пятно своей руки в `mine`, гася ложные саккады на себя."""
        from vision.eye import cell_dirs, default_eye
        cx, cy = cell_dirs(np.asarray(sight.ecc, dtype=float), np.asarray(sight.alpha, dtype=float), sight.gaze)
        k = self._mine_w
        if k is not None and float(k.sum()) > 1.0:
            self._mine_at = np.array([float((k * cx).sum() / k.sum()), float((k * cy).sum() / k.sum())])
            self._unarrived *= 0.0 if sweet > 0.0 else 0.85
        elif self._mine_at is not None:
            mu = self._muscles["moved"]
            if mu.links and all(nm in pull for nm in mu.links):
                x = np.array([float(pull[nm]) for nm in mu.links])
                self._mine_at = self._mine_at + (mu.gain @ x) * dt
        if self._mine_at is not None:
            thf = float(default_eye().thf)
            eff = np.exp(-((cx - self._mine_at[0]) ** 2 + (cy - self._mine_at[1]) ** 2) / (2.0 * (1.8 * thf) ** 2))
            self.mine = eff if self.mine is None else np.maximum(self.mine, eff)

    def _learn(self, k: str, x, y, same: float, t: float) -> None:
        """ОТОБРАЖЕНИЕ ТОЛЧКА — достаточные суммы, тот же ученик, что у мышцы: Kalman — Rescorla–Wagner (Dayan & Kakade 2001;
        Kruschke 2008; Gershman 2015) — ассоциативность есть апостериорная ковариация по каждому направлению вида, а не одна
        скорость на весь вектор: различие «занято / пусто», малое на общем фоне вида, учится наравне с ним. Пара весит долей
        одного места `same`, забывание — законом тела (`forget`)."""
        S = self._sums[k] if k in self._sums else [np.zeros((x.size, x.size)), np.zeros((x.size, y.size)), None]
        a = forget(S[2], t)
        S[0] = a * S[0] + same * np.outer(x, x)
        S[1] = a * S[1] + same * np.outer(x, y)
        S[2] = t
        self._sums[k] = S
        self._form[k] = self._read_form(S)

    @staticmethod
    def _read_form(S) -> np.ndarray:
        """Веса формы из сумм ⊕ врождённое — ОДНО наблюдение «вид остаётся, ни удара, ни сладкого» (Körding & Wolpert 2004):
        его вес тает, пока копятся пары. → W (вид ⊕ 1 → вид после ⊕ удар ⊕ сладкое)."""
        n, m = S[1].shape
        W0 = np.zeros((n, m))
        W0[: n - 1, : n - 1] = np.eye(n - 1)
        return np.linalg.pinv(np.eye(n) + S[0]) @ (W0 + S[1])

    @staticmethod
    def _seen_moving(sight, fld, dt: float) -> tuple:
        """Два свидетеля хода в стоячем поле `fld`, рад/с (реафферентация, фон Хольст): держимое (`slip`, читан в доле магно —
        `InnerEye.magno`) и поле — средний ход клеток со сдвигом меньше σ кольца (однозначность несущей), каждая весом своего
        свидетельства: необъяснённое × свой ход в дисперсиях своего кольца — средний по силе ответа (пэрсьют пулит ход по силе
        сигнала: Lisberger & Ferrera 1997; надёжность — Ernst & Banks 2002), без бара: шумный фон не разбавляет ход вещи. →
        (держимое, поле, их свидетельства хода — квадрат хода в дисперсиях своего чтения, клетки (dx, dy, w) или
        None)."""
        g, slip = float(fld.magno), np.asarray(fld.slip, dtype=float)
        held = slip / (dt * g) if g > 0.0 else np.zeros(2)
        sig = np.asarray(fld.sigma, dtype=float)
        h = float(slip @ slip) / float(sig[0]) ** 2
        mv = fld.moved(sight)
        if mv is None:
            return held, np.zeros(2), h, 0.0, None
        dx, dy, w = mv
        w = w * (np.hypot(dx, dy) < sig[:, None]) * (dx * dx + dy * dy) / (sig * sig)[:, None]
        tot = float(w.sum())
        if not tot > 0.0:
            return held, np.zeros(2), h, 0.0, None
        side = np.array([(dx * w).sum(), (dy * w).sum()]) / tot / dt
        var = float((w * w * (sig * sig)[:, None]).sum()) / tot ** 2 / dt ** 2
        return held, side, h, float(side @ side) / var, (dx, dy, w)

    def _feel(self, sight, fld, pull: dict, pain: bool, dt: float, t: float) -> None:
        """Мои тяги → ход того, что движется: мышца чувства — копиями всех моих тяг (удар пары не даёт). Свидетели хода
        сводятся по своим свидетельствам (говорит тот, кто видит ход сверх своего шума). Копия команды — ожидаемый ход моей
        вещи; моё — клетки поля, чей ход она объясняет (`_explained`)."""
        held, side, wh, ws, cells = self._seen_moving(sight, fld, dt)
        f = (wh * held + ws * side) / (wh + ws) if wh + ws > 0.0 else held
        names = tuple(sorted(pull))
        if self._muscles["moved"].links != names:
            self._muscles["moved"] = Muscle(names, 2, INNATE["moved"])    # другие звенья — другие волокна: врождённая
        m = self._muscles["moved"]
        x = np.array([float(pull[k]) for k in names])
        m.feel(x, f, t, pain)
        if cells is not None:
            self.mine = self._explained(cells, (m.gain @ x) * dt)                 # ожидаемый ход моей вещи за шаг
            sig = np.asarray(fld.sigma, dtype=float)[:, None]
            self._mine_w = self.mine * (cells[0] ** 2 + cells[1] ** 2) / (sig * sig)   # активность, не доля (Georgopoulos)

    @staticmethod
    def _explained(cells, e) -> np.ndarray:
        """МОЁ — доля хода клетки, которую объясняет копия моей команды (`e`, рад за шаг): 1 − |ход − e|²/|ход|², в [0, 1];
        клетка без своего хода (`_seen_moving`) — 0. Копия гасит предсказанный ею разрыв в зове взгляда и ставит руке место
        моего (Sommer & Wurtz 2006; Blakemore, Wolpert & Frith 1998) — без указателя и правил согласия. → (RINGS, SPOKES)."""
        dx, dy, w = cells[0], cells[1], cells[2]
        m2 = dx * dx + dy * dy
        moving = (w > 0.0) & (m2 > 0.0)
        r2 = (dx - float(e[0])) ** 2 + (dy - float(e[1])) ** 2
        return np.where(moving, np.clip(1.0 - r2 / np.where(moving, m2, 1.0), 0.0, 1.0), 0.0)

    # ── две волны ──
    def _drive(self, C: np.ndarray, link: str) -> np.ndarray:
        """Тяга толчка у видов `C` (k, D): цель (вид через выученное отображение) против продолжения (сам вид) — доля вида,
        которую толчок изменит, − удар + сладкое, 0…1; непрожитое звено ждёт пустоты — 1."""
        D = C.shape[1]
        T = (np.concatenate([C, np.ones((C.shape[0], 1))], axis=1) @ self._form[link] if link in self._form
             else np.zeros((C.shape[0], D + 2)))
        n = np.abs(C).sum(axis=1)
        share = np.where(n > 1e-12, np.abs(T[:, :D] - C).sum(axis=1) / np.maximum(n, 1e-12), 0.0)
        return np.clip(share - T[:, D] + T[:, D + 1], 0.0, 1.0)

    def pulls(self, links, eye) -> dict:
        """ТЯГИ ЗВЕНЬЕВ МИГА ГЛАЗА, что назвал закон источника → {звено: тяга}, одним законом звена (`_link`); `eye` — куда
        смотрит глаз (рад, система головы; None — не смотрел): тяга глаза — осторожное обратное мышцы чувства (`Muscle.toward`)
        на промах моего (популяционный вектор `mine` на карте взгляда) до взгляда за миг (моего не видно — к нулю: одни
        пробы; вес клетки — объяснённый копией ход в её шуме, активность, не доля: шумный фон, случайно легший вдоль копии, не
        «мой»); толчок — у вида под взглядом, глаз прыгнул — 0. Звенья тела тянет `motor`."""
        from vision.eye import cell_dirs, default_eye
        m = self._muscles["moved"]
        to = np.zeros(len(m.links))
        at = None
        k = self._mine_w
        if k is not None and eye is not None and float(k.sum()) > 0.0:
            cx, cy = cell_dirs(default_eye().ecc_of(), default_eye().alpha, eye)
            at = (float((k * cx).sum() / k.sum()), float((k * cy).sum() / k.sum()))
        elif self._mine_at is not None:
            at = (float(self._mine_at[0]), float(self._mine_at[1]))
        if at is not None and eye is not None:
            to = m.toward(np.array([float(eye[0]) - at[0], float(eye[1]) - at[1]]) / float(MOMENT_S))
        out = {}
        for k in links:
            if k in m.links:
                out[k] = self._link(k, 0.0, float(to[m.links.index(k)]), 1.0, None)
            elif self._now is None:
                out[k] = 0.0
            else:
                base = float(self._drive(self._now[0][None], k)[0])
                out[k] = max(0.0, min(1.0, base + max(0.0, self._trying(k)))) if base > 0.05 else base
        return out

    def wanted(self, sight) -> "np.ndarray | None":
        """Внимание ради акта → целевая волна на карте взгляда (кольца × спицы), 0…1: что сделали бы толчки, смотри я туда —
        независимые толчки складываются насыщением (1 − Π(1 − тяга)); держит взгляд на цели, пока волны не сойдутся (Neggers &
        Bekkering 2000). None — толчков не было или вида нет."""
        if not self._form or self._now is None:
            return None
        from vision.eye import cell_dirs
        cx, cy = cell_dirs(np.asarray(sight.ecc, dtype=float), np.asarray(sight.alpha, dtype=float), sight.gaze)
        C = view_at(sight, np.stack([cx.ravel(), cy.ravel()], axis=1), None, None, (1, 1))
        rest = np.prod([1.0 - self._drive(C, k) for k in self._form], axis=0)
        return (1.0 - rest).reshape(cx.shape) * np.asarray(sight.seen, dtype=float)

    # ── тело в мире: тонкий такт ──
    @staticmethod
    def _of(reading, key: str) -> "float | None":
        """Чтение пути `key` (`Cone.reading`); None — глаз не читал."""
        return None if reading is None or reading[key] is None else float(reading[key])

    @staticmethod
    def _tempo(pace: float, g: float) -> float:
        """Темп своего хода туда, куда смотрю (передача `g`: глядя назад и пятясь — плюс), 0…1: ход / (ход + `STILL`) — на
        пороге «стоит» половина, дальше насыщается."""
        t = max(0.0, float(g) * float(pace))
        return t / (t + STILL)

    def going(self, law, pace: float) -> "float | None":
        """Идёт ли тело → темп 0…1 (`_tempo`) по передаче этого закона — одно чтение хода, без счётчика газа рядом; без
        отолитов тела нет — None."""
        if not lives(law):
            return None
        return self._tempo(pace, gear(law))

    def live(self, law, dt: float, hurt: bool, reading, pace: float, clock: float) -> float:
        """Чем такт прожит (до каналов этого такта): исход своего акта — смыслу набегания (своими руками, `hands`: учитель
        прячет боль своего акта); стою — не приезжаю; пары звеньев — своей тягой, обоими ходами (ход со знаком — передача
        ответа). `hurt` — удар этого такта; `reading` — показание пути; `pace` — ход, 1/с; `law` — с отолитами; `clock` — часы
        тела до каналов этого такта (`Body.odometry`). Страх — условный ответ: мембрана LGMD держит набегание самый долгий лаг,
        приметы своего хода копятся следом пригодности (`Eligible`); удар — всё, что в следе, «больно»; истаявшее на ходу —
        «не больно» в той доле, которую не объяснил свой тормоз. → темп своего акта, 0…1 — исходу пути (`Cone.outcome`)."""
        self._gear, self._pace = gear(law), float(pace)
        self._dt, t = float(dt), float(clock) + float(dt)
        loom, flow = self._of(reading, "loom"), self._of(reading, "flow")
        self._lgmd += ((0.0 if loom is None else loom) - self._lgmd) * (1.0 - math.exp(-self._dt / float(LAGS[-1])))
        if not hands(law):
            self._omens.clear()
            return 0.0                             # пары, приметы и неприезд — только своей тягой (Held & Hein 1963)
        going = self._tempo(pace, self._gear)
        if hurt:
            self._omens.pain(self._danger, t, 1.0)
        else:
            moments = self._dt / float(MOMENT_S)
            self._omens.lay([(_cue(self._lgmd), _cue(flow))], going * moments)
            self._omens.fade(self._danger, t, moments, going, 1.0 - max(0.0, -self.pedal))
        self._not_arriving(min(1.0, abs(float(pace)) / STILL), self._dt)
        if "steer" in law:
            self._muscles["yaw_rate"].feel(float(law["steer"]) * float(pace), float(law["yaw_rate"]), t, hurt)
        return going

    def _aim(self, eye, law, hor: float) -> "float | None":
        """ЦЕПЬ ЗВЕНЬЕВ: тело — последнее звено за глазом и головой, снимает напряжение головы — идёт дугой, что приводит его
        туда, куда голова смотрит, на горизонте — докуда глаз видит землю (кривизна 2·sin φ / D; передача — множитель: пятясь,
        тело идёт туда, куда смотрит его зад); без шеи тело снимает напряжение глаза. Взгляд, которого голова не взяла, тело не
        ведёт; наклон взгляда дали не меняет. → кривизна, 1/высота глаза; None — глаз не смотрел."""
        if eye is None:
            return None
        held = float(law["neck"]) if "neck" in law else float(eye[0])
        return 2.0 * self._gear * math.sin(held) / float(hor)

    def arc(self, felt) -> float:
        """Дуга, по которой тело идёт, 1/высота глаза, в системе хода: КОПИЯ команды руля (руль × ответ мышцы, передача —
        множитель) и РЕАФФЕРЕНТАЦИЯ — дуга каналов и отолитов (`felt`: дуга кузова и её дисперсия, `Body.arc`; None — не идёт)
        — сводятся по точности (Wolpert, Ghahramani & Jordan 1995): у копии — неуверенность ответа ⊕ остаток чувства в мере
        хода."""
        m = self._muscles["yaw_rate"]
        copy = self._gear * self.steer * float(m.gain[0, 0])
        if felt is None:
            return copy
        kf, vf = self._gear * float(felt[0]), float(felt[1])
        if not vf > 0.0 or self._pace == 0.0:
            return kf
        vc = self.steer ** 2 * float(m.var[0]) + float(m.noise[0]) / self._pace ** 2
        return (kf * vc + copy * vf) / (vf + vc)

    def _wheel(self, eye, law, hor: float) -> "tuple[float, float]":
        """ЦЕЛЬ РУК — колесо к дуге цепи (`_aim`) осторожным обратным мышцы руля (`Muscle.toward`): врождённое «ход в ход»
        тает прожитым; глаз не смотрел — к базе; передача — множитель; руки, не лежащие на руле, тянут впустую — колесо их не
        слышит. → (цель колеса −1…1, лаг звена, с)."""
        m = self._muscles["yaw_rate"]
        ask = self._aim(eye, law, hor)
        return (0.0 if ask is None else self._gear * float(m.toward([ask])[0])), float(m.lag[0])

    def _fear(self, reading, pace: float) -> float:
        """Чем набегание грозит сейчас — смысл примет (мембрана LGMD ⊕ поток сцены) в мере своего темпа: стоя набегать нечему."""
        cues = [(_cue(self._lgmd), _cue(self._of(reading, "flow")))]
        return float(self._danger.of(cues)[0]) * self._tempo(pace, self._gear)

    def _foot(self, reading, fear: float) -> float:
        """ЦЕЛЬ НОГИ — разница двух волн: открытое по дуге, по которой тело идёт (`open`), против того, чем набегание грозит
        (`fear`, `_fear`), в доле её хода — газ сверх нуля, тормоз ниже; глаз не читал — нога отпущена."""
        opened = self._of(reading, "open")
        return 0.0 if opened is None else opened - fear

    def _head_target(self, law, held) -> float:
        """ЦЕЛЬ ГОЛОВЫ — снять напряжение глаза: держимое взглядом (`held`, рад, система головы; None — ничего) делится меж глазом
        и головой так, чтобы напряжение двух пружин было наименьшим (`SHARE`); держать голову повёрнутой — напряжение, оно
        устаёт (`_tire`), и голову в его меру снимает тело (`_aim`) или она уходит к базе; повёрнутую пробой назад голову держит
        взгляд вдоль своего хода, отпускает усталость; за четверть оборота голова уводит тело назад (передача мира). Угол — на
        ходе сустава, не по кругу. → цель головы на теле, рад."""
        neck = float(law["neck"])
        turned = min(1.0, abs(neck) / HEAD_REACH)        # присутствие акта шеи: поворот от покоя
        self._turn = _tire(self._turn, turned, self._dt / float(MOMENT_S))
        return (1.0 - _tiredness(self._turn)) * SHARE * (neck + (float(held[0]) if held is not None else 0.0))

    def _link(self, link: str, now: float, to: float, span: float, lag: "float | None") -> float:
        """ОДИН ЗАКОН ЗВЕНА — ПРУЖИНА (λ-модель, Feldman 1986): тяга ставит равновесие — промах в мере своего хода (`span`) ⊕
        проба в мере «не приезжаю»; звено-положение (руль, нога) идёт к нему со своим лагом (выученным мышцей); звено-скорость
        (шея) отдаёт тягу миру — скорость сустава у мира (`lag` None). Промах в своём ходе: беглый взгляд голову почти не
        двигает, долгий — переводит в неё."""
        pull = max(-1.0, min(1.0, (to - now) / span + self._trying(link)))
        if lag is None:
            return pull
        return max(-1.0, min(1.0, now + pull * span * (1.0 - math.exp(-self._dt / max(lag, self._dt, 1e-3)))))

    def motor(self, law, dt: float, reading, hor: float, eye, held, pace: float) -> dict:
        """Команда звеньев тела за шаг такта `dt` → {steer, throttle, neck}, одним законом звена (`_link`): руль — к дуге цепи
        по показанию пути (`reading`) на горизонте `hor` и взгляду `eye`, нога — к разнице волн своего хода (`pace`), шея — к
        доле держимого взглядом (`held`), когда закон её называет; зовёт его лишь дверь тела (`Runtime.thin`) — закон с
        отолитами. Тонус сердцу — страх ⊕ усилие ноги."""
        self._dt = float(dt)
        if "steer" in law:
            self.steer = float(law["steer"])   # руль — состояние: где колесо стоит (закон источника)
        self._trial(TURNING, self._dt)
        to, lag = self._wheel(eye, law, hor)
        steer = self._link("steer", self.steer, to, 1.0, lag)
        fear = self._fear(reading, pace)
        pedal = self._link("throttle", self.pedal, self._foot(reading, fear), 1.0, self._dt)
        # шея не названа законом — тяги нет
        neck = self._link("neck", float(law["neck"]), self._head_target(law, held), HEAD_REACH, None) if "neck" in law else 0.0
        self.steer, self.pedal, self.tone = steer, pedal, fear + abs(pedal)
        return {"steer": self.steer, "throttle": self.pedal, "neck": neck}
