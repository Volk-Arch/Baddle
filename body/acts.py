"""ОРГАН АКТА — один на тело (`docs/acts.ru.md`). Поле несёт продолжение, акт — целевую волну; звено тянет их разницу, совпали
— приезд. Звено у базы даром (руки прямо, нога отпущена, голова прямо на теле, глаз прямо и чуть вниз); держать его в стороне —
напряжение, и оно устаёт. ЦЕПЬ ЗВЕНЬЕВ (Игорь 10-13): следующее звено снимает напряжение предыдущего — голова держит взгляд
вместо глаза, тело идёт туда, куда смотрит голова; взгляд стоит на важном — что держит мысль, где продолжение порвалось, куда
открыт путь (`vision.colliculus`). Нога — та же разница волн: открытое по дуге, по которой иду, против того, чем набегание
грозит, в доле хода самой ноги. Учит только мир: ответ звена на свою тягу — мышца по оси, своей тягой (Held & Hein 1963);
чем набегание грозит —
смысл исхода (`Meaning`, тот же, что у края пути). Не приезжаю — устаю законом мысли, и звенья пробуют весь свой ход; приезд
гасит пробы. Звенья называет закон источника: ТОЛЧОК (`act`) меняет вид под взглядом, ТЯГА (`pull`) ведёт моё туда, куда
смотрит глаз; у тела в мире — руль, педаль, шея (`steer`, `throttle`, `neck`).
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from body.path import NEAR_POINT
from house.laws import BODY_WINDOW_S, FATIGUE_KEEP, HALF_SATURATED, TWO_PI, Meaning, out_of_ordinary, vertex
from house.laws import unit_rows as _unit
from vision.eye import EYE_RANGE_DEG

#: МЫШЦА — прожитый, не объявленный ответ звена на свою тягу: пар до прожитого (мера прожитых статистик тела) · память, с мира ·
#:   лаги ответа, с · «звено тянуло» — от четверти своей единицы (выбрано; мельче — покой)
MIN_LIVED = 30
TAU_S = BODY_WINDOW_S
LAGS = np.arange(0.0, 0.91, 0.06)
PULLED = 0.25

#: свой ход глаза без головы — анатомия; голова держит взгляд, пружиной своего хода до четверти оборота; доля головы в
#:   держимом — наименьшее напряжение двух пружин
EYE_RANGE = math.radians(EYE_RANGE_DEG)
HEAD_REACH = 0.5 * math.pi - EYE_RANGE
SHARE = HEAD_REACH * HEAD_REACH / (EYE_RANGE * EYE_RANGE + HEAD_REACH * HEAD_REACH)
#: тело стоит ниже этого хода, 1/с (ниже — шум хода стоящего)
STILL = HALF_SATURATED * NEAR_POINT
#: чем набегание грозит — набегание в полосе тела и поток сцены в мере самого долгого лага тела (`_cue`)
CUES = ("loom", "flow")
#: врождённый страх — само чтение набегания в мере самого долгого лага (`_cue`): что дойдёт за лаг — наполовину страшно
DANGER_INNATE = (0.0, 1.0, 0.0)
#: звенья тела в мире — их называет закон источника (шея · руль · нога); поворачивающие (шея · руль), упёршись, пробуют свой
#:   ход; нога идёт от поля
BODY_LINKS = ("neck", "steer", "throttle")
TURNING = ("neck", "steer")


def _cue(v) -> float:
    """Чтение страха в мере самого долгого лага тела: `τ·v / (1 + τ·v)`, 0…1 (темп, как ход у взгляда): что дойдёт за лаг —
    половина; дальше насыщается — удар у касания не учит, что набегание не страшно."""
    tv = float(LAGS[-1]) * max(0.0, float(v or 0.0))
    return tv / (1.0 + tv)


def _forget(at, t: float) -> float:
    """Доля прожитого, что остаётся от `at` до `t` (память `TAU_S`); часы назад (другой мир) не забывают и не раздувают."""
    return 1.0 if at is None else math.exp(-max(0.0, float(t) - float(at)) / TAU_S)


def _tire(acc: float, presence: float, moments: float) -> float:
    """Одна усталость акта — закон узлов мысли (`FATIGUE_KEEP` за миг): присутствие 0…1 копится мигами, без него накопленное
    отдыхает. → накопленное, мигов."""
    return acc * FATIGUE_KEEP ** moments + presence * moments


def _tiredness(acc: float) -> float:
    """Усталость 0…1 — доля предела `1 / (1 − FATIGUE_KEEP)` мигов."""
    return min(1.0, acc * (1.0 - FATIGUE_KEEP))


class Muscle:
    """Ответ звена на свою тягу по оси: чувство = g·тяга на лаге τ (нечётен вокруг нуля — руль, тяги глаза); лаг — вершина
    корреляции над mean + σ, g — МНК на нём; пары в суммах с забыванием `TAU_S`, удар пары не даёт. Чувство — вектор: звено
    учит свой столбец, звенья — порознь («мышца — по оси»)."""
    __slots__ = ("_cmd", "_at", "_w", "_wa", "_o", "_oo", "_c", "_cc", "_co", "lag", "_gain")

    def __init__(self, dims: int = 1) -> None:
        self._cmd: deque = deque()                   # (время, тяга) на самый долгий лаг
        self._at = None                              # последняя пара: суммы забывают временем мира
        self._w = self._wa = 0.0                     # вес пар; вес пар тяги (`PULLED`)
        self._o, self._oo = np.zeros(dims), np.zeros(dims)          # чувство, квадрат
        self._c, self._cc = np.zeros(LAGS.size), np.zeros(LAGS.size)   # по лагам — тяга, квадрат
        self._co = np.zeros((LAGS.size, dims))                      # произведение
        self.lag = 0.0                               # τ, с
        self._gain = None                            # g (чувства); None — не прожито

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
        h = np.asarray(self._cmd, dtype=float)
        c = np.interp(t - LAGS, h[:, 0], h[:, 1])        # тяга за каждый лаг до чувства
        a = 0.0 if self._at is None else _forget(self._at, t)
        self._at = t
        self._w = a * self._w + 1.0
        self._wa = a * self._wa + (1.0 if abs(x) >= PULLED else 0.0)
        self._o, self._oo = a * self._o + obs, a * self._oo + obs * obs
        self._c, self._cc = a * self._c + c, a * self._cc + c * c
        self._co = a * self._co + c[:, None] * obs[None, :]
        self._read()

    def _read(self) -> None:
        """Лаг и g из сумм, от `MIN_LIVED` пар тяги (покой в петле дал бы обратный регулятор)."""
        w = self._w
        if w < MIN_LIVED or self._wa < MIN_LIVED:
            return
        vc = self._cc / w - (self._c / w) ** 2
        vo = self._oo / w - (self._o / w) ** 2
        if float(vc[0]) < 1e-6 or not float(vo.max()) >= 1e-6:
            return
        cov = self._co / w - (self._c / w)[:, None] * (self._o / w)[None, :]
        cors = np.sqrt((cov * cov / (np.maximum(vc, 1e-18)[:, None] * np.maximum(vo, 1e-18)[None, :])).sum(axis=1))
        tau, peak, _j = vertex(LAGS, cors)
        if not np.isfinite(peak) or not peak > 0.0 or peak < float(cors.mean()) + float(cors.std()):
            return                                   # пик не выступает — лаг не прожит
        var = float(np.interp(tau, LAGS, self._cc)) / w
        if var <= 1e-9:
            return
        co = np.array([float(np.interp(tau, LAGS, self._co[:, d])) for d in range(self._co.shape[1])])
        self.lag = float(tau)
        self._gain = co / w / var

    def gain(self) -> "np.ndarray | None":
        return self._gain

    def to_dict(self) -> dict:
        return {"cmd": [[float(a), float(b)] for a, b in self._cmd], "at": self._at,
                "sums": {"w": self._w, "wa": self._wa, "o": self._o.tolist(), "oo": self._oo.tolist(),
                         "c": self._c.tolist(), "cc": self._cc.tolist(), "co": self._co.tolist()},
                "lag": float(self.lag), "gain": None if self._gain is None else self._gain.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "Muscle":
        s = d["sums"]
        m = cls(len(s["o"]))
        for a, b in d["cmd"]:
            m._cmd.append((float(a), float(b)))
        m._at = None if d["at"] is None else float(d["at"])
        m._w, m._wa = float(s["w"]), float(s["wa"])
        m._o, m._oo, m._c, m._cc, m._co = (np.asarray(s[k], dtype=float) for k in ("o", "oo", "c", "cc", "co"))
        m.lag = float(d["lag"])
        m._gain = None if d["gain"] is None else np.asarray(d["gain"], dtype=float)
        return m


class Acts:
    """Целевые волны звеньев против продолжения; своего в ядре мысли нет — прожитое: мышцы звеньев, отображения толчков,
    смысл набегания."""

    def __init__(self, rt):
        self.rt = rt
        self._muscles: dict = {}         # звено → мышца
        self._form: dict = {}            # толчок → [Σ x·xᵀ, Σ x·yᵀ, часы пары]: вид ⊕ 1 → вид после ⊕ удар ⊕ сладкое
        self._pulled: tuple = ()         # звенья тяг глаза (тянут моё к взгляду)
        self.where = None                # моя вещь (x, y рад, система головы); None — не видел её хода от тяги
        self._try: dict = {}             # звено → проба, доля диапазона
        self._unarrived = 0.0            # «не приезжаю», мигов
        self._rng = np.random.default_rng(0)
        self._now = None                 # (вид, взгляд) этого мига; None — глаз прыгнул
        self._geo = None                 # мелкие клетки: углы, телесный угол — на устройстве взгляда
        # тело в мире — тонкий такт
        self._t = 0.0                    # часы тела — сумма тонких тиков, с
        self._dt = 0.0                   # шаг тонкого тика, с — быстрее ни одна петля тела не замыкается
        self.steer = 0.0                 # руль
        self.pedal = 0.0                 # педаль (газ +, тормоз −)
        self.neck = 0.0                  # тяга шеи −1…1 (вправо +)
        self._ask = None                 # дуга тела туда, куда смотрит голова, 1/высота глаза; None — глаз не смотрел
        self._head = 0.0                 # голова на теле этого такта, рад (проприоцепция шеи)
        self._turn = 0.0                 # усталость поворота головы, мигов
        self._tail: deque = deque()      # (часы, набегание, идёт ли) за самый долгий лаг
        self._cues: list = []            # (часы, набегание, поток, срок) своего хода своими ногами — ждут исхода
        # чем набегание грозит — условный ответ (McCormick & Thompson 1984); врождённо — само набегание в мере самого долгого
        #   лага тела: что дойдёт за лаг — наполовину страшно (Schiff 1962; Lee 1976); тихий ход его не стирает
        self._danger = Meaning(CUES, innate=DANGER_INNATE)

    # ── переживает сон: процедурная память, как мышцы ──
    def to_dict(self) -> dict:
        return {"form": {k: [f[0].tolist(), f[1].tolist()] for k, f in self._form.items()},
                "muscles": {k: m.to_dict() for k, m in self._muscles.items()},
                "danger": self._danger.to_dict(), "t": float(self._t)}

    def from_dict(self, d: dict) -> None:
        """Суммы толчков держатся до первой новой пары: часов пар нет (мир сна не пережил), и она их забывает целиком."""
        self._form = {k: [np.asarray(f[0], dtype=float), np.asarray(f[1], dtype=float), None] for k, f in d["form"].items()}
        self._muscles = {k: Muscle.from_dict(m) for k, m in d["muscles"].items()}
        self._danger.restore(d["danger"])
        self._t = float(d["t"])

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
            self._try[k] = a * (self._try[k] if k in self._try else 0.0) + math.sqrt(1.0 - a * a) * float(zk)

    def _trying(self, link: str) -> float:
        """Проба звена в мере усталости «не приезжаю» (закон усталости мысли)."""
        return _tiredness(self._unarrived) * (self._try[link] if link in self._try else 0.0)

    def _not_arriving(self, going: float, dt: float) -> None:
        """Тело приезжает, идя: стою — не приезжаю (закон усталости), иду — приезд гасит пробы в меру хода (`going` 0…1)."""
        self._unarrived = (1.0 - going) * _tire(self._unarrived, 1.0 - going, dt / float(self.rt.MOMENT_S))

    # ── вид под взглядом ──
    def _what(self, sight, loci) -> "np.ndarray | None":
        """Вид у мест `loci` ((k, 2), рад, система головы): энергия ориентаций мелких клеток в фовее от места по телесному
        углу ⊕ цвет — не зависит от места на сетчатке. → (k, ориентации + 2); None — мелких клеток нет."""
        import torch
        from vision.eye import cell_dirs, default_eye, parvo_eye
        if sight.fine is None:
            return None
        z = sight.fine.z
        dev = z.device
        geo = self._geo
        if geo is None or geo[0] is not dev:
            pe = parvo_eye()
            ecc = np.asarray(pe.ecc_of(), dtype=float)
            al = np.asarray(pe._alpha, dtype=float)
            area = (ecc * np.diff(np.asarray(pe._ang[1], dtype=float)) * (TWO_PI / al.size))[:, None] * np.ones((1, al.size))
            cx, cy = cell_dirs(ecc, al)
            geo = self._geo = (dev, *(torch.as_tensor(a.ravel(), device=dev, dtype=torch.float32) for a in (cx, cy, area)))
        _d, cx, cy, area = geo
        L = torch.as_tensor(np.asarray(loci, dtype=float).reshape(-1, 2), device=dev, dtype=torch.float32)
        g = (float(sight.gaze[0]), float(sight.gaze[1]))
        near = torch.hypot(cx[None] + g[0] - L[:, :1], cy[None] + g[1] - L[:, 1:]) <= float(default_eye().thf)
        w = area[None] * near                                                        # (k, клетки)
        e = w @ (z.abs() ** 2).reshape(-1, z.shape[2]).float()                       # (k, ориентации)
        tot = torch.clamp(w.sum(dim=1, keepdim=True), min=1e-12)
        h = sight.fine.hue
        col = (torch.zeros((L.shape[0], 2), device=dev) if h is None else
               torch.stack([w @ h.real.reshape(-1).float(), w @ h.imag.reshape(-1).float()], dim=1) / tot)
        return np.concatenate([_unit(e.double().cpu().numpy()), col.double().cpu().numpy()], axis=1)

    # ── миг глаза: толчки и тяги закона источника ──
    def moment(self, m, law: "dict | None", dt: float) -> None:
        """Миг глаза по закону источника: `act` — толчки, `pull` — тяги, `blow` · `sweet` — исходы мира. Пара толчка — вид до
        (прошлый миг, то же место) → вид после ⊕ исходы. Без звеньев органу жить нечем."""
        from vision.eye import default_eye
        if law is None or not ("act" in law or "pull" in law):
            self._now = None
            return
        sight = m["look"]["sight"]
        g = (float(sight.gaze[0]), float(sight.gaze[1]))
        quiet = bool(m["world"]["suppressed"])
        c = None if quiet else self._what(sight, [g])
        prev, self._now = self._now, (None if c is None else (c[0], g))
        blow = float(law["blow"]) if "blow" in law else 0.0
        sweet = float(law["sweet"]) if "sweet" in law else 0.0
        t = float(self.rt.head.when)
        if ("act" in law and prev is not None and self._now is not None
                and np.hypot(g[0] - prev[1][0], g[1] - prev[1][1]) <= float(default_eye().thf)):
            x = np.concatenate([prev[0], [1.0]])
            y = np.concatenate([self._now[0], [blow, sweet]])
            for k, v in law["act"].items():
                if float(v) != 0.0:
                    f = self._form.setdefault(k, [np.zeros((x.size, x.size)), np.zeros((x.size, y.size)), None])
                    a = 0.0 if f[2] is None else _forget(f[2], t)
                    f[0], f[1], f[2] = a * f[0] + np.outer(x, x), a * f[1] + np.outer(x, y), t
        if "pull" in law and dt > 0.0:
            self._trial(law["pull"], dt)
            # приезд — сладкое мира — гасит пробы
            self._unarrived = 0.0 if sweet > 0.0 else _tire(self._unarrived, 1.0, dt / float(self.rt.MOMENT_S))
            if not quiet:
                self._feel(sight, law["pull"], blow > 0.0, dt, t)

    def dof(self) -> "tuple | None":
        """→ (звенья тяг, G (ход × звенья): ход держимого, рад/с на единицу тяги) или None, пока мышца хоть одного звена не
        прожита."""
        names = self._pulled
        gs = [self._muscles[k].gain() if k in self._muscles else None for k in names]
        if not names or any(g is None for g in gs):
            return None
        return names, np.stack(gs, axis=1)

    def _seen_moving(self, sight, dt: float) -> tuple:
        """Два свидетеля хода, рад/с (реафферентация, фон Хольст): держимое (`slip`) и поле — средний ход клеток со сдвигом
        меньше σ кольца (однозначность несущей), чьё необъяснённое из ряда вон. → (держимое, поле, клетки (dx, dy, w, x, y)
        или None)."""
        fld = self.rt.vision.field()
        held = np.asarray(fld.slip, dtype=float) / dt
        mv = fld.moved(sight)
        if mv is None:
            return held, np.zeros(2), None
        dx, dy, w, cx, cy = mv
        w = w * (np.hypot(dx, dy) < np.asarray(fld._sig, dtype=float)[:, None])
        v = w[w > 0.0]
        if v.size == 0:
            return held, np.zeros(2), None
        w = np.where(w > out_of_ordinary(v), w, 0.0)
        tot = float(w.sum())
        if not tot > 0.0:
            return held, np.zeros(2), None
        return held, np.array([(dx * w).sum(), (dy * w).sum()]) / tot / dt, (dx, dy, w, cx, cy)

    def _feel(self, sight, pull: dict, pain: bool, dt: float, t: float) -> None:
        """Мои тяги → ход того, что движется: мышца звена — своей тягой (удар пары не даёт). Мою вещь везёт копия команды, на
        место ставит свидетель, согласный с ожидаемым: держимое — у взгляда, поле — где его клетки."""
        held, side, cells = self._seen_moving(sight, dt)
        nh, ns = float(np.hypot(*held)), float(np.hypot(*side))
        f = (nh * held + ns * side) / (nh + ns) if nh + ns > 0.0 else held       # говорит тот, кто видит ход
        self._pulled = names = tuple(sorted(pull))
        x = np.array([float(pull[k]) for k in names])
        for k, xk in zip(names, x):
            self._muscle(k, f.size).feel(xk, f, t, pain)
        lived = self.dof()
        if lived is None:
            return
        e = lived[1] @ x                                                         # ожидаемый ход моей вещи
        if self.where is not None:
            self.where = (self.where[0] + float(e[0]) * dt, self.where[1] + float(e[1]) * dt)
        e2 = float(e @ e)
        if not e2 > 0.0:
            return
        if float(held @ e) > HALF_SATURATED * e2:
            self.where = (float(sight.gaze[0]), float(sight.gaze[1]))           # держимое движется как моё — оно моё
        elif cells is not None:
            dx, dy, w, cx, cy = cells
            agree = np.clip(dx * e[0] + dy * e[1], 0.0, None) * w * (dx * e[0] + dy * e[1] > HALF_SATURATED * e2 * dt)
            a = float(agree.sum())
            if a > 0.0:
                self.where = (float((agree * cx).sum() / a), float((agree * cy).sum() / a))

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

    def pulls(self, links) -> dict:
        """ОДИН ВЫХОД ОРГАНА → {звено: тяга} всякого звена всякого мира. Звенья тела (руль, нога, шея) — одним законом звена к
        цели цепи (`_body_pulls`); тяга глаза — обратная прямая мышц на промах моего до взгляда за миг ⊕ пробы в мере усталости
        «не приезжаю» (не прожито или моего не видел — одни пробы); толчок — у вида под взглядом, глаз прыгнул — 0."""
        law = self.rt.law
        body = tuple(k for k in links if k in BODY_LINKS)
        out = self._body_pulls(body, law) if body and law is not None else {}
        links = [k for k in links if k not in body]
        g = self.rt.gaze.eye
        names = self._pulled
        lived = self.dof()
        p = None
        if names:
            p = np.array([self._trying(k) for k in names])
            if lived is not None and self.where is not None and g is not None:
                want = np.array([float(g[0]) - self.where[0], float(g[1]) - self.where[1]]) / float(self.rt.MOMENT_S)
                p = p + np.linalg.lstsq(lived[1], want, rcond=None)[0]
            p = np.clip(p, -1.0, 1.0)
        for k in links:
            if k in names:
                out[k] = float(p[names.index(k)])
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
        C = self._what(sight, np.stack([cx.ravel(), cy.ravel()], axis=1))
        if C is None:
            return None
        best = np.max([self._drive(C, k) for k in self._form], axis=0)
        return best.reshape(cx.shape) * np.asarray(sight.seen, dtype=float)

    # ── тело в мире: тонкий такт ──
    def _read(self, key: str) -> "float | None":
        """Чтение пути `key` (`Cone.read`); None — глаз не читал."""
        iw = self.rt.vision.world
        return None if iw is None or iw[key] is None else float(iw[key])

    def looming(self) -> "float | None":
        """Набегание в полосе тела, 1/с; None — глаз не читал."""
        return self._read("loom")

    def _held(self) -> "float | None":
        """Набегание, державшееся самый долгий лаг; None — глаз не читал весь лаг."""
        seen = [r[1] for r in self._tail if r[1] is not None]
        return max(seen) if seen else None

    def _pace(self) -> float:
        """Ход, 1/с (`Body.flow`)."""
        return float(self.rt.body.flow)

    def _standing(self) -> bool:
        return abs(self._pace()) < STILL

    def _gear(self) -> float:
        """Передача — закон источника: голова за четверть оборота смотрит с зада кузова, и мир едет назад на газ (шея этого
        такта, не кадра глаза). Тот же факт держат кадр пути и взгляд. → +1 вперёд, −1 назад."""
        from body.self_motion import looks_back
        return -1.0 if looks_back(self._head) else 1.0

    def _travel(self) -> float:
        """Ход туда, куда смотрю, 1/с: глядя назад и пятясь — плюс."""
        return self._gear() * self._pace()

    def _hor(self) -> float:
        """Горизонт — докуда глаз видит землю (`Cone._reach`), высот глаза; не прожит — даль покоя взгляда."""
        from vision.eye import EYE_REST_DEG
        reach = self.rt.path._reach
        c = reach.center() if reach is not None else None
        return max(NEAR_POINT, float(c)) if c else 1.0 / math.tan(math.radians(EYE_REST_DEG))

    def how_i_go(self) -> list:
        """«Как я еду» для рта: иду ли, куда, открыт ли путь; без отолитов — ответа нет."""
        law = self.rt.law
        if law is None or "g_lat" not in law:
            return []
        t = self._travel()
        out = ["я стою" if self._standing() else ("меня катит не туда, куда смотрю" if t < 0.0
                                                   else ("я еду задом" if self._gear() < 0.0 else "я еду"))]
        opened = self._read("open")
        if opened is not None and opened < HALF_SATURATED:
            out.append("мой путь впереди закрыт")
        return out

    def live_frame(self, crashed: bool, crash_speed: float, law, dt, parvo: bool, below: bool = False) -> None:
        """Чем такт прожит: удар — испуг; исход акта — пути (и в чужих руках) и смыслу набегания (своими ногами); стою —
        не приезжаю; пары звеньев — своей тягой. Тонкая частота: парво-тик не повторяет; без отолитов телом не живёт."""
        if crashed:
            self.rt._appraise_and_apply(min(1.0, float(crash_speed)))   # удар — испуг
        if parvo or not law or "g_lat" not in law:
            return
        self._head = float(law["neck"]) if "neck" in law else 0.0
        self._t += float(dt)
        self._dt, t = float(dt), self._t
        foreign = "foreign" in law and bool(law["foreign"])
        g_lat, g_lon = float(law["g_lat"]), float(law["g_lon"])
        self.rt.vestibular._feel_load(g_lat, g_lon)    # грани читают прожитое ДО тика
        # исход — пути: больно или прошёл; не мой акт — тело стоит весь лаг (удар гасит ход тиком позже) и не тянет вперёд
        #   (касание, к которому толкала своя нога, — мой акт)
        still = self._standing() and not any(r[2] for r in self._tail) and not self.pedal > 0.0
        self.rt.path.outcome(bool(crashed), bool(crashed) and bool(below), still)
        if crashed and not below:
            self.rt.path.touched()                    # упёрлось — там стоит
        loom, flow = self.looming(), self._read("flow")
        self._tail.append((t, loom, not self._standing()))
        while self._tail and self._tail[0][0] < t - float(LAGS[-1]):
            self._tail.popleft()
        # страх — условный ответ (как мигательный): набегание, удержанное за лаг (то же, что читает нога), ждёт своего исхода —
        #   своего времени до касания (не меньше самого долгого лага, не дольше окна события); удар — предвестие, срок прошёл —
        #   «не больно» в той доле, которую не объяснил свой тормоз (как стоящее объясняет боль краю)
        from vision.look import EVENT_WINDOW_S
        held = self._held()
        if bool(crashed) and not foreign and any(r[2] for r in self._tail):
            self._danger.learn([c[1:3] for c in self._cues], True)
            self._cues = []
        elif self._travel() > 0.0 and not foreign and (held is not None or flow is not None):
            wait = min(float(EVENT_WINDOW_S), max(float(LAGS[-1]), 1.0 / held if held and held > 0.0 else 0.0))
            self._cues.append((t, _cue(held), _cue(flow), t + wait))
        gone = [c for c in self._cues if c[3] < t]
        if gone:
            self._cues = [c for c in self._cues if c[3] >= t]
            self._danger.learn([c[1:3] for c in gone], False, 1.0 - max(0.0, -self.pedal))
        if foreign:
            return                                    # пары и неприезд — только своей тягой (Held & Hein 1963)
        self._not_arriving(min(1.0, abs(self._pace()) / STILL), float(dt))
        pace = self._pace()
        if "steer" in law and pace > 0.0:                # пары — хода вперёд
            self._muscle("steer", 1).feel(float(law["steer"]) * pace, float(law["yaw_rate"]), t, bool(crashed))

    def _aim(self) -> "float | None":
        """ЦЕПЬ ЗВЕНЬЕВ: тело — последнее звено за глазом и головой, снимает напряжение головы — идёт дугой, что приводит его
        туда, куда голова смотрит, на горизонте — докуда глаз видит землю (кривизна 2·sin φ / D; фокус расширения пути стоит на
        той же дали, и петля «дуга → взгляд → голова → дуга» не раскачивает себя); без шеи тело снимает напряжение глаза.
        Взгляд, которого голова не взяла, тело не ведёт; наклон взгляда дали не меняет. → кривизна, 1/высота глаза; None —
        глаз не смотрел."""
        eye = self.rt.gaze.eye
        if eye is None:
            return None
        base = math.pi if self._gear() < 0.0 else 0.0    # пятясь, тело идёт туда, куда смотрит его зад
        law = self.rt.law
        held = self._head if law is not None and "neck" in law else self._head + float(eye[0])
        return 2.0 * math.sin(math.remainder(held - base, TWO_PI)) / self._hor()

    def arc(self) -> float:
        """Дуга, по которой тело идёт, 1/высота глаза: идя вперёд — как её чувствуют каналы и отолиты (`Body.arc`); стоя или
        пятясь — копия команды руля (руль × ответ руля, `_steer_gain`; пятясь — зеркально)."""
        if self._gear() > 0.0:
            felt = self.rt.body.arc(float(self.rt.MOMENT_S))
            if felt is not None:
                return felt
        return self._gear() * self.steer * self._steer_gain()[0]

    def _steer_gain(self) -> "tuple[float, float]":
        """Ответ руля, 1/высота глаза на полный руль: прожитый мышцей — её; не прожит — ход в ход: самая крутая дуга, которой
        цепь просит (голова на четверть оборота, `2 / горизонт`), — полный руль; петля мира и мышца поправят. → (ответ, лаг
        звена, с)."""
        g = self._gain("steer")
        if g is not None and g > 0.0:
            return g, self._muscles["steer"].lag
        return 2.0 / self._hor(), float(LAGS[-1])

    def _wheel(self, law) -> "tuple[float, float]":
        """ЦЕЛЬ РУК — колесо к дуге цепи (`_aim`) ответом руля (`_steer_gain`); глаз не смотрел — к базе; пятясь — зеркально;
        в чужих руках — держат они. → (цель колеса −1…1, лаг звена, с)."""
        self._ask = self._aim()                       # тело хочет дугу и тогда, когда руль держат другие
        gain, lag = self._steer_gain()
        if "foreign" in law and bool(law["foreign"]):
            return self.steer, lag
        return (0.0 if self._ask is None else self._gear() * self._ask / gain), lag

    def _foot(self) -> float:
        """ЦЕЛЬ НОГИ — разница двух волн: открытое по дуге, по которой тело идёт (`open`), против того, чем набегание грозит,
        в мере своего хода (темп `ход / (ход + STILL)`, как у взгляда: стоя набегать нечему), в доле её хода — газ сверх нуля,
        тормоз ниже; глаз не читал — нога отпущена."""
        opened = self._read("open")
        if opened is None:
            return 0.0
        held, flow = self._held(), self._read("flow")
        t = max(0.0, self._travel())
        fear = (float(self._danger.of([(_cue(held), _cue(flow))])[0]) * t / (t + STILL)
                if held is not None or flow is not None else 0.0)
        return opened - fear

    def _head_target(self, law) -> float:
        """ЦЕЛЬ ГОЛОВЫ — снять напряжение глаза: держимое взглядом делится меж глазом и головой так, чтобы напряжение двух
        пружин было наименьшим (`SHARE`); держать голову повёрнутой — напряжение, оно устаёт (`_tire`), и голову в его меру
        снимает тело (`_aim`) или она уходит к базе; повёрнутую пробой назад голову держит взгляд вдоль своего хода, отпускает
        усталость; за четверть оборота голова уводит тело назад (закон источника). Угол — на ходе сустава, не по кругу.
        → цель головы на теле, рад."""
        neck = float(law["neck"])
        turned = min(1.0, abs(neck) / HEAD_REACH)        # присутствие акта шеи: поворот от покоя
        self._turn = _tire(self._turn, turned, self._dt / float(self.rt.MOMENT_S))
        d0 = self.rt.gaze.hold["dir"]
        return (1.0 - _tiredness(self._turn)) * SHARE * (neck + (float(d0[0]) if d0 is not None else 0.0))

    def _link(self, link: str, now: float, to: float, span: float, lag: "float | None") -> float:
        """ОДИН ЗАКОН ЗВЕНА: тяга — промах в мере своего хода (`span`) ⊕ проба в мере «не приезжаю». Звено-положение (руль,
        нога) идёт за тягой не быстрее `1/(e·τ)` своего лага; звено-скорость (шея) отдаёт тягу — скорость сустава у мира
        (`lag` None). Промах в своём ходе: беглый взгляд голову почти не двигает, долгий — переводит в неё."""
        pull = max(-1.0, min(1.0, (to - now) / span + self._trying(link)))
        if lag is None:
            return pull
        rate = self._dt / (math.e * max(lag, self._dt, 1e-3))
        return max(-1.0, min(1.0, now + max(-rate, min(rate, pull * span))))

    def _body_pulls(self, links, law) -> dict:
        """Звенья тела в мире (закон источника называет их): руль — к дуге цепи, нога — к разнице волн, шея — к доле взгляда;
        все — одним законом звена (`_link`)."""
        out = {}
        if "steer" in links:
            to, lag = self._wheel(law)
            out["steer"] = self._link("steer", self.steer, to, 1.0, lag)
        if "throttle" in links:
            out["throttle"] = self._link("throttle", self.pedal, self._foot(), 1.0, self._dt)
        if "neck" in links:
            out["neck"] = self._link("neck", float(law["neck"]), self._head_target(law), HEAD_REACH, None)
        return out

    def motor(self, trace, law) -> None:
        """Команда звеньев тела (`pulls`) в `trace["motor"]`: руль, педаль, шея; `why`: free — глаз читает · blind — нет ·
        no_body — тела нет; `field` — путь, как его прочли звенья."""
        self.rt.path.thin()                    # путь такта — и с закрытыми глазами
        if law is None:
            self.steer = self.pedal = self.neck = 0.0
            trace["motor"] = {"steer": 0.0, "throttle": 0.0, "why": "no_body", "field": None, "neck": 0.0}
            return
        if "steer" in law:
            self.steer = float(law["steer"])   # руль — состояние: где колесо стоит (закон источника)
        self._trial(TURNING, self._dt)
        p = self.pulls(("steer", "throttle") + (("neck",) if "neck" in law else ()))
        self.steer, self.pedal = p["steer"], p["throttle"]
        self.neck = p["neck"] if "neck" in p else 0.0
        gas, brake = max(0.0, self.pedal), max(0.0, -self.pedal)
        iw = self.rt.vision.world

        def r(key, nd):
            return None if iw is None or iw[key] is None else round(float(iw[key]), nd)
        trace["motor"] = {"steer": round(self.steer, 3), "throttle": round(self.pedal, 3),
                          "why": "blind" if self.looming() is None else "free",
                          # набегание 1/с, курс рад, дуга 1/высота глаза, газ, тормоз, открыто
                          "field": (None if iw is None else (r("loom", 3), r("way", 4),
                                                             None if self._ask is None else round(self._ask, 4),
                                                             round(gas, 2), round(brake, 2), r("open", 2))),
                          "neck": round(self.neck, 3)}
