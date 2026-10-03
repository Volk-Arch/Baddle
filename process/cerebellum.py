"""Мозжечок: чем тело живёт без боли и чем оно отвечает на свою тягу — прожитые статистики без констант.

НОРМЫ — что тело прожило без удара, по имени (`NORMS`), и ПРЕДЕЛ у всех один — девятый дециль прожитого, когда оно было
(`limit`): у предела тело живёт без боли, сверх — «слишком». Нормы — МИРА (09-24, Игорь: «учиться только ошибкой»): проживаются, пока тело везёт
мир (учитель, закон источника `foreign`), своя езда их только читает (`Wheel.live_frame`); а ошибка мира — УДАР — их ужимает
(`hurt`): что тело прожило перед ударом, то и «слишком». Пока прожито меньше MIN_LIVED образцов, норма молчит (None), и читатель
живёт без неё. Ответ тела на тягу — у мышц рук и ног (`process/cerebellum.Muscle`: руки — поворот каналов = g·руль·ход; ноги —
толчок отолитов = g·газ + порог).
"""
from __future__ import annotations

import numpy as np

import math
from collections import deque

from core.primitives import BODY_WINDOW_S, Lived, vertex

# Мышца — прожитый ответ тела на СВОЮ тягу (мозжечок): закон один на все звенья, что им живут (руки, ноги).
#
# Сверху мышце приходит не команда, а то, что тело должно почувствовать (у рук — поворот, у ног — толчок), и она тянет так, чтобы
# оно сбылось: ① `pull` — тяга = (нужное − порог) / прожитое усиление. ② `feel` — чем тело отвечает на её тягу, ПРОЖИТО, а не
# объявлено: всякая безударная пара «своя тяга → прочувствованное» входит в бегущие суммы с забыванием за `TAU_S` секунд мира;
# лаг — вершина корреляции по лагам, если она выступает над кривой (mean + σ), усиление — МНК на этом лаге; вид ответа — из
# геометрии звена (двух сторон — прямая через ноль; педаль — прямая с порогом мотора). Калибрует только своё движение (Held &
# Hein 1963): тяга чужих рук — не тяга звена, у мышцы нет её копии. Пока ответ не прожит, прямой нет (`pull` — None): звено ведёт
# мера самого поля (`Wheel`).
MIN_LIVED = 30                       # пар, прежде чем ответ считается прожитым (та же мера, что у прожитых статистик тела)
TAU_S = 180.0                        # память мышцы, с мира — три минуты: пара старее забывается плавно, а не выпадает из окна
LAGS = np.arange(0.0, 0.91, 0.06)    # на каких лагах тело может отвечать тяге, с
#: выбрано: звено ТЯНУЛО — четверть хода и больше; пары мельче — покой, и они отвечают на то, что тело делает само
PULLED = 0.25


def _forget(at, t: float) -> float:
    """Доля прожитого, что остаётся через время мира от `at` до `t`: память `TAU_S`; часы, пошедшие назад (другой мир),
    не забывают и не раздувают прожитое."""
    return 1.0 if at is None else math.exp(-max(0.0, float(t) - float(at)) / TAU_S)


class Muscle:
    __slots__ = ("sides", "_cmd", "_at", "_w", "_wa", "_o", "_oo", "_c", "_cc", "_co", "lag", "_gain", "bias")

    def __init__(self, sides: int) -> None:
        # ГЕОМЕТРИЯ ЗВЕНА — сколько сторон у его хода: 2 — руль (тяга в обе стороны, ответ нечётен вокруг нуля), 1 — педаль
        #   (ход в одну сторону, мотор толкает выше своего порога)
        self.sides = int(sides)
        self._cmd: deque = deque()                   # (время, тяга) принятых пар — на длину самого долгого лага
        self._at = None                              # время последней принятой пары: суммы забывают временем мира
        # бегущие суммы с забыванием за TAU_S: вес, чувство, его квадрат; по лагам — тяга, её квадрат и произведение
        self._w = self._o = self._oo = 0.0
        self._wa = 0.0                               # вес пар, где звено ТЯНУЛО (`PULLED`): ответ — тягой
        self._c, self._cc, self._co = np.zeros(LAGS.size), np.zeros(LAGS.size), np.zeros(LAGS.size)
        self.lag = 0.0                               # τ: через сколько секунд тело отвечает тяге (прожито, не объявлено)
        self._gain = None                            # g: чувство = g·тяга + b на лаге τ; None, пока не прожито
        self.bias = 0.0                              # b: что тело чувствует при нулевой тяге (у педали — порог мотора)

    def feel(self, pull: float, felt: float, t: float, pain: bool) -> None:
        """Прожитая пара: `pull` — СВОЯ тяга в той единице, в которой ответ линеен (у рук — руль·ход), `felt` — что тело
        почувствовало (у рук — поворот каналов), `t` — часы тела. Удар пары не даёт."""
        x, obs, t = float(pull), float(felt), float(t)
        if pain or x != x:
            return
        if self._cmd and not 0.0 <= t - self._cmd[-1][0] <= float(LAGS[-1]):
            self._cmd.clear()                        # пары шли не подряд или часы пошли назад: через разрыв не интерполируют
        self._cmd.append((t, x))
        while len(self._cmd) > 1 and self._cmd[1][0] <= t - LAGS[-1]:
            self._cmd.popleft()
        h = np.asarray(self._cmd, dtype=float)
        c = np.interp(t - LAGS, h[:, 0], h[:, 1])        # чем тянули за каждый лаг до этого чувства
        a = 0.0 if self._at is None else _forget(self._at, t)
        self._at = t
        self._w = a * self._w + 1.0
        self._wa = a * self._wa + (1.0 if abs(x) >= PULLED else 0.0)
        self._o = a * self._o + obs
        self._oo = a * self._oo + obs * obs
        self._c = a * self._c + c
        self._cc = a * self._cc + c * c
        self._co = a * self._co + c * obs
        self._read()

    def _read(self) -> None:
        """Лаг, усиление и порог из бегущих сумм — корреляция тяги с чувством на каждом лаге. Прожито — когда звено ТЯНУЛО не
        меньше `MIN_LIVED` пар: пары покоя отвечают только на то, что тело делает само, и в замкнутой петле регрессия видела бы
        обратный регулятор. Вид ответа — из геометрии звена: у двух сторон — прямая через ноль, у педали — с порогом (МНК с
        центром): мотор толкает с газа выше −b/g."""
        w = self._w
        if w < MIN_LIVED or self._wa < MIN_LIVED:
            return
        vc = self._cc / w - (self._c / w) ** 2
        vo = self._oo / w - (self._o / w) ** 2
        if float(vc[0]) < 1e-6 or vo < 1e-6:
            return                                   # покой без тяги: опознавать нечего
        cors = (self._co / w - (self._c / w) * (self._o / w)) / np.sqrt(np.maximum(vc, 1e-18) * vo)
        tau, peak, _j = vertex(LAGS, cors)
        if not np.isfinite(peak) or not peak > 0.0 or peak < float(cors.mean()) + float(cors.std()):
            return                                   # пик не выступает над кривой — лаг не прожит
        c_m = float(np.interp(tau, LAGS, self._c)) / w if self.sides == 1 else 0.0
        o_m = self._o / w if self.sides == 1 else 0.0
        var = float(np.interp(tau, LAGS, self._cc)) / w - c_m * c_m
        if var <= 1e-9:
            return
        self.lag = float(tau)
        self._gain = (float(np.interp(tau, LAGS, self._co)) / w - c_m * o_m) / var
        self.bias = o_m - self._gain * c_m

    def gain(self) -> "float | None":
        return self._gain

    def pull(self, wanted: float) -> "float | None":
        """① Тяга под нужное чувство: `(wanted − b) / g` по прожитой прямой. Ответ не прожит — или прожит не в сторону тяги —
        тянуть нечем: None. Без зажима: зажимает выдача."""
        g = self._gain
        if g is None or not g > 1e-6:
            return None
        return (float(wanted) - self.bias) / g

    # ── связка ──
    def to_dict(self) -> dict:
        return {"sides": self.sides, "cmd": [[float(a), float(b)] for a, b in self._cmd], "at": self._at,
                "sums": {"w": self._w, "wa": self._wa, "o": self._o, "oo": self._oo,
                         "c": self._c.tolist(), "cc": self._cc.tolist(), "co": self._co.tolist()},
                "lag": float(self.lag), "gain": self._gain, "bias": float(self.bias)}

    @classmethod
    def from_dict(cls, d: dict) -> "Muscle":
        m = cls(int(d["sides"]))
        for a, b in d["cmd"]:
            m._cmd.append((float(a), float(b)))
        m._at = None if d["at"] is None else float(d["at"])
        s = d["sums"]
        m._w, m._wa, m._o, m._oo = float(s["w"]), float(s["wa"]), float(s["o"]), float(s["oo"])
        m._c, m._cc, m._co = (np.asarray(s[k], dtype=float) for k in ("c", "cc", "co"))
        m.lag, m._gain = float(d["lag"]), (None if d["gain"] is None else float(d["gain"]))
        m.bias = float(d["bias"])
        return m


WINDOW_S = BODY_WINDOW_S   # секунд мира истории — минуты тела (`core.primitives.BODY_WINDOW_S`)

#: НОРМЫ ТЕЛА — что тело прожило без удара, по имени: боковой бросок и продольный толчок отолитов (модуль, м/с²), набегание
#:   стоящего по ходу (1/с), поворот каналов (модуль, рад/с), поток сцены (1/с), настойчивость поля дуг, ход тела под газом (1/с)
NORMS = ("lat", "lon", "loom", "turn", "flow", "pace")


class Cerebellum:
    __slots__ = ("_norms", "_ceil", "hands", "feet", "_t")

    def __init__(self) -> None:
        self._norms = {k: Lived(WINDOW_S, MIN_LIVED) for k in NORMS}
        # где удар сказал «слишком» — тише всего, что тело прожило перед ним; предел не выше этого, даже когда прожитого ниже
        #   не осталось (live13y 09-30: удар о бордюр стёр норму набегания учителя — 12 ненулевых отсчётов из 3595, — предела не
        #   стало, и ноги 90 с не давали ни газа, ни тормоза)
        self._ceil = {k: float("inf") for k in NORMS}
        self.hands = Muscle(2)                        # руки: тяга — руль·ход, чувство — поворот каналов (`Wheel.live_frame`)
        self.feet = Muscle(1)                         # ноги: тяга — газ, чувство — продольный толчок отолитов (`Wheel._feel_feet`)
        self._t = 0.0                                   # часы органа — сумма dt тонких тиков (`tick`)

    def tick(self, dt: float) -> None:
        """Тонкий тик тела прожит: часы органа идут — до того, как этот тик прочувствован."""
        self._t += float(dt)

    def live(self, name: str, x: float, crashed: bool) -> None:
        """Норма `name` (`NORMS`) прожила величину `x` — без удара: удар — боль, а не норма; nan — не прожито."""
        if not crashed and x == x:
            self._norms[name].add(float(x), self._t)

    def hurt(self, tail: dict) -> None:
        """УДАР УЧИТ: `tail` — {норма: чем тело её прожило перед ударом, тише всего за то время, на которое оно ещё могло
        ответить}; всё прожитое не тише этого уходит из нормы — так было «слишком», и предел ужимается (как заряд значимого
        момента у мысли: удар метит хвост, а не сам миг)."""
        for name, x in tail.items():
            self._norms[name].forget_above(float(x))
            self._ceil[name] = min(self._ceil[name], float(x))

    def limit(self, name: str) -> "float | None":
        """ПРЕДЕЛ НОРМЫ — девятый дециль прожитого, КОГДА ОНО БЫЛО (ноль — чувства не было: у набегания того, что стоит в полосе
        самого тела, так почти каждый шаг — учитель в потоке машин прожил его 12 тиков из 3600, 09-29): у предела тело живёт без
        боли, сверх — «слишком» (ноги отпускают газ, поле настаивает в меру предела); None, пока норма не прожита MIN_LIVED тиков
        или чувства не было ни разу."""
        v = self._norms[name].values()
        if v.size < MIN_LIVED:
            return None
        v = v[v > 0.0]
        ceil = self._ceil[name]
        if not v.size:
            return ceil if np.isfinite(ceil) else None
        return min(float(np.percentile(v, 90)), ceil)

    def own_pace(self) -> "float | None":
        """Каким ходом тело «едет», 1/с — нижний дециль прожитого хода под газом: идёт своим ходом — не ниже; None, пока не
        прожито."""
        return self._norms["pace"].percentile(10)

    def load_excess(self, axis: str, raw: float) -> float:
        """Избыток нагрузки `raw` над типичной прожитой по оси (`lat` · `lon`) ∈ [0, 1] — дискомфорт этой грани
        (`Vestibular`); 0, пока нагрузка не прожита: тела, которого не чувствовал, не бывает «слишком»."""
        c = self._norms[axis].center()
        if c is None:
            return 0.0
        return float(min(1.0, max(0.0, (float(raw) - c) / max(c, 1e-6))))

    def load_lived(self) -> bool:
        """Прожита ли нагрузка хоть по одной оси — есть ли у тела с чем сравнивать."""
        return self._norms["lat"].lived or self._norms["lon"].lived

    # ── связка ──
    def to_dict(self) -> dict:
        return {**{k: self._norms[k].to_list() for k in NORMS}, "ceil": {k: self._ceil[k] for k in NORMS},
                "hands": self.hands.to_dict(), "feet": self.feet.to_dict(), "t": float(self._t)}

    @classmethod
    def from_dict(cls, d: dict) -> "Cerebellum":
        c = cls()
        for k in NORMS:
            c._norms[k].restore(d[k])
        if "ceil" in d:                                # связка старше 09-30 потолков не несёт — ударов не было
            c._ceil.update({k: float(d["ceil"][k]) for k in NORMS})
        c.hands, c.feet = Muscle.from_dict(d["hands"]), Muscle.from_dict(d["feet"])
        c._t = float(d["t"])
        return c
