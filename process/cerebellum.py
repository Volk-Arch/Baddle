"""Мозжечок: чем тело отвечает на свою тягу и с какого набегания оно ещё успевает — прожито своими исходами, без учителя.

Ответ тела на тягу — у мышц (`Muscle`: руки — поворот каналов = g·руль·ход; ноги — толчок отолитов = g·газ + порог мотора),
только своей тягой (Held & Hein 1963). ПОРОГИ ИСХОДА (`Boundary`, один закон): НАБЕГАНИЯ — с какого набегания тело тормозит, и
ПОТОКА СЦЕНЫ — как быстро мир может течь мимо глаза, пока тело идёт (уставка хода: пчела держит ход потоком окружающего —
Srinivasan и др. 1996; в тесноте медленнее, на просторе быстрее). Оба ставит ИСХОД
СВОЕГО акта обоими знаками (Игорь 10-03: «если он плохо затормозит, то ударится»): удар о стоящее после набегания на ходу —
порог ниже тишайшего, что тело видело перед ударом, и ниже того, что тело видело, прежде чем встретило набегание
сверх порога (тормозить надо было раньше); тишайшее сверх порога, державшееся больше половины лага, пережитое без удара (тело тормозило и
успело), — порог выше, до пережитого. Голое тело порога не знает — пока не ударится. Порог — умение своих ног: показ (руль в
чужих руках) его не двигает, как и пар звеньям не даёт (Held & Hein 1963). Ни норм, прожитых за учителем, ни нужного замедления
из геометрии (сняты 10-03: явных учителей быть не должно, у человека таких опций нет).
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
TAU_S = BODY_WINDOW_S                # память мышцы, с мира — минуты тела: пара старее забывается плавно, а не выпадает из окна
LAGS = np.arange(0.0, 0.91, 0.06)    # на каких лагах тело может отвечать тяге, с
#: выбрано: звено ТЯНУЛО — тяга в своей единице (руки: руль·ход, ноги: газ) от четверти; пары мельче — покой, и они отвечают
#:   на то, что тело делает само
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

    def full(self) -> "float | None":
        """Что звено даёт в полную тягу по прожитой прямой — его предел; None, пока ответ не прожит в сторону тяги."""
        g = self._gain
        full = None if g is None or not g > 1e-6 else g + self.bias
        return full if full is not None and full > 0.0 else None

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



class Boundary:
    """ПОРОГ ИСХОДА — один закон на всякое чувство, которым тело тормозит: где оно было, когда ударилось, — уже слишком; где было
    сверх порога и пережило — можно. `value` — порог (None — исход его ещё не ставил: голое тело не боится, пока не ударится)."""

    __slots__ = ("value", "_over")

    def __init__(self) -> None:
        self.value = None
        # (тишайшее сверх порога, что держалось; тишайшее, что тело видело перед тем; когда держалось) — ждёт своего исхода
        self._over = None

    def hurt(self, felt: float) -> None:
        """ПЛОХО ЗАТОРМОЗИЛ — УДАРИЛСЯ: тишайшее, что было перед ударом (`felt`), — уже поздно, и то, что тело видело, прежде чем
        встретило чувство сверх порога (`_over`), — тоже: порог ниже обоих. Ожидание сверх порога ударом кончено."""
        lows = [float(felt)] + ([self._over[1]] if self._over is not None and self._over[1] is not None else [])
        self.value = min(lows) if self.value is None else min([self.value] + lows)
        self._over = None

    def felt(self, held: "float | None", quiet: "float | None", lag: float, hit: bool, t: float) -> None:
        """Чувство этого тика: `held` — тишайшее сверх порога, что держалось больше половины лага на своём ходу (None — не
        держалось), `quiet` — тишайшее за тот же лаг, `hit` — больно сейчас (или руль в чужих руках: не свой акт), `t` — часы тела.
        Удар внутри лага кончает ожидание без награды; державшееся сверх порога тело пережило лаг ответа (`lag`) без удара — порог
        поднимается до пережитого. Без порога пережитое ничему не учит — страх ставит только удар."""
        if hit:
            self._over = None
            return
        if self.value is None:
            return
        if held is not None:
            self._over = ((max(float(held), self._over[0]), self._over[1], t) if self._over is not None
                          else (float(held), quiet, t))
        elif self._over is not None and t - self._over[2] > float(lag):
            self.value, self._over = max(self.value, self._over[0]), None


#: ЧУВСТВА С ПОРОГОМ ИСХОДА: набегание того, что стоит в полосе тела, и поток сцены (как быстро мир течёт мимо глаза), 1/с
BOUNDED = ("loom", "flow")


class Cerebellum:
    __slots__ = ("hands", "feet", "bounds", "_going", "_t")

    def __init__(self) -> None:
        self.hands = Muscle(2)                        # руки: тяга — руль·ход, чувство — поворот каналов (`Wheel.live_frame`)
        self.feet = Muscle(1)                         # ноги: тяга — газ, чувство — продольный толчок отолитов (`Wheel.live_frame`)
        self.bounds = {k: Boundary() for k in BOUNDED}   # пороги, поставленные исходом своего акта
        self._going = Lived(BODY_WINDOW_S)            # свой ход под своим газом, 1/с: ниже него ответ ног газу линеен
        self._t = 0.0                                 # часы органа — сумма dt тонких тиков (`tick`)

    def tick(self, dt: float) -> None:
        """Тонкий тик тела прожит: часы органа идут — до того, как этот тик прочувствован."""
        self._t += float(dt)

    def went(self, pace: float) -> None:
        """Тело идёт своим газом ходом `pace`, 1/с."""
        self._going.add(float(pace), self._t)

    def going(self) -> "float | None":
        """Каким ходом тело само идёт, 1/с — нижний дециль своего хода под своим газом; None, пока не прожит."""
        return self._going.percentile(10)

    def reach(self, eye_h: float) -> "float | None":
        """Как быстро тело само меняет ход, доля высоты глаза в секунду за секунду — полный газ по прожитой прямой ног; None, пока
        ответ не прожит (глазу верится целиком, `Body.see`)."""
        full = self.feet.full()
        return None if full is None or not eye_h > 0.0 else float(full) / float(eye_h)

    # ── связка ──
    def to_dict(self) -> dict:
        return {"hands": self.hands.to_dict(), "feet": self.feet.to_dict(),
                "bounds": {k: b.value for k, b in self.bounds.items()}, "going": self._going.to_list(), "t": float(self._t)}

    @classmethod
    def from_dict(cls, d: dict) -> "Cerebellum":
        c = cls()
        c.hands, c.feet = Muscle.from_dict(d["hands"]), Muscle.from_dict(d["feet"])
        for k in BOUNDED:
            c.bounds[k].value = None if d["bounds"][k] is None else float(d["bounds"][k])
        c._going.restore(d["going"])
        c._t = float(d["t"])
        return c
