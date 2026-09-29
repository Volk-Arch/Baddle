"""Мышца — прожитый ответ тела на СВОЮ тягу (мозжечок): закон один на все звенья, что им живут (руки, ноги).

Сверху мышце приходит не команда, а то, что тело должно почувствовать (у рук — поворот, у ног — толчок), и она тянет так, чтобы
оно сбылось: ① `pull` — тяга = (нужное − порог) / прожитое усиление. ② `feel` — чем тело отвечает на её тягу, ПРОЖИТО, а не
объявлено: всякая безударная пара «своя тяга → прочувствованное» входит в бегущие суммы с забыванием за `TAU_S` секунд мира;
лаг — вершина корреляции по лагам, если она выступает над кривой (mean + σ), усиление — МНК на этом лаге; вид ответа — из
геометрии звена (двух сторон — прямая через ноль; педаль — прямая с порогом мотора). ④ `owe` — долг несбывшегося: тянул, а
тело не ответило, — копится у акта одной стороны, и потребитель отпускает акт (Игорь 09-21: «упёрся — не газуй дальше,
попробуй другое»; у рыбы несбывшийся акт копят астроциты — Mu et al. 2019). Калибрует только своё движение (Held & Hein 1963):
тяга чужих рук — не тяга звена, у мышцы нет её копии. Пока ответ не прожит, прямой нет (`pull` — None): звено ведёт петля мира
(`Wheel`).
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from core.primitives import vertex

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
    __slots__ = ("sides", "_cmd", "_at", "_w", "_wa", "_o", "_oo", "_c", "_cc", "_co", "lag", "_gain", "bias",
                 "debt", "side", "_asked")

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
        self.debt = 0.0                              # ДОЛГ АКТА: что тяга должна была дать телу и не дала, в единице ∫чувства
        self.side = 0.0                              # в какую сторону тянул акт, копящий долг (знак; 0 — ещё ни в какую)
        self._asked: deque = deque()                 # (время, тяга) долга — на длину самого долгого лага: тело отвечает с лагом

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

    def owe(self, pull: float, felt: float, t: float, dt: float) -> float:
        """④ ДОЛГ АКТА — «тяну, а тело не отвечает»: чего тяга лаг назад должна была дать по прожитому усилению и чего тело
        вдоль неё не дочувствовало, копится — односторонне: отвечающее тело отдаёт долг само. Единица — интеграл чувства (у ног
        м/с). Долг принадлежит акту ОДНОЙ стороны: тяга повернула — новый акт, прежний долг не его; пауза (тяга ниже порога
        тела) долг держит; акт, который ничего не просил весь самый долгий лаг, кончился — и долг с ним. Пока усиление не
        прожито в сторону тяги, долга нет: иначе он копился бы от самого ответа тела. Порог — у потребителя."""
        t = float(t)
        if self._asked and not 0.0 <= t - self._asked[-1][0] <= float(LAGS[-1]):
            self._asked.clear()
        self._asked.append((t, float(pull)))
        while len(self._asked) > 1 and self._asked[1][0] <= t - float(LAGS[-1]):
            self._asked.popleft()
        g = self._gain
        if g is not None and g > 0.0:
            h = np.asarray(self._asked, dtype=float)
            if not h[:, 1].any():
                self.debt, self.side = 0.0, 0.0      # акт молчит весь самый долгий лаг — кончился
                return self.debt
            p = float(np.interp(t - self.lag, h[:, 0], h[:, 1]))
            want = g * p + self.bias if p != 0.0 else 0.0
            if want * p <= 0.0:
                return self.debt                     # пауза акта: тело ещё может отвечать — долг ждёт
            side = math.copysign(1.0, want)
            if side != self.side:
                self.debt, self.side = 0.0, side
            self.debt = max(0.0, self.debt + (abs(want) - side * float(felt)) * float(dt))
        return self.debt

    def forgive(self) -> None:
        """Акт удался (или звено в чужих руках) — долга нет."""
        self.debt = 0.0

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
