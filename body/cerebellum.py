"""Мозжечок: прожито своими исходами, без учителя. Ответ тела на тягу — у мышц (`Muscle`: руки — поворот каналов = g·руль·ход,
ноги — толчок отолитов = g·газ + порог мотора), только своей тягой (Held & Hein 1963). СТРАХ — условный ответ (мигательный
рефлекс, McCormick & Thompson 1984): набегание и поток своего хода ждут исхода самый долгий лаг — удар: предвестие боли, нет:
прошло; Рескорла–Вагнер обоими знаками, вес — удивление (Pearce & Hall 1980); закон и врождённое «не знаю» (½) — как у смысла
края (`Cone.outcome`). Показ страху не учит.
"""
from __future__ import annotations

import numpy as np

import math
from collections import deque

from house.laws import BODY_WINDOW_S, HALF_SATURATED, Lived, vertex

# Мышца — прожитый, не объявленный ответ на свою тягу; сверху — что тело должно почувствовать: `pull` = (нужное − b) / g;
# `feel` — безударные пары в суммах с забыванием `TAU_S`; лаг — вершина корреляции над mean + σ, g — МНК на нём; вид ответа —
# из геометрии звена (`sides`). Не прожито — `pull` None, звено ведёт поле (`Wheel`).
MIN_LIVED = 30                       # пар до прожитого ответа — мера прожитых статистик тела
TAU_S = BODY_WINDOW_S                # память мышцы, с мира — минуты тела; забывание плавное
LAGS = np.arange(0.0, 0.91, 0.06)    # лаги ответа, с
PULLED = 0.25                        # выбрано: звено тянуло — от четверти своей единицы; мельче — покой


def _forget(at, t: float) -> float:
    """Доля прожитого, что остаётся от `at` до `t` (память `TAU_S`); часы назад (другой мир) не забывают и не раздувают."""
    return 1.0 if at is None else math.exp(-max(0.0, float(t) - float(at)) / TAU_S)


class Muscle:
    __slots__ = ("sides", "_cmd", "_at", "_w", "_wa", "_o", "_oo", "_c", "_cc", "_co", "lag", "_gain", "bias")

    def __init__(self, sides: int) -> None:
        self.sides = int(sides)                      # 2 — руль (нечётен вокруг нуля), 1 — педаль (порог мотора)
        self._cmd: deque = deque()                   # (время, тяга) на самый долгий лаг
        self._at = None                              # последняя пара: суммы забывают временем мира
        # суммы: вес, чувство, квадрат; по лагам — тяга, квадрат, произведение
        self._w = self._o = self._oo = 0.0
        self._wa = 0.0                               # вес пар тяги (`PULLED`)
        self._c, self._cc, self._co = np.zeros(LAGS.size), np.zeros(LAGS.size), np.zeros(LAGS.size)
        self.lag = 0.0                               # τ, с
        self._gain = None                            # g: чувство = g·тяга + b на лаге τ; None — не прожито
        self.bias = 0.0                              # b — чувство при нулевой тяге (у педали — порог мотора)

    def feel(self, pull: float, felt: float, t: float, pain: bool) -> None:
        """Пара «своя тяга → чувство»: `pull` — в единице, где ответ линеен (у рук — руль·ход), `t` — часы тела; удар пары
        не даёт."""
        x, obs, t = float(pull), float(felt), float(t)
        if pain or x != x:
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
        self._o = a * self._o + obs
        self._oo = a * self._oo + obs * obs
        self._c = a * self._c + c
        self._cc = a * self._cc + c * c
        self._co = a * self._co + c * obs
        self._read()

    def _read(self) -> None:
        """Лаг, g и b из сумм, от `MIN_LIVED` пар тяги (покой в петле дал бы обратный регулятор); педаль — МНК с центром."""
        w = self._w
        if w < MIN_LIVED or self._wa < MIN_LIVED:
            return
        vc = self._cc / w - (self._c / w) ** 2
        vo = self._oo / w - (self._o / w) ** 2
        if float(vc[0]) < 1e-6 or vo < 1e-6:
            return
        cors = (self._co / w - (self._c / w) * (self._o / w)) / np.sqrt(np.maximum(vc, 1e-18) * vo)
        tau, peak, _j = vertex(LAGS, cors)
        if not np.isfinite(peak) or not peak > 0.0 or peak < float(cors.mean()) + float(cors.std()):
            return                                   # пик не выступает — лаг не прожит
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
        """Что звено даёт в полную тягу (g + b) — предел; None — не прожито в сторону тяги."""
        g = self._gain
        full = None if g is None or not g > 1e-6 else g + self.bias
        return full if full is not None and full > 0.0 else None

    def pull(self, wanted: float) -> "float | None":
        """Тяга под нужное чувство → `(wanted − b) / g`; не прожито — None. Зажимает выдача."""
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


CUES = ("loom", "flow")   # чтения страха: набегание в полосе тела, поток сцены; 1/с


class Cerebellum:
    __slots__ = ("hands", "feet", "_going", "_t", "_fear")

    def __init__(self) -> None:
        self.hands = Muscle(2)                        # руль·ход → поворот каналов
        self.feet = Muscle(1)                         # газ → продольный толчок отолитов
        self._going = Lived(BODY_WINDOW_S)            # свой ход под своим газом, 1/с
        self._t = 0.0                                 # часы органа — сумма dt тонких тиков, с
        # страх: (Σ XᵀX, Σ Xᵀy), свободный член первым; врождённо — наблюдение на признак, ожидание ½ (как `body.path.INNATE`)
        self._fear = (np.eye(len(CUES) + 1), np.r_[HALF_SATURATED, np.zeros(len(CUES))])

    def fear(self, cues) -> float:
        """Ожидание боли от чтений `cues` (`CUES`, 1/с) → [0, 1]."""
        A, z = self._fear
        return float(np.clip(np.r_[1.0, np.asarray(cues, dtype=float)] @ np.linalg.solve(A, z), 0.0, 1.0))

    def condition(self, cues: list, hurt: bool) -> None:
        """Исход (удар 1, прошло 0) на дождавшиеся чтения поровну одним событием, вес — удивление |исход − ожидание|."""
        if not cues:
            return
        X = np.c_[np.ones(len(cues)), np.asarray(cues, dtype=float)]
        A, z = self._fear
        y = 1.0 if hurt else 0.0
        wt = np.abs(y - np.clip(X @ np.linalg.solve(A, z), 0.0, 1.0)) / float(len(cues))
        self._fear = (A + (X * wt[:, None]).T @ X, z + y * (X * wt[:, None]).sum(axis=0))

    def tick(self, dt: float) -> None:
        """Часы органа идут до того, как тик прочувствован."""
        self._t += float(dt)

    def went(self, pace: float) -> None:
        self._going.add(float(pace), self._t)

    def going(self) -> "float | None":
        """Каким ходом тело само идёт — нижний дециль хода под своим газом, 1/с; None — не прожит."""
        return self._going.percentile(10)

    # ── связка ──
    def to_dict(self) -> dict:
        return {"hands": self.hands.to_dict(), "feet": self.feet.to_dict(), "going": self._going.to_list(), "t": float(self._t),
                "fear": {"cues": list(CUES), "A": self._fear[0].tolist(), "z": self._fear[1].tolist()}}

    @classmethod
    def from_dict(cls, d: dict) -> "Cerebellum":
        c = cls()
        c.hands, c.feet = Muscle.from_dict(d["hands"]), Muscle.from_dict(d["feet"])
        c._going.restore(d["going"])
        c._t = float(d["t"])
        if list(d["fear"]["cues"]) != list(CUES):
            raise ValueError(f"страх прожит другими чтениями: {d['fear']['cues']} против {list(CUES)}")
        c._fear = (np.asarray(d["fear"]["A"], dtype=float), np.asarray(d["fear"]["z"], dtype=float))
        return c
