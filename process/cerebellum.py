"""Мозжечок: ожидаемое чувство собственного акта против прожитого, на прожитых статистиках без констант.

Скорость — притязание глаза против интеграла отолитов; руль — поворот = g·руль·скорость на лаге τ (читатель берёт
руль = κ/g); боковой бросок и торможение — пределы педали. Пишет тонкий путь каждый тик; пока прожито меньше
MIN_LIVED образцов, орган молчит (None), и читатель живёт без него. См. `docs/eye.md` §9.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from core.primitives import Lived, vertex

MIN_LIVED = 30          # образцов, прежде чем статистика считается прожитой (та же мера, что у нормы шага места)
WINDOW = 3000           # тонких тиков истории — три минуты при 60 мс (учёт, не физика: свойства тела живут минутами)
TAU_S = 180.0           # память руля, с мира — те же три минуты: пара старее забывается плавно, а не выпадает из окна
LAGS = np.arange(0.0, 0.91, 0.06)   # на каких лагах поворот может отвечать рулю, с


class Cerebellum:
    __slots__ = ("_v_resid", "_lat", "_dec", "_cmd", "_at", "_w", "_o", "_oo", "_c", "_cc", "_co", "_turn_resid",
                 "_agree", "eye_refused", "_refused_run", "turn_resid", "lag", "_gain", "_t")

    def __init__(self) -> None:
        self._v_resid = Lived(WINDOW, MIN_LIVED, 2.0 * 1.4826, robust=True)     # |глаз − отолиты| по скорости, прожито без удара
        self._lat = Lived(WINDOW, MIN_LIVED)         # |g_lat| без удара
        self._dec = Lived(WINDOW, MIN_LIVED)         # замедление (−g_lon > 0) без удара — чем тело тормозит
        self._cmd: deque = deque()                   # (время, руль·скорость) принятых пар — на длину самого долгого лага
        self._at = None                              # время последней принятой пары: суммы забывают временем мира
        # бегущие суммы с забыванием за TAU_S: вес, поворот, его квадрат; по лагам — команда, её квадрат и произведение
        self._w = self._o = self._oo = 0.0
        self._c, self._cc, self._co = np.zeros(LAGS.size), np.zeros(LAGS.size), np.zeros(LAGS.size)
        self._turn_resid = Lived(WINDOW, MIN_LIVED)  # |ждал − прожил| поворота — ширина ответа руля
        self._agree = Lived(WINDOW, MIN_LIVED, 2.0 * 1.4826, robust=True)   # невязка поворота поля и каналов — согласие
        self.eye_refused = 0                            # прибор: сколько притязаний глаза отолиты отвергли
        self._refused_run = 0                           # сколько тактов подряд глаз отвергнут — векция на MIN_LIVED
        self.turn_resid = 0.0                           # последняя невязка поворота: ждал − прожил, рад/с
        self.lag = 0.0                                  # τ: через сколько секунд поворот отвечает рулю (прожито, не объявлено)
        self._gain = None                               # g: поворот = g·руль·скорость на лаге τ; None, пока не прожито
        self._t = 0.0                                   # часы органа — сумма dt тонких тиков

    # ── скорость ──
    def speed(self, v_oto: float, v_eye: float, crashed: bool) -> float:
        """Скорость тела после чтения глаза, м/с: притязание глаза принимается, если его невязка с отолитами в
        прожитой ширине (без удара); иначе — отолиты. Пока ширина не прожита — глаз."""
        if v_oto != v_oto:
            return float(v_eye)                  # у тела нет ожидания (рождение, сон): притязание глаза и есть скорость — векция
        resid = abs(float(v_eye) - float(v_oto))
        if not crashed:
            self._v_resid.add(resid)             # и отвергнутая невязка: ширина по одной принятой сужалась бы храповиком
        if self._v_resid.out_of_ordinary(resid):
            self.eye_refused += 1
            self._refused_run += 1
            if self._refused_run < MIN_LIVED:
                return float(v_oto)
            # векция: глаз, отвергнутый MIN_LIVED тактов подряд, прав — отолиты потеряли уровень (разрыв мира гасит
            #   известную скорость); ниже он принят, и счёт отказов начинается заново
        self._refused_run = 0
        return float(v_eye)

    # ── нагрузка: боковой бросок ⊕ торможение ──
    def feel_load(self, g_lat: float, g_lon: float, crashed: bool) -> None:
        """Прожитая нагрузка без удара: |боковой бросок| — предел кривизны; замедление (продольная сила назад) — чем
        тело тормозит. Разгон торможением не считается."""
        if crashed:
            return
        self._lat.add(abs(float(g_lat)))
        if float(g_lon) < 0.0:
            self._dec.add(-float(g_lon))

    def lateral_limit(self) -> "float | None":
        """На каком боковом броске тело обычно ездит без удара — предел педали, м/с²; None, пока не прожито.
        Девятый дециль, не максимум: один всплеск держал бы педаль на полном ходу."""
        return self._lat.percentile(90)

    def decel_limit(self) -> "float | None":
        """Каким замедлением тело обычно тормозит без удара, м/с² — предел педали перед стоящим впереди;
        None, пока не прожито."""
        return self._dec.percentile(90)

    # ── руль ──
    def learn_turn(self, steer: float, v: float, yaw_rate: float, dt: float, crashed: bool,
                   disagree: "float | None" = None) -> None:
        """Пара (время, руль·скорость, прожитый поворот); `steer` — применённый руль (под автопилотом — руки
        водителя). Пара входит в бегущие суммы с забыванием за TAU_S секунд мира: на каждом лаге 0…0.9 с — связь
        команды с поворотом; лаг τ — вершина корреляции по лагам, если она выступает над кривой (mean + σ), усиление
        g — МНК на τ. Читается на каждой паре: ни истории пар, ни расписания подгонки.
        `disagree` — невязка поворота поля и каналов тела на последнем шаге мира (`act_residual`, рад): пара
        берётся, лишь когда она в прожитой ширине (где мир не слушался, руль не учится); в историю входит всякая."""
        self._t += float(dt)
        x = float(steer) * float(v)
        if crashed or v != v:
            return                                   # без скорости пары нет
        if disagree is not None:
            self._agree.add(float(disagree))
            if self._agree.out_of_ordinary(float(disagree)):
                return                               # поле и каналы разошлись сверх обычного: мир не слушался — не пара
        t, obs = self._t, float(yaw_rate)
        self._cmd.append((t, x))
        while len(self._cmd) > 1 and self._cmd[1][0] <= t - LAGS[-1]:
            self._cmd.popleft()                      # одна команда не новее самого долгого лага — края интерполяции
        if self._gain is not None and abs(x) > 1e-3:
            self.turn_resid = self.expect_turn() - obs
            self._turn_resid.add(abs(self.turn_resid))
        h = np.asarray(self._cmd, dtype=float)
        c = np.interp(t - LAGS, h[:, 0], h[:, 1])     # что командовали за каждый лаг до этого поворота
        a = 0.0 if self._at is None else math.exp(-(t - self._at) / TAU_S)
        self._at = t
        self._w = a * self._w + 1.0
        self._o = a * self._o + obs
        self._oo = a * self._oo + obs * obs
        self._c = a * self._c + c
        self._cc = a * self._cc + c * c
        self._co = a * self._co + c * obs
        self._read_turn()

    def _read_turn(self) -> None:
        """Лаг и усиление руля из бегущих сумм — корреляция команды с поворотом на каждом лаге."""
        w = self._w
        if w < MIN_LIVED:
            return
        vc = self._cc / w - (self._c / w) ** 2
        vo = self._oo / w - (self._o / w) ** 2
        if float(vc[0]) < 1e-6 or vo < 1e-6:
            return                                      # прямая без руля: опознавать нечего
        cors = np.abs(self._co / w - (self._c / w) * (self._o / w)) / np.sqrt(np.maximum(vc, 1e-18) * vo)
        tau, peak, _j = vertex(LAGS, cors)              # вершина ландшафта лагов — тот же примитив, что у хода тела
        if not np.isfinite(peak) or peak < float(cors.mean()) + float(cors.std()):
            return                                      # пик не выступает над кривой — лаг не прожит
        cc = float(np.interp(tau, LAGS, self._cc))
        if cc <= 1e-9:
            return
        self.lag = float(tau)
        self._gain = float(np.interp(tau, LAGS, self._co)) / cc

    def expect_turn(self) -> float:
        """Ожидаемый поворот сейчас: g · (руль·скорость) на τ раньше."""
        if self._gain is None or len(self._cmd) < 2:
            return 0.0
        h = np.asarray(self._cmd, dtype=float)
        return float(self._gain) * float(np.interp(self._t - self.lag, h[:, 0], h[:, 1]))

    def turn_gain(self) -> "float | None":
        return self._gain

    def turn_answered(self) -> "float | None":
        """Насколько мир ответил на руль ∈ [−1, 1]: 1 — невязка нулевая, 0 — на ширине прожитого, ниже — «не слушается»;
        None, пока ширина не прожита. Читает агентность руля (тот же вход, что ответ педали)."""
        width = None if self._gain is None else self._turn_resid.percentile(90)
        if width is None:
            return None
        if width <= 1e-9:
            return 1.0
        return float(np.clip(1.0 - abs(self.turn_resid) / width, -1.0, 1.0))

    def steer_for(self, kappa: float, fallback: float) -> float:
        """Руль под нужную кривизну пути κ: нужный поворот κ·v, руль = κ·v / (g·v) = κ/g — от скорости не зависит; единица тела,
        выученная на своих актах; пока усиления нет — `fallback` (геометрическая единица зовущего)."""
        g = self.turn_gain()
        if g is None or abs(g) < 1e-6:
            return float(fallback)
        return float(np.clip(float(kappa) / g, -1.0, 1.0))

    # ── связка ──
    def to_dict(self) -> dict:
        return {"v_resid": self._v_resid.to_list(), "lat": self._lat.to_list(), "dec": self._dec.to_list(),
                "cmd": [[float(a), float(b)] for a, b in self._cmd], "at": self._at,
                "sums": {"w": self._w, "o": self._o, "oo": self._oo,
                         "c": self._c.tolist(), "cc": self._cc.tolist(), "co": self._co.tolist()},
                "turn_resid": self._turn_resid.to_list(), "agree": self._agree.to_list(),
                "lag": float(self.lag), "gain": self._gain, "t": float(self._t)}

    @classmethod
    def from_dict(cls, d: dict) -> "Cerebellum":
        c = cls()
        c._v_resid.restore(d["v_resid"])
        c._lat.restore(d["lat"])
        c._dec.restore(d["dec"])
        for a, b in d["cmd"]:
            c._cmd.append((float(a), float(b)))
        c._at = None if d["at"] is None else float(d["at"])
        s = d["sums"]
        c._w, c._o, c._oo = float(s["w"]), float(s["o"]), float(s["oo"])
        c._c, c._cc, c._co = (np.asarray(s[k], dtype=float) for k in ("c", "cc", "co"))
        c._turn_resid.restore(d["turn_resid"])
        c._agree.restore(d["agree"])
        c.lag, c._gain, c._t = float(d["lag"]), (None if d["gain"] is None else float(d["gain"])), float(d["t"])
        return c
