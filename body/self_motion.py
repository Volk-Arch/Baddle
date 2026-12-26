"""Своё движение тела: бегущие интегралы каналов и часов, ХОД (доля высоты глаза в секунду — отолиты за вычетом тяжести,
сведённые со свидетелем глаза по точности), путь — ход по курсу на каждом тонком такте, в высотах глаза. Метров,
спидометра и компаса нет; с дороги впереди хода не прочесть; место тела не переставляет. Углы в рад.
"""
from __future__ import annotations

import math
import threading
from collections import deque

import numpy as np

#: ВНУТРЕННЯЯ МОДЕЛЬ ТЯЖЕСТИ (Laurens & Angelaki 2017, eLife 6:e28074, Methods): врождённый приор «ускорения нет» — σ_A,
#:   шум афферента отолита σ_F, в долях g, на шаге модели DT_LA (интенсивности σ²·DT_LA — от шага не зависят); вращение
#:   приором σ_Ω, глазом σ_VIS, каналом σ_CANAL (рад/с) — наклон блуждает тем, чего не чувствует ни глаз, ни канал
SIGMA_A, SIGMA_F, DT_LA = 0.3, 0.002, 0.01
SIG_OMEGA, SIG_VIS, SIG_CANAL = 0.7, 0.12, 0.175
#: ХОД ТАЕТ (Igor 10-16: «берём»): утечка скорости в модели наблюдателя, горизонталь (Newman 2009; Nooij et al. 2016,
#:   Appendix 1) — инерциальный канал скорости не держит, уровень держит глаз; приор хода — до размаха чтения глаза
PACE_LEAK_S = 16.67
PACE_SPAN = 30.0                  # высот глаза/с — неуверенность хода при пробуждении: что глаз пары может прочесть
#: доверие глазу — популяция законов (10^0 … 10^−4 через полдекады), взвешенных свидетельством мира: чтение поля сжато
#:   соседством клеток, во сколько — учит ошибка мира, не правило
EYE_TRUST = 10.0 ** (-0.5 * np.arange(9))
from vision.eye import EYE_RANGE_DEG

#: ЦЕПЬ «ГЛАЗ → ГОЛОВА»: свой ход глаза без головы — анатомия; голова держит взгляд, пружиной своего хода до четверти оборота;
#:   доля головы в держимом — наименьшее напряжение двух пружин; держать взгляд стоит напряжения всей цепи
EYE_RANGE = math.radians(EYE_RANGE_DEG)
HEAD_REACH = 0.5 * math.pi - EYE_RANGE
SHARE = HEAD_REACH * HEAD_REACH / (EYE_RANGE * EYE_RANGE + HEAD_REACH * HEAD_REACH)


def lives(law) -> bool:
    """Тело живёт мир, когда закон источника несёт его отолиты (`g_lat`): без них тела нет."""
    return law is not None and "g_lat" in law


def hands(law) -> bool:
    """Руки свои: закон источника объявляет органы управления (`throttle` — педаль под своей ногой) — исход акта мой; в
    чужих руках (показ учителя, запись) тело — пассажир."""
    return lives(law) and "throttle" in law


def gear(law) -> float:
    """ПЕРЕДАЧА — факт мира, ключ закона источника (`gear`: −1 — назад; голова за четвертью оборота смотрит с зада кузова):
    дискретное приходит ключом источника, орган его не вычисляет; мир без передачи идёт вперёд. → +1 · −1."""
    return -1.0 if "gear" in law and float(law["gear"]) < 0.0 else 1.0


class Head:
    """Голова — проприоцепция шеи и часы кадра (`feel`): смотрит ли назад (`back`; None — ещё не смотрела); шея и часы
    кадра держатся от прошлого шага — шаг чувствуется разностью."""

    def __init__(self) -> None:
        self._when_prev = None           # часы прошлого кадра, с
        self._neck_prev = None           # шея прошлого шага, рад
        self._tilt_prev = None
        self.back = None                 # голова смотрит назад; None — ещё не смотрела

    def feel(self, took, law, pace: float) -> dict:
        """Своё движение за шаг, до движения глаза (VOR): взятое тела за шаг (`Body.take`: поворот, тангаж, время, когда) ⊕
        шея = поворот головы; голова встаёт, как прочувствовала. `neck` закона источника кадра — шея, рад (у тела без шеи ключа
        нет); смотрит ли голова назад — передача мира (`gear`): тело идёт туда, куда она смотрит. КУДА ИДЁТ ГЛАЗ В ГОЛОВЕ —
        чувство шеи (туловище в голове: Mergner и др. 1991) ⊕ кинематика твёрдого тела: глаза впереди оси поворота (`pivot`
        закона источника, м) в повороте идут вбок поворотом × плечом — `ahead` = полоборота назад − шея ⊕
        atan2(ω·плечо, |ход|) знаком передачи (`pace` — ход тела, высот глаза/с): стоя — прямо, поворот на месте — вбок. →
        {step_s, turn, when, back, neck (None — шеи нет), ahead — рад, flip — обернулась или вернулась}."""
        neck = float(law["neck"]) if "neck" in law else None
        when = float(took[3])
        if self._when_prev is not None and when < self._when_prev:
            self._neck_prev = self._tilt_prev = None
        step_s = 0.0 if self._when_prev is None else max(0.0, when - self._when_prev)   # с
        self._when_prev = when
        turn = took[:2]
        if neck is not None:
            # поле в системе головы: приор — поворот тела ⊕ шеи; путь тела шея не трогает
            turn = (turn[0] + (0.0 if self._neck_prev is None else neck - self._neck_prev), turn[1])
        self._neck_prev = neck
        tilt = law.get("neck_pitch")
        if tilt is not None and self._tilt_prev is not None:
            turn = turn[0], turn[1] + tilt - self._tilt_prev
        self._tilt_prev = tilt
        back = gear(law) < 0.0
        flip = self.back is not None and back != self.back
        self.back = back
        lever = float(law["pivot"]) / float(law["eye_h"]) if "pivot" in law else 0.0
        rate = float(took[0]) / float(took[2]) if float(took[2]) > 0.0 else 0.0
        side = gear(law) * math.atan2(rate * lever, abs(float(pace)))
        ahead = math.pi * back - (0.0 if neck is None else neck) + side
        return {"step_s": step_s, "turn": turn, "when": when, "back": back, "neck": neck,
                "ahead": math.remainder(ahead, 2.0 * math.pi), "flip": flip}


def _locked(law):
    """Закон тела под его замком: тонкий такт пишет каналы и позу, миг глаза читает их на времени своего кадра — два
    потока."""
    def run(self, *a, **k):
        with self._lock:
            return law(self, *a, **k)
    run.__name__, run.__doc__ = law.__name__, law.__doc__
    return run


class Body:
    """Своё движение между кадрами; тонкий такт и миг глаза — два потока, тело держит свой замок."""

    __slots__ = ("flow", "_sd", "yaw_sum", "pitch_sum", "t_sum", "_seen", "x", "y", "walked", "_hist", "_seen_at",
                 "_v", "_th", "_P", "_ev", "_lock")

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.flow = 0.0                # ХОД, доля высоты глаза/с — смесь законов популяции; просыпается стоя
        self._sd = PACE_SPAN           # его неуверенность, высот глаза/с
        self._v = None                 # ход каждого закона популяции доверия глазу; None — не чувствовало
        self._th = None                # наклон каждого закона, рад (нос вверх +)
        self._P = None                 # неуверенность (ход·ход, ход·наклон, наклон·наклон) каждого закона
        self._ev = None                # свидетельство мира каждого закона, лог
        # интегралы бегут, не обнуляясь: пишет `sense`, `take` читает разность — пришедшее посреди шага достаётся следующему
        self.yaw_sum = 0.0      # рад
        self.pitch_sum = 0.0    # тангаж, рад
        self.t_sum = 0.0        # с
        self._seen = (0.0, 0.0, 0.0)   # интегралы при прошлом чтении
        self._hist: deque = deque(maxlen=64)   # (время мира, поворот, тангаж, время тела, x, y): часы тела — часы мира
        self._seen_at = None           # время мира прошлого чтения
        # путь — пространство тела (`body.path.Cone`), не карта: место его не правит; высот глаза, ноль — где проснулось
        self.x = 0.0
        self.y = 0.0
        self.walked = 0.0       # пройдено своим ходом, высот глаза — не где оно

    @property
    def heading(self) -> float:
        """Курс, рад — интеграл своих каналов."""
        return float(self.yaw_sum) % (2.0 * math.pi)

    @_locked
    def sense(self, law, dt: float) -> None:
        """Закон источника тонкого тика → приращение каналов, отолитов, часов и позы: поворот и тангаж за тик, продольная сила
        и тяжесть в мере роста тела (высота глаза — анатомия из закона); `t` закона — время мира кадра. Зовёт его лишь дверь
        тела (`Runtime.thin`) и лишь с отолитами (`lives`); канал тангажа — если объявлен. ОДИН ЗАКОН ТЕЛА — ход ⊕ наклон:
        отолит чувствует силу = ускорение ⊕ тяжесть при наклоне (Merfeld, Zupan & Peterka 1999); что из силы — ускорение,
        что — наклон, решает внутренняя модель с врождённым приором «ускорения нет» (Laurens & Angelaki 2017): долгая сила
        уходит в наклон сама, без правила покоя; наклон блуждает тем вращением, которого не чувствуют канал или глаз. Ход
        тает (утечка наблюдателя — Newman 2009; Nooij et al. 2016): уровень держит глаз (`see_pace`). Время назад — другой
        мир: тело просыпается стоя, первая сила может быть вся разгоном. ПОЗА — один интеграл на такт: ход за такт по курсу
        каналов (`x`, `y`) и пройденное (`walked`) — пишет только тонкий такт."""
        dt = float(dt)                    # с мира; 0 — первый кадр
        at = float(law["t"])
        eh = float(law["eye_h"])
        # отолиты впереди оси поворота (`otolith` закона источника, м) в повороте чувствуют −ω²·L вдоль тела — это не смена
        #   хода: ход меняется силой ⊕ ω²·L (кинематика твёрдого тела; ω — канал)
        lever = float(law["otolith"]) if "otolith" in law else 0.0
        f = (float(law["g_lon"]) + float(law["yaw_rate"]) ** 2 * lever) / eh
        g = float(law["gravity"]) / eh
        if self._hist and at < self._hist[-1][0]:
            self._hist.clear()
            self._v = None
        if self._v is None:
            r = max(-1.0, min(1.0, f / g))
            n = EYE_TRUST.size
            self._v, self._th, self._ev = np.zeros(n), np.full(n, math.asin(r)), np.zeros(n)
            self._P = np.tile([PACE_SPAN * PACE_SPAN, 0.0, r * r], (n, 1))
        self.yaw_sum += float(law["yaw_rate"]) * dt
        # носом вверх — плюс; канала тангажа нет (запись) — тангаж тела не меняется
        canal = "pitch_rate" in law
        self.pitch_sum += float(law["pitch_rate"]) * dt if canal else 0.0
        self.t_sum += dt
        if dt > 0.0:
            P = self._P
            if canal:
                self._th += float(law["pitch_rate"]) * dt
            so = SIG_OMEGA * SIG_OMEGA
            sense = SIG_CANAL * SIG_CANAL if canal else SIG_VIS * SIG_VIS        # без канала наклон ведёт поворот поля
            P[:, 2] += so * sense / (so + sense) * DT_LA * dt
            ra, rf = (SIGMA_A * g) ** 2 * DT_LA / dt, (SIGMA_F * g) ** 2 * DT_LA / dt
            c, sn = np.cos(self._th), np.sin(self._th)
            y = f - g * sn
            h = g * c
            S = h * h * P[:, 2] + ra + rf
            kv, kt, ka = h * P[:, 1] / S, h * P[:, 2] / S, ra / S
            a = ka * y
            svv, svt, stt = P[:, 0] - kv * kv * S, P[:, 1] - kv * kt * S, P[:, 2] - kt * kt * S
            sva, sta, saa = -kv * ka * S, -kt * ka * S, ra - ka * ka * S
            self._v = self._v + kv * y + a * dt
            self._th = self._th + kt * y
            keep = math.exp(-dt / PACE_LEAK_S)
            P[:, 0] = keep * keep * (svv + 2.0 * dt * sva + dt * dt * saa)      # ход меняется лишь ускорением
            P[:, 1] = keep * (svt + dt * sta)
            P[:, 2] = stt
            self._v *= keep
            self._mix()
        step = self.flow * dt                                   # ход такта — по курсу каналов
        self.x += step * math.cos(self.yaw_sum)
        self.y += step * math.sin(self.yaw_sum)
        self.walked += abs(step)
        self._hist.append((at, self.yaw_sum, self.pitch_sum, self.t_sum, self.x, self.y))

    def _mix(self) -> None:
        """Ход тела — смесь законов популяции весом их свидетельства (ни один не выбран)."""
        w = np.exp(self._ev - self._ev.max())
        w /= w.sum()
        self.flow = float((w * self._v).sum())
        self._sd = math.sqrt(max(float((w * (self._P[:, 0] + self._v * self._v)).sum()) - self.flow * self.flow, 0.0))

    @_locked
    def see_pace(self, travel, step_s: float, law) -> None:
        """ГЛАЗ ДЕРЖИТ УРОВЕНЬ ХОДА: свой ход поля за шаг взгляда (`InnerEye.travel`: среднее и дисперсия, баз глаз за шаг; nan —
        не прочтён) — в высотах глаза/с базой пары и высотой глаза закона источника, знак — передачей мира (поле читает ход
        туда, куда тело идёт); каждый закон популяции берёт его с доверием своей гипотезы (Калман; наклон правится через
        ковариацию — MacNeilage et al. 2007) и копит свидетельство того, как глаз предсказал его ход."""
        s, var = float(travel[0]), float(travel[1])
        if self._v is None or not (np.isfinite(s) and np.isfinite(var)) or not step_s > 0.0:
            return
        k = float(law["baseline"]) / (float(law["eye_h"]) * float(step_s))
        obs = gear(law) * s * k
        R = max(var, 1e-12) * k * k / EYE_TRUST
        P = self._P
        S = P[:, 0] + R
        e = obs - self._v
        g0, g1 = P[:, 0] / S, P[:, 1] / S
        self._v = self._v + g0 * e
        self._th = self._th + g1 * e
        p00, p01, p11 = P[:, 0].copy(), P[:, 1].copy(), P[:, 2].copy()
        P[:, 0] = p00 - g0 * p00
        P[:, 1] = p01 - g0 * p01
        P[:, 2] = p11 - g1 * p01
        self._ev += -0.5 * (e * e / S + np.log(2.0 * math.pi * S))
        self._mix()

    @_locked
    def arc(self, moment: float) -> "tuple | None":
        """Дуга, по которой тело идёт, как её чувствует само: поворот каналов за последний миг `moment` (с), делённый на ход
        (`flow`), 1/высота глаза, в системе кузова, ⊕ её дисперсия — неуверенность хода в доле хода; не идёт или без истории —
        None."""
        h = self._hist
        if len(h) < 2 or self.flow == 0.0:
            return None
        t1, y1 = h[-1][3], h[-1][1]
        old = next((r for r in reversed(h) if t1 - r[3] >= float(moment)), h[0])
        dt = float(t1 - old[3])
        if not dt > 0.0:
            return None
        k = float(y1 - old[1]) / dt / float(self.flow)
        return k, (k * self._sd / float(self.flow)) ** 2

    @_locked
    def take(self, law) -> tuple:
        """Одно чтение на шаг мира на времени мира кадра (`t` закона источника; без него — всё прочувствованное) → (поворот,
        тангаж, рад; время, с — с прошлого чтения; когда — время мира кадра, иначе часы тела). Время назад — другой мир, как
        у `sense`: чтение начинается заново; каждый читатель судит его на своих часах."""
        at = law["t"] if "t" in law else None
        when = float(at) if at is not None else float(self.t_sum)
        if at is None:
            now = (self.yaw_sum, self.pitch_sum, self.t_sum)
        else:
            at = float(at)
            if self._seen_at is not None and at < self._seen_at:
                self._seen_at = None                     # время назад — другой мир
                self._seen = (self.yaw_sum, self.pitch_sum, self.t_sum)
            if self._seen_at is not None and at == self._seen_at:
                return (0.0, 0.0, 0.0, when)             # кадр не новее
            # A camera-only frame carries time but no angular velocity.
            # Extrapolating the old velocity here would invent a turn and
            # then its reversal when the body's measurements resume.
            sample_at = min(at, self._hist[-1][0]) if self._hist and "yaw_rate" not in law else at
            now = self._sums_at(sample_at)[:3]
            self._seen_at = at
        out = (now[0] - self._seen[0], now[1] - self._seen[1], now[2] - self._seen[2])
        self._seen = now
        return out + (when,)

    def _sums_at(self, at: float) -> tuple:
        """Интегралы и поза на времени `at` (поворот, тангаж, время тела, x, y): по прямой между кадрами, за последним — его
        темпом."""
        h = self._hist
        if not h:
            return (self.yaw_sum, self.pitch_sum, self.t_sum, self.x, self.y)
        if at >= h[-1][0]:
            if at == h[-1][0] or len(h) < 2 or h[-1][0] <= h[-2][0]:
                return h[-1][1:]
            a, b = h[-2], h[-1]
        else:
            i = len(h) - 1
            while i > 0 and h[i - 1][0] > at:
                i -= 1
            if i == 0:
                return h[0][1:]                          # старше памяти
            a, b = h[i - 1], h[i]
            if a[0] == at:
                return a[1:]
        k = (at - a[0]) / (b[0] - a[0])
        return tuple(x + (y - x) * k for x, y in zip(a[1:], b[1:]))

    @_locked
    def pose_at(self, at: float) -> tuple:
        """Поза тела на времени мира кадра `at` → (x, y, курс, с — часы тела): что глаз увидел, лежит там, откуда он видел;
        без истории (тело не жило отолитами) — сейчас."""
        yaw, _pitch, t, x, y = self._sums_at(float(at))
        return float(x), float(y), float(yaw) % (2.0 * math.pi), float(t)

    @_locked
    def odometry(self) -> tuple:
        """Поза сейчас ⊕ часы тела → (x, y, курс, с), высот глаза и рад: один интеграл каналов и хода на каждом тонком
        такте."""
        return float(self.x), float(self.y), self.heading, float(self.t_sum)
