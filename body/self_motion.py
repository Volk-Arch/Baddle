"""Своё движение тела: бегущие интегралы каналов и часов, ХОД (доля высоты глаза в секунду — отолиты за вычетом тяжести),
путь в высотах глаза. Метров, спидометра и компаса нет; с дороги впереди хода не прочесть; место тела не переставляет.
Углы в рад.
"""
from __future__ import annotations

import math
import threading
from collections import deque

from vision.eye import EYE_RANGE_DEG

#: ЦЕПЬ «ГЛАЗ → ГОЛОВА»: свой ход глаза без головы — анатомия; голова держит взгляд, пружиной своего хода до четверти оборота;
#:   доля головы в держимом — наименьшее напряжение двух пружин; держать взгляд стоит напряжения всей цепи (`gaze_process`)
EYE_RANGE = math.radians(EYE_RANGE_DEG)
HEAD_REACH = 0.5 * math.pi - EYE_RANGE
SHARE = HEAD_REACH * HEAD_REACH / (EYE_RANGE * EYE_RANGE + HEAD_REACH * HEAD_REACH)


def lives(law) -> bool:
    """Тело живёт мир, когда закон источника несёт его отолиты (`g_lat`): без них тела нет."""
    return law is not None and "g_lat" in law


def on_head(az: float, el: float, neck: float) -> tuple:
    """Направление тела (`az` вправо, `el` вверх, рад) → система головы: поворот шеи (проприоцепция) вычитается по кругу."""
    return math.remainder(float(az) - float(neck), 2.0 * math.pi), float(el)


def looks_back(neck: float) -> bool:
    """Голова смотрит назад — дальше четверти оборота: тело идёт туда, куда она смотрит (передача — у мира)."""
    return abs(float(neck)) > 0.5 * math.pi


def at_rest(az: float, neck: float) -> tuple:
    """Азимут тела на высоте покоя глаза (`EYE_REST_DEG` ниже прямого) → система головы."""
    from vision.eye import EYE_REST_DEG
    return on_head(az, -math.radians(EYE_REST_DEG), neck)


class Head:
    """Голова — проприоцепция шеи и часы кадра: куда повёрнута (`neck`, рад), смотрит ли назад (`back`; None — ещё не
    смотрела), когда был кадр (`when`, с мира)."""

    def __init__(self) -> None:
        self.when = 0.0                  # часы кадра, с
        self._when_prev = None
        self._neck_prev = None           # шея прошлого шага, рад
        self.back = None                 # голова смотрит назад; None — ещё не смотрела
        self.neck = 0.0                  # шея этого шага, рад

    def feel(self, took, law) -> dict:
        """Своё движение за шаг, до движения глаза (VOR): взятое тела за шаг (`Body.take`: поворот, тангаж, время, когда) ⊕
        шея = поворот головы; голова встаёт, как прочувствовала. `neck` закона источника кадра — шея, рад (у тела без шеи ключа
        нет): дальше четверти оборота голова смотрит назад, и тело идёт туда, куда она смотрит. → {step_s, took, turn, when,
        back, neck (None — шеи нет), head — голова на теле, рад, travel — куда идёт тело в его системе, рад, flip —
        обернулась или вернулась}."""
        neck = float(law["neck"]) if law is not None and "neck" in law else None
        self.when = float(took[3])
        step_s = 0.0 if self._when_prev is None else max(0.0, self.when - self._when_prev)   # с
        self._when_prev = self.when
        turn = took[:2]
        if neck is not None:
            # поле в системе головы: приор — поворот тела ⊕ шеи; путь тела шея не трогает
            turn = (turn[0] + (0.0 if self._neck_prev is None else neck - self._neck_prev), turn[1])
            self._neck_prev = neck
        back = neck is not None and looks_back(neck)
        flip = self.back is not None and back != self.back
        self.back, self.neck = back, 0.0 if neck is None else neck
        return {"step_s": step_s, "took": took, "turn": turn, "when": self.when, "back": back, "neck": neck,
                "head": self.neck, "travel": math.pi if back else 0.0, "flip": flip}


def _locked(law):
    """Закон тела под его замком: тонкий такт пишет каналы, миг глаза читает и шагает — два потока."""
    def run(self, *a, **k):
        with self._lock:
            return law(self, *a, **k)
    run.__name__, run.__doc__ = law.__name__, law.__doc__
    return run


class Body:
    """Своё движение между кадрами; тонкий такт и миг глаза — два потока, тело держит свой замок."""

    __slots__ = ("flow", "yaw_sum", "pitch_sum", "t_sum", "_seen", "x", "y", "heading", "walked", "_hist",
                 "_seen_at", "_took", "_tilt", "_moment", "_felt", "_lock")

    def __init__(self, moment: float) -> None:
        self._lock = threading.RLock()
        self.flow = 0.0                # ХОД, доля высоты глаза/с; просыпается стоя
        self._tilt = None              # наклон стоя, рад (нос вверх +); None — не чувствовало
        self._moment = float(moment)   # миг покоя, с времени мира — миг поля веры
        self._felt: deque = deque()    # (время тела, сила) за миг
        # интегралы бегут, не обнуляясь: пишет `feel`, `take` читает разность — пришедшее посреди шага достаётся следующему
        self.yaw_sum = 0.0      # рад
        self.pitch_sum = 0.0    # тангаж, рад
        self.t_sum = 0.0        # с
        self._seen = (0.0, 0.0, 0.0)   # интегралы при прошлом чтении
        self._took = (0.0, 0.0)        # взято, не проведено в путь (поворот, время)
        self._hist: deque = deque(maxlen=64)   # (время мира, поворот, тангаж, время тела): часы тела — часы мира
        self._seen_at = None           # время мира прошлого чтения
        # путь — пространство тела (`body.path.Cone`), не карта: место его не правит; высот глаза, ноль — где проснулось
        self.x = 0.0
        self.y = 0.0
        self.heading = 0.0      # курс, рад — интеграл своих каналов
        self.walked = 0.0       # пройдено своим ходом, высот глаза — не где оно

    @_locked
    def feel(self, yaw: float = 0.0, pitch: float = 0.0, dt: float = 0.0, at: "float | None" = None,
             push: float = 0.0, gravity: float = 0.0) -> bool:
        """Приращение каналов, отолитов и часов за тик; `at` — время мира кадра. `push` — продольная сила, 1/с² в мере роста;
        `gravity` — тяжесть в той же мере (закон источника; 0 — отолиты её не чувствуют). Отолит не отличает наклона от разгона:
        ХОД = ∫(сила − тяжесть, повёрнутая каналами) — внутренняя модель тяжести (Merfeld и др. 1999). ПОКОЙ — сила неизменна
        целый миг: ход 0, тяжесть заново. → проснулось ли тело (первая сила в этом мире)."""
        if at is not None and self._hist and float(at) < self._hist[-1][0]:
            # время назад — другой мир: просыпается стоя
            self._hist.clear()
            self._felt.clear()
            self.flow, self._tilt = 0.0, None
        self.yaw_sum += float(yaw)
        self.pitch_sum += float(pitch)
        self.t_sum += float(dt)
        woke = push == push and self._tilt is None
        if push == push:
            g = float(gravity)
            if float(dt) > 0.0:
                self._felt.append((self.t_sum, float(push)))
                while len(self._felt) > 1 and self._felt[1][0] <= self.t_sum - self._moment:
                    self._felt.popleft()            # одна сила старше мига
            calm = bool(self._felt) and self.t_sum - self._felt[0][0] >= self._moment and len({f for _t, f in self._felt}) == 1
            if woke or calm:
                # проснулось или стоит: сила = тяжесть
                self._tilt = math.atan2(float(push), math.sqrt(max(g * g - float(push) ** 2, 0.0))) - self.pitch_sum
            self.flow = 0.0 if calm else self.flow + (float(push) - g * math.sin(self._tilt + self.pitch_sum)) * float(dt)
        if at is not None:
            self._hist.append((float(at), self.yaw_sum, self.pitch_sum, self.t_sum))
        return woke

    def sense(self, law, dt: float) -> None:
        """Закон источника тонкого тика → каналы ⊕ отолиты (`feel`): поворот и тангаж за тик, продольная сила и тяжесть в мере
        роста тела (высота глаза — анатомия из закона); `t` закона — время мира кадра. Без закона или каналов в нём тело не
        чувствует: без отолитов тело не живёт и его часы стоят (`lives` — один закон с актом)."""
        _dt = float(dt)                   # с мира; 0 — первый кадр
        if not lives(law):
            return
        at = law["t"] if "t" in law else None
        _dy = float(law["yaw_rate"]) * _dt
        _dp = float(law["pitch_rate"]) * _dt if "pitch_rate" in law else 0.0     # носом вверх — плюс
        eh = float(law["eye_h"]) if "eye_h" in law else 0.0
        felt = eh > 0.0 and "g_lon" in law
        push = float(law["g_lon"]) / eh if felt else 0.0
        gravity = float(law["gravity"]) / eh if felt else 0.0
        self.feel(yaw=_dy, pitch=_dp, dt=_dt, at=at, push=push, gravity=gravity)

    @_locked
    def wake(self, flow: float, tilt: float) -> None:
        """Начальное условие мира, начатого на ходу: ход `flow`, наклон `tilt` (рад, нос вверх +); живое просыпается стоя."""
        self.flow = float(flow)
        self._tilt = float(tilt) - self.pitch_sum

    @_locked
    def arc(self, moment: float) -> "float | None":
        """Дуга, по которой тело идёт, как её чувствует само: поворот каналов за последний миг `moment` (с), делённый на ход
        (`flow`), 1/высота глаза; стоя или без истории — None."""
        h = self._hist
        if len(h) < 2 or not float(self.flow) > 0.0:
            return None
        t1, y1 = h[-1][3], h[-1][1]
        old = next((r for r in reversed(h) if t1 - r[3] >= float(moment)), h[0])
        dt = float(t1 - old[3])
        return float(y1 - old[1]) / dt / float(self.flow) if dt > 0.0 else None

    @_locked
    def take(self, law) -> tuple:
        """Одно чтение на шаг мира на времени мира кадра (`t` закона источника; без него — всё прочувствованное) → (поворот,
        тангаж, рад; время, с — с прошлого чтения; когда — время мира кадра, иначе часы тела)."""
        at = law["t"] if law is not None and "t" in law else None
        when = float(at) if at is not None else float(self.t_sum)
        if at is None:
            now = (self.yaw_sum, self.pitch_sum, self.t_sum)
        else:
            if self._seen_at is not None and float(at) < self._seen_at - 1.0:
                # назад на секунду — другой мир
                self._seen_at = None
                self._seen = (self.yaw_sum, self.pitch_sum, self.t_sum)
            if self._seen_at is not None and float(at) <= self._seen_at:
                return (0.0, 0.0, 0.0, when)             # кадр не новее
            now = self._sums_at(float(at))
            self._seen_at = float(at)
        out = (now[0] - self._seen[0], now[1] - self._seen[1], now[2] - self._seen[2])
        self._seen = now
        self._took = (self._took[0] + out[0], self._took[1] + out[2])
        return out + (when,)

    def _sums_at(self, at: float) -> tuple:
        """Интегралы на времени `at`: по прямой между кадрами, за последним — его темпом."""
        h = self._hist
        if not h:
            return (self.yaw_sum, self.pitch_sum, self.t_sum)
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
    def advance(self, took) -> None:
        """Шаг пути взятым шагом мира (`take`: поворот, тангаж, время), раз на шаг мира: курс += поворот, положение +=
        ход·время по курсу, пройденное += |ход·время|."""
        yaw, dt = took[0], took[2]
        self.heading = (float(self.heading) + float(yaw)) % (2.0 * math.pi)
        step = float(self.flow) * float(dt)
        self.x += step * math.cos(self.heading)
        self.y += step * math.sin(self.heading)
        self.walked += abs(step)
        self._took = (self._took[0] - float(yaw), self._took[1] - float(dt))   # проведённое — не «взято»

    @_locked
    def now(self) -> tuple:
        """Поза сейчас без глаза: путь ⊕ взятое шагом мира ⊕ доложенное с тех пор → (x, y, курс), высот глаза и рад."""
        h = (float(self.heading) + float(self.yaw_sum - self._seen[0]) + float(self._took[0])) % (2.0 * math.pi)
        step = float(self.flow) * (float(self.t_sum - self._seen[2]) + float(self._took[1]))
        return float(self.x) + step * math.cos(h), float(self.y) + step * math.sin(h), h

    @_locked
    def odometry(self) -> tuple:
        """Поза сейчас ⊕ часы тела → (x, y, курс, с): пространство тела стареет одним временем."""
        x, y, h = self.now()
        return x, y, h, float(self.t_sum)
