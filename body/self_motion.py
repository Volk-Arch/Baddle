"""Своё движение тела: бегущие интегралы каналов и часов, ХОД (доля высоты глаза в секунду — отолиты за вычетом тяжести,
сведённые со свидетелем глаза по точности), путь — ход по курсу на каждом тонком такте, в высотах глаза. Метров,
спидометра и компаса нет; с дороги впереди хода не прочесть; место тела не переставляет. Углы в рад.
"""
from __future__ import annotations

import math
import threading
from collections import deque

#: постоянная вестибулярных законов, с — запас скорости (velocity storage: Raphan, Matsuo & Cohen 1979, 15…20 с; приор
#:   «стою» — Laurens & Angelaki 2011): за неё ход отолитов тает к покою и наклон тянется к тому, что отолит говорит один;
#:   окно прожитых свойств тела (`BODY_WINDOW_S`, минуты) — не закон канала
VESTIBULAR_S = 20.0
from house.laws import MOMENT_S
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
        нет); смотрит ли голова назад — передача мира (`gear`): тело идёт туда, куда она смотрит. КУДА ИДЁТ ТЕЛО В ГОЛОВЕ —
        одно чувство шеи (туловище в голове: Mergner и др. 1991): `ahead` = полоборота назад − шея, по кругу. → {step_s, turn,
        when, back, neck (None — шеи нет), ahead — рад, flip — обернулась или вернулась}."""
        neck = float(law["neck"]) if "neck" in law else None
        self.when = float(took[3])
        step_s = 0.0 if self._when_prev is None else max(0.0, self.when - self._when_prev)   # с
        self._when_prev = self.when
        turn = took[:2]
        if neck is not None:
            # поле в системе головы: приор — поворот тела ⊕ шеи; путь тела шея не трогает
            turn = (turn[0] + (0.0 if self._neck_prev is None else neck - self._neck_prev), turn[1])
            self._neck_prev = neck
        back = gear(law) < 0.0
        flip = self.back is not None and back != self.back
        self.back, self.neck = back, 0.0 if neck is None else neck
        return {"step_s": step_s, "turn": turn, "when": self.when, "back": back, "neck": neck,
                "ahead": math.remainder(math.pi * back - self.neck, 2.0 * math.pi), "flip": flip}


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

    __slots__ = ("flow", "_sd", "yaw_sum", "pitch_sum", "t_sum", "_seen", "x", "y", "walked", "_hist", "_seen_at", "_tilt",
                 "_run", "_lock")

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.flow = 0.0                # ХОД, доля высоты глаза/с; просыпается стоя
        self._sd = 0.0                 # его неуверенность, высот глаза/с
        self._tilt = None              # наклон, рад (нос вверх +); None — не чувствовало
        self._run = None               # (часы тела, сила) с тех пор, как сила неизменна; None — не чувствовало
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
        тела (`Runtime.thin`) и лишь с отолитами (`lives`); канал тангажа — если объявлен. Отолит не отличает наклона от
        разгона: ХОД = ∫(сила − тяжесть, повёрнутая каналами) — внутренняя модель тяжести (Merfeld и др. 1999); наклон тянется к
        тому, что отолит говорит один, за постоянную вестибулярного закона (`VESTIBULAR_S`; соматогравитация; первая сила мира
        — тяжесть: тело просыпается стоя). ХОД РЕЛАКСИРУЕТ К ПРИОРУ «СТОЮ» тем же законом (постоянного хода отолит не
        чувствует — Laurens & Angelaki 2011); неуверенность хода растёт всем, чем он сдвинулся сам, и тает свидетелем глаза (`see_pace`).
        ПОКОЙ — сила неизменна целый миг (`MOMENT_S`): фазические афференты отолита, что кодируют смену силы, молчат
        (Fernández & Goldberg 1976), нет вибрации качения — тело стоит: запас скорости разряжен (ход 0, его неуверенность 0), тяжесть прочитана
        заново; без него ошибка наклона от торможения читалась на стоянке разгоном весь запас скорости (фантомный ход).
        Время назад — другой мир: тело просыпается стоя. ПОЗА — один интеграл на такт: ход за такт по курсу каналов (`x`,
        `y`) и пройденное (`walked`) — пишет только тонкий такт."""
        dt = float(dt)                    # с мира; 0 — первый кадр
        at = float(law["t"])
        eh = float(law["eye_h"])
        push, g = float(law["g_lon"]) / eh, float(law["gravity"]) / eh
        if self._hist and at < self._hist[-1][0]:
            self._hist.clear()
            self.flow, self._sd, self._tilt, self._run = 0.0, 0.0, None, None
        self.yaw_sum += float(law["yaw_rate"]) * dt
        # носом вверх — плюс; канала тангажа нет (запись) — тангаж тела не меняется
        self.pitch_sum += float(law["pitch_rate"]) * dt if "pitch_rate" in law else 0.0
        self.t_sum += dt
        if dt > 0.0 and (self._run is None or push != self._run[1]):
            self._run = (self.t_sum, push)                      # сила сменилась — ряд заново
        rest = self._run is not None and self.t_sum - self._run[0] >= MOMENT_S
        lean = math.atan2(push, math.sqrt(max(g * g - push ** 2, 0.0))) - self.pitch_sum
        keep = math.exp(-dt / VESTIBULAR_S)
        self._tilt = lean if self._tilt is None or rest else lean + (self._tilt - lean) * keep
        a = (push - g * math.sin(self._tilt + self.pitch_sum)) * dt
        self._sd = 0.0 if rest else self._sd + abs(a) + (1.0 - keep) * abs(self.flow)   # неуверенность — чем сдвинулся не глазом
        self.flow = 0.0 if rest else keep * self.flow + a
        step = self.flow * dt                                   # ход такта — по курсу каналов
        self.x += step * math.cos(self.yaw_sum)
        self.y += step * math.sin(self.yaw_sum)
        self.walked += abs(step)
        self._hist.append((at, self.yaw_sum, self.pitch_sum, self.t_sum, self.x, self.y))

    @_locked
    def see_pace(self, seen) -> None:
        """СВИДЕТЕЛЬ ГЛАЗА — ход, прочтённый трансляционным VOR (`Cone._pace`: ход, его дисперсия; None — не видел): сводится с
        интегралом отолитов по точности (Калман 1960; зрение и вестибулярный ход — Zacharias & Young 1981)."""
        if seen is None:
            return
        v, var = float(seen[0]), float(seen[1])
        own = self._sd * self._sd
        if not own + var > 0.0:
            return
        k = own / (own + var)
        self.flow += k * (v - self.flow)
        self._sd *= math.sqrt(1.0 - k)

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
            now = self._sums_at(at)[:3]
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
