"""Тело: своё движение и ритм — бегущие интегралы каналов и часов, ХОД, путь по своим чувствам, поправки от узнанного
места. Своё движение вперёд — ХОД, СОСТОЯНИЕ тела (доля высоты глаза в секунду): его несут отолиты за вычетом тяжести, как
тело её знает (внутренняя модель тяжести — `Body.feel`); с дороги впереди хода не прочесть (Игорь 10-02). Метров и
спидометра у тела нет, путь — в высотах глаза. Углы в радианах.
"""
from __future__ import annotations

import math
from collections import deque


def on_head(az: float, el: float, neck: float) -> tuple:
    """Направление тела (вправо `az` · вверх `el`, рад от его оси) → в систему ГОЛОВЫ, что стоит на шее: поворот шеи
    вычитается (по кругу: голова, обернувшаяся назад, видит то, что позади тела, у себя впереди). Один закон — фокусу
    расширения поля (`Vision.world_step`: куда идёт тело) и цели взгляда идущего тела (`Gaze._going`); где голова стоит —
    проприоцепция шеи."""
    return math.remainder(float(az) - float(neck), 2.0 * math.pi), float(el)


def looks_back(neck: float) -> bool:
    """Голова смотрит НАЗАД — обернулась дальше четверти оборота (проприоцепция шеи): глаза смотрят с другого конца тела, и
    тело идёт туда, куда она смотрит (передача — у мира с головы)."""
    return abs(float(neck)) > 0.5 * math.pi


def at_rest(az: float, neck: float) -> tuple:
    """Направление тела `az` на высоте ПОКОЯ ГЛАЗА (`EYE_REST_DEG` ниже прямого) — в систему головы (`on_head`): куда смотрит
    расслабленный глаз, ищущий по азимуту тела."""
    from adapters.eye import EYE_REST_DEG
    return on_head(az, -math.radians(EYE_REST_DEG), neck)


class Body:
    """Что тело знает о собственном движении между кадрами."""

    __slots__ = ("flow", "yaw", "yaw_sum", "pitch_sum", "t_sum", "_seen", "x", "y", "heading", "_fixes", "_hist",
                 "_seen_at", "_took", "_tilt", "_moment", "_felt")

    def __init__(self, moment: float) -> None:
        # ХОД — состояние, доля высоты глаза в секунду: несут отолиты за вычетом тяжести (`feel`); тело просыпается стоя
        self.flow = 0.0
        # НАКЛОН, на котором тело стоит, рад (носом вверх — плюс): что отолиты чувствуют стоя, есть тяжесть; None — тело ещё
        #   ничего не почувствовало
        self._tilt = None
        # ПОКОЙ — отолиты не почувствовали ни одной перемены целый миг (`moment`, с времени мира — миг поля веры): сила тела за
        #   последний миг (время тела, сила)
        self._moment = float(moment)
        self._felt: deque = deque()
        self.yaw = 0.0          # поворот за тик, рад — каналы (гироскоп живьём)
        # интегралы каналов и часов бегут и не обнуляются: пишет один путь (`feel`), шаг мира читает разность
        #   с прошлого чтения (`take`) — приращение, пришедшее посреди шага, достаётся следующему, а не стирается
        self.yaw_sum = 0.0      # интеграл каналов, рад
        self.pitch_sum = 0.0    # смена посадки (тангаж), рад — вторая ось той же копии
        self.t_sum = 0.0        # прожитое время, с
        self._seen = (0.0, 0.0, 0.0)   # те же интегралы при прошлом чтении шагом мира
        self._took = (0.0, 0.0)        # шаг, взятый шагом мира, но ещё не проведённый в путь (поворот, время) — его видит `now`
        # часы тела — часы мира: интегралы помнят время мира каждого кадра, и шаг мира читает их на времени
        #   своего кадра (`take(at)`), а не в миг стенки — иначе приор поворота покрывал бы не те два кадра
        self._hist: deque = deque(maxlen=64)   # (время мира, поворот, тангаж, время тела) на кадрах тела
        self._seen_at = None           # время мира прошлого чтения шагом мира
        # путь тела — одометрия (решётчатые клетки): интеграл своего потока земли по своему курсу, высот глаза; ноль — где
        #   тело проснулось. Читает этаж места (`PlaceFloor._place_moment`).
        self.x = 0.0
        self.y = 0.0
        self.heading = 0.0      # курс, рад — интеграл собственных каналов; узнанное место правит его (HD-клетки)
        self._fixes: list = []  # поправки позы от узнанного места — ждут хозяина тела (`take_fix`)

    def feel(self, yaw: float = 0.0, pitch: float = 0.0, dt: float = 0.0, at: "float | None" = None,
             push: float = 0.0, gravity: float = 0.0) -> bool:
        """Приращение каналов, отолитов и часов за тик. Пишет один путь, что держит время тела (живьём тонкий, на записи —
        `Recording.drive`). `at` — время мира кадра, которым приращение кончилось: по нему шаг мира найдёт интегралы своего
        кадра. `push` — продольная сила отолитов в мере своего роста, 1/с²; `gravity` — тяжесть мира в той же мере (закон
        источника; 0 — отолиты источника тяжести не чувствуют). Отолит не отличает наклона от разгона: ХОД несёт то, что от
        силы остаётся за ТЯЖЕСТЬЮ, как тело её знает, — проснувшись стоя, тело чувствует одну тяжесть, и каналы поворачивают
        её вместе с телом (тангаж; внутренняя модель тяжести — Merfeld и др. 1999): стоящему на уклоне ход не мерещится.
        ПОКОЙ — отолиты не почувствовали ни одной перемены целый миг: тело стоит, и оно снова как проснувшееся — ход ноль, что
        чувствуется, есть тяжесть (едущее тело дорога трясёт всегда; удар, взятый отолитами и каналами раз на тик мира, сбивает
        оба интеграла, и покой их возвращает). → проснулось ли тело этим мигом (первая сила в этом мире)."""
        if at is not None and self._hist and float(at) < self._hist[-1][0]:
            # время мира пошло назад — это другой мир: прежние кадры ему чужие, и тело в нём просыпается стоя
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
                    self._felt.popleft()            # держится одна сила старше мига: миг покрыт целиком
            calm = bool(self._felt) and self.t_sum - self._felt[0][0] >= self._moment and len({f for _t, f in self._felt}) == 1
            if woke or calm:
                # проснулось или стоит: что отолиты чувствуют, есть тяжесть
                self._tilt = math.atan2(float(push), math.sqrt(max(g * g - float(push) ** 2, 0.0))) - self.pitch_sum
            self.flow = 0.0 if calm else self.flow + (float(push) - g * math.sin(self._tilt + self.pitch_sum)) * float(dt)
        if at is not None:
            self._hist.append((float(at), self.yaw_sum, self.pitch_sum, self.t_sum))
        return woke

    def wake(self, flow: float, tilt: float) -> None:
        """Проснуться в этом миге с ходом `flow` (доля высоты глаза в секунду) на наклоне `tilt` (рад, носом вверх — плюс) —
        начальное условие мира, начатого на ходу (`Recording.drive`: автопилот трогается до первого кадра записи, и судья
        записи кормит тело не с её первого кадра); живое тело просыпается стоя (`feel`)."""
        self.flow = float(flow)
        self._tilt = float(tilt) - self.pitch_sum

    def take(self, at: "float | None" = None) -> tuple:
        """Чтение шагом мира, одно на шаг: (поворот, рад; тангаж, рад; время, с) с прошлого чтения. `at` — время
        мира кадра шага: интегралы берутся на нём (`_sums_at`). Без `at` — всё прочувствованное (запись, камера:
        чувствует и шагает один поток)."""
        if at is None:
            now = (self.yaw_sum, self.pitch_sum, self.t_sum)
        else:
            if self._seen_at is not None and float(at) < self._seen_at - 1.0:
                # время мира пошло назад на секунду и больше — другой мир (новый прогон на том же теле, 09-16: с
                #   застрявшими часами глаз не правил скорость, и отолиты разогнали стоящее тело до 74 м/с за 300 с)
                self._seen_at = None
                self._seen = (self.yaw_sum, self.pitch_sum, self.t_sum)
            if self._seen_at is not None and float(at) <= self._seen_at:
                return (0.0, 0.0, 0.0)                   # кадр не новее прочитанного — шагу нечего есть
            now = self._sums_at(float(at))
            self._seen_at = float(at)
        out = (now[0] - self._seen[0], now[1] - self._seen[1], now[2] - self._seen[2])
        self._seen = now
        self._took = (self._took[0] + out[0], self._took[1] + out[2])
        return out

    def _sums_at(self, at: float) -> tuple:
        """Интегралы на времени мира `at` по кадрам, которые тело застало: точно на кадре, по прямой между
        кадрами; за последним — темпом последнего промежутка (живьём тонкий бывает на кадр позади глаза; ошибка
        продолжения достаётся следующему шагу, сумма не теряется)."""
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
                return h[0][1:]                          # старше памяти — самый ранний кадр, что тело помнит
            a, b = h[i - 1], h[i]
            if a[0] == at:
                return a[1:]
        k = (at - a[0]) / (b[0] - a[0])
        return tuple(x + (y - x) * k for x, y in zip(a[1:], b[1:]))

    def advance(self, yaw: float, dt: float) -> None:
        """Шаг пути, раз на шаг мира: курс += поворот этого шага, положение += ход × его время по курсу, высот глаза.
        Компаса и спидометра у тела нет: курс и положение правит только узнанное место."""
        self.heading = (float(self.heading) + float(yaw)) % (2.0 * math.pi)
        step = float(self.flow) * float(dt)
        self.x += step * math.cos(self.heading)
        self.y += step * math.sin(self.heading)
        self._took = (self._took[0] - float(yaw), self._took[1] - float(dt))   # проведённое — уже не «взято»

    def now(self) -> tuple:
        """Где тело СЕЙЧАС по своему телу, без глаза: поза последнего шага пути ⊕ шаг, взятый шагом мира и ещё не проведённый
        (глаз этого шага видит мир уже после него), ⊕ что каналы и ход доложили с тех пор (с закрытыми глазами тело знает, куда
        идёт) → (x, y, курс), высот глаза и рад. Тонкий такт, пришедший между взятием и шагом пути, видит то же тело (аудит
        10-03: поза отскакивала на шаг назад — (0.25, 0.005, 0.02) → (0, 0, 0))."""
        h = (float(self.heading) + float(self.yaw_sum - self._seen[0]) + float(self._took[0])) % (2.0 * math.pi)
        step = float(self.flow) * (float(self.t_sum - self._seen[2]) + float(self._took[1]))
        return float(self.x) + step * math.cos(h), float(self.y) + step * math.sin(h), h

    def post_fix(self, before, after) -> None:
        """Поправка позы от узнанного места: (x, y, курс) мига, для которого место прочитано, и та же поза,
        исправленная местом. Кладёт медленный путь; применяет хозяин тела (`take_fix`) — у позы один писатель."""
        self._fixes.append((tuple(before), tuple(after)))

    def take_fix(self) -> list:
        """Применить отложенные поправки: путь, пройденный с того мига, переносится вместе с ним жёстко — поворот
        на поправку курса вокруг прежней позы ⊕ сдвиг в исправленную (замыкание петли — один сдвиг, узнанный
        после разрыва вид — и курс). → применённые переносы [(прежняя поза, исправленная)] — их же проходит всё, что тело
        знает о своём пространстве (`Cone.follow`): поправка карты мест не двигает того, что стоит у тела."""
        done = []
        while self._fixes:
            (x0, y0, h0), (x1, y1, h1) = self._fixes.pop(0)
            done.append(((float(x0), float(y0), float(h0)), (float(x1), float(y1), float(h1))))
            if (float(self.x), float(self.y), float(self.heading)) == (float(x0), float(y0), float(h0)):
                self.x, self.y, self.heading = float(x1), float(y1), float(h1)   # с того мига тело не сдвинулось
                continue
            self.x, self.y = rigid(float(self.x), float(self.y), (x0, y0, h0), (x1, y1, h1))
            self.heading = (float(self.heading) + float(h1) - float(h0)) % (2.0 * math.pi)
        return done


def rigid(X, Y, before, after):
    """ЖЁСТКИЙ ПЕРЕНОС того, что пройдено с позы `before` (x, y, курс): поворот на поправку курса вокруг прежней позы ⊕ сдвиг в
    исправленную `after` — так узнанное место правит тело (`Body.take_fix`) и всё, что тело знает о своём пространстве
    (`Cone.follow`). Скаляры или массивы."""
    (x0, y0, h0), (x1, y1, h1) = before, after
    c, s = math.cos(float(h1) - float(h0)), math.sin(float(h1) - float(h0))
    dx, dy = X - float(x0), Y - float(y0)
    return float(x1) + c * dx - s * dy, float(y1) + s * dx + c * dy


class Pose:
    """Поза одного мига — (x, y, курс) тела, снятые быстрым путём: по ней медленный путь читает место и правит её;
    в живое тело правку вносит его хозяин (`Body.take_fix`)."""

    __slots__ = ("x", "y", "heading")

    def __init__(self, x: float, y: float, heading: float) -> None:
        self.x, self.y, self.heading = float(x), float(y), float(heading)
