"""Тело за рулём: чем кадр прожит (удар · нагрузка · набегание) ⊕ рефлексы рук, ног, шеи — мышцы у базы (руки прямо, ноги
отпущены, голова прямо), читающие путь поля (`Cone.read`) напрямую, без несомого решения: К ОТКРЫТОМУ (руки к `ask`, газ —
`open`) и ОТ НАБЕГАЮЩЕГО (страх, тормоз `away`); петлю замыкает мир. Ожидание, поворот шеи и усилие без движения — акты, устают
законом узлов мысли (`_tire`). Газ везёт туда, куда смотрит голова; отход кончает чтение, не одометрия. Учит исход обоими
знаками, без учителя: поле дуг (`Cone.outcome`), мышцы — своей тягой, страх — условный ответ (`Cerebellum.condition`);
геометрии замедления нет; показ (`foreign`) учит смыслу прочтённого, не ногам.
"""
from __future__ import annotations

import math
from collections import deque

from vision.eye import EYE_RANGE_DEG
from house.laws import FATIGUE_KEEP, HALF_SATURATED
from body.cerebellum import LAGS
from body.path import FULL_LOCK, NEAR_POINT

#: ноги — векторы 0…1 (доли хода педали): вектор → (чувство, знак, порог в единице чувства); + возбуждает, − тормозит сверх
#:   порога (`settle`); правил нет — новое чувство есть строка таблицы. «Прочь» и отпускает газ (нога одна); страх тормозит
#:   сверх ½, газ отпускает весь; катящееся против взгляда (`against`) сперва тормозит
COUPLING = {
    "gas": (("open", +1, 0.0), ("away", -1, 0.0), ("against", -1, 0.0), ("fear", -1, 0.0)),
    "brake": (("away", +1, 0.0), ("against", +1, 0.0), ("fear", +1, HALF_SATURATED)),
}

#: чувства таблицы — их объявляет `Wheel._senses`; None — не прожито
SENSES = tuple(sorted({s for links in COUPLING.values() for s, _sg, _th in links}))


def settle(senses: dict) -> dict:
    """Один закон на оба вектора: Σ возбуждений − сильнейшее торможение (не складываются), сверх порогов, в 0…1; None — не
    прожито, не действует. → {вектор: 0…1}."""
    out = {}
    for name, links in COUPLING.items():
        up, down = 0.0, 0.0
        for s, sign, th in links:
            v = senses[s]
            if v is None:
                continue
            over = max(0.0, float(v) - th)
            if sign > 0:
                up += over
            else:
                down = max(down, over)
        out[name] = min(1.0, max(0.0, up - down))
    return out


EYE_RANGE = math.radians(EYE_RANGE_DEG)     # свой диапазон глаза, рад — анатомия; сверх него голову ведёт шея
HEAD_REACH = 0.5 * math.pi - EYE_RANGE      # докуда взгляд ведёт голову, рад: с глазом — четверть оборота; дальше — акт шеи
STILL = HALF_SATURATED * NEAR_POINT         # тело стоит ниже этого хода, 1/с (ниже — шум хода стоящего)


def _tire(acc: float, presence: float, moments: float) -> float:
    """Одна усталость акта тела — закон узлов мысли (`FATIGUE_KEEP` за миг): присутствие 0…1 копится мигами, без него
    накопленное отдыхает. → накопленное, мигов."""
    return acc * FATIGUE_KEEP ** moments + presence * moments


def _tiredness(acc: float) -> float:
    """Усталость 0…1 — доля предела `1 / (1 − FATIGUE_KEEP)` мигов."""
    return min(1.0, acc * (1.0 - FATIGUE_KEEP))


class Wheel:
    """Руки, ноги и шея — и чем тик прожит телом."""

    def __init__(self, rt):
        self.rt = rt
        self._motor_steer = 0.0          # руль
        self._ask = None                 # дуга цепи звеньев (`_aim`), 1/высота глаза; None — глаз не смотрел
        self._motor_throttle = 0.0       # педаль (газ +, тормоз −)
        self._neck = 0.0                 # тяга шеи −1…1 (вправо +)
        self._dt = 0.0                   # шаг тонкого тика, с — быстрее ни одна петля тела не замыкается
        self._tail: deque = deque()      # (часы, набегание, идёт ли) за самый долгий лаг
        self._cues: deque = deque()      # (часы, набегание, поток) своего хода своими ногами — ждут исхода
        self._wait = 0.0                 # усталость ожидания, мигов
        self._turn = 0.0                 # усталость поворота шеи, мигов
        self._refused = 0.0              # усталость отказа мира, мигов
        self._head = 0.0                 # голова на теле этого такта, рад (проприоцепция шеи)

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

    def how_i_go(self) -> list:
        """«Как я еду» для рта: иду ли, куда, открыт ли путь; без отолитов — ответа нет."""
        law = self.rt.law
        if law is None or "g_lat" not in law:
            return []
        t = self._travel()
        out = ["я стою" if abs(t) < STILL else ("меня катит не туда, куда смотрю" if t < 0.0
                                                else ("я еду задом" if self._gear() < 0.0 else "я еду"))]
        opened, away = self._read("open"), self._read("away")
        if away is not None and away > HALF_SATURATED:
            out.append("пути нет — закрыто всюду")
        elif opened is not None and opened < HALF_SATURATED:
            out.append("мой путь впереди закрыт")
        return out

    def tired(self) -> float:
        """Усталость ожидания, 0…1."""
        return _tiredness(self._wait)

    def refused(self) -> float:
        """Усталость отказа мира — стою, хотя давлю, 0…1."""
        return _tiredness(self._refused)

    def _standing(self) -> bool:
        return abs(self._pace()) < STILL

    def _gear(self) -> float:
        """+1 вперёд, −1 — голова назад, тело идёт туда (шея этого такта, не кадра глаза)."""
        from body.self_motion import looks_back
        return -1.0 if looks_back(self._head) else 1.0

    def _travel(self) -> float:
        """Ход туда, куда смотрю, 1/с: глядя назад и пятясь — плюс."""
        return self._gear() * self._pace()

    # ── чем кадр прожит ────────────────────────────────────────────────────────────────────────
    def live_frame(self, crashed: bool, crash_speed: float, depth_law, dt, parvo: bool, below: bool = False) -> None:
        """Чем кадр прожит: удар, нагрузка, исход акта (полю дуг — и в чужих руках; страху — своими ногами), пары звеньев.
        Тонкая частота: парво-тик не повторяет; без отолитов телом не живёт."""
        if crashed:
            self.rt._appraise_and_apply(min(1.0, float(crash_speed)))   # удар — испуг
        if parvo or not depth_law or "g_lat" not in depth_law:
            return
        self._head = float(depth_law["neck"]) if "neck" in depth_law else 0.0
        cb = self.rt.cerebellum
        cb.tick(float(dt))
        self._dt = float(dt)
        foreign = "foreign" in depth_law and bool(depth_law["foreign"])
        g_lat, g_lon = float(depth_law["g_lat"]), float(depth_law["g_lon"])
        self.rt.vestibular._feel_load(g_lat, g_lon)    # грани читают прожитое ДО тика
        # исход — полю своих дуг: больно или прошёл; стоит ли — весь лаг: удар гасит ход тиком позже
        still = self._standing() and not any(r[2] for r in self._tail)
        self.rt.path.outcome(bool(crashed), bool(crashed) and bool(below), still)
        loom = self.looming()
        self._tail.append((cb._t, loom, not self._standing()))
        while self._tail and self._tail[0][0] < cb._t - float(LAGS[-1]):
            self._tail.popleft()
        # страх — условный ответ (как мигательный): ждавшее лаг своего хода своими ногами — удар: предвестие, нет: прошло
        flow = self._read("flow")
        if bool(crashed) and not foreign and any(r[2] for r in self._tail):
            cb.condition([c[1:] for c in self._cues], True)
            self._cues.clear()
        elif self._travel() > 0.0 and not foreign and (loom is not None or flow is not None):
            self._cues.append((cb._t, loom or 0.0, flow or 0.0))
        gone = []
        while self._cues and self._cues[0][0] < cb._t - float(LAGS[-1]):
            gone.append(self._cues.popleft()[1:])
        if gone:
            cb.condition(gone, False)
        pace = self._pace()
        gas = max(0.0, float(depth_law["throttle"])) if "throttle" in depth_law else 0.0
        # ожидание — стою, а путь закрыт; отказ мира — стою, хотя давлю
        opened = self._read("open")
        moments = float(dt) / float(self.rt.MOMENT_S)
        pushed = gas if self._standing() and not foreign and self._gear() > 0.0 else 0.0
        waits = max((1.0 - opened) if self._standing() and opened is not None else 0.0, pushed)
        self._wait = _tire(self._wait, waits, moments)
        self._refused = _tire(self._refused, pushed, moments)
        if foreign:
            return                                    # пары — только своей тягой (Held & Hein 1963)
        ahead = self._gear() > 0.0                    # пары — хода вперёд
        if "throttle" in depth_law and float(depth_law["throttle"]) >= 0.0 and ahead:
            if gas > 0.0 and not self._standing():
                cb.went(pace)
            own = cb.going()
            if own is not None and 0.0 <= pace < own:
                cb.feet.feel(gas, g_lon, cb._t, bool(crashed))   # ниже своего хода ответ газу линеен
        if "steer" in depth_law and pace > 0.0 and ahead:
            cb.hands.feel(float(depth_law["steer"]) * pace, float(depth_law["yaw_rate"]), cb._t, bool(crashed))

    # ── рефлексы ──────────────────────────────────────────────────────────────────────────────
    def _senses(self) -> dict:
        """Чувства ног (`SENSES`) в системе хода: открыто — путь тела, слабеет отказом мира (пятясь — нет); прочь — закрыты
        все пути; против — ход против взгляда сверх `STILL`; страх — набегание за лаг и поток (`Cerebellum.fear`), лишь на
        ходу. Стоя тормозит одно «прочь»."""
        pace = max(self._travel(), 0.0)
        away = self._read("away")
        refused = self.refused() if self._gear() > 0.0 else 0.0
        against = min(1.0, max(0.0, -self._travel() - STILL) / STILL)
        opened = self._read("open")
        held, flow = self._held(), self._read("flow")
        return {"open": None if opened is None else opened * (1.0 - refused),
                "away": away,
                "against": against,
                "fear": (None if held is None and flow is None
                         else (self.rt.cerebellum.fear((held or 0.0, flow or 0.0)) if pace > 0.0 else 0.0))}

    def _aim(self) -> "float | None":
        """ЦЕПЬ ЗВЕНЬЕВ (Игорь 10-13: «посмотрел вправо и увидел важное — крутишь телом, чтобы встать туда прямо»): тело —
        последнее звено за глазом и головой; оно поворачивается, пока держимое взглядом не встанет прямо, — дугой через точку
        взгляда (направление в теле — шея ⊕ глаз от базы головы, даль — наклоном взгляда, не ближе ближней точки и не дальше
        прожитого горизонта: кривизна 2·sin φ / D). Покой взгляда — прямо и чуть вниз — прямо и ведёт; просветы пути зовут
        взгляд (`Gaze._openings`), фиксация решает, тело идёт за ней. → кривизна, 1/высота глаза; None — глаз не смотрел."""
        from vision.eye import EYE_REST_DEG
        eye = self.rt.gaze.eye
        if eye is None:
            return None
        base = math.pi if self._gear() < 0.0 else 0.0
        phi = math.remainder(self._head + float(eye[0]) - base, 2.0 * math.pi)
        reach = self.rt.path._reach
        hor = reach.center() if reach is not None and reach.center() else 1.0 / math.tan(math.radians(EYE_REST_DEG))
        d = min(float(hor), 1.0 / math.tan(-float(eye[1]))) if float(eye[1]) < 0.0 else float(hor)
        return 2.0 * math.sin(phi) / max(NEAR_POINT, d)

    def arc(self) -> float:
        """Дуга, по которой тело идёт, 1/высота глаза: идя вперёд — как её чувствуют каналы и отолиты (`Body.arc`); стоя или
        пятясь — копия команды рук (руль × прожитый ответ рук, не прожит — `FULL_LOCK`; пятясь — зеркально)."""
        if self._gear() > 0.0:
            felt = self.rt.body.arc(float(self.rt.MOMENT_S))
            if felt is not None:
                return felt
        g = self.rt.cerebellum.hands.gain()
        return self._gear() * self._motor_steer * (g if g is not None and g > 0.0 else FULL_LOCK)

    def _hands(self, law) -> float:
        """Руки — колесо к дуге цепи звеньев (`_aim`) прожитым ответом рук, не прожит — `FULL_LOCK`; не быстрее `1/(e·τ)`;
        глаз не смотрел — к базе; пятясь — зеркально; в чужих руках — держат они. → руль."""
        cb, dt = self.rt.cerebellum, self._dt
        steer = self._motor_steer
        self._ask = self._aim()                       # тело хочет дугу и тогда, когда руль держат другие
        if "foreign" in law and bool(law["foreign"]):
            return steer
        g = cb.hands.gain()
        lived = g is not None and g > 0.0
        rate = dt / (math.e * max(float(cb.hands.lag) if lived else float(LAGS[-1]), dt, 1e-3))
        to = 0.0 if self._ask is None else max(-1.0, min(1.0, self._gear() * self._ask / (g if lived else FULL_LOCK)))
        return steer + max(-rate, min(rate, to - steer))

    def _feet(self, vec: dict) -> tuple:
        """→ (педаль −1…1: газ +, тормоз −; газ; тормоз). Газ — доля полного толчка через прожитую прямую ног; не прожита —
        вектор как есть."""
        cb = self.rt.cerebellum
        full = cb.feet.full()
        want = vec["gas"]
        pedal = cb.feet.pull(want * full) if want > 0.0 and full is not None else None
        gas = want if pedal is None else min(1.0, max(0.0, pedal))
        return gas - vec["brake"], gas, vec["brake"]

    def _neck_pull(self, law) -> float:
        """Шея — звено цепи между глазом и телом: держимое взглядом делится меж глазом и головой так, чтобы напряжение двух
        пружин было наименьшим (доля головы — `HEAD_REACH²/(EYE_RANGE² + HEAD_REACH²)`), голова не дальше `HEAD_REACH`; покой —
        база. Поворот устаёт (`_tire`), зов взгляда слабеет в его меру. Обернуться — стоящему с уставшим вполовину ожиданием, когда
        впереди закрыто сильнее, чем позади; держится, пока так. → тяга −1…1 (промах головы в мере `EYE_RANGE`); без шеи — 0."""
        if "neck" not in law:
            return 0.0
        neck = float(law["neck"])
        away, behind = self._read("away"), self._read("behind")
        ahead = self._gear() > 0.0
        closed_ahead, closed_behind = (away, behind) if ahead else (behind, away)
        fresh = 1.0 - _tiredness(self._turn)
        back = (closed_ahead is not None and closed_behind is not None and closed_ahead * fresh > closed_behind
                and (not ahead or (self._standing() and self.tired() > HALF_SATURATED)))
        base = math.pi if back else 0.0
        turned = min(1.0, abs(math.remainder(neck, 2.0 * math.pi)) / HEAD_REACH)   # присутствие акта шеи: поворот от покоя
        self._turn = _tire(self._turn, turned, self._dt / float(self.rt.MOMENT_S))
        if back or not ahead:
            head = base                               # оборачиваясь, голова уводит взгляд с собой
        else:
            d0 = self.rt.gaze.hold["dir"]
            rel = math.remainder(neck + (float(d0[0]) if d0 is not None else 0.0) - base, 2.0 * math.pi)   # взгляд от базы
            share = HEAD_REACH * HEAD_REACH / (EYE_RANGE * EYE_RANGE + HEAD_REACH * HEAD_REACH)
            head = base + fresh * math.copysign(min(HEAD_REACH, share * abs(rel)), rel)
        return max(-1.0, min(1.0, math.remainder(head - neck, 2.0 * math.pi) / EYE_RANGE))

    def _motor_emit(self, trace, law) -> None:
        """Команда в `trace["motor"]`: руль (`_hands`), педаль (`_feet`), шея (`_neck_pull`); `why`: free — глаз читает ·
        blind — нет · no_body — тела нет; `field` — путь, как его прочли звенья."""
        self.rt.path.thin()                    # путь такта — и с закрытыми глазами
        if law is None:
            self._motor_steer = self._motor_throttle = self._neck = 0.0
            trace["motor"] = {"steer": 0.0, "throttle": 0.0, "why": "no_body", "field": None, "neck": 0.0}
            return
        iw = self.rt.vision.world
        senses = dict.fromkeys(SENSES)
        if iw is not None:
            senses.update(self._senses())
        vec = settle(senses)
        if "steer" in law:
            self._motor_steer = float(law["steer"])   # руль — состояние: где колесо стоит (закон источника)
        self._motor_steer = max(-1.0, min(1.0, self._hands(law)))
        self._motor_throttle, gas, brake = self._feet(vec)
        self._neck = self._neck_pull(law)

        def r(key, nd):
            return None if iw is None or iw[key] is None else round(float(iw[key]), nd)
        trace["motor"] = {"steer": round(self._motor_steer, 3), "throttle": round(self._motor_throttle, 3),
                          "why": "blind" if self.looming() is None else "free",
                          # набегание 1/с, курс рад, закрыт, спрос 1/высота глаза, газ, тормоз, открыто, прочь, позади
                          "field": (None if iw is None else (r("loom", 3), r("way", 4), r("shut", 4),
                                                             None if self._ask is None else round(self._ask, 4),
                                                             round(gas, 2), round(brake, 2), r("open", 2), r("away", 2),
                                                             r("behind", 2))),
                          "neck": round(self._neck, 3)}
