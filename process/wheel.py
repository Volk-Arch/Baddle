"""Тело за рулём, один орган: чем кадр прожит телом (удар · нагрузка · набегание) ⊕ рефлексы звеньев — руки, ноги, шея.

Звенья читают путь, который зрение читает из стоячего поля (`Cone.read`), напрямую и каждый шаг заново — две популяции одной
карты (Игорь 09-29: «субстрат с базовыми принципами и рефлексами»): К ОТКРЫТОМУ — руки ведут колесо туда, где открыто
(`world["ask"]`), ноги дают газ в меру того, насколько открыт путь самого тела (`world["open"]`); ОТ НАБЕГАЮЩЕГО — ноги тормозят
то, что набегает в полосе тела (`world["loom"]`), в мере порога, который поставил исход (`Cerebellum.bounds`), и то, что
закрыло все пути (`world["away"]`: ни один путь не уводит мимо — прочь). Между полем и звеньями ничего нет: ни несомого решения, ни «своего
хода» вместо хода, ни правил стоящего тела. Звенья — мышцы у базы: руки прямо, ноги отпущены, голова прямо; чтения их
возбуждают, мир замыкает петлю.

ОЖИДАНИЕ — ТОЖЕ АКТ (Игорь 10-01: «не всегда нужно объезжать: водители едут за другой машиной… главное — стартовать, если
поехала другая»; «важна способность оценивать собственные действия»): тело, которому закрыт его путь, стоит и ждёт, что
закрывшее уйдёт, — и мир отвечает или нет: ушло — путь открылся, и тело трогается само; не ушло — ожидание устаёт тем же
законом, что узлы мысли (`core.belief_core.FATIGUE_KEEP` за миг, присутствие — единица за миг: пройденное устаёт, непройденное
манит), и уставшее вполовину отдаёт голову взгляду назад (курс ожидание не держит — его ведёт поле своих дуг,
`process.cone`). Тем же законом устаёт поворот
шеи (`_tire`): голова, долго державшая взгляд в стороне, отдыхает у базы.

ПОСЛЕДСТВИЕ — ТОЖЕ ЧТЕНИЕ (Игорь 10-03: «действие — последствие — оценка»): тело стоит, а ноги давят — мир отказал моему акту.
Это УСИЛИЕ БЕЗ ДВИЖЕНИЯ, и устаёт им сама мышца ног (изометрическая усталость) тем же законом: газ того, кто давит и не идёт,
слабеет (вплотную к вещи глаз слеп: ближе ближней точки поле не читает — live19: тело давило в фургон педалью в пол 50 с при
«открыто 1.0»); ожидание оно утомляет как закрытый путь. Идёт тело — отказ отдыхает.

ЗАДНИЙ ХОД — ТУДА, КУДА СМОТРИТ ГОЛОВА (Игорь 10-01: «если смотрит назад и газует»): стоящее тело, которому путь впереди
закрыт сильнее, чем позади (насколько тело знает, что позади), оборачивается; глаза смотрят с зада кузова, все чтения — в
системе хода, и газ везёт тело туда, куда оно смотрит; впереди, насколько тело помнит, открылось сильнее, чем позади, — голова
возвращается. Отход кончает чтение, а не одометрия, и позади глаз видит то, во что пятится.

Учится тело ИСХОДОМ своего акта, обоими знаками, без учителя (Игорь 10-03: «только как у человека показы и самообучение»):
где пройти — у поля своих дуг (`Cone.outcome`: прошёл без боли — прочтённое закрывало меньше, больно — больше); с какого набегания
тормозить и как быстро идти — у порогов (`Cerebellum.bounds`: набегание и поток сцены; плохо затормозил — ударился, тормозил и
успел — можно позже); чем звено отвечает на
тягу — у мышц, своей тягой. Руль и педаль в чужих руках (`foreign`) — показ: смыслу прочтённого он учит так же, а умению своих
ног — порогу и парам звеньев — нет.
"""
from __future__ import annotations

import math
from collections import deque

from adapters.eye import EYE_RANGE_DEG
from core.belief_core import FATIGUE_KEEP
from core.suppression_posterior import HALF_SATURATED
from process.cerebellum import LAGS
from process.cone import FULL_LOCK, NEAR_POINT

# НОГИ — ВЕКТОРЫ (Игорь 09-23): газ и тормоз — безразмерные состояния 0…1, доли хода педали; на них действуют чувства — чтения
# поля (доли сами по себе) и набегание в мере порога, поставленного исходом (1 — у порога);
# связи — одна таблица сил (`COUPLING`), закон — один (`settle`): сумма возбуждений − сильнейшее торможение. Торможения не
# складываются: побеждает сильнейшее — газ отпущен настолько, насколько его отпускает самое тесное из чувств. Правила «если…то»
# здесь нет: поведение — сумма связей, новое чувство — строка таблицы. Кто пишет чувства — `Wheel._senses`; кто читает —
# `Wheel._feet`.
#: ТАБЛИЦА СВЯЗЕЙ: вектор → связи (чувство, знак, порог). Знак + возбуждает сверх порога, − тормозит сверх порога; порог — в
#:   единице чувства (0 — с первой доли, 1 — сверх порога, поставленного исходом). Две популяции одной карты: К ОТКРЫТОМУ — газ
#:   есть то, насколько открыт путь самого тела; ОТ НАБЕГАЮЩЕГО — тормоз есть то, насколько закрыты все пути (прочь — оно же
#:   отпускает газ: у педали одна нога, и газ, спорящий с «прочь», держал тело на месте — live15a E1: 22 с, педаль −0.1…−0.2), и
#:   набегание сверх своего порога; ниже порога оно отпускает газ; поток сцены сверх своей уставки отпускает газ и тормозит (ход
#:   держится потоком мира мимо глаза — Srinivasan и др. 1996); тело, катящееся не туда, куда смотрит (`against`), сперва тормозит
COUPLING = {
    "gas": (("open", +1, 0.0), ("away", -1, 0.0), ("against", -1, 0.0), ("loom", -1, 0.0), ("flow", -1, 1.0)),
    "brake": (("away", +1, 0.0), ("against", +1, 0.0), ("loom", +1, 1.0), ("flow", +1, 1.0)),
}

#: чувства, которые таблица читает, — все, и только их объявляет писатель (`Wheel._senses`); не прожитое чувство — None
SENSES = tuple(sorted({s for links in COUPLING.values() for s, _sg, _th in links}))


def settle(senses: dict) -> dict:
    """ОДИН ЗАКОН НА ОБА ВЕКТОРА — Σ возбуждений сверх порога − сильнейшее торможение сверх порога, в пределах хода педали
    0…1. `senses` — все чувства таблицы; None — не прожито и не действует. → {вектор: 0…1}."""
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

#: СВОЙ ДИАПАЗОН ГЛАЗА, рад — анатомия (`adapters.eye.EYE_RANGE_DEG`): в нём глаз смотрит сам, сверх него голову поворачивает шея
EYE_RANGE = math.radians(EYE_RANGE_DEG)
#: ДОКУДА ВЗГЛЯД ПОВОРАЧИВАЕТ ГОЛОВУ от её базы, рад: вместе со своим диапазоном глаза — четверть оборота; дальше глаза смотрят с
#:   другого конца кузова и передача другая (`carla_host`) — это акт шеи, не взгляд
HEAD_REACH = 0.5 * math.pi - EYE_RANGE
#: ТЕЛО СТОИТ — ход меньше половины ближней точки за секунду, 1/с: так далеко оно уходит, пока голова оборачивается (ниже — шум
#:   хода стоящего)
STILL = HALF_SATURATED * NEAR_POINT


def _tire(acc: float, presence: float, moments: float) -> float:
    """ОДНА УСТАЛОСТЬ АКТА ТЕЛА — закон узлов мысли (`core.belief_core.FATIGUE_KEEP` за миг): присутствие акта (доля 0…1)
    копится мигами, без него накопленное отдыхает тем же законом. Им устают ожидание и поворот шеи. → накопленное, мигов."""
    return acc * FATIGUE_KEEP ** moments + presence * moments


def _tiredness(acc: float) -> float:
    """Насколько устал акт, 0…1: доля своего предела (присутствие без конца копит `1 / (1 − FATIGUE_KEEP)` мигов)."""
    return min(1.0, acc * (1.0 - FATIGUE_KEEP))


class Wheel:
    """Руки, ноги и шея одного дома — и то, чем этот тик был прожит телом."""

    def __init__(self, rt):
        self.rt = rt
        self._motor_steer = 0.0          # где руки держат руль — сам акт
        self._motor_throttle = 0.0       # где нога держит педаль (газ плюс, тормоз минус)
        self._neck = 0.0                 # тяга шеи −1…1 (вправо — плюс)
        self._dt = 0.0                   # шаг последнего тонкого тика, с — быстрее него ни одна петля тела не замыкается
        self._tail: deque = deque()      # (часы тела, набегание, поток сцены, идёт ли, своими ли ногами) за самый долгий лаг
        self._hit = False                # был ли удар на прошлом тике: исход — у начала удара, а не у прижатости
        self._wait = 0.0                 # усталость ожидания, мигов присутствия (закон усталости узлов мысли, `_tire`)
        self._turn = 0.0                 # усталость поворота шеи от базы, мигов присутствия (тот же закон)
        self._refused = 0.0              # усталость отказа мира: тело стоит, а ноги давят, мигов присутствия (тот же закон)
        self._head = 0.0                 # где голова стоит на теле на этом тонком такте, рад (проприоцепция шеи)

    def _read(self, key: str) -> "float | None":
        """Чтение пути `key` последнего шага мира (`Cone.read`); None — глаз не читал."""
        iw = self.rt.vision.world
        return None if iw is None or iw[key] is None else float(iw[key])

    def looming(self) -> "float | None":
        """Набегание того, что стоит в полосе тела, как глаз его прочёл, 1/с; 0 — ничего не набегает; None — глаз не читал."""
        return self._read("loom")

    def _held(self) -> "float | None":
        """Набегание, державшееся самый долгий лаг тела, — ноги отвечают тому, на что ещё могут ответить: миг, в который глаз
        не прочёл стоящего, газа не даёт. None — глаз не читал весь лаг."""
        seen = [r[1] for r in self._tail if r[1] is not None]
        return max(seen) if seen else None

    def _pace(self) -> float:
        """Ход тела, 1/с (`Body.flow`: несут отолиты, тянет глаз)."""
        vs = self.rt._video_stream
        return float(vs.body.flow) if vs is not None else float("nan")

    def how_i_go(self) -> list:
        """«Как я еду» — чтение звеньев для рта (`llm_gateway`), как «где я» — чтение карты: иду ли тело или стоит и куда, и открыт
        ли путь, как его читает поле своих дуг. Источник без тела (без отолитов) — ответа нет."""
        vs = self.rt._video_stream
        if vs is None or vs._depth_law is None or "g_lat" not in vs._depth_law:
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
        """Насколько устало ожидание, 0…1 (`_tiredness`)."""
        return _tiredness(self._wait)

    def refused(self) -> float:
        """Насколько устал отказ мира моему толчку, 0…1 (`_tiredness`): стою, хотя давлю."""
        return _tiredness(self._refused)

    def _standing(self) -> bool:
        """Стоит ли тело — ход меньше `STILL`."""
        return abs(self._pace()) < STILL

    def _gear(self) -> float:
        """Куда тело идёт: +1 — вперёд, −1 — голова смотрит назад, и тело идёт туда (проприоцепция шеи этого такта — передачу
        мир берёт с головы сейчас, не с кадра глаза)."""
        from process.body import looks_back
        return -1.0 if looks_back(self._head) else 1.0

    def _travel(self) -> float:
        """Ход тела туда, куда оно смотрит, 1/с: глядя назад и пятясь — плюс."""
        return self._gear() * self._pace()

    # ── чем кадр прожит ────────────────────────────────────────────────────────────────────────
    def live_frame(self, crashed: bool, crash_speed: float, depth_law, dt, parvo: bool, below: bool = False) -> None:
        """ЧЕМ ЭТОТ КАДР БЫЛ ПРОЖИТ ТЕЛОМ ЗА РУЛЁМ: удар (испуг), нагрузка (вестибуляр), ИСХОД акта обоими знаками (полю своих
        дуг — своими руками и в чужих; порогу набегания — только своими), пары звеньев. Тонкая частота: параллельный парво-тик их
        не повторяет; источник без тела (без отолитов) телом не живёт."""
        if crashed:
            self.rt._appraise_and_apply(min(1.0, float(crash_speed)))   # удар — испуг: сильнее удар, сильнее вздрог
        if parvo or not depth_law or "g_lat" not in depth_law:
            return
        self._head = float(depth_law["neck"]) if "neck" in depth_law else 0.0
        cb = self.rt._cerebellum
        cb.tick(float(dt))
        self._dt = float(dt)
        foreign = "foreign" in depth_law and bool(depth_law["foreign"])
        g_lat, g_lon = float(depth_law["g_lat"]), float(depth_law["g_lon"])
        self.rt.vestibular._feel_load(g_lat, g_lon)    # грани дискомфорта читают прожитое ДО этого тика
        # ИСХОД АКТА — полю своих дуг: больно или прошёл (показ — чужие руки — учит смыслу прочтённого тем же законом); что
        #   стояло под телом в миг боли — урок тормозу
        #   стоит ли тело — весь самый долгий лаг: удар приходит к телу тиком позже и сам гасит ход (live32 life 1: 17 ударов о
        #   стоящее — ни одного урока, тело в миг боли уже «стояло»)
        still = self._standing() and not any(r[3] for r in self._tail)
        struck = self.rt.vision.cone.outcome(bool(crashed), bool(crashed) and bool(below), still)
        loom, flow = self.looming(), self._read("flow")
        if bool(crashed) and not self._hit and not foreign:
            # ПЛОХО ЗАТОРМОЗИЛ — УДАРИЛСЯ О СТОЯЩЕЕ: набегание, которое тело видело самый долгий свой лаг до удара своими ногами,
            #   идя, — уже поздно, даже мелькнувшее: на ходу глаз видит стоящим лишь ближнее (live32 life 1: 16 м/с, набегание 4.2
            #   за четверть секунды до удара — урока не было, порог не встал за всю жизнь); где ничего не набегало или тело стояло
            #   (пятилось, его толкнули сзади), учиться нечему; боль не от стоящего под телом (бордюр) набеганию не урок, а потоку —
            #   урок: шёл слишком быстро для того, что видит. Страх, ставший лишним, снимает пережитое (`Boundary.felt`)
            for name, i, own_cause in (("loom", 1, struck > 0.0), ("flow", 2, True)):
                seen = [r[i] for r in self._tail if r[3] and r[4] and r[i] is not None and r[i] > 0.0]
                if own_cause and seen:
                    cb.bounds[name].hurt(min(seen))
        self._hit = bool(crashed)
        self._tail.append((cb._t, loom, flow, not self._standing(), not foreign))
        while self._tail and self._tail[0][0] < cb._t - float(LAGS[-1]):
            self._tail.popleft()
        # ТОРМОЗИЛ И УСПЕЛ — тишайшее сверх порога, что держалось больше половины хвоста на своём ходу (тот же закон, что у урока
        #   удара), пережитое без удара лаг тела, поднимает порог; удар или чужие руки — ожидание без награды
        for i, name in ((1, "loom"), (2, "flow")):
            b = cb.bounds[name].value
            over = [r[i] for r in self._tail if r[3] and r[4] and r[i] is not None and b is not None and r[i] > b]
            lows = [r[i] for r in self._tail if r[3] and r[4] and r[i] is not None and r[i] > 0.0]
            cb.bounds[name].felt(min(over) if over and len(over) > HALF_SATURATED * len(self._tail) else None,
                                 min(lows) if lows else None, float(LAGS[-1]), bool(crashed) or foreign, cb._t)
        pace = self._pace()
        gas = max(0.0, float(depth_law["throttle"])) if "throttle" in depth_law else 0.0
        # ОЖИДАНИЕ — присутствие акта: тело стоит, а путь его закрыт (насколько закрыт); мир ответил — путь открылся, и ожидание
        #   отдыхает тем же законом
        opened = self._read("open")
        moments = float(dt) / float(self.rt.MOMENT_S)
        # ОТКАЗ МИРА — стою, хотя мои ноги давят (своя тяга: педаль в чужих руках — не мой акт): ожидание устаёт и им — путь
        #   закрыт, вижу я это или чувствую
        pushed = gas if self._standing() and not foreign and self._gear() > 0.0 else 0.0
        waits = max((1.0 - opened) if self._standing() and opened is not None else 0.0, pushed)
        self._wait = _tire(self._wait, waits, moments)
        self._refused = _tire(self._refused, pushed, moments)
        if foreign:
            return                                    # тяга чужих рук — не тяга звена: пар у показа нет
        # ПАРЫ ЗВЕНЬЕВ — только своей тягой (Held & Hein 1963). Ноги: «газ → толчок отолитов» на ходу вперёд ниже своего хода
        #   (там ответ газу линеен; на своём ходу газ держит ход, толчка нет). Руки: «руль на ходу тела → поворот каналов»
        ahead = self._gear() > 0.0                    # пары — хода вперёд: назад ответ звеньев другой
        if "throttle" in depth_law and float(depth_law["throttle"]) >= 0.0 and ahead:
            if gas > 0.0 and not self._standing():
                cb.went(pace)                         # свой ход под своим газом
            own = cb.going()
            if own is not None and 0.0 <= pace < own:
                cb.feet.feel(gas, g_lon, cb._t, bool(crashed))
        if "steer" in depth_law and pace > 0.0 and ahead:
            cb.hands.feel(float(depth_law["steer"]) * pace, float(depth_law["yaw_rate"]), cb._t, bool(crashed))

    # ── рефлексы ──────────────────────────────────────────────────────────────────────────────
    def _senses(self) -> dict:
        """ЧУВСТВА НОГ (`SENSES`). Чтения поля — доли сами по себе: ОТКРЫТО — насколько открыт путь самого тела, ПРОЧЬ —
        насколько закрыты все пути. НАБЕГАНИЕ, державшееся самый долгий лаг ног, и ПОТОК СЦЕНЫ — в мере порогов, которые поставил
        исход (`Cerebellum.bounds`: 1 — у порога); голое тело порогов не знает и не тормозит ими, пока не ударится. Все — в
        системе хода: глядя назад, «вперёд» — позади тела. Стоя тормозит одно «прочь»: ход ноль — набегать нечему, а закрытое
        всюду закрыто и стоящему; тормоз стоящего его держит (что делает тормоз, решает мир: передача — у головы, тормоз назад не
        везёт)."""
        cb = self.rt._cerebellum
        pace, held, flow = max(self._travel(), 0.0), self._held(), self._read("flow")
        away = self._read("away")
        # отказ мира — усталость самой мышцы ног: давила и не шла — газ слабеет (пятясь, тело уходит от того, что его не пустило)
        refused = self.refused() if self._gear() > 0.0 else 0.0
        # КАТИТСЯ НЕ ТУДА, КУДА СМОТРИТ — сперва стоп (live15h E3: голова вернулась вперёд, а тело укатилось назад ещё на 8 м в
        #   очередь, 10 касаний): ход против взгляда сверх «стоит» (половина ближней точки за секунду — ниже шум хода стоящего), в
        #   той же мере
        against = min(1.0, max(0.0, -self._travel() - STILL) / STILL)
        opened = self._read("open")
        return {"open": None if opened is None else opened * (1.0 - refused),
                "away": away,
                "against": against,
                "loom": (None if held is None or cb.bounds["loom"].value is None
                         else (held if pace > 0.0 else 0.0) / max(cb.bounds["loom"].value, 1e-9)),
                "flow": (None if flow is None or cb.bounds["flow"].value is None
                         else (flow if pace > 0.0 else 0.0) / max(cb.bounds["flow"].value, 1e-9))}

    def _hands(self, law) -> float:
        """РУКИ — МЫШЦА У БАЗЫ, рефлекс к открытому: колесо идёт туда, где тело пойдёт по дуге, которую просит путь
        (`world["ask"]`, 1/высота глаза), не быстрее своего звена `1/(e·τ)`; спроса нет — к базе, прямо. Сколько колеса на
        дугу — прожитый ответ рук (`Muscle`: поворот каналов на руль и ход); пока он не прожит — мера самого поля: полный ход
        колеса есть самый крутой путь популяции (`FULL_LOCK`). Хода руки не читают: дуга — место колеса, и стоя оно встаёт
        туда же. Петлю замыкает мир: тело повернуло — путь впереди другой, и спрос с ним. Пятясь, колесо ведёт дугу зеркально:
        тело, идущее задом, поворачивает туда, куда смотрит, обратным колесом. Колесо в чужих руках — держат его они. → руль
        этого тика."""
        cb, dt = self.rt._cerebellum, self._dt
        steer = self._motor_steer
        if "foreign" in law and bool(law["foreign"]):
            return steer
        g = cb.hands.gain()
        lived = g is not None and g > 0.0
        rate = dt / (math.e * max(float(cb.hands.lag) if lived else float(LAGS[-1]), dt, 1e-3))   # скорость звена
        ask = self._read("ask")
        to = 0.0 if ask is None else max(-1.0, min(1.0, self._gear() * ask / (g if lived else FULL_LOCK)))
        return steer + max(-rate, min(rate, to - steer))

    def _feet(self, vec: dict) -> tuple:
        """Две ноги → педаль −1…1 (газ плюс, тормоз минус) ⊕ газ и тормоз порознь — прибору судьи. Вектор газа — доля полного
        толчка, который ноги хотят почувствовать; педаль из неё делает прожитая прямая ног с её порогом (`Muscle.pull`); не
        прожита — вектор идёт в педаль как есть: голое тело едет туда, где открыто, с первого тика; глаз закрыт — ноги читают то,
        что тело знает о своём пространстве (`Cone.thin`), как с открытыми."""
        cb = self.rt._cerebellum
        full = cb.feet.full()                                          # толчок полной педали по прожитой прямой
        want = vec["gas"]
        pedal = cb.feet.pull(want * full) if want > 0.0 and full is not None else None
        gas = want if pedal is None else min(1.0, max(0.0, pedal))
        return gas - vec["brake"], gas, vec["brake"]

    def _neck_pull(self, law) -> float:
        """ШЕЯ — разгрузить глаз, покой — база (Игорь 09-28: «шея по умолчанию прямо… поворот — акт, который стоит энергии»):
        голова идёт туда, где взгляд, ушедший за свой диапазон (`EYE_RANGE`), встанет на его край, а взгляд в своём диапазоне
        голову не зовёт — она у базы. Взгляд поворачивает голову не дальше `HEAD_REACH` от базы — с краем глаза до четверти
        оборота: за ней глаза смотрят с другого конца кузова и передача другая, а это акт, не взгляд (q1002g: взгляд переходил 90°
        12–19 раз в минуту, и каждый переход перекладывал передачу под газом). ПОВОРОТ УСТАЁТ (Игорь 09-28: «каждое звено само
        стремится к базе… поворот — акт, стоит энергии и устаёт») тем же законом, что ожидание (`_tire`; присутствие — доля
        досягаемого взгляду поворота, на которую голова ушла от базы), и зов взгляда на голову слабеет в меру этой усталости:
        голову, ушедшую за 45°, держал лишь взгляд, ищущий в той стороне, куда она смотрит, — петля без возврата. База — туда,
        куда тело пойдёт: ОБЕРНУТЬСЯ (Игорь 10-01: «смотрит назад и газует») — стоящему телу, чьё ожидание устало вполовину (как
        картина, на которую не смотрят: `FATIGUE_KEEP` за миг), путь туда, куда оно смотрит, закрыт сильнее, чем
        противоположный, насколько тело его знает (`away` против `behind`); обернувшееся смотрит назад, пока впереди закрыто
        сильнее, чем позади; открылось — голова возвращается. Тяга — промах головы в мере того же диапазона: полная, когда голове
        недостаёт целого диапазона глаза. Источник без шеи — тянуть нечем."""
        if "neck" not in law:
            return 0.0
        neck = float(law["neck"])
        away, behind = self._read("away"), self._read("behind")
        ahead = self._gear() > 0.0
        closed_ahead, closed_behind = (away, behind) if ahead else (behind, away)
        # оборачивается стоящее тело, чьё ожидание устало вполовину, когда путь вперёд закрыт сильнее, чем позади: сперва ждёт
        #   (произведение «закрыто впереди · усталость > закрыто позади» при позади 0 — о заде тело почти ничего не знает —
        #   срабатывало при всякой усталости: 0–2 с ложной стоянки за автобусом, carla_pair120_1002); обернувшееся смотрит назад,
        #   пока впереди закрыто сильнее, чем позади, в мере неуставшей шеи: поворот назад — самый дальний от покоя, он устаёт
        #   (live25 E1: голова стояла назад 36 с, тело ушло задом на 177 м)
        fresh = 1.0 - _tiredness(self._turn)
        back = (closed_ahead is not None and closed_behind is not None and closed_ahead * fresh > closed_behind
                and (not ahead or (self._standing() and self.tired() > HALF_SATURATED)))
        base = math.pi if back else 0.0
        # поворот от ПОКОЯ шеи — присутствие акта шеи этого шага (обернуться — тоже поворот, и самый дальний)
        turned = min(1.0, abs(math.remainder(neck, 2.0 * math.pi)) / HEAD_REACH)
        self._turn = _tire(self._turn, turned, self._dt / float(self.rt.MOMENT_S))
        if back or not ahead:
            # оборачиваясь (и возвращаясь), голова уводит взгляд с собой: разгружать глаз, державший то, что было впереди, значило
            #   бы держать голову там, куда он смотрел (live15c E1: голова качалась у ±0.5 рад 95 с — глаз по VOR держал фургон;
            #   live15d E1: вернуться не смогла — глаз держал то, что позади, и тело 40 с ехало задом)
            head = base
        else:
            d0 = self.rt._gaze_hold["dir"]
            rel = math.remainder(neck + (float(d0[0]) if d0 is not None else 0.0) - base, 2.0 * math.pi)   # взгляд от базы
            # где голове стоять: глаз в своём диапазоне, голова не дальше досягаемого взгляду и в меру неуставшей шеи
            head = base + fresh * math.copysign(min(HEAD_REACH, max(0.0, abs(rel) - EYE_RANGE)), rel)
        return max(-1.0, min(1.0, math.remainder(head - neck, 2.0 * math.pi) / EYE_RANGE))

    def _motor_emit(self, trace, law) -> None:
        """Команда в след (`trace["motor"]`): руль — руки (`_hands`), педаль — ноги (`_feet`), шея (`_neck_pull`). `why`: «free» —
        глаз читает, «blind» — не читал, «no_body» — тела нет; `field` — путь, как его прочли звенья (прибору судьи)."""
        self.rt.vision.cone.thin()                    # путь этого такта — из конуса тела, и с закрытыми глазами
        vs = self.rt._video_stream
        if vs is None or law is None or self.rt._cerebellum is None:
            self._motor_steer = self._motor_throttle = self._neck = 0.0
            trace["motor"] = {"steer": 0.0, "throttle": 0.0, "why": "no_body", "field": None, "neck": 0.0}
            return
        iw = self.rt.vision.world
        senses = dict.fromkeys(SENSES)
        if iw is not None:
            senses.update(self._senses())
        vec = settle(senses)
        # РУЛЬ — СОСТОЯНИЕ (Игорь 09-20: «каждая секунда — продолжение того, что было»): руки чувствуют, где колесо стоит
        #   (применённый руль из закона источника), и ведут его; в чужих руках — идут за ним
        if "steer" in law:
            self._motor_steer = float(law["steer"])
        self._motor_steer = max(-1.0, min(1.0, self._hands(law)))
        self._motor_throttle, gas, brake = self._feet(vec)
        self._neck = self._neck_pull(law)

        def r(key, nd):
            return None if iw is None or iw[key] is None else round(float(iw[key]), nd)
        trace["motor"] = {"steer": round(self._motor_steer, 3), "throttle": round(self._motor_throttle, 3),
                          "why": "blind" if self.looming() is None else "free",
                          # путь, как его прочли звенья: набегание стоящего (1/с), свой курс (рад), насколько он закрыт,
                          #   спрос (1/высота глаза), газ и тормоз, открыто · прочь · позади
                          "field": (None if iw is None else (r("loom", 3), r("way", 4), r("shut", 4), r("ask", 4),
                                                             round(gas, 2), round(brake, 2), r("open", 2), r("away", 2),
                                                             r("behind", 2))),
                          "neck": round(self._neck, 3)}
