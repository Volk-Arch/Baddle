"""Тело за рулём, один орган: чем кадр прожит телом (удар · нагрузка · набегание) ⊕ рефлексы звеньев — руки, ноги, шея.

Звенья читают путь, который зрение читает из стоячего поля (`Vision._way`), напрямую — две популяции одной карты (Игорь 09-29:
«субстрат с базовыми принципами и рефлексами»): К ОТКРЫТОМУ — руки ведут курс туда, где открыто (`world["ask"]`); ОТ
НАБЕГАЮЩЕГО — ноги тормозят то, что стоит в полосе самого тела и набежит на своём ходу (`world["loom"]` ⊕ `world["near"]`:
близкое впереди держит газ и стоя; мир, текущий мимо, внимания не стоит), и поворот, которого путь просит на их ходу («надо повернуть»), — против прожитых пределов (`vectors`). Звенья —
мышцы у базы: руки прямо, ноги отпущены, голова прямо; чтения их возбуждают, мир замыкает петлю — каналы рукам, отолиты
ногам. Мозжечок подстраивает силу по ошибке: прожитая прямая мышцы (`process/muscle`) ставит звено сразу, петля мира
дотягивает; пока прямая не прожита, звено ведёт одна петля.

Учится тело только ошибкой мира. УДАР: что тело прожило перед ним, то «слишком» (`Cerebellum.hurt`). УПЁРСЯ — попробуй
другое: газ, которому тело не отвечает, копит долг (`Muscle.owe`), и долг сверх обычного жмёт антагониста — тормоз; мир на
долгий тормоз стоящему телу отвечает задним ходом, и тело отступает на свой рост — пятится на свою высоту глаза (ход назад
несут отолиты и глаз, `Body.flow`). Руль и педаль в чужих руках (учитель, закон источника `foreign`) звеньям пар не дают —
живутся нормы мира.
"""
from __future__ import annotations

import math
from collections import deque

from adapters.eye import EYE_RANGE_DEG
from core.suppression_posterior import HALF_SATURATED
from process import vectors
from process.muscle import LAGS

#: СВОЙ ДИАПАЗОН ГЛАЗА, рад — анатомия (`adapters.eye.EYE_RANGE_DEG`): в нём глаз смотрит сам, сверх него голову поворачивает шея
EYE_RANGE = math.radians(EYE_RANGE_DEG)
#: выбрано: осторожный акт — половина хода звена; тело пятится тормозом вполсилы — назад глаз не смотрит
HALF = 0.5
#: УПЁРСЯ — ОТСТУПИ НА СВОЙ РОСТ: пятится тело на одну свою высоту глаза (своя мера тела; ⊗ пятиться, пока толчок назад не
#:   отдаст долг, — на ровном медленном заднем ходу толчка нет, и тело отъезжало на сантиметры: live13m, 09-29)
BACK = 1.0


class Wheel:
    """Руки, ноги и шея одного дома — и то, чем этот тик был прожит телом."""

    def __init__(self, rt):
        self.rt = rt
        self._motor_steer = 0.0          # где руки держат руль — сам акт
        self._motor_throttle = 0.0       # где нога держит педаль (газ плюс, тормоз минус)
        self._neck = 0.0                 # тяга шеи −1…1 (вправо — плюс)
        self._g_lat = self._g_lon = 0.0  # последняя прожитая нагрузка, м/с² — бросок и толчок, что чувствуют ноги
        self._dt = 0.0                   # шаг последнего тонкого тика, с — быстрее него ни одна петля тела не замыкается
        self._backing = 0.0              # сколько ещё пятиться, высот глаза (ход назад — `Body.flow`: отолиты ⊕ глаз)
        self._tail: deque = deque()      # (часы тела, набегание на своём ходу, прочитанное набегание) за самый долгий лаг — чему
        #   отвечают ноги (на своём ходу) и чему учит удар (прожитое)
        self._hit = False                # был ли удар на прошлом тике: учит начало удара, а не прижатость

    def looming(self) -> "float | None":
        """Набегание того, что стоит в полосе тела, как глаз его прочёл, 1/с (`Vision._way`); 0 — ничего не набегает; None — глаз
        не читал."""
        iw = self.rt.vision.world
        return None if iw is None or iw["loom"] is None else float(iw["loom"])

    def ahead(self) -> "float | None":
        """НАБЕГАНИЕ НА СВОЁМ ХОДУ, 1/с (Игорь 09-29: «близкое впереди держит газ и стоя, и на подходе»): как быстро набежит то, что
        стоит в полосе тела, если тело пойдёт своим ходом (`Cerebellum.own_pace`) — прочитанное набегание ⊕ близость стоящего на
        недостачу хода до своего (стоя и пятясь — весь свой ход; на своём ходу и быстрее — одно прочитанное). Своего хода не
        прожито — одно прочитанное. None — глаз не читал."""
        iw = self.rt.vision.world
        loom = self.looming()
        if loom is None:
            return None
        own = self.rt._cerebellum.own_pace()
        lack = max(0.0, float(own) - max(self._pace(), 0.0)) if own is not None else 0.0
        return loom + lack * float(iw["near"])

    def _held(self) -> "float | None":
        """Что набегало на своём ходу за самый долгий лаг тела — ноги отвечают тому, на что ещё могут ответить: миг, в который
        глаз не прочёл стоящего, газа не даёт (live13o: набегание мигало нулём посреди подхода — 64…246 раз за ногу — и каждый
        нулевой тик давал полный газ). None — глаз не читал весь лаг."""
        seen = [float(r[1]) for r in self._tail if r[1] is not None]
        return max(seen) if seen else None

    def _pace(self) -> float:
        """Ход тела, 1/с (`Body.flow`: несут отолиты, тянет глаз)."""
        vs = self.rt._video_stream
        return float(vs.body.flow) if vs is not None else float("nan")

    # ── чем кадр прожит ────────────────────────────────────────────────────────────────────────
    def live_frame(self, crashed: bool, crash_speed: float, depth_law, dt, parvo: bool) -> None:
        """ЧЕМ ЭТОТ КАДР БЫЛ ПРОЖИТ ТЕЛОМ ЗА РУЛЁМ: удар (испуг и урок), нагрузка (вестибуляр), нормы мира, пары звеньев. Тонкая
        частота: параллельный парво-тик их не повторяет; источник без тела (без отолитов) телом не живёт."""
        if crashed:
            self.rt._appraise_and_apply(min(1.0, 0.6 + float(crash_speed)))   # удар — испуг: сильнее удар, сильнее вздрог
        if parvo or not depth_law or "g_lat" not in depth_law:
            return
        cb = self.rt._cerebellum
        cb.tick(float(dt))
        self._dt = float(dt)
        foreign = "foreign" in depth_law and bool(depth_law["foreign"])
        g_lat, g_lon = float(depth_law["g_lat"]), float(depth_law["g_lon"])
        self.rt.vestibular._feel_load(g_lat, g_lon)    # грани дискомфорта читают прожитое ДО этого тика
        self._g_lat, self._g_lon = g_lat, g_lon
        loom = self.looming()
        if bool(crashed) and not self._hit:
            self._learn_hit(cb)
        self._hit = bool(crashed)
        self._tail.append((cb._t, self.ahead(), loom))
        while self._tail and self._tail[0][0] < cb._t - float(LAGS[-1]):
            self._tail.popleft()
        if foreign:
            # НОРМЫ — МИРА (09-24, Игорь: «учиться только ошибкой»): проживаются, пока тело везёт мир; своя езда их только читает
            cb.live("lat", abs(g_lat), bool(crashed))
            cb.live("lon", abs(g_lon), bool(crashed))
            if loom is not None:
                cb.live("loom", loom, bool(crashed))
            if "yaw_rate" in depth_law:
                cb.live("turn", abs(float(depth_law["yaw_rate"])), bool(crashed))   # как тело поворачивает, когда поворачивает
            iw = self.rt.vision.world
            if iw is not None:
                cb.live("flow", float(iw["flow"]), bool(crashed))
                cb.live("insist", float(iw["insist"]), bool(crashed))
        self._feel_feet(cb, depth_law, float(dt), bool(crashed), foreign)
        pace = self._pace()
        if "steer" in depth_law and not foreign and pace > 0.0:
            # ② пара рук «своя тяга → прочувствованное»: руль на ходу тела (1/с; метров нет) → поворот каналов; тело не идёт —
            #   пары нет
            cb.hands.feel(float(depth_law["steer"]) * pace, float(depth_law["yaw_rate"]), cb._t, bool(crashed))

    def _learn_hit(self, cb) -> None:
        """УДАР УЧИТ (`Cerebellum.hurt`): набегание, которое тело ПРОЖИЛО самый долгий свой лаг до удара — то, на что оно ещё
        могло ответить, — тише всего за это время, «слишком». Удар метит то, что держалось (было больше половины хвоста): мелькнувшее не
        учит, и где ничего не набегало, учиться нечему — тело стояло или пятилось (набегание впереди читается на ходу вперёд), его
        толкнули сзади или сбоку (⊗ хвост набегания «на своём ходу»: стоящему он вменял близкое впереди на свой ход, и удар о машину
        очереди сзади на заднем ходу навсегда опускал предел набегания впереди — live13y…14a 09-30, тело вставало на старте)."""
        seen = [float(r[2]) for r in self._tail if r[2] is not None and r[2] > 0.0]
        if seen and len(seen) > HALF_SATURATED * len(self._tail):
            cb.hurt({"loom": min(seen)})

    def _feel_feet(self, cb, law, dt: float, crashed: bool, foreign: bool) -> None:
        """Ноги прожили тик. ② Пары «газ → толчок отолитов» — на ходу ниже своего (там ответ газу линеен; на своём ходу газ
        держит ход, толчка нет) и пока тело не в долгу: упор не учит. ④ ДОЛГ — «жму, а тело не отвечает»: газ должен был толкнуть
        тело, как толкал всегда, а тело не дочувствовало; идущее своим ходом тело газу отвечает — долга нет. Долг сверх того, что
        обычный толчок даёт за прожитое время до касания, — путь вперёд закрыт: тело ПЯТИТСЯ (`_motor_emit`) на свою высоту глаза
        (`BACK`). Педаль в чужих ногах: её газ — не тяга ног, ни пар, ни долга; ход, которым тело везут под газом, — норма
        мира."""
        v = self._pace()
        pedal = float(law["throttle"]) if "throttle" in law else 0.0
        gas = max(0.0, pedal)
        g_lon = float(law["g_lon"])
        if self._backing > 0.0:
            self._backing = max(0.0, self._backing - max(0.0, -v) * dt)       # отступ идёт ходом назад
            return
        if foreign:
            cb.feet.forgive()
            if gas > 0.0:
                cb.live("pace", v, crashed)
            return
        own = cb.own_pace()
        if own is not None and v >= own:
            cb.feet.forgive()                              # тело идёт своим ходом — газ ему отвечает, упора нет
        else:
            cb.feet.owe(gas, g_lon, cb._t, dt)
        if not cb.feet.debt > 0.0:
            if pedal >= 0.0 and own is not None and v < own:
                cb.feet.feel(gas, g_lon, cb._t, crashed)   # тормоз — другой антагонист: под ним толчок не ответ газу
            return
        lim, push = cb.limit("loom"), cb.limit("lon")
        if lim and push and cb.feet.debt > float(push) / float(lim):
            self._backing = BACK
            cb.feet.forgive()

    # ── рефлексы ──────────────────────────────────────────────────────────────────────────────
    def _senses(self) -> dict:
        """ЧУВСТВА НОГ — каждое в единице своего ПРОЖИТОГО предела (`Cerebellum.limit`: 1 — у предела, с которым тело жило без
        боли); не прожитое — None и не действует. Набегание на своём ходу, державшееся самый долгий лаг (`_held`; так пчела
        держит поток, а не скорость — скорость не задана, она выходит из открытости сцены); НАДО ТОРМОЗИТЬ — сколько пришлось бы
        тормозить, чтобы не коснуться (ход × набегание / 2 на своём ходу — Lee 1976: чем быстрее идёшь, тем раньше то же
        набегание требует тормоза; live13o: на 6.6 и 9 м/с тормоз по одному набеганию приходил на 7…9 м), в мере прожитого
        толчка отолитов; НАДО ПОВЕРНУТЬ — какой поворот путь просит на этом ходу (спрос поля
        дуг × ход, рад/с) против поворота, которым тело жило: газ уходит ДО изгиба и в объезде (Игорь 09-28: «тормози, если
        видишь что-то сильно приближающееся или надо повернуть»); бросок и толчок отолитов; поток сцены."""
        cb, iw = self.rt._cerebellum, self.rt.vision.world
        ask, pace = (iw["ask"] if iw is not None else None), self._pace()
        held, own = self._held(), cb.own_pace()
        law = self.rt._video_stream._depth_law
        eh = float(law["eye_h"]) if law is not None and "eye_h" in law else None
        need = None
        if held is not None and eh:
            # тормоз, которым тело остановилось бы у того, что стоит, идя своим ходом: ход²/(2·близость), высот глаза за с², — в
            #   метрах мира, как толчок отолитов
            need = 0.5 * max(pace, float(own) if own is not None else 0.0) * held * eh

        def unit(x, name):
            lim = cb.limit(name)
            return None if x is None or x != x or not lim else float(x) / lim
        return {"loom": unit(held, "loom"), "need": unit(need, "lon"),
                "turn": unit(abs(float(ask)) * pace if ask is not None and pace > 0.0 else None, "turn"),
                "throw": unit(abs(self._g_lat), "lat"), "push": unit(abs(self._g_lon), "lon"),
                "flow": unit(float(iw["flow"]) if iw is not None else None, "flow")}

    def _hands(self, law) -> float:
        """РУКИ — МЫШЦА У БАЗЫ, рефлекс к открытому: колесо идёт туда, где тело повернёт так, как просит путь (`world["ask"]`,
        дуга, куда открыто, 1/высота глаза; на ход тела — поворот, рад/с), не быстрее своего звена `1/(e·τ)`; спроса нет —
        колесо к базе, прямо. Поворот — на том ходу, каким тело пойдёт (не медленнее своего, `Cerebellum.own_pace`): стоя руки
        поворачивают туда, куда просит путь. Ответ рук прожит — колесо ставит прожитая прямая (`Muscle.pull`); не прожит — ведёт петля мира:
        колесо шагает туда, чего каналам не хватает до спрошенного поворота, в мере прожитого поворота (недостача у предела —
        полный шаг звена; ⊗ знаковый шаг дрожал на шуме каналов у прямой, и ответ рук не прожился ни в одной ноге — live13m);
        поворот не прожит — мерить нечем, колесо к базе. Петлю замыкает мир: тело повернуло — путь впереди другой, и спрос с
        ним. Колесо в чужих руках — держат его они. → руль этого тика."""
        cb, dt = self.rt._cerebellum, self._dt
        g = cb.hands.gain()
        lived = g is not None and g > 0.0
        rate = dt / (math.e * max(float(cb.hands.lag) if lived else float(LAGS[-1]), dt, 1e-3))   # скорость звена
        steer = self._motor_steer
        iw = self.rt.vision.world
        ask = iw["ask"] if iw is not None else None
        own = cb.own_pace()
        pace = max(self._pace(), float(own) if own is not None else 0.0)   # ход, каким тело пойдёт
        turn = float(ask) * pace if ask is not None and pace > 0.0 else None
        pulled = None if turn is None else cb.hands.pull(turn)
        if "foreign" in law and bool(law["foreign"]):
            to = steer                                            # колесо в чужих руках — держат его они
        elif turn is None:
            to = 0.0                                              # спроса нет — к базе
        elif pulled is not None:
            to = max(-1.0, min(1.0, float(pulled) / pace))
        elif cb.limit("turn"):
            to = steer + rate * max(-1.0, min(1.0, (turn - float(law["yaw_rate"])) / float(cb.limit("turn"))))
        else:
            to = 0.0
        return steer + max(-rate, min(rate, to - steer))

    def _feet(self, vec: dict) -> tuple:
        """Две ноги → педаль −1…1 (газ плюс, тормоз минус) ⊕ газ и тормоз порознь — прибору судьи. Вектор газа — доля полного
        толчка, который ноги хотят почувствовать; педаль из неё делает прожитая прямая ног с её порогом (`Muscle.pull`); не
        прожита — вектор идёт в педаль как есть. Тело, которого не возили, нормы набегания не имеет и само не едет; глаз не
        читал — тело останавливается."""
        cb = self.rt._cerebellum
        if self.looming() is None:
            return -1.0, 0.0, 1.0
        lim = cb.limit("loom")
        if lim is None or not lim > 0.0:
            return 0.0, 0.0, 0.0
        g = cb.feet.gain()
        full = None if g is None else g + cb.feet.bias                 # толчок полной педали по прожитой прямой
        want = vec["gas"]
        pedal = cb.feet.pull(want * full) if want > 0.0 and full and full > 0.0 else None
        gas = want if pedal is None else min(1.0, max(0.0, pedal))
        return gas - vec["brake"], gas, vec["brake"]

    def _neck_pull(self, law) -> float:
        """ШЕЯ — разгрузить глаз, покой — база (Игорь 09-28: «шея по умолчанию прямо… поворот — акт, который стоит энергии»):
        голова идёт туда, где взгляд, ушедший за свой диапазон (`EYE_RANGE`), встанет на его край, а взгляд в своём диапазоне
        голову не зовёт — она у базы, прямо на теле. Тяга — промах головы в мере того же диапазона: полная, когда голове
        недостаёт целого диапазона глаза. Источник без шеи — тянуть нечем."""
        if "neck" not in law:
            return 0.0
        neck = float(law["neck"])
        d0 = self.rt._gaze_hold["dir"]
        gaze = neck + (float(d0[0]) if d0 is not None else 0.0)      # взгляд от оси тела
        head = math.copysign(max(0.0, abs(gaze) - EYE_RANGE), gaze)  # где голове стоять, чтобы глаз был в своём диапазоне
        return max(-1.0, min(1.0, (head - neck) / EYE_RANGE))

    def _motor_emit(self, trace) -> None:
        """Команда в след (`trace["motor"]`): руль — руки (`_hands`), педаль — ноги (`_feet`), шея (`_neck_pull`). `why`: «free» —
        глаз читает, «blind» — не читал, «no_body» — тела нет; `field` — путь, как его прочли звенья (прибору судьи)."""
        vs = self.rt._video_stream
        if vs is None or vs._depth_law is None or self.rt._cerebellum is None:
            self._motor_steer = self._motor_throttle = self._neck = 0.0
            trace["motor"] = {"steer": 0.0, "throttle": 0.0, "why": "no_body", "field": None, "neck": 0.0}
            return
        law = vs._depth_law
        senses = {s: None for s in vectors.SENSES}
        senses.update(self._senses())
        vec = vectors.settle(senses)
        # РУЛЬ — СОСТОЯНИЕ (Игорь 09-20: «каждая секунда — продолжение того, что было»): руки чувствуют, где колесо стоит
        #   (применённый руль из закона источника), и ведут его; в чужих руках — идут за ним
        if "steer" in law:
            self._motor_steer = float(law["steer"])
        back = self._backing > 0.0
        if back or "yaw_rate" not in law:
            rate = self._dt / (math.e * max(float(LAGS[-1]), self._dt, 1e-3))
            self._motor_steer += max(-rate, min(rate, -self._motor_steer))     # пятясь (назад глаз не смотрит) — колесо к базе
        else:
            self._motor_steer = max(-1.0, min(1.0, self._hands(law)))
        self._motor_throttle, gas, brake = self._feet(vec)
        if back or (brake > HALF and not self._pace() > 0.0):
            # пятится — или стоит перед тем, что набежало бы на своём ходу: стоящему телу тормозить нечем, тормоз на месте — знак
            #   миру «назад», и назад тело идёт вполсилы: назад глаз не смотрит
            self._motor_throttle, gas, brake = -HALF, 0.0, HALF
        self._neck = self._neck_pull(law)
        iw = self.rt.vision.world
        trace["motor"] = {"steer": round(self._motor_steer, 3), "throttle": round(self._motor_throttle, 3),
                          "why": "blind" if self.looming() is None else "free",
                          # путь, как его прочли звенья: набегание стоящего (1/с), куда открыто (рад), настойчивость, спрос
                          #   (1/высота глаза), газ и тормоз
                          "field": (None if iw is None else (None if iw["loom"] is None else round(float(iw["loom"]), 3),
                                                             None if iw["way"] is None else round(float(iw["way"]), 4),
                                                             round(float(iw["insist"]), 4),
                                                             None if iw["ask"] is None else round(float(iw["ask"]), 4),
                                                             round(gas, 2), round(brake, 2))),
                          "neck": round(self._neck, 3)}