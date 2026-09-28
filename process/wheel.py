"""Тело за рулём, один орган: чем кадр прожит телом (удар · нагрузка · набегание) ⊕ команда — руки и ноги.

Вождение — по зрению ⊕ неудобности от отолитов; метров положения у руля нет. ОДНО ПОЛЕ — ЧТЕНИЯ — ЗВЕНЬЯ (Игорь 09-28: «всё
должно читаться со стоячего поля или теменной — это всё чтения поля, скоростные рефлекторные… тормози, если видишь что-то сильно
приближающееся или надо повернуть»): карта одна (стоячее поле ⊕ ближнее пространство тела), её чтение одно — ПОЛЕ ДУГ
(`Parietal.field`: куда открыто и как быстро схлопывается), и звенья читают его напрямую, без органов посередине. РУКИ —
мышца у базы (`_hands`): колесо идёт туда, где прожитая прямая рук даёт дугу, которую просит поле (`Vision.world["ask"]`),
не быстрее своего звена; поле не настаивает — колесо у базы, прямо; петлю замыкает мир — тело повернуло, поле впереди
другое. Изгиб, полоса, объезд — одно чтение: дальнее открытое уходит в изгиб, линии держат полосу, стоящее закрывает свои
дуги. НОГИ — пара антагонистов вокруг прожитых пределов (`process/vectors`): набегание стоящего и края своей земли по СВОЕЙ
дуге (каналы; край — «надо повернуть»: время до пересечения линии) ниже предела отпускают газ, сверх — тормозят; бросок,
прочувствованный отолитами, поток сцены, продольный толчок и долги соседних звеньев — так же. Квадратов в теле нет:
нагрузку оно чувствует, а не считает. Держит своё: где руки держат колесо и где нога педаль, копию команды голове (дугу,
которую колесо даст) и последнюю прожитую нагрузку.

ГОЛОВА — ТЕЛО НА ШЕЕ (09-23): у шеи три звена позы — поворот, наклон к плечу и кивок, — векторы той же таблицы
(`_posture_senses`): покой звена — его база, голова прямо на теле (Игорь 09-28: поворот — акт, стоит энергии и напряжения
мышц); повороту к пути — глаз, ушедший за свой диапазон (`EYE_RANGE`): шея его разгружает; нагрузку, которую мир добавит звену, оно ждёт по копии команды соседа
(боковую — по дуге, которую даёт колесо, продольную — по педали ног) и по отолитам, и тянет против неё. ДОЛГ ЗВЕНА ОТДАЁТ ДЕЛО
ТОМУ, КТО ЕГО СДЕЛАЕТ (④ ⑤): шея в упоре отпускает тягу в упор (`release`) — довернут руки; наклон и кивок в долгу отпускают
газ — ход сбросят ноги; ноги в долгу пятятся — передача.
СВОЁ ДВИЖЕНИЕ КАЛИБРУЕТ ЗВЕНО (Held & Hein 1963): руль и педаль в чужих руках (закон источника `foreign` — учитель,
инструктор) не дают рукам и ногам ни пар, ни долга; голова своя всегда. НОРМЫ — МИРА (09-24): пределы, которыми тело живёт,
проживаются, пока тело везёт мир, — своя езда их только читает. Звенья, чей ответ не прожит, тело пробует само, по
одному, первым по цепи (`_trial`: голова и ноги; руки проживают себя своим ходом). Операции звена — `process/muscle`.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from adapters.eye import EYE_RANGE_DEG
from process import vectors
from process.muscle import HALF, LAGS, Muscle

#: единица отолитов — вес покоя, м/с² (1 g): контекст нагрузки звеньев позы меряется в ней, и бросок много меньше веса учит
#:   в меру себя (`Assoc.teach`, `unit`)
G = 9.81

#: ЗВЕНЬЯ ПОЗЫ ГОЛОВЫ — три оси одной шеи, один закон (`posture`): имя (угол в законе источника, мышца мозжечка) ↔ ось
#:   нагрузки, которая валит звено: боковой бросок кузова валит голову к наружному плечу (Игорь 09-22: «шея её держит и на
#:   выходе отпускает»), продольный — кивает ею (торможение — вперёд, разгон — назад); у поворота своей нагрузки почти нет —
#:   центр масс головы на его оси, контекст ему — боковой
POSTURE = (("neck", "lat"), ("tilt", "lat"), ("nod", "lon"))
#: СВОЙ ДИАПАЗОН ГЛАЗА, рад — анатомия (`adapters.eye.EYE_RANGE_DEG`): в нём глаз смотрит сам, сверх него шея разгружает глаз; им же
#:   мерятся долги звеньев, которые отпускают акт потребителю
EYE_RANGE = math.radians(EYE_RANGE_DEG)




class Wheel:
    """Руки и ноги одного дома — и то, чем этот тик был прожит телом."""

    def __init__(self, rt):
        self.rt = rt
        self._motor_steer: float = 0.0     # где руки держат руль — сам акт, за ним мира больше нет
        self._motor_throttle: float = 0.0  # где нога держит педаль (газ плюс, тормоз минус)
        self._arc: float = 0.0             # дуга, которую колесо даст (ноль — прямо), 1/м — копия команды голове (`_load_ctx`)
        self._g_lon: float = 0.0           # последняя прожитая продольная нагрузка, м/с² — неудобство, что правит газ
        self._g_lat: float = 0.0           # последняя прожитая боковая нагрузка, м/с² — бросок, что чувствуют ноги (`_senses`)
        self._dt: float = 0.0              # шаг последнего тонкого тика, с — быстрее него ни одна петля тела не замыкается
        self._backing: float = 0.0         # сколько этого долга ещё отдать, пятясь, м/с
        self._backed: float = 0.0          # сколько тело уже отошло назад, пятясь, м (своим ходом со знаком)
        # звенья позы головы (`POSTURE`): тяга мышцы −1…1 (вправо · к правому плечу · подбородок вниз — плюс), намерение — та
        #   часть тяги, что должна двигать голову (мера долга), и (часы тела, угол) прошлого тика — из разности рождается
        #   прочувствованный ход звена
        self._pose = {name: {"pull": 0.0, "intent": 0.0, "was": None} for name, _axis in POSTURE}
        self._ctx: deque = deque()         # (часы тела, контексты нагрузки по осям) — на самый долгий лаг: уроки звеньев позы
        self._trying = None                # какое звено пробует себя сейчас (`_trial`): звено позы · "feet" · None

    def looming(self) -> "float | None":
        """Набегание по ходу, 1/с — обратное время до касания стоящего в полосе тела на дуге, которой оно идёт (поле дуг,
        `Parietal.field`): скорость глаза / свободная дальность от ПЕРЕДА тела (`nose` — где у тела перёд относительно глаза, геометрия тела из закона источника, как высота
        глаза). Оба сомножителя — в масштабе тела, он сокращается: величина относительна. 0 — впереди чисто, и 0 у
        СТОЯЩЕГО тела: стоящему ничто не набегает (⊗ ∞ при нулевой скорости: живьём тело 26 с стояло с полным тормозом
        перед тем, во что упёрлось); None — глаз не читал (пары нет) или скорость неизвестна."""
        vs = self.rt._video_stream
        iw = self.rt.vision.world
        if vs is None or vs._depth_law is None or iw is None:
            return None
        free, v = float(iw["free"]), float(vs.body.v)
        if v == v and not v > 0.0:
            return 0.0                                # стоящему ничто не набегает — и когда глаз не читает (⊗ вплотную к
            #                                           стене пара слепа: «глаз не читал — стой» держало тормоз без конца)
        if free != free or v != v:
            return None
        room = free - (float(vs._depth_law["nose"]) if "nose" in vs._depth_law else 0.0)
        return v / max(room, 1e-9)                    # free = ∞ → 0; перёд уже у стоящего — время до касания ноль

    def edging(self) -> "float | None":
        """НАБЕГАНИЕ КРАЯ СВОЕЙ ЗЕМЛИ, 1/с — обратное время до того, как тело на дуге, которой идёт, ляжет на линию (поле дуг,
        `Parietal.field`; время до пересечения линии — Godthelp 1984: водитель поправляет курс при одном и том же его значении на
        любом ходу): ход / край своей земли. 0 — край не ближе пространства или тело стоит; None — линий не видели или ход
        неизвестен."""
        vs = self.rt._video_stream
        iw = self.rt.vision.world
        if vs is None or iw is None:
            return None
        edge, v = float(iw["edge"]), float(vs.body.v)
        if v == v and not v > 0.0:
            return 0.0
        if edge != edge or v != v:
            return None
        return v / max(edge, 1e-9)

    def live_frame(self, crashed: bool, crash_speed: float, depth_law, dt, parvo: bool) -> None:
        """ЧЕМ ЭТОТ КАДР БЫЛ ПРОЖИТ ТЕЛОМ ЗА РУЛЁМ: удар (боль), нагрузка и пол (вестибуляр), набегание без удара (норма
        ног) и пары звеньев мозжечку. Тонкая частота: параллельный парво-тик их не повторяет."""
        if crashed:                          # a crash is pain, not hunger (startle, like looming)
            self.rt._appraise_and_apply(min(1.0, 0.6 + float(crash_speed)))   # harder hit → bigger startle
        if not parvo:                        # удар мига, нагрузка и пара руля — у тонкого пути
            self.rt._crashed_now = bool(crashed)
            # тело — из закона источника; источник без тела (настольная пара) нагрузки не даёт — она не
            #   чувствуется, а не «нагрузка ноль»
            if depth_law and "g_lat" in depth_law:
                cb = self.rt._cerebellum
                cb.tick(float(dt))                                             # часы тела — тонкие тики
                self._dt = float(dt)
                # руль и педаль в ЧУЖИХ руках (учитель, инструктор — закон источника): их ход — не тяга звеньев тела
                foreign = "foreign" in depth_law and bool(depth_law["foreign"])
                # грани дискомфорта читают прожитую нагрузку ДО того, как этот тик в неё войдёт
                self.rt.vestibular._feel_load(float(depth_law["g_lat"]), float(depth_law["g_lon"]))
                self._g_lon = float(depth_law["g_lon"])
                self._g_lat = float(depth_law["g_lat"])
                if foreign:
                    # НОРМЫ — МИРА (09-24, Игорь: «учиться только ошибкой»): нагрузка, поворот, набегание, поток сцены и
                    #   настойчивость поля дуг проживаются, пока тело везёт мир; своя езда их только читает. ⊗ Нормы своей ездой:
                    #   боковой предел 1.99 рядом с учителем → 3.29 за одну свою ногу — тело виляло, виляние становилось нормой:
                    #   храповик
                    cb.feel_load(float(depth_law["g_lat"]), float(depth_law["g_lon"]), bool(crashed))
                    lam = self.looming()
                    if lam is not None:
                        cb.feel_loom(lam, bool(crashed))   # как близко по времени мир держит тело к стоящему впереди — без удара
                    lam = self.edging()
                    if lam is not None:
                        cb.feel_edge(lam, bool(crashed))   # как скоро по времени мир подводит тело к краю своей земли
                    iw = self.rt.vision.world
                    if iw is not None:                     # поток сцены и настойчивость поля дуг — чем тело живёт без удара
                        cb.feel_flow(float(iw["flow"]), bool(crashed))
                        cb.feel_insist(float(iw["insist"]), bool(crashed))
                self._feel_feet(cb, depth_law, float(dt), bool(crashed), foreign)
                # звенья позы — проприоцепция шеи: пара «тяга → прочувствованный ход головы на теле», долг намерения
                for name, _axis in POSTURE:
                    if name in depth_law:
                        p = self._pose[name]
                        p["was"] = self._feel_joint(getattr(cb, name), float(depth_law[name]), p["was"], p["pull"],
                                                    p["intent"], bool(crashed), float(dt))
                self._posture_lessons(cb, float(dt))
                if "steer" in depth_law and self.rt._video_stream is not None:
                    hv = float(self.rt._video_stream.body.v)
                    if foreign:
                        cb.hands.forgive()                 # колесо в чужих руках: ни пары, ни долга у рук
                    else:
                        # ② пара мышцы рук «своя тяга → прочувствованное»: применённый руль на скорости → поворот каналов
                        #   (форма ответа — степень, прожитая парами: хост поворачивает квадратом руля); без скорости пары нет
                        #   (`nan`); колесо, которое руки держат, пока пробует другое звено, пар не живёт (`_held`)
                        if not self._held("hands"):
                            cb.hands.feel(float(depth_law["steer"]) * hv, float(depth_law["yaw_rate"]), cb._t, bool(crashed))

    def _feel_joint(self, m: Muscle, angle: float, was, pull: float, intent: float, crashed: bool, dt: float) -> tuple:
        """Звено позы прожило тик: ④ долг намерения — упор хода копит его сам: тяга есть, хода нет; ② ⑥ пара «тяга →
        прочувствованный ход головы на теле» (мышца читает из неё и усиление, и нагрузку) — пока звено не упёрлось и пока его
        тяга — СВОЙ акт, а не противодействие миру: звено, что держит голову против ожидаемой нагрузки больше, чем ведёт её к
        покою (|тяга − намерение| > |намерение|), тянет коллинеарно контексту нагрузки, и пара его ответа не несёт (⊗ 09-23
        стенд: пары «тяну −1, а голову почти не ведёт» под долгим броском роняли усиление кивка впятеро; ⊗ вычитать ожидаемую
        нагрузку из пары — усиление и ожидание на одних данных разнесли связь наклона до 10⁶⁵). УПОР НЕ
        УЧИТ ни ответу, ни нагрузке (тот же закон, что у ног). Упёрлось — долг перерос меру, которой потребитель отпускает
        акт (свой диапазон глаза `EYE_RANGE`, `release`); малый долг — не упор: у звена позы под нагрузкой он копится всегда, пока
        звено не выучило её держать (09-23: «в долгу не учиться» запирало выучку нагрузки, а упор без запрета проживался
        «нагрузкой» — шея тянула в него изо всех сил). → (часы тела, угол) этого тика."""
        cb = self.rt._cerebellum
        if was is not None and cb._t > was[0]:
            felt = (float(angle) - was[1]) / (cb._t - was[0])
            m.owe(intent, felt, cb._t, dt)
            if not self._stuck(m):
                m.feel(pull, felt, cb._t, crashed, own=abs(float(pull) - float(intent)) <= abs(float(intent)))
        return (cb._t, float(angle))

    def _held(self, name: str) -> bool:
        """Звено ДЕРЖАТ, пока пробует другое (`_try`: руки держат колесо, пока пробуют голова или ноги; ноги на тормозе, пока
        пробует голова) — и держимое звено ответа не проживает: его тяга стоит, и пара говорит лишь шум того, чем тягу
        множат (09-23 живьём: колесо застыло в упоре после толчка пробы рук, голова пробовала кивок, и ложный ход глаза стоящего
        тела, 0.3…0.9 м/с, дал рукам «тянущие» пары при нулевом повороте — руки «прожили» усиление 0.002 при истинных 0.08, и
        дуга раскачала тело на прямой до съезда)."""
        if name == "hands":
            return self._trying is not None and self._trying != "hands"
        return self._trying in dict(POSTURE)

    def _stuck(self, m: Muscle) -> bool:
        """Звено упёрлось: его долг перерос меру, которой потребитель отпускает акт (`release`: свой диапазон глаза)."""
        return m.debt > EYE_RANGE

    def _posture_lessons(self, cb, dt: float) -> None:
        """③ ⑥ НАГРУЗКА УЧИТ ОЖИДАНИЕ: звено позы прожило, чем мир толкнул его сейчас (`Muscle.load`), — и учит свою связь
        (`Muscle.brace`) контекстом своей оси, который был его лаг назад (тогда тянуть и надо было, чтобы тяга подействовала
        вовремя); доля — шаг тика в петле звена `1/(e·τ)`, контекст — в единице отолитов (`G`). Контекст пишет `_load_ctx`.
        Звено, что пробует себя, нагрузки не проживает: толчок пробы проживает ответ, а «нагрузкой» ему была бы ошибка модели
        на самом толчке."""
        for name, axis in POSTURE:
            m = getattr(cb, name)
            if m.load is None or self._stuck(m) or self._trying == name:
                continue                                  # упёршееся звено нагрузки не проживает (упор не учит)
            then = self._ctx_then(float(m.lag))
            if then is not None:
                m.brace.teach(then[axis], float(m.load), float(dt) / (math.e * max(float(m.lag), float(dt), 1e-3)), cb._t, G)

    def _ctx_then(self, lag: float) -> "dict | None":
        """Контекст нагрузки (`_load_ctx`), каким он был лаг назад: тогда тянуть и надо было, чтобы тяга подействовала вовремя,
        и по нему звено ждёт нагрузку, которую чувствует сейчас. Памяти нет — None."""
        now, then = self.rt._cerebellum._t, None
        for t, c in self._ctx:
            if t > now - lag:
                break
            then = c
        return then

    def _feel_feet(self, cb, law, dt: float, crashed: bool, foreign: bool) -> None:
        """Ноги прожили тик — теми же операциями, что всякое звено. ⑦ Пары пробы — толчки газа из покоя. ④ ДОЛГ — «жму, а тело
        не отвечает» (`Muscle.owe`): газ должен был толкнуть тело, как толкал всегда (прожитое усиление), а тело не
        дочувствовало ни толчка отолитами, ни хода глазом — движущееся тело газу отвечает (доля хода за прожитое время до
        касания): сопротивление на ходу берёт толчок газа (у учителя газ 0.18 держит 8.2 м/с без толчка — ~0.7 м/с², мерено на
        трёх записях 09-23), и без хода в ответе оно копилось бы в ложный долг. Долг больше обычного хода тела — путь вперёд
        закрыт: тело ПЯТИТСЯ (газ вполсилы, руль наоборот), пока не отдаст долг, и пробует снова. ② Пары «газ → толчок»
        живутся на ходу ниже своего — там ответ газу линеен (со старта 3.5…4.5 м/с² на единицу газа; на своём ходу газ держит
        ход, толчка нет) — и пока тело не в долгу: упор не учит ни ответу, ни ходу. ⊗ До 09-23 долг копился только ниже своего
        хода — ворота, которые делал ход в ответе. Педаль в чужих ногах (учитель, инструктор): её газ — не тяга ног, ни пар,
        ни долга; ход, которым тело везут, — норма мира, как набегание и поток. Пятится тело само: у хоста своего рефлекса
        нет. Тело, идущее своим ходом, газу отвечает — упора нет, и долга там нет (⊗ подпорка `g_lon + ход·предел набегания`
        до 09-24: прямая, прожитая стартами, сулила толчок газу, что на своём ходу лишь держит ход, и без подпорки на ходу копился
        ложный долг)."""
        vs = self.rt._video_stream
        v = float(vs.body.v) if vs is not None and vs.body.v == vs.body.v else float("nan")
        pedal = float(law["throttle"]) if "throttle" in law else 0.0
        gas = max(0.0, pedal)
        g_lon, push = float(law["g_lon"]), cb.feet.gain()
        # ответ ГАЗУ живётся, пока тормоз не действует: тормоз — другой антагонист, и под ним толчок не ответ газу (прямая с
        #   порогом легла бы на торможение: газ ноль — толчок −5)
        braked = pedal < 0.0
        if self._trying == "feet" and not braked:
            cb.feet.feel(gas, g_lon, cb._t, crashed)              # ⑦ пары пробы ног — толчки газа из покоя
        if self._backing > 0.0:
            # ПЯТИТСЯ — на комнату тела для поворота (перёд за глазом ⊕ высота глаза — та же, что у пробы ног), мерой своего хода
            #   назад (ход со знаком), — или пока долг не отдан прожитым ответом газу (застрявшему и назад пути нет). ⊗ Пятиться
            #   только по часам долга (до 09-24): ход вперёд-только не видел хода назад, и тело отходило до 5 м/с на десятки
            #   метров
            self._backed += (max(0.0, -v) if v == v else 0.0) * dt
            room = float(law["nose"]) + float(law["eye_h"]) if "nose" in law and "eye_h" in law else None
            self._backing = max(0.0, self._backing - (0.0 if push is None else max(0.0, push * gas + cb.feet.bias)) * dt)
            if room is not None and self._backed >= room:
                self._backing = 0.0
            return
        if foreign:
            cb.feet.forgive()
            cb.feel_pace(v, gas, crashed)                  # ход, которым тело везёт мир, — норма мира
            return
        own = cb.own_pace()
        if own is not None and v == v and v >= own:
            cb.feet.forgive()                              # тело идёт своим ходом — газ ему отвечает, упора нет
        else:
            cb.feet.owe(gas, g_lon, cb._t, dt)
        if not cb.feet.debt > 0.0:
            # ответ газу живётся, пока тело не в долгу: упор его не учит; свой ход — норма мира, своя езда его только читает
            if (self._trying != "feet" and not self._held("feet") and not braked and own is not None and v == v
                    and v < own):
                cb.feet.feel(gas, g_lon, cb._t, crashed)          # пара мышцы ног «газ → толчок отолитов»; упор её не учит
            return
        usual = cb.pace_typical()
        if usual is not None and cb.feet.debt > usual:
            self._backing, self._backed = cb.feet.debt, 0.0
            cb.feet.forgive()

    def _posture_senses(self, law, ctx) -> dict:
        """ЧУВСТВА ГОЛОВЫ — в доле полного хода звена (ответ звена на полную тягу, `Muscle.gain`; у звена двух сторон ответ
        через ноль, и доля есть сама тяга), по сторонам пары: ПОКОЙ — звено идёт к нему петлёй вокруг себя, не быстрее
        `1/(e·e·τ)` своей задержки; ПОКОЙ ЗВЕНА — ЕГО БАЗА, голова прямо на теле (Игорь 09-28: «шея по умолчанию прямо должна
        стремиться быть в базовом положении — поворот это акт, который стоит энергии и напряжения мышц»): наклону и кивку —
        кивку — ноль; к пути голову ведёт не покой, а глаз — он смотрит вдоль пути, и сверх своего диапазона шея его разгружает;
        ВСТРЕЧНАЯ НАГРУЗКА — что мир добавит звену за его задержку (`Muscle.brace` по контексту своей оси, `_load_ctx`): звено
        тянет против неё; УПОР — долг шеи в мере своего диапазона глаза (`EYE_RANGE`): сверх меры тяга в упор гаснет —
        довернут руки; ГЛАЗ — отклонение взгляда в голове сверх своего диапазона, ведомое той же петлёй шеи: шея разгружает
        глаз. Звено, чей ответ не прожит или чью геометрию источник не объявил (`<звено>_rate`), не чувствует ничего — держит
        или пробует себя. Намерение звена (часть тяги, что ведёт голову к покою, — мера его долга) пишется здесь же."""
        cb = self.rt._cerebellum
        turn = EYE_RANGE
        out = {}
        for name, axis in POSTURE:
            m = getattr(cb, name)
            full = m.gain()
            keys = [f"{k}_{name}{sg}" for k in ("rest", "brace") for sg in "+-"]
            if name == "neck":
                keys += [f"{k}_neck{sg}" for k in ("eye", "stop") for sg in "+-"]
            if name + "_rate" not in law or not (full and full > 0.0):
                out.update({k: None for k in keys})
                self._pose[name]["intent"] = 0.0
                continue
            tau = max(float(m.lag), self._dt, 1e-3)
            # к базе: голова прямо на теле. ⊗ Покой шеи идущего — куда уходит путь (09-21, живьём 09-28 r10): петля «голова →
            #   вид → посул → путь → голова» при охвате, прожитом в потоке машин (время до касания 0.7 с против ~3 с у учителя
            #   09-21), шла вразнос — шея ±30…60°, дуга рук ±1…2.6 1/м, тело крутилось (1103° за 132 м); и голова, вертевшаяся
            #   под учителем, ломала ему свой ход (3.3 м/с при 7.5), а посул учился в заниженных метрах. Изгиб несёт посул рукам
            #   (r +0.92 к повороту впереди на записи кольца), голову к пути ведёт глаз
            wanted = -float(law[name]) / (math.e * math.e * tau)
            load = m.brace.expect(ctx[axis]) if ctx is not None else None
            load = 0.0 if load is None else float(load)
            out[f"rest_{name}+"], out[f"rest_{name}-"] = max(0.0, wanted) / full, max(0.0, -wanted) / full
            out[f"brace_{name}+"], out[f"brace_{name}-"] = max(0.0, -load) / full, max(0.0, load) / full
            if name == "neck":
                d0 = self.rt._gaze_hold["dir"]
                over = 0.0 if d0 is None else math.copysign(max(0.0, abs(float(d0[0])) - turn), float(d0[0]))
                out["eye_neck+"] = max(0.0, over) / (math.e * math.e * tau) / full
                out["eye_neck-"] = max(0.0, -over) / (math.e * math.e * tau) / full
                # намерение шеи — всё, чего она хочет: к базе ⊕ разгрузить глаз; долг копится у той стороны, куда она просит (⊗ только
                #   к покою, 09-28 стенд: глаз держал голову в упоре +1.2, база просила −, и долг «минус», перерос меру, запер возврат)
                wanted = wanted + over / (math.e * math.e * tau)
                owe = m.debt / turn
                out["stop_neck+"] = owe if m.side > 0 else 0.0
                out["stop_neck-"] = owe if m.side < 0 else 0.0
            self._pose[name]["intent"] = max(-1.0, min(1.0, wanted / full))
        return out

    def _posture(self, law, vec: dict) -> None:
        """Тяги звеньев головы — суставы их пар векторов (`vectors.joint`); источник не объявил геометрию звена (запись несёт
        лишь угол головы) — тянуть там нечего. Звенья, что держат голову против нагрузки, тяги не отпускают: их долг сбрасывает
        ход (`_feet`)."""
        for name, _axis in POSTURE:
            self._pose[name]["pull"] = (vectors.joint(vec[name + "+"], vec[name + "-"]) if name + "_rate" in law else 0.0)

    def _head(self, law, kappa: float) -> None:
        """Голова одна, без рук и ног (стенд, запись): контекст нагрузки по дуге `kappa` → чувства головы → таблица → тяги."""
        ctx = self._load_ctx(law, kappa)
        senses = {s: None for s in vectors.SENSES}
        senses.update(self._posture_senses(law, ctx))
        self._posture(law, vectors.settle(senses))

    def _load_ctx(self, law, kappa: float) -> "dict | None":
        """③ ⑥ Чем звенья позы ждут нагрузку — по оси: БОКОВОЙ бросок, который тело вот-вот почувствует, — поворот, который даст
        копия команды рук (κ·v, рад/с; упреждающая поза готовится по команде движения, а во что он обернётся нагрузкой, связь
        выучит сама — ⊗ κ·v², формула квадрата, 09-25), — и тот, что отолиты чувствуют сейчас;
        ПРОДОЛЬНЫЙ — копия педали, которую жмут ноги (газ плюс, тормоз минус), и толчок, что отолиты чувствуют сейчас (м/с²).
        Упругости самой шеи в контексте нет: у головы на оси она ноль и держать её незачем, а угол, почти нулевой у стоящего
        тела, делал шаги дельта-правила гигантскими (09-23, стенд: вес угла −56 после пробы; та же болезнь, что у взгляда у
        края орбиты — `rejected.md`). Контекст тика кладётся в память на самый долгий лаг мышцы — урок звена берёт тот, что
        был его лаг назад (`_posture_lessons`). Хода или отолитов нет — контекста нет."""
        cb, vs = self.rt._cerebellum, self.rt._video_stream
        v = float(vs.body.v)
        if not v == v or "g_lat" not in law:
            return None
        ctx = {"lat": np.array([float(kappa) * v, float(law["g_lat"])]),
               "lon": np.array([float(self._motor_throttle), float(law["g_lon"])])}
        self._ctx.append((cb._t, ctx))
        while len(self._ctx) > 1 and self._ctx[1][0] <= cb._t - float(LAGS[-1]):
            self._ctx.popleft()
        return ctx

    def _trial(self, law, gas: float) -> "str | None":
        """⑦ ЧЬЯ ПРОБА (09-23): первое по цепи звено, чей ответ не прожит и чей ответ сейчас может прийти (Blumberg 2013:
        подёргивания — одна мышца из покоя; Held & Hein 1963). Голова своя всегда — её звенья (поворот, наклон, кивок)
        пробуют, пока путь её не держит: тело стоит или его везут чужие руки; начатая проба головы идёт до конца всей головы —
        звено за звеном, пока тело ждёт на тормозе (09-23 живьём: у проснувшегося тела ход ещё не прочитан, ноги то молчат, то
        просят газ, и проба рвалась на обрывки по тику; а между звеньями ложный ход глаза отпускал ноги, и следующее звено
        оставалось без пробы). Руль и педаль в чужих руках не пробуются: их ход до тела не доходит. Ноги — из покоя,
        когда они никуда не просят и впереди свободно дальше высоты глаза за передом тела (толчок газа тело проедет), пока
        свободно дальше переда (у стоящего тела свободная дальность дрожит: без запаса проба ног рвалась, 81 обрывок за 10 с). Руки
        отдельно не пробуют: пока их ответ не прожит, колесо идёт осторожным шагом звена (`_hands`). → имя пробующего звена или
        None."""
        cb = self.rt._cerebellum
        if self._trying in dict(POSTURE):
            for name, _axis in POSTURE:
                if name + "_rate" in law and getattr(cb, name).gain() is None:
                    return name                           # начатая проба головы идёт до конца ВСЕЙ головы: звенья подряд
        foreign = "foreign" in law and bool(law["foreign"])
        v = float(self.rt._video_stream.body.v)
        if foreign or not (v > 0.0 and gas > 0.0):        # голову путь не держит: тело стоит или его везут чужие руки
            for name, _axis in POSTURE:
                if name + "_rate" in law and getattr(cb, name).gain() is None:
                    return name
        if foreign or self._backing > 0.0:
            return None                                   # руль и педаль в чужих руках — или тело пятится: не до проб
        if cb.feet.gain() is None and not gas > 0.0 and (self._trying == "feet" or not v > 0.0):
            # ноги пробуют из покоя: на ходу их ответ живёт сам ход (пары ниже своего хода), а проба держала бы руль
            #   (09-23, стенд: ноги учителем не прожиты, в изгибе газ отпущен — и ноги пробовали на ходу, держа колесо)
            iw = self.rt.vision.world
            free = float(iw["free"]) if iw is not None else float("nan")
            nose = float(law["nose"]) if "nose" in law else 0.0
            if free > nose + (0.0 if self._trying == "feet" else float(law["eye_h"])):
                return "feet"
        return None

    def _try(self, trying, felt: float, gas: float, brake: float) -> tuple:
        """⑦ Проба в акте: пробует одно звено (`trying`, `_trial`) — его тяга есть толчок пробы (`Muscle.trial`). Пробует
        звено головы или ноги — прочие стоят: руки держат колесо там, где оно стоит (`felt`), ноги, если пробуют не они, — на
        тормозе.
        Звенья, что не пробуют, забывают свой ход пробы. → (газ, тормоз) этого тика."""
        cb = self.rt._cerebellum
        self._trying = trying
        links = {name: getattr(cb, name) for name, _axis in POSTURE}
        links["feet"] = cb.feet
        for name, m in links.items():
            if name != trying:
                m.trial_end()
        if trying is None:
            return gas, brake
        pulse = links[trying].trial(cb._t)
        self._motor_steer = float(felt)                           # руки держат колесо, пока пробует другое звено
        if trying == "feet":
            self._motor_throttle = pulse
            return pulse, 0.0
        self._motor_throttle = -1.0
        self._pose[trying]["pull"] = self._pose[trying]["intent"] = pulse
        return 0.0, 1.0

    def _senses(self) -> dict:
        """ВНЕШНИЕ ВОЗДЕЙСТВИЯ НА ВЕКТОРЫ — каждое в единице своего ПРОЖИТОГО предела (1 — тело у предела, с которым жило без
        боли); не прожитое — None и не действует (`vectors.settle`). НОГАМ — чтения того же поля и тела: набегание стоящего по
        своей дуге (`looming` против `Cerebellum.loom_limit`: так пчела держит поток, а не скорость — скорость не задана, она
        выходит из открытости сцены); НАДО ПОВЕРНУТЬ — набегание края своей земли по своей дуге (`edging` против
        `edge_limit`): дорога уходит в сторону, своя дуга ложится на линию скорее, чем тело живёт, — газ уходит ДО изгиба (Игорь
        09-28: «тормози, если видишь что-то сильно приближающееся или надо повернуть»); БРОСОК — боковая нагрузка, прочувствованная
        отолитами, против прожитого предела (`lateral_limit`); поток сцены (`flow_limit`); продольный толчок (`push_limit`); ④ ⑤
        долги наклона и кивка («держу голову, а её валит») — в мере своего диапазона глаза (`EYE_RANGE`). ⊗ Вид сулит
        нагрузку впереди (`world["load_far"]`, до 09-28) — память видов; поле дуг видит изгиб само. ⊗ Бросок дуги `κ·v²` (до
        09-25) — формула квадрата, которой тело не знает. ⊗ Поворот, которого просит поле, против прожитого поворота (09-28,
        стенд): спрос поля растёт на самом входе в изгиб, газ уходил поздно — край своей земли по своей дуге виден раньше. ⊗ Долг
        рук (акт у предела броска, до 09-28) — «надо повернуть» говорит ногам то же раньше. ⊗ «Замедление, нужное, чтобы встать у
        стоящего в полосе» (`v² = 2aD`): в полосе почти всегда что-то стоит — на записи тормоз был полным там, где учитель ехал
        ровно."""
        cb, iw = self.rt._cerebellum, self.rt.vision.world
        lam, lim, lat, push, turn = self.looming(), cb.loom_limit(), cb.lateral_limit(), cb.push_limit(), EYE_RANGE
        flow, stream = (float(iw["flow"]) if iw is not None else float("nan")), cb.flow_limit()
        edge, rim = self.edging(), cb.edge_limit()
        return {"loom": None if lam is None or not lim else lam / lim,
                "edge": None if edge is None or not rim else edge / rim,
                "throw": abs(self._g_lat) / lat if lat else None,
                "flow": flow / stream if flow == flow and stream else None,
                "push": abs(self._g_lon) / push if push else None,
                "debt_tilt": cb.tilt.debt / turn if turn else None,
                "debt_nod": cb.nod.debt / turn if turn else None}

    def _hands(self, law, v: float) -> float:
        """РУКИ — МЫШЦА У БАЗЫ: колесо идёт туда, где прожитая прямая рук даёт дугу, которую просит поле (`world["ask"]`, 1/м:
        куда открыто, в мере прожитой настойчивости поля), не быстрее своего звена `1/(e·τ)`; спроса нет (поле не прожито) —
        колесо идёт к базе, прямо (Игорь 09-28: «каждое звено само стремится к базе»). Петлю замыкает мир: тело повернуло — поле
        впереди другое, и спрос с ним. Ответ рук не прожит — колесо идёт осторожно, по знаку того, чего каналам не хватает до
        спрошенного поворота (молодые руки). Колесо в чужих руках (учитель, инструктор) — его держат они. ⊗ Мышца с
        аттрактором и актами (до 09-28: дуга дороги — посул вида ⊕ шея ⊕ уставка центровки, манёвр — хват руки стоящим в
        полосе, выносимая нагрузка × бодрость, предиктор Смита, долг рук): между полем и колесом стояли органы-алгоритмы; поле
        дуг несёт и изгиб, и полосу, и объезд. → руль этого тика."""
        cb, dt = self.rt._cerebellum, self._dt
        g = cb.hands.gain()
        lived = g is not None and g > 0.0
        rate = dt / (math.e * max(float(cb.hands.lag) if lived else float(LAGS[-1]), dt, 1e-3))   # скорость звена
        steer = self._motor_steer
        iw = self.rt.vision.world
        ask = iw["ask"] if iw is not None else None
        pulled = None if ask is None else cb.hands.pull(float(ask))      # ход, которым прожитая прямая рук даёт эту дугу
        if "foreign" in law and bool(law["foreign"]):
            to = steer                                            # колесо в чужих руках — держат его они
        elif ask is None:
            to = 0.0                                              # спроса нет — к базе
        elif pulled is not None:
            to = max(-1.0, min(1.0, float(pulled)))
        else:
            yaw = float(law["yaw_rate"])
            to = steer + (rate if yaw < float(ask) * v else -rate) if v > 0.0 else steer
        steer = steer + max(-rate, min(rate, to - steer))
        self._arc = g * steer if lived else (0.0 if ask is None else float(ask))   # копия команды голове: дугу, которую колесо даст
        return steer

    def _feet(self, vec: dict) -> "tuple[float, float, float]":
        """Две ноги → педаль −1…1 (газ плюс, тормоз минус) ⊕ газ и тормоз порознь — прибору судьи: пара векторов таблицы
        (`vectors.joint`). Вектор газа — доля полного толчка, который ноги хотят почувствовать (① тянуть к нужному чувству);
        педаль из неё делает прожитая прямая мышцы ног с её порогом (`Muscle.pull`), как дугу рук — их прожитый ответ: «чуть-
        чуть» есть педаль сразу за порогом мотора (⊗ вектор педалью как есть, 09-23 живьём: у стоящей за машиной ноги доля 0.2…0.29
        ниже порога 0.27 не толкала ничего, долга не копила — пауза — и тело стояло с газом 50…100 с). Ответ ног не прожит —
        вектор идёт в педаль как есть. Тело, которого не возили, нормы набегания не имеет и само не едет; глаз не читал — тело
        останавливается."""
        cb = self.rt._cerebellum
        if self.looming() is None:
            return -1.0, 0.0, 1.0
        lim = cb.loom_limit()
        if lim is None or not lim > 0.0:
            return 0.0, 0.0, 0.0
        g = cb.feet.gain()
        full = None if g is None else g + cb.feet.bias                 # толчок полной педали по прожитой прямой
        want = vec["gas"]
        pedal = cb.feet.pull(want * full) if want > 0.0 and full and full > 0.0 else None
        gas = want if pedal is None else min(1.0, max(0.0, pedal))
        return vectors.joint(gas, vec["brake"]), gas, vec["brake"]

    def _motor_emit(self, trace) -> None:
        """Команда в след (`trace["motor"]`): руль — мышца рук к спросу поля дуг (`_hands`); педаль — ноги (`_feet`); тяги звеньев
        позы головы (`posture`). `why`: «route» — память места знает путь отсюда (руля она не ведёт), «free» — не знает, «blind»
        — глаз не читал, «no_body» — тела нет."""
        import numpy as _np
        vs = self.rt._video_stream
        if vs is None or vs._depth_law is None or self.rt._cerebellum is None:
            self._motor_steer = self._motor_throttle = 0.0
            for p in self._pose.values():
                p["pull"] = 0.0
            trace["motor"] = {"steer": 0.0, "throttle": 0.0, "route": False, "why": "no_body", "field": None,
                              "reverse": False, "neck": 0.0, "tilt": 0.0, "nod": 0.0, "trial": None}
            return
        k_route = self.rt.place.route_kappa()                   # знает ли память места путь отсюда (судье; руля не ведёт)
        cb = self.rt._cerebellum
        # ВСЕ ВЕКТОРЫ ТЕЛА — ОДНИМ ВЫЗОВОМ: ноги и голова читают чувства этого тика; голова ждёт нагрузку по копиям команд
        #   прошлого тика (дуга, которую даёт колесо, педаль ног — `_load_ctx`)
        law = vs._depth_law
        senses = {**self._senses(), **self._posture_senses(law, self._load_ctx(law, self._arc))}
        vec = vectors.settle(senses)
        back = self._backing > 0.0
        # РУЛЬ — СОСТОЯНИЕ, А НЕ ПЕРЕСЧЁТ (Игорь 09-20: «каждая секунда — продолжение того, что было»): руки чувствуют, где
        #   колесо стоит (проприоцепция — применённый руль из закона источника), и ведут его к спросу поля. Колесо в чужих руках
        #   (учитель, инструктор) — руки идут за ним и примут руль там, где он стоит. Тело пятится — колесу стоять наоборот: перёд
        #   уходит оттуда, куда звало поле
        felt = float(law["steer"]) if "steer" in law else self._motor_steer
        self._motor_steer = felt
        v = float(vs.body.v)
        iw = self.rt.vision.world
        if back or "yaw_rate" not in law or not v == v:
            rate = self._dt / (math.e * max(float(cb.hands.lag), self._dt, 1e-3))
            ask = iw["ask"] if iw is not None else None
            side = 0.0 if ask is None else float(ask)
            wanted = (-HALF if side > 0.0 else HALF if side < 0.0 else 0.0) if back else 0.0
            self._motor_steer = float(_np.clip(felt + max(-rate, min(rate, wanted - felt)), -1.0, 1.0))
            self._arc = 0.0
        else:
            self._motor_steer = float(_np.clip(self._hands(law, v), -1.0, 1.0))
        self._motor_throttle, gas, brake = self._feet(vec)
        if back:
            self._motor_throttle = HALF
        why = "blind" if self.looming() is None else "route" if k_route is not None else "free"
        self._posture(law, vec)
        gas, brake = self._try(self._trial(law, gas), felt, gas, brake)
        trace["motor"] = {"steer": round(self._motor_steer, 3), "throttle": round(self._motor_throttle, 3),
                          "route": k_route is not None, "why": why,
                          # поле дуг, как его прочли руки и ноги этого тика — прибору судьи: свободная дальность и край своей
                          #   земли по своей дуге (м), куда открыто (1/м), настойчивость, спрос (1/м), газ и тормоз
                          "field": (None if iw is None else (round(float(iw["free"]), 2), round(float(iw["edge"]), 2),
                                                             round(float(iw["open"]), 4),
                                                             round(float(iw["insist"]), 4),
                                                             None if iw["ask"] is None else round(float(iw["ask"]), 4),
                                                             round(gas, 2), round(brake, 2))),
                          "reverse": back,
                          "neck": round(self._pose["neck"]["pull"], 3), "tilt": round(self._pose["tilt"]["pull"], 3),
                          "nod": round(self._pose["nod"]["pull"], 3), "trial": self._trying}
