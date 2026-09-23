"""Тело за рулём, один орган: чем кадр прожит телом (удар · нагрузка · набегание) ⊕ команда — руки и ноги.

Вождение — по зрению ⊕ неудобности от отолитов; метров положения у руля нет. У глаза и у рук ОДНА ПРИЧИНА — куда уходит
путь (`Gaze.way`: его сулит вид, память помогает): глаз смотрит вдоль пути, голова идёт за путём вперёд тела, руки
доворачивают к пути колесо. Каждое звено — мышца одного закона (`process/muscle`) и гасит своё отклонение не быстрее `1/(e·τ)` своей
задержки: РУЛЬ — СОСТОЯНИЕ, а не пересчёт, и руки крутят его, пока тело не почувствует обещанный поворот. Поверх — рефлекс: отворот от стоящего в
полосе тела (`InnerEye.free_ahead` → `Vision.world["pull"]`); слагаемые — кривизнами, зажим один. НОГИ —
пара антагонистов вокруг прожитых пределов: набегание ниже предела — газ, сверх него — тормоз; поток сцены у
предела отпускает газ; то же боковой бросок
намеренной дуги, а продольный толчок отпускает газ. Держит своё: намерение руля (по нему гнётся полоса глаза) и последнюю продольную
нагрузку.

ГОЛОВА — ТЕЛО НА ШЕЕ (09-23): у шеи два звена позы — поворот и наклон к плечу, — и оба живут ОДНИМ законом (`posture`):
покой звену говорит предыдущее в цепи (повороту — куда уходит путь, наклону — ось туловища), нагрузку, которую мир добавит
звену, оно ждёт по копии дуги, которую просят руки, и по отолитам, и тянет против неё; долг отпускает акт в ту сторону, где
звено упёрлось (`release`). Звенья, чей ответ не прожит, тело пробует само, по одному, когда его никто не везёт (`_trial`).
Семь операций звена — `process/muscle`.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from process.muscle import HALF, LAGS, Muscle

#: единица отолитов — вес покоя, м/с² (1 g): контекст нагрузки звеньев позы меряется в ней, и боковой бросок много меньше
#:   веса учит в меру себя (`Muscle.teach`, `unit`)
G = 9.81


def posture(m: Muscle, rest: float, angle: float, ctx, rate: float, dt: float) -> tuple:
    """ОДИН ЗАКОН ЗВЕНА ПОЗЫ (голова на шее: поворот и наклон; 09-23). ⑤ Покой звену говорит предыдущее в цепи (`rest`), и
    звено идёт к нему петлёй вокруг себя — не быстрее `1/(e·e·τ)` своей задержки; ③ ⑥ нагрузку, которую мир добавит звену за
    его задержку, звено ждёт по контексту (`ctx`: копия дуги рук ⊕ отолиты; `Muscle.expect`) и тянет против неё — ждать
    нечего (связь не прожита, контекста нет), тянет к покою одной петлёй; ① тяга — нужное чувство на прожитом усилении, пока
    оно не прожито — на геометрической единице тела (`rate`: как быстро полная тяга двигает звено). → (тяга −1…1; НАМЕРЕНИЕ —
    ход, которого звено хочет, в пределах своего хода: им меряется долг (④) — тянул, а голова не пошла)."""
    tau = max(float(m.lag), float(dt), 1e-3)
    wanted = (float(rest) - float(angle)) / (math.e * math.e * tau)
    load = m.expect(ctx) if ctx is not None else None
    load = 0.0 if load is None else float(load)
    pull = max(-1.0, min(1.0, m.pull(wanted - load, (wanted - load) / float(rate))))
    return pull, max(-1.0, min(1.0, m.pull(wanted, wanted / float(rate))))


def release(m: Muscle, pull: float, measure) -> float:
    """④ ДОЛГ ОТПУСКАЕТ АКТ (Игорь 09-21: «упёрся — не газуй дальше, попробуй другое»): тяга в ту сторону, где звено копит
    долг (`Muscle.side`), гаснет, когда долг перерос меру потребителя (`measure`, в прожитой единице того же рода): вдвое — и
    её нет; в другую сторону звено тянет свободно — там новый акт. Меры нет — не гаснет."""
    if measure and m.debt > 0.0 and pull != 0.0 and math.copysign(1.0, pull) == m.side:
        return float(pull) * max(0.0, min(1.0, 2.0 - m.debt / float(measure)))
    return float(pull)


class Wheel:
    """Руки и ноги одного дома — и то, чем этот тик был прожит телом."""

    def __init__(self, rt):
        self.rt = rt
        self._motor_steer: float = 0.0     # где руки держат руль — сам акт, за ним мира больше нет
        self._motor_throttle: float = 0.0  # где нога держит педаль (газ плюс, тормоз минус)
        self.kappa_src: float = 0.0        # кривизна, которой руль намерен идти (без рук), 1/м — полоса глаза гнётся по ней
        self._g_lon: float = 0.0           # последняя прожитая продольная нагрузка, м/с² — неудобство, что правит газ
        self._dt: float = 0.0              # шаг последнего тонкого тика, с — быстрее него ни одна петля тела не замыкается
        self._backing: float = 0.0         # сколько этого долга ещё отдать, пятясь, м/с
        self._motor_neck: float = 0.0      # куда и как сильно тянет мышца шеи, −1…1 (вправо — плюс)
        self._neck_was = None              # (часы тела, угол шеи) прошлого тика — из разности рождается прочувствованный поворот головы
        self._neck_intent: float = 0.0     # та часть тяги шеи, что должна двигать голову (мера её долга)
        self._motor_tilt: float = 0.0      # куда и как сильно тянет мышца наклона головы, −1…1 (к правому плечу — плюс)
        self._tilt_was = None              # (часы тела, наклон головы) прошлого тика
        self._tilt_intent: float = 0.0     # та часть тяги наклона, что должна двигать голову
        self._ctx: deque = deque()         # (часы тела, контекст нагрузки) — на самый долгий лаг: уроки звеньев позы
        self._trying = None                # какое звено пробует себя сейчас (`_trial`): "neck" · "tilt" · "feet" · None
        self._hand: int = 0                # какая рука держит руль: −1 левая · +1 правая · 0 никакая (`_hands`)
        self._grip: float = 0.0            # какой кривизной она его держит, 1/м

    def looming(self) -> "float | None":
        """Набегание по ходу, 1/с — обратное время до касания стоящего в полосе тела: скорость глаза / свободная дальность
        от ПЕРЕДА тела (`nose` — где у тела перёд относительно глаза, геометрия тела из закона источника, как высота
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

    def live_frame(self, crashed: bool, crash_speed: float, depth_law, dt, parvo: bool) -> None:
        """ЧЕМ ЭТОТ КАДР БЫЛ ПРОЖИТ ТЕЛОМ ЗА РУЛЁМ: удар (боль), нагрузка и пол (вестибуляр), набегание без удара (норма
        ног) и пара «руль → поворот» мозжечку. Тонкая частота: параллельный парво-тик их не повторяет."""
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
                # грани дискомфорта читают прожитую нагрузку ДО того, как этот тик в неё войдёт
                self.rt.vestibular._feel_load(float(depth_law["g_lat"]), float(depth_law["g_lon"]))
                cb.feel_load(float(depth_law["g_lat"]), float(depth_law["g_lon"]), bool(crashed))
                self._g_lon = float(depth_law["g_lon"])
                lam = self.looming()
                if lam is not None:
                    cb.feel_loom(lam, bool(crashed))       # как близко по времени тело живёт к стоящему впереди — без удара
                iw = self.rt.vision.world
                if iw is not None:                         # поток сцены и тяга рук — чем тело живёт без удара
                    cb.feel_flow(float(iw["flow"]), bool(crashed))
                    cb.feel_pull(max(float(iw["pull"][0]), float(iw["pull"][1])), bool(crashed))
                self._live_start(cb, depth_law, float(dt), bool(crashed))
                # звенья позы — проприоцепция шеи: пара «тяга → прочувствованный ход головы на теле», долг намерения
                if "neck" in depth_law:
                    self._neck_was = self._feel_joint(cb.neck, float(depth_law["neck"]), self._neck_was, self._motor_neck,
                                                      self._neck_intent, bool(crashed), float(dt))
                if "tilt" in depth_law:
                    self._tilt_was = self._feel_joint(cb.tilt, float(depth_law["tilt"]), self._tilt_was, self._motor_tilt,
                                                      self._tilt_intent, bool(crashed), float(dt))
                self._posture_lessons(cb, float(dt))
                if "steer" in depth_law and self.rt._video_stream is not None:
                    # пара мышцы рук «тяга → прочувствованное»: применённый руль (под автопилотом — руки водителя) на
                    #   скорости → поворот каналов; без скорости пары нет (`nan`)
                    cb.hands.feel(float(depth_law["steer"]) * float(self.rt._video_stream.body.v),
                                  float(depth_law["yaw_rate"]), cb._t, bool(crashed))
                    # ДОЛГ РУК — «кручу, а тело не поворачивает» (колесо в упоре, тело скользит или стоит у бордюра); тело,
                    #   которое рулю отвечает, отдаёт его само; гасит его газ ног (`_feet`)
                    hv = float(self.rt._video_stream.body.v)
                    if hv == hv:
                        cb.hands.owe(float(depth_law["steer"]) * hv, float(depth_law["yaw_rate"]), cb._t, float(dt))

    def _feel_joint(self, m: Muscle, angle: float, was, pull: float, intent: float, crashed: bool, dt: float) -> tuple:
        """Звено позы прожило тик: ④ долг намерения — упор хода копит его сам: тяга есть, хода нет; ② ⑥ пара «тяга →
        прочувствованный ход головы на теле» (мышца читает из неё и усиление, и нагрузку) — пока звено не упёрлось: УПОР НЕ
        УЧИТ ни ответу, ни нагрузке (тот же закон, что у ног). Упёрлось — долг перерос меру, которой потребитель отпускает
        акт (привычный диапазон глаза, `release`); малый долг — не упор: у звена позы под нагрузкой он копится всегда, пока
        звено не выучило её держать (09-23: «в долгу не учиться» запирало выучку нагрузки, а упор без запрета проживался
        «нагрузкой» — шея тянула в него изо всех сил). → (часы тела, угол) этого тика."""
        cb = self.rt._cerebellum
        if was is not None and cb._t > was[0]:
            felt = (float(angle) - was[1]) / (cb._t - was[0])
            m.owe(intent, felt, cb._t, dt)
            if not self._stuck(m):
                m.feel(pull, felt, cb._t, crashed)
        return (cb._t, float(angle))

    def _stuck(self, m: Muscle) -> bool:
        """Звено упёрлось: его долг перерос меру, которой потребитель отпускает акт (`release`: привычный диапазон глаза);
        пока меры нет — не упирается."""
        turn = self.rt._cerebellum.eye_range()
        return bool(turn) and m.debt > float(turn)

    def _posture_lessons(self, cb, dt: float) -> None:
        """③ ⑥ НАГРУЗКА УЧИТ ОЖИДАНИЕ: звено позы прожило, чем мир толкнул его сейчас (`Muscle.load`), — и учит свою связь
        контекстом, который был его лаг назад (тогда тянуть и надо было, чтобы тяга подействовала вовремя); доля — шаг тика в
        петле звена `1/(e·τ)`, контекст — в единице отолитов (`G`). Контекст пишет `_load_ctx`. Звено, что пробует себя,
        нагрузки не проживает: толчок пробы проживает ответ, а «нагрузкой» ему была бы ошибка модели на самом толчке."""
        for name, m in (("neck", cb.neck), ("tilt", cb.tilt)):
            if m.load is None or self._stuck(m) or self._trying == name:
                continue                                  # упёршееся звено нагрузки не проживает (упор не учит)
            then = None
            for t, c in self._ctx:
                if t > cb._t - float(m.lag):
                    break
                then = c
            if then is not None:
                m.teach(then, float(m.load), float(dt) / (math.e * max(float(m.lag), float(dt), 1e-3)), G)

    def _live_start(self, cb, law, dt: float, crashed: bool) -> None:
        """«Жму, а тело не отвечает» — долг мышцы ног (`Muscle.owe`: один закон у всякой мышцы): на ходу ниже своего
        (`own_pace`) газ должен толкать тело, как толкал всегда; чего отолиты и глаз не дочувствовали, копится ходом, который
        газ должен был дать и не дал. Долг больше обычного хода тела — путь вперёд закрыт: тело ПЯТИТСЯ (газ вполсилы, руль
        наоборот), пока не отдаст долг, и пробует снова; поехало своим ходом — долг прощён. Пятится тело: у хоста своего
        рефлекса нет."""
        vs = self.rt._video_stream
        v = float(vs.body.v) if vs is not None and vs.body.v == vs.body.v else float("nan")
        gas = max(0.0, float(law["throttle"])) if "throttle" in law else 0.0
        g_lon, push = float(law["g_lon"]), cb.feet.gain()
        due = None if push is None else push * gas                # толчок, который этот газ обычно даёт телу
        if self._trying == "feet":
            cb.feet.feel(gas, g_lon, cb._t, crashed)              # ⑦ пары пробы ног — толчки газа из покоя
        if self._backing > 0.0:                                   # пятится: долг отдаётся тем же прожитым ответом газу
            self._backing = max(0.0, self._backing - (due or 0.0) * dt)
            return
        own, usual = cb.own_pace(), cb.pace_typical()
        if own is None or (v == v and v >= own):
            cb.feet.forgive()
        else:
            # тело, которое газу отвечает, отдаёт долг само — толчком отолитов и самим ходом, который видит глаз (доля
            #   хода за прожитое время до касания: ⊗ без неё малая ошибка ожидания «газ → толчок» при неполном газе
            #   копилась в ложный долг, и тело пятилось, ползя в своей полосе)
            seen = (v * cb.loom_limit()) if v == v and cb.loom_limit() else 0.0
            cb.feet.owe(gas, g_lon + seen, cb._t, dt)
        if not cb.feet.debt > 0.0:
            # свой ход и ответ газу живутся, пока тело не в долгу: упор не учит ни тому, ни другому (⊗ ход под газом в
            #   упоре — нули: нижний дециль падал в ноль, «ход не ниже своего» сбывалось у стоящего, и тело не пятилось)
            cb.feel_pace(v, gas, crashed)
            if self._trying != "feet" and own is not None and v == v and v < own:
                cb.feet.feel(gas, g_lon, cb._t, crashed)          # пара мышцы ног «газ → толчок отолитов»; упор её не учит
        elif cb.feet.debt > usual:
            self._backing = cb.feet.debt
            cb.feet.forgive()

    def _hands(self) -> float:
        """Две руки → кривизна отворота, 1/м, вправо — плюс: стоящее справа в полосе тела тянет левую руку, стоящее
        слева — правую (`InnerEye.free_ahead` → `Vision.world["pull"]`). Пара антагонистов одной степени свободы СО
        ВЗАИМНЫМ ТОРМОЖЕНИЕМ: рука, взявшая руль, держит его и глушит другую, пока её саму тянет, — и пока путь вперёд
        закрыт (долг хода, пячение: вплотную пара слепа, и решение не пересматривается); руль никем не взят — берёт та,
        которую тянет сильнее. Так выбирает сторону человек, когда на него выезжают: резко и до конца. ⊗ Разность рук:
        стена поперёк полосы тянет обе поровну — ноль, тело ехало в стену, а пятясь, возвращалось в неё же. Тянет то,
        что сверх тяги, прожитой без боли (`Cerebellum.pull_limit`): дальний столб у края полосы руль не берёт. Тяга
        мерится от дуги, которой руль намерен идти (`kappa_src` → полоса глаза гнётся по ней): это кривизна СВЕРХ
        намеренной. Глаза нет — 0."""
        iw, cb = self.rt.vision.world, self.rt._cerebellum
        if iw is None or cb is None:
            return 0.0
        lim = cb.pull_limit()
        pull = [max(0.0, float(p) - (0.0 if lim is None else lim)) for p in iw["pull"]]   # левая рука · правая рука
        held = pull[self._hand > 0] if self._hand else 0.0
        if held > 0.0:
            self._grip = held
        elif not (cb.feet.debt > 0.0 or self._backing > 0.0):
            # хват заперт, пока ноги в долгу или тело пятится (вплотную пара слепа, решение не пересматривается). ⊗ 09-22:
            #   запирать только СТОЯЩЕЕ в долгу тело — у стены хуже: ползущее тело перевыбирало руку вслепую и возвращалось
            #   в стену (носом к стене 9.6 ударов/мин против 4.9 на той же связке)
            self._hand = 0 if not max(pull) > 0.0 else (1 if pull[1] >= pull[0] else -1)
            self._grip = max(pull)
        return self._hand * self._grip

    def _neck(self, law, ctx, dt: float) -> float:
        """Шея: ГОЛОВА ИДЁТ ТУДА, КУДА УХОДИТ ПУТЬ, — вперёд тела (у идущего и у водителя голова поворачивается к будущему
        направлению раньше тела: Grasso 1998; Land & Tatler 2001). Покой головы — направление пути от оси тела
        (`Gaze._going`: та же причина, что у глаза и у рук); пути никто не говорит или тело стоит — покой на оси тела. Недорул
        тогда несёт проприоцепция шеи — точно при любом угле (`Gaze.way`: дуга пути = посул вида ⊕ 2·шея/охват): не
        доворачивает — голова всё дальше от оси тела — руки крутят ещё (живьём 09-21 угол брался РОВНО в тех ногах, где
        голова в него вошла: шея до +20…22°, из дуги 0.022…0.026 она несла 0.013…0.026). Петля «голова → вид → посул → путь →
        голова» замкнута ВОКРУГ звена шеи, и гасит отклонение в e раз медленнее его самого: `1/(e·e·τ)`, τ не короче тика — тот
        же закон, что у горизонта рук; у головы масса (хост). Нужное чувство — скорость поворота головы, рад/с; тяга — через
        прожитое усиление мышцы (`Cerebellum.neck`; пока не прожито — геометрия тела из закона источника, `neck_rate`).
        ⊗ Гасить ВСЯКОЕ отклонение глаза: голова металась за каждой фиксацией (09-20: 37% шагов быстрее 2.5°/шаг).
        ⊗ «Шея берёт только излишек глаза над его привычным диапазоном» (09-20…21): диапазон — девятый дециль ВСЕХ прожитых
        отклонений взгляда, 14…17° (с саккадами к вещам; медиана 4°), и взгляд вдоль пути перешагивал его лишь в удачных ногах,
        где посул рано дорастал до 0.02, — отсюда двугорбость всех серий дня. ⊗ Та же цель со скоростью СВОЕГО звена
        `1/(e·τ)` (09-21): вразнос, шея ±20° раз в секунду — петля через вид не звено шеи. ⊗ Ограничение скорости перемены тяги
        её же прожитым девятым децилем (`ease`): поверх петли положения оно даёт перелёт. ЗВЕНО ПОЗЫ (09-23, `posture`): против
        нагрузки держит тем же законом, что наклон (у поворота её почти нет — центр масс головы на его оси); у УПОРА шея (70°)
        копит долг намерения и отпускает тягу в упор, когда долг перерос привычный диапазон глаза (`release`: дальше глаза
        голова не довернёт — довернут руки, разгружая шею), и тянет обратно свободно, когда путь повернул. → тяга −1…1,
        вправо — плюс."""
        cb = self.rt._cerebellum
        neck = float(law["neck"])
        going = self.rt.gaze._going()
        rest = 0.0 if going is None else float(going[0]) + neck      # путь от оси ТЕЛА: взгляд вдоль пути дан в системе головы
        pull, self._neck_intent = posture(cb.neck, rest, neck, ctx, float(law["neck_rate"]), dt)
        return release(cb.neck, pull, cb.eye_range())

    def _tilt(self, law, ctx, dt: float) -> float:
        """НАКЛОН ГОЛОВЫ К ПЛЕЧУ (09-23) — второе звено позы той же шеи, тот же закон (`posture`). Покой — на оси туловища:
        предыдущего звена у наклона нет (кручения глаз не читает). Боковой бросок кузова валит голову к наружному плечу (хост,
        `Head`); звено держит её, ожидая нагрузку по копии дуги, которую просят руки, и по отолитам (③ ⑥; так поза готовится
        к движению раньше самого движения — упреждающая поза), и отпускает, когда нагрузка ушла, — Игорь 09-22: «шея её держит
        и на выходе отпускает». Долг наклона — «держу, а голову валит» — отпускает газ ног (`_feet`). → тяга −1…1, к правому
        плечу — плюс."""
        cb = self.rt._cerebellum
        pull, self._tilt_intent = posture(cb.tilt, 0.0, float(law["tilt"]), ctx, float(law["tilt_rate"]), dt)
        return pull

    def _try(self, trying, felt: float, gas: float, brake: float) -> tuple:
        """⑦ Проба в акте: пробует одно звено (`trying`, `_trial`) — его тяга есть толчок пробы (`Muscle.trial`), прочие
        стоят: руки держат колесо там, где оно стоит (`felt`), ноги, если пробуют не они, — на тормозе. Звенья, что не
        пробуют, забывают свой ход пробы. → (газ, тормоз) этого тика."""
        cb = self.rt._cerebellum
        self._trying = trying
        links = {"neck": cb.neck, "tilt": cb.tilt, "feet": cb.feet}
        for name, m in links.items():
            if name != trying:
                m.trial_end()
        if trying is None:
            return gas, brake
        pulse = links[trying].trial(cb._t, 1 if trying == "feet" else 2)
        self._motor_steer = float(felt)
        if trying == "feet":
            self._motor_throttle = pulse
            return pulse, 0.0
        self._motor_throttle = -1.0
        if trying == "neck":
            self._motor_neck = self._neck_intent = pulse
        else:
            self._motor_tilt = self._tilt_intent = pulse
        return 0.0, 1.0

    def _load_ctx(self, law, kappa: float) -> "np.ndarray | None":
        """③ ⑥ Чем звенья позы ждут нагрузку: боковой бросок, который тело вот-вот почувствует, — копия дуги, которую просят
        руки (κ·v², м/с²; упреждающая поза готовится по команде движения), — и тот, что отолиты чувствуют сейчас (м/с²).
        Упругости самой шеи в контексте нет: у головы на оси она ноль и держать её незачем, а угол, почти нулевой у стоящего
        тела, делал шаги дельта-правила гигантскими (09-23, стенд: вес угла −56 после пробы; та же болезнь, что у взгляда у
        края орбиты — `rejected.md`). Контекст тика кладётся в память на самый долгий лаг мышцы — урок звена берёт тот, что
        был его лаг назад (`_posture_lessons`). Хода или отолитов нет — контекста нет."""
        cb, vs = self.rt._cerebellum, self.rt._video_stream
        v = float(vs.body.v)
        if not v == v or "g_lat" not in law:
            return None
        ctx = np.array([float(kappa) * v * v, float(law["g_lat"])])
        self._ctx.append((cb._t, ctx))
        while len(self._ctx) > 1 and self._ctx[1][0] <= cb._t - float(LAGS[-1]):
            self._ctx.popleft()
        return ctx

    def _trial(self, law, gas: float) -> "str | None":
        """⑦ ЧЬЯ ПРОБА (09-23): тело, которое никто не везёт и ноги которого никуда не просят (стоит — или ещё не знает, куда
        ему), пробует свои звенья ПО ОДНОМУ (Blumberg 2013: подёргивания — одна мышца из покоя; Held & Hein 1963) — первое по
        цепи, чей ответ не прожит: шея, наклон, ноги; ноги — начиная, когда впереди свободно дальше одной высоты глаза за
        передом тела (толчок газа тело проедет), и пока свободно дальше переда. Рукам нужен ход — их проба есть сама рефлекторная дуга: пока усиление не
        прожито, она тянет геометрической единицей тела и проживает ответ. Начатая проба звена головы идёт, пока тело стоит,
        и тогда, когда ноги уже просят ход (09-23 живьём: у проснувшегося тела ход ещё не прочитан, ноги то молчат, то просят
        газ, и проба наклона рвалась на обрывки по тику). → имя пробующего звена или None."""
        cb = self.rt._cerebellum
        if ("driven" in law and law["driven"]) or self._backing > 0.0:
            return None                                   # тело везут или тело пятится — не до проб
        links = {"neck": cb.neck, "tilt": cb.tilt}
        v = float(self.rt._video_stream.body.v)
        if self._trying in links and links[self._trying].gain() is None and not v > 0.0:
            return self._trying                           # начатая проба звена головы идёт, пока тело стоит (ноги на тормозе)
        if gas > 0.0:
            return None                                   # ноги просят ход — не до проб
        iw = self.rt.vision.world
        free = float(iw["free"]) if iw is not None else float("nan")
        nose = float(law["nose"]) if "nose" in law else 0.0
        # начать — когда впереди свободно дальше высоты глаза за передом; пробующим ногам — пока свободно дальше переда: у
        #   стоящего тела свободная дальность дрожит, и порог без запаса рвал пробу ног на обрывки (09-23 живьём: 81 за 10 с)
        room = free > nose + (0.0 if self._trying == "feet" else float(law["eye_h"]))
        for name, m, has in (("neck", cb.neck, "neck_rate" in law), ("tilt", cb.tilt, "tilt_rate" in law),
                             ("feet", cb.feet, room)):
            if has and m.gain() is None:
                return name
        return None

    def _feet(self, kappa: float) -> "tuple[float, float, float]":
        """Две ноги → педаль −1…1 (газ плюс, тормоз минус), ⊕ газ и тормоз порознь — прибору судьи. Один закон на каждое
        чувство — держать его у ПРОЖИТОГО предела: ниже предела нога жмёт газ, сверх предела тормозит. Набегание по
        ходу (`looming` против `Cerebellum.loom_limit` — так близко по времени к стоящему впереди тело жило без удара):
        на открытой дороге газ полный, у предела отпущен, сверх него — тормоз; скорость не задана, она выходит из
        открытости сцены (так пчела держит поток, а не скорость). Боковой бросок намеренной дуги `κ·v²` против прожитого
        (`lateral_limit`) — то же, и дуга берётся с упреждением — самая крутая дуга, которую ВИД сулит на пути, что тело
        пройдёт за прожитое время до касания (`world["bend_far"]`; правило гонщика: оттормозился ДО угла): в дуге газ
        отпускается, сверх прожитого — тормоз. Продольный толчок сверх прожитого
        (`push_limit`) отпускает газ. Тормоз гасит газ (взаимное торможение антагонистов). Тело, которого не возили,
        нормы не имеет и само не едет; глаз не читал — тело останавливается. ⊗ «Замедление, нужное, чтобы встать у
        стоящего в полосе» (`v² = 2aD`): в полосе почти всегда что-то стоит (дальний дом за поворотом) — на записи
        тормоз был полным там, где учитель ехал ровно."""
        import numpy as _np
        cb, vs = self.rt._cerebellum, self.rt._video_stream
        lam = self.looming()
        if lam is None:
            return -1.0, 0.0, 1.0
        v = max(0.0, float(vs.body.v))
        lim, lat, push = cb.loom_limit(), cb.lateral_limit(), cb.push_limit()
        if lim is None or not lim > 0.0:
            return 0.0, 0.0, 0.0
        over = lam / lim                                              # набегание долей прожитого предела
        gas, brake = float(_np.clip(1.0 - over, 0.0, 1.0)), float(_np.clip(over - 1.0, 0.0, 1.0))
        if lat is not None and lat > 0.0:
            # ноги читают ТОТ ЖЕ вид, что руки, на СВОЁМ горизонте — самая крутая дуга на пути, который тело пройдёт за
            # прожитое время до касания (`Vision._expect_bend` → `world["bend_far"]`; дуга без знака, меньше нуля — «нет»)
            iw = self.rt.vision.world
            far = iw["bend_far"] if iw is not None else None
            bend = max(abs(float(kappa)), 0.0 if far is None else max(0.0, float(far)))
            load = bend * v * v / lat                                 # боковой бросок этой дуги долей прожитого
            gas, brake = min(gas, float(_np.clip(1.0 - load, 0.0, 1.0))), max(brake, float(_np.clip(load - 1.0, 0.0, 1.0)))
        if push is not None and push > 0.0:
            gas *= float(_np.clip(2.0 - abs(self._g_lon) / push, 0.0, 1.0))   # толчок сверх прожитого — газ отпускается
        turn = cb.eye_range()
        if turn:
            # руки в долгу — «кручу, а тело не поворачивает» на угол больше того, на который глаз привык уходить вперёд
            #   тела, — газ отпускается тем же законом (недоворачивает — сбрось ход); наклон в долгу — «держу голову, а её
            #   валит» — тоже: боковой бросок больше, чем шея держит (09-23)
            gas *= float(_np.clip(2.0 - cb.hands.debt / turn, 0.0, 1.0))
            gas *= float(_np.clip(2.0 - cb.tilt.debt / turn, 0.0, 1.0))
        flow, stream = float(self.rt.vision.world["flow"]), cb.flow_limit()
        if flow == flow and stream is not None and stream > 0.0:
            # поток сцены у прожитого предела — газ отпускается (пчела держит поток, не скорость): в узком медленнее, на
            #   широком быстрее при том же пределе; тормоза у потока нет — тормозят набегание и дуга
            gas = min(gas, float(_np.clip(1.0 - flow / stream, 0.0, 1.0)))
        return float(gas * (1.0 - brake) - brake), gas, brake

    def _motor_emit(self, trace) -> None:
        """Команда в след (`trace["motor"]`): руль — руки доворачивают колесо к дуге пути (`Gaze.way`) ⊕ отвороту от
        стоящего со скоростью своего звена, пока тело не ПОЧУВСТВУЕТ эту дугу (колесо — состояние; недочувствованный поворот в
        руль переводит усиление мозжечка, пока не прожито — геометрическая единица тела: полный руль — радиус в высоту глаза);
        педаль — ноги (`_feet`). `why`: «route» — ветку говорит память, «free» — памяти нет, «blind» —
        глаз не читал, «no_body» — тела нет."""
        import numpy as _np
        vs = self.rt._video_stream
        if vs is None or vs._depth_law is None or self.rt._cerebellum is None:
            self._motor_steer = self._motor_throttle = self._motor_neck = self._motor_tilt = 0.0
            trace["motor"] = {"steer": 0.0, "throttle": 0.0, "route": False, "why": "no_body", "geo": None, "avoid": 0.0,
                              "reverse": False, "neck": 0.0, "tilt": 0.0, "trial": None}
            return
        eye_h = float(vs._depth_law["eye_h"])
        k_route = self.rt.place.route_kappa()                   # говорит ли память (судье: кто вёл)
        cb = self.rt._cerebellum
        # ОДНА ПРИЧИНА у глаза и у рук — куда уходит путь (`Gaze.way`): глаз смотрит вдоль него, руки доворачивают к нему
        #   колесо. Никто не говорит (вид молчит, памяти нет, тело стоит) — руки держат то, что держали. ⊗ 09-20 крюк «посул →
        #   точка взгляда → дуга через точку»: геометрия в нём сокращалась (дуга через точку посула есть сам посул), а крюк
        #   тянул за собой флаг «взгляд служит пути», посадку взгляда в цель, насыщение предела и шум покадровой скорости
        way = self.rt.gaze.way()
        if way is not None and way[0] is not None:
            self.kappa_src = float(way[0])
        avoid = self._hands()
        # ПОЛОСУ ДЕРЖИТ БЛИЖНЯЯ ТОЧКА: где тело на полосе (`world["lane"]` — куда ближний путь уходит от оси ТЕЛА) руки берут
        #   дугой как есть, без интеграла: вместе с ответом посула на ошибку курса петля «курс ⊕ снос» затухает сама (при 8 м/с
        #   ω ≈ 0.54 рад/с, ζ ≈ 0.55 — мерено 09-22: −0.0046 на метр сноса). Это читатель ПОЛОЖЕНИЯ — шеей его не приводят
        #   (⊗ `+2·шея/охват`, 09-22: шея входила в дугу неснятой, смена полосы в 4 ногах из 5); ⊗ интеграл ошибки ближнего
        #   пути (09-21) — раскачка до предела на первой прямой. Везёт учитель или ближняя земля молчит — полосы нет
        near = self.rt.vision.world["lane"] if self.rt.vision.world is not None else None
        driven = "driven" in vs._depth_law and vs._depth_law["driven"]
        lane = float(near) if near is not None and not driven else 0.0
        kappa = self.kappa_src + lane + avoid
        back = self._backing > 0.0
        # РУЛЬ — СОСТОЯНИЕ, А НЕ ПЕРЕСЧЁТ (Игорь 09-20: «каждая секунда — продолжение того, что было»): руки чувствуют, где
        #   колесо стоит (проприоцепция — применённый руль из закона источника), и доворачивают его туда, где ему стоять для
        #   этой дуги (через прожитое усиление мышцы; пока не прожито — геометрия тела: полный руль есть радиус в высоту
        #   глаза), со скоростью своего звена: петля с задержкой τ гасит отклонение без перелёта не быстрее `1/(e·τ)` — тот же
        #   закон, что у шеи. Колесо в чужих руках (учитель, инструктор) — руки идут за ним и примут руль там, где он стоит.
        #   Тело пятится — колесу стоять наоборот: перёд уходит от того, во что упёрся
        law = vs._depth_law
        felt = float(law["steer"]) if "steer" in law else self._motor_steer
        rate = self._dt / (math.e * max(float(cb.hands.lag), self._dt, 1e-3))
        v = float(vs.body.v)
        if back or "yaw_rate" not in law or not v == v:
            # пятится (перёд уходит от того, во что упёрся: колесу стоять наоборот) или каналов у тела нет — колесо идёт
            #   туда, где ему стоять по прожитому усилению
            wanted = float(_np.clip(cb.hands.pull(kappa, kappa * eye_h), -1.0, 1.0)) * (-1.0 if back else 1.0)
            self._motor_steer = float(_np.clip(felt + (wanted - felt) * rate, -1.0, 1.0))
        else:
            # РЕФЛЕКТОРНАЯ ДУГА (Игорь 09-21: «человек, если чувствует, что не доворачивает, крутит ещё»): руки крутят колесо,
            #   пока тело не ПОЧУВСТВУЕТ обещанный поворот, — ошибка в единице чувства (нужный поворот κ·v минус поворот
            #   каналов), в руль её переводит прожитое усиление мышцы (ход — не ниже своего малого: стоящему телу делить не
            #   на что). ⊗ Колесо туда, где ему стоять «по усилению»: живьём 09-21 тело чувствовало 0.28 прошенного поворота
            #   на прямой (малый руль почти не отвечает) и 0.77 в углу — и недостающего никто не добирал
            own = cb.own_pace()
            err = kappa * v - float(law["yaw_rate"])
            ahead = max(v, own if own is not None else 0.0, 1e-3)
            self._motor_steer = float(_np.clip(felt + cb.hands.pull(err, err * eye_h) / ahead * rate, -1.0, 1.0))
        self._motor_throttle, gas, brake = self._feet(kappa)
        if back:
            self._motor_throttle = HALF
        why = "blind" if self.looming() is None else "route" if k_route is not None else "free"
        # привычный диапазон глаза проживается всяким телом, у которого есть взгляд: им живут уроки посула на взглядах в
        #   сторону (`Vision._expect_bend`)
        d0 = self.rt._gaze_hold["dir"]
        if d0 is not None:
            cb.feel_eye(float(d0[0]), bool(self.rt._crashed_now))
        # звенья позы тянут, когда источник объявил их геометрию (`neck_rate` · `tilt_rate`): запись несёт лишь угол головы —
        #   тянуть там нечего
        ctx = self._load_ctx(law, kappa)
        self._motor_neck = self._neck(law, ctx, self._dt) if "neck_rate" in law else 0.0
        self._motor_tilt = self._tilt(law, ctx, self._dt) if "tilt_rate" in law else 0.0
        gas, brake = self._try(self._trial(law, gas), felt, gas, brake)
        trace["motor"] = {"steer": round(self._motor_steer, 3), "throttle": round(self._motor_throttle, 3),
                          "route": k_route is not None, "why": why,
                          "geo": (round(self.kappa_src, 4), round(avoid, 4), round(gas, 2), round(brake, 2), round(lane, 4)),
                          "avoid": round(avoid, 4), "reverse": back, "neck": round(self._motor_neck, 3),
                          "tilt": round(self._motor_tilt, 3), "trial": self._trying}
