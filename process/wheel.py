"""Тело за рулём, один орган: чем кадр прожит телом (удар · нагрузка · набегание) ⊕ команда — руки и ноги.

Вождение — по зрению ⊕ неудобности от отолитов; метров положения у руля нет. ЦЕПЬ ДВИЖЕНИЙ «глаз → шея → руки»: каждое
звено — мышца одного закона (`process/muscle`), медленное гасит отклонение быстрого от покоя. Быстрый глаз смотрит туда,
куда тело идёт (`Gaze._going`: память руля при виде тянет взгляд в наученный поворот),
а руки гасят его отклонение от покоя — поворачивают тело так, чтобы пройти через точку земли, которую держит взгляд
(`_gaze_kappa`); поверх — рефлекс: отворот от стоящего в
полосе тела (`InnerEye.free_ahead` → `Vision.world["pull"]`); слагаемые — кривизнами, зажим один. НОГИ —
пара антагонистов вокруг прожитых пределов: набегание ниже предела — газ, сверх него — тормоз; поток сцены у
предела отпускает газ; то же боковой бросок
намеренной дуги, а продольный толчок отпускает газ. Держит своё: намерение руля (по нему гнётся полоса глаза) и последнюю продольную
нагрузку.
"""
from __future__ import annotations

import math

#: газ заднего хода — вполсилы: назад глаз не смотрит, и тело пятится осторожно
_BACK_GAS = 0.5


class Wheel:
    """Руки и ноги одного дома — и то, чем этот тик был прожит телом."""

    def __init__(self, rt):
        self.rt = rt
        self._motor_steer: float = 0.0     # где руки держат руль — сам акт, за ним мира больше нет
        self._motor_throttle: float = 0.0  # где нога держит педаль (газ плюс, тормоз минус)
        self.kappa_src: float = 0.0        # кривизна, которой руль намерен идти (без рук), 1/м — полоса глаза гнётся по ней
        self._g_lon: float = 0.0           # последняя прожитая продольная нагрузка, м/с² — неудобство, что правит газ
        self._dt: float = 0.0              # шаг последнего тонкого тика, с — быстрее него ни одна петля тела не замыкается
        self._owed: float = 0.0            # ход, который газ должен был дать и не дал, м/с — «жму, а тело не отвечает»
        self._backing: float = 0.0         # сколько этого долга ещё отдать, пятясь, м/с
        self._motor_neck: float = 0.0      # куда и как сильно тянет мышца шеи, −1…1 (вправо — плюс)
        self._neck_was = None              # (часы тела, угол шеи) прошлого тика — из разности рождается прочувствованный поворот головы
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
                if "neck" in depth_law:
                    # пара мышцы шеи «тяга → прочувствованный поворот головы на теле» (проприоцепция шеи)
                    if self._neck_was is not None and cb._t > self._neck_was[0]:
                        cb.neck.feel(self._motor_neck, (float(depth_law["neck"]) - self._neck_was[1]) / (cb._t - self._neck_was[0]),
                                     cb._t, bool(crashed))
                    self._neck_was = (cb._t, float(depth_law["neck"]))
                if "steer" in depth_law and self.rt._video_stream is not None:
                    # пара мышцы рук «тяга → прочувствованное»: применённый руль (под автопилотом — руки водителя) на
                    #   скорости → поворот каналов; без скорости пары нет (`nan`)
                    cb.hands.feel(float(depth_law["steer"]) * float(self.rt._video_stream.body.v),
                                  float(depth_law["yaw_rate"]), cb._t, bool(crashed))

    def _live_start(self, cb, law, dt: float, crashed: bool) -> None:
        """«Жму, а тело не отвечает» — ожидание своего акта против прожитого: на ходу ниже своего (`own_pace`) газ
        должен толкать тело, как толкал всегда (усиление мышцы ног, `Cerebellum.feet`); чего отолиты не дочувствовали, копится ходом,
        который газ должен был дать и не дал. Долг больше обычного хода тела — путь вперёд закрыт: тело ПЯТИТСЯ (газ
        вполсилы, руль наоборот), пока не отдаст долг, и пробует снова; поехало своим ходом — долга нет. Пятится тело:
        у хоста своего рефлекса нет."""
        vs = self.rt._video_stream
        v = float(vs.body.v) if vs is not None and vs.body.v == vs.body.v else float("nan")
        gas = max(0.0, float(law["throttle"])) if "throttle" in law else 0.0
        g_lon, push = float(law["g_lon"]), cb.feet.gain()
        due = None if push is None else push * gas                # толчок, который этот газ обычно даёт телу
        if self._backing > 0.0:                                   # пятится: долг отдаётся тем же прожитым ответом газу
            self._backing = max(0.0, self._backing - (due or 0.0) * dt)
            return
        own, usual = cb.own_pace(), cb.pace_typical()
        if own is None or (v == v and v >= own):
            self._owed = 0.0
        elif due is not None:
            # долг знаковый: тело, которое газу отвечает, отдаёт его само — толчком отолитов и самим ходом, который
            #   видит глаз (доля хода за прожитое время до касания: ⊗ без неё малая ошибка ожидания «газ → толчок» при
            #   неполном газе копилась в ложный долг, и тело пятилось, ползя в своей полосе)
            seen = (v * cb.loom_limit()) if v == v and cb.loom_limit() else 0.0
            self._owed = max(0.0, self._owed + (due - g_lon - seen) * dt)
        if self._owed <= 0.0:
            # свой ход и ответ газу живутся, пока тело не в долгу: упор не учит ни тому, ни другому (⊗ ход под газом в
            #   упоре — нули: нижний дециль падал в ноль, «ход не ниже своего» сбывалось у стоящего, и тело не пятилось)
            cb.feel_pace(v, gas, crashed)
            if own is not None and v == v and v < own:
                cb.feet.feel(gas, g_lon, cb._t, crashed)          # пара мышцы ног «газ → толчок отолитов»; упор её не учит
        elif self._owed > usual:
            self._backing, self._owed = self._owed, 0.0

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
        elif not (self._owed > 0.0 or self._backing > 0.0):
            self._hand = 0 if not max(pull) > 0.0 else (1 if pull[1] >= pull[0] else -1)
            self._grip = max(pull)
        return self._hand * self._grip

    def _gaze_kappa(self) -> "float | None":
        """Руки идут за взглядом: кривизна дуги, 1/м (вправо — плюс), которая проводит тело через точку ЗЕМЛИ, что
        держит взгляд, — `2·sin(азимут) / дальность`, дальность точки — из высоты глаза и угла взгляда под горизонт
        (геометрия тела, пара не нужна). Взгляд выше горизонта точки земли не держит — None: руки за ним не идут и
        держат то, что держали (взглянув в зеркало, водитель руль не выпрямляет). Так ведёт руль человек: взгляд входит
        в изгиб раньше рук, и угол взгляда сам есть команда рулю (Land & Lee 1994; руль по одному взгляду — r 0.85…0.95).
        Глаз в покое (прямо) — ноль."""
        d0 = self.rt._gaze_hold["dir"]
        vs = self.rt._video_stream
        if d0 is None or vs is None or vs._depth_law is None or "eye_h" not in vs._depth_law:
            return None
        dep = -float(d0[1])
        if not dep > 0.0:
            return None
        # руки гасят отклонение от покоя и глаза, и шеи: азимут точки — от оси ТЕЛА (взгляд в голове ⊕ голова на теле)
        az = float(d0[0]) + (float(vs._depth_law["neck"]) if "neck" in vs._depth_law else 0.0)
        return 2.0 * math.sin(az) * math.tan(dep) / float(vs._depth_law["eye_h"])

    def _neck(self, law, dt: float) -> float:
        """Шея — среднее звено цепи: ЗВЕНО ПОКОИТСЯ, ПОКА ПРЕДЫДУЩЕЕ ЖИВЁТ В СВОЁМ ПРИВЫЧНОМ ДИАПАЗОНЕ, и берёт на себя
        излишек. Голова стоит на оси тела, если при этом глаз остаётся в привычном (прожитом) диапазоне отклонений от оси
        головы (`Cerebellum.eye_range`); взгляд ушёл дальше — голова поворачивается ровно настолько, чтобы глаз вернулся
        в диапазон: покой головы = ближайшая к оси тела точка отрезка `взгляд от тела ± диапазон глаза`. Так у человека:
        малые повороты взгляда делает один глаз, к большим подключается голова, а диапазон «одним глазом» у каждого свой,
        привычный; вернулся взгляд к пути — голова возвращается на ось. Глаз никуда не смотрит или диапазон не прожит —
        покой на оси тела. К покою голова идёт так быстро, как позволяет её собственная задержка: петля с задержкой τ
        гасит отклонение без перелёта не быстрее `1/(e·τ)`, и τ не короче самого тика. Нужное чувство — скорость поворота
        головы, рад/с; тяга — через прожитое усиление мышцы (`Cerebellum.neck`; пока не прожито — геометрия тела из
        закона источника, `neck_rate`). ⊗ Гасить ВСЯКОЕ отклонение глаза: голова металась за каждой фиксацией на полной
        скорости (живьём 09-20, нога учителя: 37% шагов быстрее 2.5°/шаг; объяснённое поля 0.54 стоя → 0.27 на лету), вид
        в системе головы качался, и посул вида учился на качании. ⊗ Ограничение скорости перемены тяги её же прожитым
        девятым децилем (`ease`): поверх петли положения оно даёт перелёт (на симуляции петли голова ушла за цель до
        −64°), а предел, учимый на собственных ограниченных движениях, только сжимается. → тяга −1…1, вправо — плюс."""
        cb = self.rt._cerebellum
        d0 = self.rt._gaze_hold["dir"]
        neck, rest = float(law["neck"]), 0.0
        if d0 is not None:
            usual = cb.eye_range()
            cb.feel_eye(float(d0[0]), bool(self.rt._crashed_now))
            if usual is not None:
                gaze = float(d0[0]) + neck                              # куда смотрит глаз — от оси ТЕЛА
                rest = min(max(0.0, gaze - usual), gaze + usual)
        wanted = (rest - neck) / (math.e * max(float(cb.neck.lag), float(dt), 1e-3))
        return max(-1.0, min(1.0, cb.neck.pull(wanted, wanted / float(law["neck_rate"]))))

    def _feet(self, kappa: float) -> "tuple[float, float, float]":
        """Две ноги → педаль −1…1 (газ плюс, тормоз минус), ⊕ газ и тормоз порознь — прибору судьи. Один закон на каждое
        чувство — держать его у ПРОЖИТОГО предела: ниже предела нога жмёт газ, сверх предела тормозит. Набегание по
        ходу (`looming` против `Cerebellum.loom_limit` — так близко по времени к стоящему впереди тело жило без удара):
        на открытой дороге газ полный, у предела отпущен, сверх него — тормоз; скорость не задана, она выходит из
        открытости сцены (так пчела держит поток, а не скорость). Боковой бросок намеренной дуги `κ·v²` против прожитого
        (`lateral_limit`) — то же, и дуга берётся с упреждением — самый крутой изгиб памяти маршрута на пути, что тело
        пройдёт за прожитое время до касания: в дуге газ отпускается, сверх прожитого — тормоз. Продольный толчок сверх прожитого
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
            # ноги смотрят в память маршрута на своё время до касания: самый крутой изгиб на пути, который тело пройдёт
            # за прожитое время до касания (в видах — высотах глаза пути)
            far = self.rt.place.route_kappa(reach=v / lim, strongest=True)
            bend = max(abs(float(kappa)), 0.0 if far is None else abs(far))
            load = bend * v * v / lat                                 # боковой бросок этой дуги долей прожитого
            gas, brake = min(gas, float(_np.clip(1.0 - load, 0.0, 1.0))), max(brake, float(_np.clip(load - 1.0, 0.0, 1.0)))
        if push is not None and push > 0.0:
            gas *= float(_np.clip(2.0 - abs(self._g_lon) / push, 0.0, 1.0))   # толчок сверх прожитого — газ отпускается
        flow, stream = float(self.rt.vision.world["flow"]), cb.flow_limit()
        if flow == flow and stream is not None and stream > 0.0:
            # поток сцены у прожитого предела — газ отпускается (пчела держит поток, не скорость): в узком медленнее, на
            #   широком быстрее при том же пределе; тормоза у потока нет — тормозят набегание и дуга
            gas = min(gas, float(_np.clip(1.0 - flow / stream, 0.0, 1.0)))
        return float(gas * (1.0 - brake) - brake), gas, brake

    def _motor_emit(self, trace) -> None:
        """Команда в след (`trace["motor"]`): руль — руки идут за взглядом (`_gaze_kappa`, с прожитой плавностью мышцы) ⊕
        отворот от стоящего, зажим один, через усиление мозжечка (κ/g; пока не прожито — геометрическая единица тела: полный руль — радиус
        в высоту глаза); педаль — ноги (`_feet`). `why`: «route» — ветку говорит память, «free» — памяти нет, «blind» —
        глаз не читал, «no_body» — тела нет."""
        import numpy as _np
        vs = self.rt._video_stream
        if vs is None or vs._depth_law is None or self.rt._cerebellum is None:
            self._motor_steer = self._motor_throttle = 0.0
            trace["motor"] = {"steer": 0.0, "throttle": 0.0, "route": False, "why": "no_body", "geo": None, "avoid": 0.0,
                              "reverse": False, "neck": 0.0}
            return
        eye_h = float(vs._depth_law["eye_h"])
        k_route = self.rt.place.route_kappa()                   # говорит ли память (она тянет взгляд, `Gaze._going`)
        cb = self.rt._cerebellum
        # намерение: руки идут за взглядом, КОТОРЫЙ СЛУЖИТ ПУТИ (его поставило или держит «куда иду», `Stream`): взгляд на
        #   заметное в стороне — взгляд, не путь, и руки держат то, что держали (взглянув на бордюр рядом, водитель в него
        #   не рулит; мерено 09-20 на записи: взгляд на землю в 3 м сбоку просил 0.14…0.40 1/м). ⊗ Отличать путь от взгляда
        #   ВЕЛИЧИНОЙ броска: девятый дециль прожитого броска и ЕСТЬ изгибы учителя — на его ходу граница запирала руки
        #   ровно в изгибах (живьём 09-20: тело просило +0.004…+0.010 из 0.027 и уходило в первом изгибе), а старую дугу
        #   руки держали и тогда, когда новая была в другую сторону
        ask = self._gaze_kappa() if self.rt._gaze_hold["way"] else None
        if ask is None:
            ask = self.kappa_src
        # тело делает, что МОЖЕТ: дуга рук — не круче той, что на этом ходу бросает вбок на прожитый предел (мышца
        #   упирается в свой предел, а не замирает); что путь просит больше — чувствуют ноги и сбавляют ход, и предел
        #   отпускает руки. Ход в пределе — не ниже своего малого хода: на ползке `ход²` обнуляет бросок
        lat, v, own = cb.lateral_limit(), float(vs.body.v), cb.own_pace()
        pace2 = max(v if v == v else 0.0, own if own is not None else 0.0) ** 2
        can = (lat / pace2) if lat is not None and pace2 > 0.0 else float("inf")
        self.kappa_src = float(_np.clip(ask, -can, can))
        avoid = self._hands()
        kappa = self.kappa_src + avoid
        self._motor_steer = float(_np.clip(cb.hands.pull(kappa, kappa * eye_h), -1.0, 1.0))
        self._motor_throttle, gas, brake = self._feet(max(abs(kappa), abs(ask)))
        back = self._backing > 0.0
        if back:                                   # тело пятится: газ назад, руль наоборот — перёд уходит от того, во что упёрся
            self._motor_steer, self._motor_throttle = -self._motor_steer, _BACK_GAS
        why = "blind" if self.looming() is None else "route" if k_route is not None else "free"
        # шея тянет, когда источник объявил её геометрию (`neck_rate`): запись несёт лишь угол головы — тянуть там нечего
        self._motor_neck = self._neck(vs._depth_law, self._dt) if "neck_rate" in vs._depth_law else 0.0
        trace["motor"] = {"steer": round(self._motor_steer, 3), "throttle": round(self._motor_throttle, 3),
                          "route": k_route is not None, "why": why,
                          "geo": (round(self.kappa_src, 4), round(avoid, 4), round(gas, 2), round(brake, 2)),
                          "avoid": round(avoid, 4), "reverse": back, "neck": round(self._motor_neck, 3)}
