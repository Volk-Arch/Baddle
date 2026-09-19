"""Тело за рулём, один орган: чем кадр прожит телом (удар · нагрузка · набегание) ⊕ команда — руки и ноги.

Вождение — по зрению ⊕ неудобности от отолитов; метров положения у руля нет. РУКИ: дорогу ведёт вид — одна память
знакомости мозжечка (`Cerebellum.novelty`) ⊕ собственное качание рук «лево-право»: где знакомее — туда дорога; ветку на развилке
говорит память руля при виде (`PlaceFloor.route_kappa`: что тело чувствовало на следующих видах прошлого прохода);
поверх — отворот от стоящего в полосе тела (`InnerEye.free_ahead` → `Vision.world["pull"]`); слагаемые — кривизнами,
зажим один. НОГИ —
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
        self._owed: float = 0.0            # ход, который газ должен был дать и не дал, м/с — «жму, а тело не отвечает»
        self._backing: float = 0.0         # сколько этого долга ещё отдать, пятясь, м/с
        self._phase: float = 0.0           # фаза собственного качания рук «лево-право», рад (`_road`)
        self._swing: list = []             # (часы тела, куда качнулся курс, новизна) за последний период качания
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
                # грани дискомфорта читают прожитую нагрузку ДО того, как этот тик в неё войдёт
                self.rt.vestibular._feel_load(float(depth_law["g_lat"]), float(depth_law["g_lon"]))
                cb.feel_load(float(depth_law["g_lat"]), float(depth_law["g_lon"]), bool(crashed))
                self._g_lon = float(depth_law["g_lon"])
                if cb.loom_limit():                        # период качания рук — прожитое время до касания
                    self._phase = (self._phase + 2.0 * math.pi * float(dt) * cb.loom_limit()) % (2.0 * math.pi)
                lam = self.looming()
                if lam is not None:
                    cb.feel_loom(lam, bool(crashed))       # как близко по времени тело живёт к стоящему впереди — без удара
                iw = self.rt.vision.world
                if iw is not None:                         # поток сцены и тяга рук — чем тело живёт без удара
                    cb.feel_flow(float(iw["flow"]), bool(crashed))
                    cb.feel_pull(max(float(iw["pull"][0]), float(iw["pull"][1])), bool(crashed))
                self._live_start(cb, depth_law, float(dt), bool(crashed))
                if "steer" in depth_law and self.rt._video_stream is not None:    # пара «применённый руль → поворот»
                    cb.learn_turn(float(depth_law["steer"]), float(self.rt._video_stream.body.v),
                                  float(depth_law["yaw_rate"]), bool(crashed))

    def _live_start(self, cb, law, dt: float, crashed: bool) -> None:
        """«Жму, а тело не отвечает» — ожидание своего акта против прожитого: на ходу ниже своего (`own_pace`) газ
        должен толкать тело, как толкал всегда (`Cerebellum.pushed`); чего отолиты не дочувствовали, копится ходом,
        который газ должен был дать и не дал. Долг больше обычного хода тела — путь вперёд закрыт: тело ПЯТИТСЯ (газ
        вполсилы, руль наоборот), пока не отдаст долг, и пробует снова; поехало своим ходом — долга нет. Пятится тело:
        у хоста своего рефлекса нет."""
        vs = self.rt._video_stream
        v = float(vs.body.v) if vs is not None and vs.body.v == vs.body.v else float("nan")
        gas = max(0.0, float(law["throttle"])) if "throttle" in law else 0.0
        g_lon, due = float(law["g_lon"]), cb.pushed(gas)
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
                cb.feel_push(gas, g_lon, crashed)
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

    def _strange(self) -> "float | None":
        """Новизна вида из ряда вон ∈ [0, 1): новизна против своего прожитого уровня на дороге, контрастом Вебера
        `(n − обычная)/(n + обычная)`; None — память знакомости не прожита."""
        iw, cb = self.rt.vision.world, self.rt._cerebellum
        if iw is None or cb is None or iw["novel"] is None or cb.novel_usual() is None:
            return None
        n, usual = float(iw["novel"]), float(cb.novel_usual())
        return max(0.0, (n - usual) / max(n + usual, 1e-9))

    def _road(self) -> float:
        """Вид дороги → кривизна, 1/м, вправо — плюс. ОДНА память знакомости (`Cerebellum.novelty`: узнаёт, а вспомнить не
        может) ⊕ собственное качание рук «лево-право»: новизна — скаляр (на сырье своей ноги растёт с настоящим уходом
        от прожитой дороги, r +0.93), а СТОРОНУ даёт само тело — руль качается с периодом прожитого времени до касания,
        размах растёт с новизной из ряда вон (на знакомом руки почти стоят), и за период сравнивается новизна, встреченная,
        пока КУРС качался вправо, с встреченной, пока влево (курс отстаёт от кривизны на четверть периода): где знакомее —
        туда дорога. Так идут муравьи (внутренний осциллятор ⊕ знакомость вида); воображаемых видов нет — только
        настоящие. Потолок дуги — самая крутая, какой тело живёт без боли на своём обычном ходу (боковой предел / ход²). С памятью маршрута не спорит: наученный поворот знаком, и качание на нём молчит."""
        iw, vs, cb = self.rt.vision.world, self.rt._video_stream, self.rt._cerebellum
        if iw is None or cb is None or vs is None or vs._depth_law is None:
            return 0.0
        strange, lat, lim = self._strange(), cb.lateral_limit(), cb.loom_limit()
        v = float(vs.body.v)
        if strange is None or lat is None or not lim or not (v == v and v > 0.0):
            return 0.0
        # потолок дуги — самая крутая, какой тело живёт без боли на ЭТОМ ходу, но не ниже своего малого хода (на ползке
        #   `ход²` в знаменателе взрывался, и руки выкручивали руль у почти стоящего тела; от ОБЫЧНОГО хода потолок 0.022
        #   1/м выходил ниже кривизны изгиба — а ноги перед дугой ход сбрасывают сами)
        own = cb.own_pace()
        top = lat / max(v, own if own is not None else v) ** 2
        now, usual, n = float(cb._t), cb.novel_usual(), float(iw["novel"])
        # качание есть всегда (муравей качается и на знакомом пути, на незнакомом — шире): без него на дороге сторон не
        #   сравнить; сторона — по ПРОЧУВСТВОВАННОМУ курсу (каналы), со снятым трендом поворота, а не по фазе команды
        self._swing.append((now, float(vs.body.heading), n))
        self._swing = [x for x in self._swing if x[0] > now - 1.0 / lim]
        lean = 0.0
        if len(self._swing) >= 8:
            import numpy as _np
            t, h, nn = (_np.asarray(c, dtype=float) for c in zip(*self._swing))
            h = _np.unwrap(h)
            swing = h - _np.polyval(_np.polyfit(t - t[0], h, 1), t - t[0])
            right, left = nn[swing > 0.0], nn[swing < 0.0]
            if right.size and left.size and float(left.mean() + right.mean()) > 0.0:
                lean = float((left.mean() - right.mean()) / (left.mean() + right.mean()))   # слева незнакомее — дорога справа
        return top * (max(n, usual if usual is not None else n) * math.sin(self._phase) + lean)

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
        strange, own = self._strange(), cb.own_pace()
        if strange is not None and own is not None and v > own:
            # на незнакомом газ отпускается — но не ниже своего малого хода: тело идёт медленно, но идёт (⊗ до нуля:
            #   стоящее тело курсом не качает, сторону узнать нечем — тупик)
            gas = min(gas, 1.0 - strange)
        flow, stream = float(self.rt.vision.world["flow"]), cb.flow_limit()
        if flow == flow and stream is not None and stream > 0.0:
            # поток сцены у прожитого предела — газ отпускается (пчела держит поток, не скорость): в узком медленнее, на
            #   широком быстрее при том же пределе; тормоза у потока нет — тормозят набегание и дуга
            gas = min(gas, float(_np.clip(1.0 - flow / stream, 0.0, 1.0)))
        return float(gas * (1.0 - brake) - brake), gas, brake

    def _motor_emit(self, trace) -> None:
        """Команда в след (`trace["motor"]`): руль — кривизна памяти маршрута (`route_kappa`; её нет — прямо) ⊕ руки,
        зажим один, через усиление мозжечка (κ/g; пока не прожито — геометрическая единица тела: полный руль — радиус
        в высоту глаза); педаль — ноги (`_feet`). `why`: «route» — ветку говорит память, «road» — памяти нет, ведёт вид
        дороги, «free» — нет ни памяти, ни прожитой дороги, «blind» — глаз не читал, «no_body» — тела нет."""
        import numpy as _np
        vs = self.rt._video_stream
        if vs is None or vs._depth_law is None or self.rt._cerebellum is None:
            self._motor_steer = self._motor_throttle = 0.0
            trace["motor"] = {"steer": 0.0, "throttle": 0.0, "route": False, "why": "no_body", "geo": None, "avoid": 0.0,
                              "road": 0.0, "reverse": False}
            return
        eye_h = float(vs._depth_law["eye_h"])
        k_route = self.rt.place.route_kappa()
        road = self._road()
        self.kappa_src = (0.0 if k_route is None else float(k_route)) + road     # намерение: ветка памяти ⊕ ход дороги
        avoid = self._hands()
        kappa = self.kappa_src + avoid
        self._motor_steer = float(_np.clip(self.rt._cerebellum.steer_for(kappa, kappa * eye_h), -1.0, 1.0))
        self._motor_throttle, gas, brake = self._feet(kappa)
        back = self._backing > 0.0
        if back:                                   # тело пятится: газ назад, руль наоборот — перёд уходит от того, во что упёрся
            self._motor_steer, self._motor_throttle = -self._motor_steer, _BACK_GAS
        why = ("blind" if self.looming() is None else "route" if k_route is not None
               else "road" if self.rt.vision.world["novel"] is not None else "free")
        trace["motor"] = {"steer": round(self._motor_steer, 3), "throttle": round(self._motor_throttle, 3),
                          "route": k_route is not None, "why": why,
                          "geo": (round(self.kappa_src, 4), round(avoid, 4), round(gas, 2), round(brake, 2)),
                          "avoid": round(avoid, 4), "road": round(road, 4), "reverse": back}
