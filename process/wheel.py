"""ТЕЛО ЗА РУЛЁМ — ОДИН ОРГАН: прожитое кадра (агентность · удар · полотно) ⊕ команда (путь впереди ·
привычка коры · блуждание).

⊙ Перенесено из `api/runtime_sensors` как есть. Орган держит СВОЁ: ожидающий исхода акт, применённый
акт, состояние блуждания, фронт удара и полотна, очередь эпизодов удара. ⊗ Очередь была ИЗМЕНЯЕМЫМ
УМОЛЧАНИЕМ КЛАССА (`_incidents: list = []` на `SensorsMixin`) — один список на все экземпляры дома;
теперь она своя у каждого руля и есть очередь (`deque`), потому что пишет её тонкий путь, а читает
поток ядра (`process.episodes.Episodes.drain_incidents`).
"""
from __future__ import annotations

from collections import deque

from utils.swallow import swallowed


class _MotorAct:
    """Один акт руля: когда, какая команда, чем окупился (проставляется задним числом)."""
    __slots__ = ("ts", "command", "outcome_rpe")

    def __init__(self, ts: float, command: list):
        self.ts, self.command, self.outcome_rpe = float(ts), list(command), None


class Wheel:
    """Руль и педаль одного дома — и то, чем этот тик был прожит телом."""

    def __init__(self, rt):
        self.rt = rt
        self._pursuit_why = ""             # почему у руля нет цели на этом тике (прибор судьи 6)
        self._pursuit_geo = None           # (d, β°, κ, v, v_max) выбранной точки пути — прибор судьи, не орган
        self._pending_motor_entry = None
        self._applied_act = None           # чем вели машину этот тик (руль, педаль) — из закона источника; None без него
        self._motor_steer: float = 0.0
        self._motor_throttle: float = 0.3
        self._prev_crash_kinds: int = 0
        self._offroad = False              # полотно под колёсами — уровень, переходы которого проживаются
        self._offroad_entered = False
        self._incidents: deque = deque()   # эпизоды удара, ждущие потока ядра (пишет тонкий путь, читает узнавание)

    def live_frame(self, crashed: bool, crash_speed: float, crash_kinds: int, offroad: bool,
                   depth_law, dt, parvo: bool) -> None:
        """ЧЕМ ЭТОТ КАДР БЫЛ ПРОЖИТ ТЕЛОМ ЗА РУЛЁМ: исход прошлого акта (агентность), удар (боль ⊕ рассказ),
        нагрузка и пол (вестибуляр), пара «руль → поворот» мозжечку, полотно под колёсами как уровень с
        двумя переходами. Всё это — тонкая частота: параллельный парво-тик ни закрывает, ни открывает акта."""
        # AGENCY BACKFILL — close the command→outcome loop: the PREVIOUS tick's motor act gets its lived
        # outcome stamped now (crash → bad, survived → mildly good) and goes to felt agency («я веду, и выходит так»).
        prev_motor = self._pending_motor_entry
        if prev_motor is not None and not parvo:    # the act↔outcome loop lives on the thin cadence —
            #                                         a parallel parvo tick neither closes nor opens acts
            # OUTCOME from the GOAL (explore without crashing — and COVER ROAD: скорость сама цель, Igor
            # 2026-07-02 «быстрее круги, чтобы пытался»), not «energy was high» — a человек едет из ЦЕЛИ.
            # Crash → bad; moved → good ∝ the substrate's OWN sense of speed (forward-zoom proprioception,
            # not world telemetry): surviving FAST out-rewards surviving slow, so the policy pulls toward
            # pace where pace survived — while the crash toll already scales with speed, so the racer's
            # trade (speed is worth it, a fast crash costs more) is built into the outcomes themselves.
            prev_thr = float(prev_motor.command[1]) if len(prev_motor.command) > 1 else 0.0
            if crashed:
                prev_motor.outcome_rpe = -(0.65 + 0.5 * float(crash_speed))   # faster crash → worse lesson
            else:
                # ⊙⊙⊙⊙ ИСХОД АКТА = ПРОДВИНУЛСЯ ЛИ Я ПО СВОЕМУ ПУТИ ⊕ ОТВЕТИЛ ЛИ МИР НА КОМАНДУ.
                # Две безразмерные величины, обе ПРОЖИТЫЕ, одна общая шкала — и ни одного гейта.
                #
                # ① ОТВЕТ МИРА читается ТЕЛОМ. Прежняя форма выводила его из зрительного ЗУМА и
                #   считала «недобор» как `thr − pace`, то есть сравнивала команду с УРОВНЕМ
                #   скорости; но команда на этой педали — УСКОРЕНИЕ, и её прямое следствие есть
                #   продольная перегрузка. Мерено 08-05, три сида: corr(газ, g_lon) = +0.75…+0.85,
                #   а corr(зум, g_lon) = −0.51…−0.56 — зрение отвечает на этот вопрос ХУЖЕ, чем
                #   тело, и с обратным знаком. Согласие команды и последствия — это произведение:
                #   попросил разгон и получил его (или попросил тормоз и получил) → плюс; попросил
                #   и не получил (нос в дерево, бордюр) → минус. Ноль команды даёт ноль исхода —
                #   и этим САМ СОБОЙ снимается ветвь «глохнет = −0.05».
                # ⊗⊗ Та ветвь была вторым замком педали: НЕ-АКТ штамповался как ПРОВАЛЕННЫЙ АКТ,
                #   а вигор (доля исходов ≥ 0) на этом падал и переставал поднимать педаль, из-за
                #   которой акт бы и случился. Мерено: «глохнет» 49-60% всех штампов.
                # ⊙ Шкала не заводится: `vest_lon` — собственная медленная шкала покоя той самой
                #   грани, которую тело уже держит для продольной нагрузки. Разделение вестибуляра
                #   (08-05) окупилось здесь же — до него величина была схлопнута с боковой.
                #
                # ② ПРОДВИНУЛСЯ — темп, и он платит ТОЛЬКО НА СВОЁМ ПУТИ (Igor 08-05: «не
                #   наказывать каждый кадр за выезд, а поощрять за возврат»). Это не награда за
                #   возврат и не штраф за съезд: цель — продвижение ПО МАРШРУТУ, а маршрут лежит
                #   на полотне, поэтому скорость по траве просто не засчитывается. Возврат
                #   возвращает оплату — то есть поощряется ровно то, что просил Игорь, но
                #   СЛЕДСТВИЕМ цели, а не отдельным членом.
                # ⚠ И это ещё не полноценная цель: маршрут как таковой (`_route_expect`) ждёт
                #   кругов, а эпистемический драйв до педали не доходит. Здесь стоит минимальная
                #   честная форма — «моё продвижение там, где я намерен ехать».
                _vs0 = self.rt._video_stream
                # ⊙ ТЕМП одной единицей: доля проектного (`video._pace_abs`). Умолчание 0.0 честно —
                # оно означает «глаза нет», а не «стою»: без потока темп не измеряется вовсе.
                _pace = float(min(1.2, max(0.0, float(_vs0.body.pace) if _vs0 is not None else 0.0)))
                # ⊙ прожитое продольное — из закона источника, как и вся остальная поза тела. Источник без тела
                #   (настольная пара) и педаль, чья грань ещё не бывала под нагрузкой (`vest_lon` без шкалы), не
                #   отвечают вовсе — ноль, а не деление на выдуманную шкалу.
                _scales = self.rt.vestibular._disc_scales
                _answered = 0.0
                if depth_law and "g_lon" in depth_law and "vest_lon" in _scales:
                    _answered = float(min(1.0, max(-1.0, float(depth_law["g_lon"]) / max(float(_scales["vest_lon"]), 1e-6))))
                # ⊙ ответ руля — от мозжечка (невязка «ждал поворот — прожил» на лаге, к прожитой ширине): тот же вход
                #   агентности, что ответ педали; пока не прожито — руль не судится
                _turned = self.rt._cerebellum.turn_answered() if self.rt._cerebellum is not None else None
                prev_motor.outcome_rpe = 0.15 * (
                    (0.0 if bool(offroad) else _pace) + prev_thr * _answered
                    + (0.0 if _turned is None else abs(float(prev_motor.command[0])) * float(_turned)))
            # ⊗ A «motor prediction error» stood here — expected rpe minus lived — and it both
            # emitted a jolt and GATED the grounding of words. Measured 07-28: the expectation is
            # near-constant (−0.795) while the outcome is −1.0 on a crash and +0.1 otherwise, so
            # the error came out INVERTED (0.335 on a crash against 0.726 when it went fine) and
            # the gate stood open on ~90% of frames. It also did not predict anything (corr +0.05
            # with the lived outcome, control +0.004). A predictor of a REWARD is the wrong organ
            # for «мир перестал слушаться» anyway — that is a sensorimotor question, and the body
            # already asks it properly: `_sense_body_lag` predicts the SENSATION its command should
            # produce and measures how much of the order the world actually returned. The grounding
            # of consequence-words now hangs there, one floor down, where the break really happens.
            # STEERING is an ACT — feed felt-AGENCY the same way the verbal "respond" does (runtime.py:770),
            # so driving is LIVED («я веду, и выходит так»): a clean move lifts «я причина», a crash drops it.
            # Then it surfaces on its OWN in «currently feel» — the substrate SENSES it's driving, no «you are
            # driving» injected into the prompt (that would be role-play; this is proprioception of the act).
            self.rt.loop._pending_felt_agency = float(prev_motor.outcome_rpe)
            self._pending_motor_entry = None
        if crashed:                          # the world bit back — a crash is PAIN, not hunger: the startle
            try:                             # (NE/ACh кас­кад, как looming) + the backfilled outcome_rpe carry
                # the whole lesson. It used to ALSO drain metabolic energy («ставка»), which pinned energy
                # to 0 for entire runs (existential floor stuck, exploration amplitude crushed) while
                # learning demonstrably proceeded WITHOUT it (lived run 2026-07-02: crashes/lap fell at
                # energy=0.00) — the stake was a vestige in this loop. Energy is metabolism again: spent
                # by effort, recovered by rest. (Igor + audit, решение «(а)».)
                self.rt._appraise_and_apply(min(1.0, 0.6 + float(crash_speed)))   # harder hit → bigger startle
            except Exception:
                swallowed()
            # INCIDENT → EPISODE, told in words — the same ingest primitive chat turns use (text-phases +
            # felt with state_phases inside), so (а) chat recall can retell the trip and (б) the EXISTING
            # spontaneous channel surfaces it by state-resonance later — «сам вспомнил-сказал», never an
            # event→utterance hardcode. Every kind plants on its RISING edge only (see below), not per
            # crashed sample. (контуры 3+4, 2026-07-02; edge widened 2026-07-05)
            try:
                # RISING EDGE for EVERY kind, not just off-road: an incident is told once per
                # episode — scraping the same wall (or the same duel replayed across consecutive
                # crashed samples) is ONE lived event, not a story per frame. Under a crash storm
                # the per-sample retellings each cost an ingest thread (embedder HTTP + phases)
                # and strangled the free-run loop through the GIL (probe 2026-07-05).
                _k = int(crash_kinds) & ~int(self._prev_crash_kinds)
                parts = []
                if _k & 2:
                    parts.append("проехал на красный — удар")
                if _k & 4:
                    parts.append("столкнулся со встречной машиной")
                if _k & 16:
                    parts.append("сбил пешехода")
                # ⊗ «Вылетел с дороги» ЖИЛ ЗДЕСЬ и ушёл отсюда (08-05): съезд перестал быть ударом,
                # а этот блок стоит внутри `if crashed:` — то есть рассказ о съезде выходил только
                # тогда, когда рядом случался НАСТОЯЩИЙ удар. Переход живёт ниже, у уровня.
                if parts:
                    if float(crash_speed) > 0.8:
                        parts.append("на скорости")
                    # ⊙ 09-15: эпизод удара читается в ядро ПОТОКОМ ЯДРА (медленный путь), а не отсюда: чтение с тонкого
                    #   потока рвало `accrete_window` узнавания («dictionary changed size») — у ядра один писатель
                    self._incidents.append("за рулём: " + ", ".join(parts))
            except Exception:
                swallowed()
        if not parvo:                        # crash channel (pain + episodes + edge state) is thin-owned
            self.rt._crashed_now = bool(crashed)
            self._prev_crash_kinds = int(crash_kinds) if crashed else 0
            # ⊙ тело — из закона источника, не из рук зовущего; источник без тела (настольная пара глаз без
            #   отолитов и каналов) тела не даёт — и тогда нагрузка не чувствуется, а не «нагрузка ноль»
            if depth_law and "g_lat" in depth_law:
                self.rt._feel_load(float(depth_law["g_lat"]), float(depth_law["g_lon"]))
                self.rt._cerebellum.feel_lateral(float(depth_law["g_lat"]), bool(crashed))
                if "steer" in depth_law and self.rt._video_stream is not None:    # пара «применённый руль → поворот»
                    self.rt._cerebellum.learn_turn(float(depth_law["steer"]), float(self.rt._video_stream.body.v),
                                                   float(depth_law["yaw_rate"]), float(dt), bool(crashed))
                self.rt._feel_gravity(pitch=float(depth_law["seat_pitch"]), roll=float(depth_law["roll"]),
                                      g_lon=float(depth_law["g_lon"]), g_lat=float(depth_law["g_lat"]),
                                      yaw_rate=float(depth_law["yaw_rate"]), fov_deg=float(depth_law["fov_deg"]))
            # ⊙⊙ ПОЛОТНО ПОД КОЛЁСАМИ — УРОВЕНЬ, и живёт он тут, а не в маске ударов. Съезд и возврат
            # суть ДВА ПЕРЕХОДА одного уровня; наказание за состояние их не различает вовсе — оно
            # бьёт одинаково и на первом кадре в траве, и на трёхсотом, и потому не говорит, какое
            # действие помогает. Переход же есть следствие АКТА, и его можно прожить.
            _off = bool(offroad)
            self._offroad_entered = _off and not bool(self._offroad)
            self._offroad = _off
            if self._offroad_entered:        # тот же примитив эпизода, что у ударов — но по переходу; в ядро — его потоком
                self._incidents.append("за рулём: вылетел с дороги")

    def apply(self, depth_law) -> None:
        """ЧЕМ ВЕЛИ МАШИНУ ЭТОТ ТИК — применённый акт из закона источника (под автопилотом это руки
        водителя); его кора и кладёт в моторный слот, а не выданную команду. Без закона — None."""
        self._applied_act = ((float(depth_law["steer"]), float(depth_law["throttle"]))
                             if depth_law and "steer" in depth_law else None)

    def _pursuit(self, body) -> "tuple[float, float] | None":
        """ТЕЛО ДОГОНЯЕТ ПОЛЕ (роадмап 7 · 6 · 9; Игорь 09-15: «поле уходит вперёд, что позволяет мыслить наперёд, и тело
        подтягивается к мыслям»). Поле помнит путь — файлы мест: позы тела при видах (клетки места), — и тело едет по
        ЗНАКОМОМУ ПУТИ ВПЕРЕДИ: среди поз всех ям в пределах досягаемости перед собой берёт точку пути в упреждении
        (три высоты глаза ⊕ секунда своего хода). Руль — угол на неё в единице тела (полный руль — поворот радиусом в
        высоту глаза); педаль — кривизна пути впереди против прожитого без удара бокового броска. «Когда» поворачивать
        даёт карта, не зрение. Без знакомого пути впереди (карты ещё нет, тело перед своим же следом) руля нет —
        блуждание, разведка.
        ⊗ 09-15, третий живой прогон: цель бралась у «что впереди» (шаг по `W_asym` от нынешнего места) — живьём оно
          называет следующее место верно раз из четырёх (⑦ 25% · 10%), и путь чужого места лежал позади или в стороне:
          свой руль — behind 3497 · ok 87 тиков из 4000. Ряд мест — чтение ожидания и ⑦, а руль ведёт геометрия пути."""
        import numpy as _np
        vs = self.rt._video_stream
        self._pursuit_why = "no_body" if body is None or vs is None or vs._depth_law is None or self.rt._cerebellum is None else ""   # путь впереди знаком и между местами
        if self._pursuit_why:
            return None
        pf = self.rt.place._places_core()
        P = pf.pose
        P = P[_np.isfinite(P).all(axis=1)] if P.shape[0] else P
        if P.shape[0] == 0:
            self._pursuit_why = "no_path"
            return None
        eye_h = float(vs._depth_law["eye_h"])
        c, s = _np.cos(float(body.heading)), _np.sin(float(body.heading))
        dx, dy = P[:, 0] - float(body.x), P[:, 1] - float(body.y)
        along = dx * c + dy * s                       # вперёд по курсу тела
        across = -dx * s + dy * c                     # вправо по курсу (мир левосторонний: правый поворот — across > 0, руль > 0)
        d = _np.hypot(dx, dy)
        reach = 3.0 * eye_h + max(0.0, float(body.v)) * 1.0      # упреждение: три высоты глаза ⊕ секунда своего хода
        cand = _np.flatnonzero((along > 0.0) & (d <= 3.0 * reach))
        if cand.size == 0:
            self._pursuit_why = "behind"
            return None                               # знакомого пути впереди нет — разведка
        i = int(cand[_np.argmin(_np.abs(d[cand] - reach))])
        beta = float(_np.arctan2(across[i], along[i]))
        kappa_near = 2.0 * _np.sin(beta) / max(float(d[i]), eye_h)                 # кривизна к точке упреждения
        # ⊙ руль — через усиление мозжечка (κ/g, выучено на своих актах и на руках водителя); пока усиления нет —
        #   геометрическая единица тела: полный руль — радиус в высоту глаза
        steer = self.rt._cerebellum.steer_for(kappa_near,
                                              float(_np.clip(2.0 * eye_h * _np.sin(beta) / max(float(d[i]), eye_h), -1.0, 1.0)))
        # ⊙ ПЕДАЛЬ — КРИВИЗНА ПУТИ ВПЕРЕДИ ПРОТИВ ПРОЖИТОГО БОКОВОГО БРОСКА (второй живой прогон: полный ход в поворот
        #   при мягком руле — 20 ударов в минуту, как у блуждания). Дальняя точка пути (2.5 упреждения) даёт кривизну
        #   κ = 2·sin β / d; скорость, при которой бросок κ·v² не превысит прожитого без удара, — предел тела; пока тело
        #   ничего не прожило — полхода. Единицы — закон источника (`v_design`, м/с; `g_lat`, м/с²).
        j = int(cand[_np.argmin(_np.abs(d[cand] - 2.5 * reach))])
        kappa = max(abs(2.0 * _np.sin(beta) / max(float(d[i]), eye_h)),
                    abs(2.0 * _np.sin(float(_np.arctan2(across[j], along[j]))) / max(float(d[j]), eye_h)))
        v_design = float(vs._depth_law["v_design"])
        lat = self.rt._cerebellum.lateral_limit()
        v_max = float(_np.sqrt(lat / max(kappa, 1e-6))) if lat is not None else 0.5 * v_design
        target_v = min(v_design, v_max)
        throttle = float(_np.clip(2.0 * target_v / v_design - 1.0, -1.0, 1.0))
        self._pursuit_why = "ok"
        self._pursuit_geo = (round(float(d[i]), 2), round(float(_np.degrees(beta)), 1), round(float(kappa), 4),
                             round(float(body.v), 2), round(float(v_max), 2))       # прибор судьи: что видел руль
        return steer, throttle

    def _habit(self) -> "tuple[float, float] | None":
        """ПРИВЫЧКА РУЛЯ ИЗ КОРЫ (40 · 6; Игорь 09-15: «автопилотом обучить субстрат — он будет видеть, как рулить»): кора
        сцепляет слот веры (место ⊕ что держится) ⊕ вестибуляр ⊕ тело с ПРИМЕНЁННЫМ актом (руки водителя под автопилотом,
        своя команда при своём руле); достройка моторного слота по присутствующим слотам — «здесь крутили так». Засчитывается,
        когда уверенность достройки выступает над своей историей; зажим `Z` её глушит (4-й критерий)."""
        import numpy as _np
        from adapters.phase_motor import MOTOR_CHANNELS
        cr = self.rt.substrate.cortical_resonator
        s, e = self.rt.CORTICAL_MOTOR_SLOTS
        ph, conf = cr.complete(s, e)
        si, ti = MOTOR_CHANNELS.index("steer"), MOTOR_CHANNELS.index("throttle")
        if not cr.completion_bar("motor", float(min(conf[si], conf[ti]))):
            return None
        return float(_np.clip(float(ph[si]) / _np.pi - 1.0, -1.0, 1.0)), float(_np.clip(float(ph[ti]) / _np.pi - 1.0, -1.0, 1.0))

    def _motor_emit(self, trace, dt) -> None:
        """РУЛЬ — ТЕЛО ДОГОНЯЕТ ПОЛЕ (`_pursuit`: знакомый путь впереди), без пути — ПРИВЫЧКА КОРЫ (`_habit`: как здесь
        крутили), без привычки — блуждание Орнштейна-Уленбека (разведка), энергия правит лишь его размахом. В моторный слот
        коры ложится ПРИМЕНЁННЫЙ акт (`_applied_act`, чем вели машину этот тик — под автопилотом это руки водителя, и
        кора учится у него), а не выданная команда; своя команда ждёт исхода (`_pending_motor_entry` → felt agency)."""
        import numpy as _np
        vs = self.rt._video_stream
        act = self._pursuit(vs.body if vs is not None else None)
        if act is None:
            act = self._habit()
            if act is not None:
                self._pursuit_why = "habit"
        if act is not None:
            steer, throttle = act
            self._motor_steer, self._motor_throttle = steer, throttle     # блуждание продолжится с места, где руль отпустили
        else:
            energy = float(self.rt.substrate.energy)
            _rel = float(_np.clip((float(dt) if dt else 0.18) / 0.18, 0.25, 8.0))
            amp = 0.45 * max(0.3, energy)                   # foray wide enough to actually TRY the wheel (±0.6
            _a, _b = 0.40 ** _rel, 0.85 ** _rel
            self._motor_steer = self._motor_steer * _a + _np.random.normal(0.0, 0.024 * _np.sqrt(_rel))
            self._motor_throttle = self._motor_throttle * _b + _np.random.normal(0.0, amp * _np.sqrt(_rel))
            steer = self._motor_steer = float(_np.clip(self._motor_steer, -1.0, 1.0))
            throttle = self._motor_throttle = float(_np.clip(self._motor_throttle, -1.0, 1.0))
        felt = self._applied_act if self._applied_act is not None else (steer, throttle)
        self.rt._feel_act(steer=felt[0], throttle=felt[1])
        trace["motor"] = {"steer": round(steer, 3), "throttle": round(throttle, 3), "pursuit": act is not None,
                          "why": self._pursuit_why, "geo": self._pursuit_geo if self._pursuit_why == "ok" else None}
        self._pending_motor_entry = _MotorAct(self.rt.loop.ts, [steer, throttle])
