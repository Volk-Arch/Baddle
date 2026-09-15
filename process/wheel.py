"""Тело за рулём, один орган: прожитое кадра (агентность · удар · полотно) ⊕ команда (путь впереди · взгляд ·
блуждание). Держит своё: ожидающий исхода акт, состояние блуждания, фронт удара и полотна и очередь эпизодов
удара (`deque`: пишет тонкий путь, читает поток ядра — `Episodes.drain_incidents`).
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
        self._pursuit_why = ""             # чем правил руль на этом тике или почему нечем — прибор судьи, не орган
        self._pursuit_geo = None           # (d, β°, κ, v, v_max) выбранной точки пути — прибор судьи, не орган
        self._pending_motor_entry = None
        self._motor_steer: float = 0.0
        self._motor_throttle: float = 0.3
        self._prev_crash_kinds: int = 0
        self._offroad = False              # полотно под колёсами — уровень, переходы которого проживаются
        self._incidents: deque = deque()   # эпизоды удара, ждущие потока ядра (пишет тонкий путь, читает узнавание)

    def live_frame(self, crashed: bool, crash_speed: float, crash_kinds: int, offroad: bool,
                   depth_law, dt, parvo: bool) -> None:
        """ЧЕМ ЭТОТ КАДР БЫЛ ПРОЖИТ ТЕЛОМ ЗА РУЛЁМ: исход прошлого акта (агентность), удар (боль ⊕ рассказ),
        нагрузка и пол (вестибуляр), пара «руль → поворот» мозжечку, полотно под колёсами как уровень с
        двумя переходами. Всё это — тонкая частота: параллельный парво-тик ни закрывает, ни открывает акта."""
        # Agency backfill: the previous tick's act gets its lived outcome stamped now and goes to felt agency.
        prev_motor = self._pending_motor_entry
        if prev_motor is not None and not parvo:    # the act↔outcome loop lives on the thin cadence
            # The outcome comes from the goal — cover road without crashing: surviving fast out-rewards surviving
            # slow, and a crash costs more the faster it was.
            prev_thr = float(prev_motor.command[1]) if len(prev_motor.command) > 1 else 0.0
            if crashed:
                prev_motor.outcome_rpe = -(0.65 + 0.5 * float(crash_speed))   # faster crash → worse lesson
            else:
                # Исход акта = продвинулся ли я по своему пути ⊕ ответил ли мир на команду: безразмерные прожитые
                # величины на одной шкале, без гейтов.
                # ① ответ мира читает тело, не зум зрения (тот отвечает хуже и с обратным знаком): команда педали —
                #   ускорение, её следствие — продольная перегрузка в шкале покоя вестибуляра `vest_lon`. Согласие —
                #   произведение: просил и получил → плюс, не получил → минус, нет команды → ноль (не-акт не провал).
                # ② продвижение — темп, и он платит только на полотне: скорость по траве не засчитывается, возврат
                #   на дорогу возвращает оплату.
                _vs0 = self.rt._video_stream
                # темп — доля проектной скорости (`Body.pace`); 0.0 без потока значит «глаза нет», а не «стою»
                _pace = float(min(1.2, max(0.0, float(_vs0.body.pace) if _vs0 is not None else 0.0)))
                # продольное — из закона источника; источник без тела и грань без прожитой шкалы (`vest_lon`) не
                #   отвечают — ноль, а не деление на выдуманную шкалу
                _scales = self.rt.vestibular._disc_scales
                _answered = 0.0
                if depth_law and "g_lon" in depth_law and "vest_lon" in _scales:
                    _answered = float(min(1.0, max(-1.0, float(depth_law["g_lon"]) / max(float(_scales["vest_lon"]), 1e-6))))
                # ответ руля — от мозжечка (невязка «ждал поворот — прожил» на лаге, к прожитой ширине): тот же вход
                #   агентности, что ответ педали; пока не прожито — руль не судится
                _turned = self.rt._cerebellum.turn_answered() if self.rt._cerebellum is not None else None
                prev_motor.outcome_rpe = 0.15 * (
                    (0.0 if bool(offroad) else _pace) + prev_thr * _answered
                    + (0.0 if _turned is None else abs(float(prev_motor.command[0])) * float(_turned)))
            # Steering is an act: its outcome feeds felt agency like a verbal reply does, so driving is felt,
            # never told to the prompt.
            self.rt.loop._pending_felt_agency = float(prev_motor.outcome_rpe)
            self._pending_motor_entry = None
        if crashed:                          # a crash is pain, not hunger (startle, like looming)
            try:
                # energy is not drained here: that pinned it at zero while learning went on without it
                self.rt._appraise_and_apply(min(1.0, 0.6 + float(crash_speed)))   # harder hit → bigger startle
            except Exception:
                swallowed()
            # Incident → episode told in words, read into the core like a chat turn: recall can retell it and the
            # spontaneous channel can surface it later — never an event→utterance hardcode.
            try:
                # rising edge per kind: one scrape of one wall is one lived event, not a story per frame
                # (each retelling costs an ingest)
                _k = int(crash_kinds) & ~int(self._prev_crash_kinds)
                parts = []
                if _k & 2:
                    parts.append("проехал на красный — удар")
                if _k & 4:
                    parts.append("столкнулся со встречной машиной")
                if _k & 16:
                    parts.append("сбил пешехода")
                # съезд — не удар: его рассказ живёт ниже, у перехода уровня полотна
                if parts:
                    if float(crash_speed) > 0.8:
                        parts.append("на скорости")
                    # в ядро эпизод читает поток ядра, а не тонкий путь: у ядра один писатель (иначе рвётся
                    #   `accrete_window` узнавания)
                    self._incidents.append("за рулём: " + ", ".join(parts))
            except Exception:
                swallowed()
        if not parvo:                        # crash channel (pain + episodes + edge state) is thin-owned
            self.rt._crashed_now = bool(crashed)
            self._prev_crash_kinds = int(crash_kinds) if crashed else 0
            # тело — из закона источника; источник без тела (настольная пара) нагрузки не даёт — она не
            #   чувствуется, а не «нагрузка ноль»
            if depth_law and "g_lat" in depth_law:
                self.rt._feel_load(float(depth_law["g_lat"]), float(depth_law["g_lon"]))
                self.rt._cerebellum.feel_load(float(depth_law["g_lat"]), float(depth_law["g_lon"]), bool(crashed))
                if "steer" in depth_law and self.rt._video_stream is not None:    # пара «применённый руль → поворот»
                    _iw = self.rt._inner_world                                     # …берётся при согласии поля и каналов
                    self.rt._cerebellum.learn_turn(float(depth_law["steer"]), float(self.rt._video_stream.body.v),
                                                   float(depth_law["yaw_rate"]), float(dt), bool(crashed),
                                                   disagree=None if _iw is None else _iw["act_residual"])
            # полотно под колёсами — уровень, не удар: проживается переход (следствие акта), а не состояние —
            # наказание за состояние не говорит, какое действие помогает
            _off = bool(offroad)
            entered = _off and not bool(self._offroad)
            self._offroad = _off
            if entered:        # тот же примитив эпизода, что у ударов — но по переходу; в ядро — его потоком
                self._incidents.append("за рулём: вылетел с дороги")

    def _pursuit(self, body) -> "tuple[float, float] | None":
        """Тело догоняет поле: едет по знакомому пути впереди → (руль, педаль) или None (блуждание). Поле помнит путь —
        позы тела при видах мест; из поз мест плана перед собой берётся точка в упреждении (три высоты глаза ⊕
        секунда своего хода). Руль — кривизна на неё через мозжечок; педаль — `_pedal`. Руль ведёт геометрия пути,
        а не «что впереди» по `W_asym`: то называет следующее место слишком редко."""
        import numpy as _np
        vs = self.rt._video_stream
        self._pursuit_why = "no_body" if body is None or vs is None or vs._depth_law is None or self.rt._cerebellum is None else ""
        if self._pursuit_why:
            return None
        pf = self.rt.place._places_core()
        # план — куда домыслила мысль: путь только мест, что она держит впереди (`Runtime._plan`: путь последнего
        #   боя по местам), ⊕ нынешнего; не всей карты — на развилке ближайшая поза бывает чужой
        cur = self.rt.place._place_cur
        plan = self.rt.place.plan_wells()
        if cur is not None:
            plan.add(int(cur))
        P = pf.pose
        keep = (_np.isfinite(P).all(axis=1) & _np.isin(pf.well[:P.shape[0]], list(plan))) if (P.shape[0] and plan) else _np.zeros(0, bool)
        P = P[keep] if P.shape[0] else P
        if P.shape[0] == 0:
            self._pursuit_why = "no_plan" if not plan else "no_path"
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
        # руль — через усиление мозжечка (κ/g, выучено на своих актах и на руках водителя); пока усиления нет —
        #   геометрическая единица тела: полный руль — радиус в высоту глаза
        steer = self.rt._cerebellum.steer_for(kappa_near,
                                              float(_np.clip(2.0 * eye_h * _np.sin(beta) / max(float(d[i]), eye_h), -1.0, 1.0)))
        # педаль (`_pedal`) — по большей кривизне ближней точки и дальней (2.5 упреждения), κ = 2·sin β / d
        j = int(cand[_np.argmin(_np.abs(d[cand] - 2.5 * reach))])
        kappa = max(abs(2.0 * _np.sin(beta) / max(float(d[i]), eye_h)),
                    abs(2.0 * _np.sin(float(_np.arctan2(across[j], along[j]))) / max(float(d[j]), eye_h)))
        throttle, target_v = self._pedal(kappa)
        self._pursuit_why = "ok"
        self._pursuit_geo = (round(float(d[i]), 2), round(float(_np.degrees(beta)), 1), round(float(kappa), 4),
                             round(float(body.v), 2), round(float(target_v), 2))    # прибор судьи: что видел руль
        return steer, throttle

    def _free_ahead(self) -> float:
        """Свободная дальность впереди, м (шаг мира, `InnerEye.free_ahead`): `inf` — чисто, `nan` — пары нет."""
        iw = self.rt._inner_world
        return float("nan") if iw is None else float(iw["free"])

    def _pedal(self, kappa: float) -> "tuple[float, float]":
        """Педаль → (команда −1…1, целевая скорость, м/с). Цель — наименьшая из: проектной (`v_design`); той, при
        которой бросок κ·v² остаётся в прожитом без удара (`lateral_limit`); той, с которой прожитое торможение
        остановит тело до стоящего впереди (`v² = 2·a·D`, D — свободная дальность за вычетом упреждения стоя;
        пока торможение не прожито — D за секунду хода). Пары нет — последнего предела нет."""
        import numpy as _np
        law = self.rt._video_stream._depth_law
        v_design, eye_h = float(law["v_design"]), float(law["eye_h"])
        cb = self.rt._cerebellum
        target = v_design
        lat = cb.lateral_limit()
        if lat is not None:
            target = min(target, float(_np.sqrt(lat / max(abs(float(kappa)), 1e-6))))
        free = self._free_ahead()
        if free == free:
            room = max(0.0, free - 3.0 * eye_h)                     # до стоящего впереди за вычетом упреждения стоя
            dec = cb.decel_limit()
            target = min(target, float(_np.sqrt(2.0 * dec * room)) if dec is not None else room / 1.0)
        return float(_np.clip(2.0 * target / v_design - 1.0, -1.0, 1.0)), float(target)

    def _follow_gaze(self, body) -> "tuple[float, float] | None":
        """Руль за взглядом, где пути в карте нет: взгляд тянет ожидание — точка кадра, где ждётся перемена раскладки
        к следующему месту плана (`_ahead_gaze`; `_gaze_hold`: «pull» = «ahead», «dir» — направление от оси головы,
        рад). Кривизна κ = 2·sin β / упреждение через мозжечок, педаль — `_pedal`. Взгляд тянет вещь или никто — None."""
        import numpy as _np
        vs = self.rt._video_stream
        st = self.rt._gaze_hold
        if body is None or vs is None or vs._depth_law is None or self.rt._cerebellum is None:
            return None
        if st["pull"] != "ahead" or st["dir"] is None:
            return None
        eye_h = float(vs._depth_law["eye_h"])
        beta = float(st["dir"][0])                                   # вправо от оси головы — правый руль
        reach = 3.0 * eye_h + max(0.0, float(body.v)) * 1.0
        kappa = 2.0 * _np.sin(beta) / reach
        steer = self.rt._cerebellum.steer_for(kappa, float(_np.clip(2.0 * eye_h * _np.sin(beta) / reach, -1.0, 1.0)))
        throttle, target_v = self._pedal(kappa)
        self._pursuit_why = "gaze"
        self._pursuit_geo = (round(reach, 2), round(float(_np.degrees(beta)), 1), round(float(kappa), 4),
                             round(float(body.v), 2), round(float(target_v), 2))
        return steer, throttle

    def _motor_emit(self, trace, dt) -> None:
        """Команда руля в след (`trace["motor"]`): знакомый путь впереди (`_pursuit`), без него — за взглядом, который
        тянет ожидание места (`_follow_gaze`), без него — блуждание Орнштейна-Уленбека (разведка): энергия правит его
        размахом, педаль и тут не выше свободной дальности. Команда ждёт исхода (`_pending_motor_entry` → felt agency)."""
        import numpy as _np
        vs = self.rt._video_stream
        act = self._pursuit(vs.body if vs is not None else None)
        if act is None:
            act = self._follow_gaze(vs.body if vs is not None else None)
        if act is not None:
            steer, throttle = act
            self._motor_steer, self._motor_throttle = steer, throttle     # блуждание продолжится с места, где руль отпустили
        else:
            energy = float(self.rt.substrate.energy)
            _rel = float(_np.clip(float(dt) / 0.18, 0.25, 8.0))
            amp = 0.45 * max(0.3, energy)                   # throttle wander amplitude — the only thing energy governs
            _a, _b = 0.40 ** _rel, 0.85 ** _rel
            self._motor_steer = self._motor_steer * _a + _np.random.normal(0.0, 0.024 * _np.sqrt(_rel))
            self._motor_throttle = self._motor_throttle * _b + _np.random.normal(0.0, amp * _np.sqrt(_rel))
            steer = self._motor_steer = float(_np.clip(self._motor_steer, -1.0, 1.0))
            throttle = self._motor_throttle = float(_np.clip(self._motor_throttle, -1.0, 1.0))
            if vs is not None and vs._depth_law is not None and self.rt._cerebellum is not None and "v_design" in vs._depth_law:
                throttle = min(throttle, self._pedal(0.0)[0])       # и разведка не едет в стоящее впереди
        trace["motor"] = {"steer": round(steer, 3), "throttle": round(throttle, 3), "pursuit": act is not None,
                          "why": self._pursuit_why, "geo": self._pursuit_geo if self._pursuit_why in ("ok", "gaze") else None}
        self._pending_motor_entry = _MotorAct(self.rt.loop.ts, [steer, throttle])
