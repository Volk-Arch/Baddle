"""Тело за рулём, один орган: прожитое кадра (удар · нагрузка) ⊕ команда (путь впереди · взгляд ·
блуждание) ⊕ две руки — отворот от стоящего в полосе тела, поверх любого источника. Держит своё: состояние блуждания.
"""
from __future__ import annotations


class Wheel:
    """Руль и педаль одного дома — и то, чем этот тик был прожит телом."""

    def __init__(self, rt):
        self.rt = rt
        self._pursuit_why = ""             # чем правил руль на этом тике или почему нечем — прибор судьи, не орган
        self._pursuit_geo = None           # (d, β°, κ, v, v_max) выбранной точки пути — прибор судьи, не орган
        self._motor_steer: float = 0.0
        self._motor_throttle: float = 0.3
        self.kappa_src: float = 0.0        # кривизна, которой руль намерен идти (без рук), 1/м — полоса глаза гнётся по ней

    def live_frame(self, crashed: bool, crash_speed: float, depth_law, dt, parvo: bool) -> None:
        """ЧЕМ ЭТОТ КАДР БЫЛ ПРОЖИТ ТЕЛОМ ЗА РУЛЁМ: удар (боль), нагрузка и пол (вестибуляр), пара «руль → поворот»
        мозжечку. Нагрузка и пара — тонкая частота: параллельный парво-тик их не повторяет."""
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
                if "steer" in depth_law and self.rt._video_stream is not None:    # пара «применённый руль → поворот»
                    cb.learn_turn(float(depth_law["steer"]), float(self.rt._video_stream.body.v),
                                  float(depth_law["yaw_rate"]), bool(crashed))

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
        steer = self.rt._cerebellum.steer_for(kappa_near, 2.0 * eye_h * float(_np.sin(beta)) / max(float(d[i]), eye_h))
        self.kappa_src = float(kappa_near)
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
        iw = self.rt.vision.world
        return float("nan") if iw is None else float(iw["free"])

    def _pedal(self, kappa: float) -> "tuple[float, float]":
        """Педаль → (команда −1…1, целевая скорость, м/с). Цель — наименьшая из: проектной (`v_design`); той, при
        которой бросок κ·v² остаётся в прожитом без удара (`lateral_limit`); той, при которой время до касания
        стоящего впереди не меньше прожитого времени остановки: `τ = D/v ≥ v/2a`, то есть `v² = 2·a·D` — набегание
        относительно, метров запаса нет (Lee 1976; так садится пчела). Запас — путь вслепую между взглядами (`v·шаг
        глаза`): у стоящего тела τ = ∞, и оно трогается само (⊗ запас в три высоты глаза: у препятствия цель была
        ноль навсегда — живьём 274 с стояния). Торможение не прожито — D за секунду хода. Пары нет — предела нет."""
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
            dec = cb.decel_limit()
            if dec is not None and _np.isfinite(free):
                blind = float(dec) * float(self.rt.vision.step_s)     # v² = 2·a·(D − v·шаг): корень квадратного уравнения
                target = min(target, float(-blind + _np.sqrt(blind * blind + 2.0 * float(dec) * free)))
            elif dec is None:
                target = min(target, free / 1.0)
        return float(_np.clip(2.0 * target / v_design - 1.0, -1.0, 1.0)), float(target)

    def _hands(self) -> float:
        """Две руки → кривизна отворота, 1/м, вправо — плюс: стоящее справа в полосе тела тянет левую руку, стоящее
        слева — правую (`InnerEye.free_ahead` → `Vision.world["pull"]`), разность рук и есть поворот. Пара
        антагонистов одной степени свободы, как мышцы сустава и крылья мухи; на пути хорошего водителя молчит
        (мерено: p90 0.002 1/м при его собственных поворотах 0.04…0.09). Тяга мерится от дуги, которой руль намерен
        идти (`kappa_src` → полоса глаза гнётся по ней): это кривизна СВЕРХ намеренной. Глаза нет — 0."""
        iw = self.rt.vision.world
        return 0.0 if iw is None else float(iw["pull"][1]) - float(iw["pull"][0])

    def _follow_gaze(self, body) -> "tuple[float, float] | None":
        """Руль за взглядом, где пути в карте нет: взгляд ведёт ландшафт с предсказанием места — ожидаемая раскладка
        следующего места плана входит в него остатком против памяти (`Gaze.expected_layout`, `InnerEye.landscape`;
        `_gaze_hold`: «pull» = «ahead», «dir» — направление от оси головы, рад). Кривизна κ = 2·sin β / упреждение через
        мозжечок, педаль — `_pedal`. Взгляд тянет вещь-цель или впереди ничего не ждётся — None."""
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
        steer = self.rt._cerebellum.steer_for(kappa, 2.0 * eye_h * float(_np.sin(beta)) / reach)
        self.kappa_src = float(kappa)
        throttle, target_v = self._pedal(kappa)
        self._pursuit_why = "gaze"
        self._pursuit_geo = (round(reach, 2), round(float(_np.degrees(beta)), 1), round(float(kappa), 4),
                             round(float(body.v), 2), round(float(target_v), 2))
        return steer, throttle

    def _motor_emit(self, trace, dt) -> None:
        """Команда руля в след (`trace["motor"]`): знакомый путь впереди (`_pursuit`), без него — за взглядом, который
        ведёт предсказание места (`_follow_gaze`), без него — блуждание Орнштейна-Уленбека (разведка); педаль и тут не
        выше свободной дальности. Поверх любого источника — руки (`_hands`): отворот от стоящего в полосе."""
        import numpy as _np
        vs = self.rt._video_stream
        act = self._pursuit(vs.body if vs is not None else None)
        if act is None:
            act = self._follow_gaze(vs.body if vs is not None else None)
        if act is not None:
            steer, throttle = act
            # блуждание продолжится с места, где руль отпустили
            self._motor_steer, self._motor_throttle = float(_np.clip(steer, -1.0, 1.0)), throttle
        else:
            _rel = float(_np.clip(float(dt) / 0.18, 0.25, 8.0))
            amp = 0.45                                      # размах блуждания педали
            _a, _b = 0.40 ** _rel, 0.85 ** _rel
            self._motor_steer = self._motor_steer * _a + _np.random.normal(0.0, 0.024 * _np.sqrt(_rel))
            self._motor_throttle = self._motor_throttle * _b + _np.random.normal(0.0, amp * _np.sqrt(_rel))
            steer = self._motor_steer = float(_np.clip(self._motor_steer, -1.0, 1.0))
            throttle = self._motor_throttle = float(_np.clip(self._motor_throttle, -1.0, 1.0))
            if vs is not None and vs._depth_law is not None and self.rt._cerebellum is not None and "v_design" in vs._depth_law:
                throttle = min(throttle, self._pedal(0.0)[0])       # и разведка не едет в стоящее впереди
                eye_h = float(vs._depth_law["eye_h"])
                self.kappa_src = self.rt._cerebellum.kappa_of(steer, steer / eye_h)   # куда блуждание ведёт тело
        avoid = self._hands()
        if avoid != 0.0 and vs is not None and vs._depth_law is not None and self.rt._cerebellum is not None:
            # руки — поверх источника, не в его памяти (блуждание продолжится со своего места); слагаемые — КРИВИЗНАМИ,
            # зажим один: вблизи стоящего отворот растёт как 1/x² и перевешивает цель (⊗ зажим слагаемых порознь:
            # «путь вправо» и «отворот влево» давали прямой руль — живьём 60 тычков в одно препятствие)
            eye_h = float(vs._depth_law["eye_h"])
            steer = steer + self.rt._cerebellum.steer_for(avoid, avoid * eye_h)
        steer = float(_np.clip(steer, -1.0, 1.0))
        trace["motor"] = {"steer": round(steer, 3), "throttle": round(throttle, 3), "pursuit": act is not None,
                          "why": self._pursuit_why, "geo": self._pursuit_geo if self._pursuit_why in ("ok", "gaze") else None,
                          "avoid": round(avoid, 4)}
