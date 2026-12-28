"""Миги тела — строки дома. ТОНКИЙ ТАКТ: чем он прожит (`lived_moment`: отолиты — ощущение и боль снизу, исход такта — акту
и пути, ощущение — в среду), звенья (`motor_moment`: горизонт → дуга, по которой тело идёт → путь сейчас → тяги). МИГ ГЛАЗА
(`eye_moment`): ожидание места сверху → голова чувствует свой ход, пространство тела поворачивается с ней → куда смотрит глаз
→ глаз ⊕ стоячее поле ⊕ клетки пути одной записью (`Vision.see`) → путь читает записанное по позе тела на времени кадра и
ложится по дуге → память: вид под глазом звучит вещам, раскладка — местам (`memory`) → что сделал акт (тяги звеньев, что
назвал закон) → куда смотреть дальше (что держит мысль среди вещей — шаблоном вида, `ThingFloor.template`). Каждый орган —
один свой миг на своих входах; закон источника мига — его аргумент; дом ставит их по порядку и ничего не считает сам."""
from __future__ import annotations

from house.laws import MOMENT_S


def lived_moment(rt, law, dt: float, touch: bool) -> None:
    """Чем тонкий такт прожит — до каналов этого такта: отолиты (`Vestibular.moment`) — ощущение и боль снизу; исход такта —
    касание или боль снизу — один, и дом отдаёт его каждому, кто им учится (аверсивный исход идёт к обучающемуся, Han et
    al. 2015; ошибка складывается внутри `Meaning`): акт своим ходом (`Acts.live` — темп своего акта), путь — исходом акта
    в этом темпе (`Cone.outcome`); ощущение — волной в среду (`Runtime.feel`). Дверь тела (`Runtime.thin`) зовёт его лишь
    для живого тела — закона с отолитами."""
    odo = rt.body.odometry()                                           # тело одним чтением: часы — до каналов этого такта
    felt, below = rt.vestibular.moment(law)
    hurt = bool(touch) or below
    going = rt.acts.live(law, float(dt), hurt, rt.path.reading, rt.body.flow, odo[3])
    rt.path.outcome(hurt, below, going, float(dt), odo, law)
    rt.feel(felt, dt)


def motor_moment(rt, law, dt: float) -> dict:
    """Звенья тонкого такта за шаг `dt` → {steer, throttle, neck}: горизонт пути → дуга, по которой тело идёт (`Acts.arc`) → путь сейчас
    по ней (`Cone.thin`; и с закрытыми глазами) → тяги звеньев к цели цепи (`Acts.motor`)."""
    hor = rt.path.horizon()
    reading = rt.path.thin(rt.acts.arc(rt.body.arc(MOMENT_S)), rt.body.odometry(), law)
    return rt.acts.motor(law, dt, reading, hor, rt.gaze.eye, rt.gaze.held, rt.body.flow)


def eye_moment(rt, frame, frame_right, law: dict, dt: float, *, defer_gaze=False, retinal_only=False) -> dict:
    """Миг глаза по кадру пары → след {paired, pulls}. `law` — закон источника этого кадра: часы, шея, тело в мире (кузов,
    оптика, отолиты), толчки и тяги; поза тела — на времени этого кадра (`Body.pose_at`)."""
    took = rt.body.take(law)                                           # одно чтение интегралов тела на шаг
    own = rt.head.feel(took, law, rt.body.flow)                        # своё движение головы — прежде, чем глаз двинется
    rt.path.face(own)                                                  # пространство тела поворачивается с головой
    continuing = rt.vision.between_views
    gaze, eye, saccade = rt.gaze.now(own["turn"], own["flip"], dt, pitch=law.get("neck_pitch", 0.),
                                     continuing=continuing)
    if retinal_only:
        m = rt.vision.see(frame, frame_right, gaze, eye, saccade, own, law, None, retinal_only=True)
        with rt._core:
            receptors(rt, m)
        rt.gaze.retinal_overlap = rt.gaze.spatial_overlap = None
        return {"paired": m["paired"], "pulls": {}}
    with rt._core:
        want = rt.place.next_layout()
    arc = rt.acts.arc(rt.body.arc(MOMENT_S))                           # дуга, по которой тело идёт
    odo = rt.body.pose_at(own["when"])                                 # поза тела на времени кадра
    m = rt.vision.see(frame, frame_right, gaze, eye, saccade, own, law, rt.path.rider(rt.body.flow, arc, law, odo, gaze, own))
    if continuing:
        dt += m["step_s"] - own["step_s"]
        own = dict(own, step_s=m["step_s"], turn=m["turn"])
    rt.path.read(m, own, odo, law)                                     # что записал шаг: свидетели, горизонт, что стоит
    rt.body.see_pace(m["field"].travel, own["step_s"], law)            # свой ход поля держит уровень хода тела
    going = rt.acts.going(law, rt.body.flow)                           # темп своего акта; без отолитов тела нет — None
    rt.path.lie(arc, going, odo, law)                                  # путь по дуге, по которой тело идёт, ждёт исхода
    memory(rt, m, frame=frame, law=law)
    pulls = rt.acts.moment(m, law, own["when"], float(dt), gaze)

    def next_gaze():
        with rt._core:
            template = rt.thing.template if rt.thing.minded() else None
            bc = rt.substrate.belief_core
            m["retinal_return"], m["spatial_return"] = bc.optical_return(
                m.get("current_change"), m.get("contrast_change"))
            if template is not None and m.get("contrast") is not None:
                m["spatial_power"] = bc.spatial_response(m["contrast"].shape)
        # Only the separate steering controller has a road to follow.
        # A body with independent actuators receives no preferred route.
        route = rt.path.reading if "steer" in law else None
        rt.gaze.next(m, rt.place.mismatch(m["head"], want), template, route, going,
                     rt.acts.wanted(m["sight"]), rt.acts.mine, own, dt)

    result = {"paired": bool(m["paired"]), "pulls": pulls}
    if defer_gaze:
        # В комнате свет и тело получают общую экспозицию до следующей тяги глаза.
        result["next_gaze"] = next_gaze
    else:
        next_gaze()
    return result


def receptors(rt, m):
    """Light and motion reach the field even between view recognitions."""
    bc = rt.substrate.belief_core
    if m.get("current") is not None:
        bc.retina(m["current"], rt._clock, rt._clock + rt._frame_dt)
    if m.get("contrast") is not None:
        bc.retina(m["contrast"], rt._clock, rt._clock + rt._frame_dt, spatial=True)


def memory(rt, m: dict, frame=None, law=None) -> None:
    """Память мига `m` под замком ядра: вид под глазом звучит вещам (`ThingFloor.moment`; держимые вещи едут
    с миром ходом стоячего поля, саккада мига начинает новый вход), потом раскладка — местам на своих часах
    (`PlaceFloor.moment`) — последней в среду входит самая крупная единица мига (место содержит вещь).
    Одновременно впекаем зрительный образ в обратную сетчатку V1 (`rt.imagery.imprint`)."""
    rt.thing.prepare(m["view"])                                        # проекторы строятся вне замка: под ним только читаются
    rt.place.prepare(m["layout"])
    with rt._core:
        bc = rt.substrate.belief_core
        receptors(rt, m)
        k_th = rt.thing.moment(m["view"], m["at"], m["saccade"], m["field"].shift_at)
        k_pl = rt.place.moment(m["layout"], rt.body.walked, m["surprise"])
        if frame is not None:
            import numpy as np
            from vision.optics import eye_cams, gaze_frac, optics_of
            optics = optics_of(law or {})
            planes = optics["planes"]
            rgb = np.asarray(frame)
            if not planes.startswith("RGB"):
                rgb = rgb[..., [planes.index(c) for c in "RGB"]]
            if k_th is not None and k_th in bc:
                # V1 берёт срез левого кадра тем же лучом, что и сетчатка.
                left = eye_cams(optics["toe_deg"])[0]
                ray = (m["at"][0] + .5 * m["sight"].verge, m["at"][1])
                cx, cy = gaze_frac(ray, rgb.shape, optics["fov_deg"], left)
                if 0 <= cx <= 1 and 0 <= cy <= 1:
                    # Тот же вход, что звучит в MA: за время фиксации фаза меняется при общей строке.
                    row = bc._row[k_th]
                    wave = bc.last_input(row)
                    rt.imagery.imprint(k_th, bc.Z[row] if wave is None else wave, rgb, cx_norm=cx, cy_norm=cy,
                                       view_mask=m["view_mask"], fov_deg=optics["fov_deg"])
            if k_pl is not None and k_pl in bc:
                rt.imagery.imprint(k_pl, bc.Z[bc._row[k_pl]], rgb, full_frame=True)
