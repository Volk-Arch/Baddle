"""Миги тела — строки дома. ТОНКИЙ ТАКТ: чем он прожит (`lived_moment`: отолиты — ощущение и боль снизу, исход такта — акту
и пути, ощущение — в среду), звенья (`motor_moment`: горизонт → дуга, по которой тело идёт → путь сейчас → тяги). МИГ ГЛАЗА (`eye_moment`):
ожидание сверху → голова чувствует свой ход, пространство тела поворачивается с ней → куда смотрит глаз → глаз ⊕ стоячее поле
⊕ клетки пути одной записью (`Vision.see`) → путь читает записанное и ложится по дуге → тело шагает путём → файлы вещей едут с
миром → память: вещь, потом место → что сделал акт → куда смотреть дальше. Каждый орган — один
свой миг на своих входах; дом ставит их по порядку и ничего не считает сам."""
from __future__ import annotations

from body.self_motion import lives
from house.laws import MOMENT_S


def lived_moment(rt, law, dt: float, touch: bool) -> None:
    """Чем тонкий такт прожит — до каналов этого такта: отолиты (`Vestibular.moment` на часах тела) — ощущение и боль снизу;
    исход такта — касание или боль снизу — один, и дом отдаёт его каждому, кто им учится (аверсивный исход идёт к
    обучающемуся, Han et al. 2015; ошибка складывается внутри `Meaning`): акт своим ходом (`Acts.live`), путь — исходом акта
    (`Cone.outcome`); ощущение — волной в среду (`Runtime.feel`). Без отолитов телом не живёт."""
    if not lives(law):
        return
    odo = rt.body.odometry()                                           # тело одним чтением: часы — до каналов этого такта
    felt, below = rt.vestibular.moment(law, odo[3])
    hurt = bool(touch) or below
    still = rt.acts.live(law, float(dt), hurt, rt.path.reading, rt.body.flow, odo[3])
    rt.path.outcome(hurt, below, still, odo, law)
    rt.feel(felt, dt)


def motor_moment(rt, law, dt: float) -> dict:
    """Звенья тонкого такта за шаг `dt` → {steer, throttle, neck}: горизонт пути → дуга, по которой тело идёт (`Acts.arc`) → путь сейчас
    по ней (`Cone.thin`; и с закрытыми глазами) → тяги звеньев к цели цепи (`Acts.motor`)."""
    hor = rt.path.horizon()
    reading = rt.path.thin(rt.acts.arc(rt.body.arc(MOMENT_S), hor), rt.body.odometry(), rt.law)
    return rt.acts.motor(law, dt, reading, hor, rt.gaze.eye, rt.gaze.held, rt.body.flow)


def eye_moment(rt, frame, frame_right=None, law=None, dt: float = 0.18) -> dict:
    """Миг глаза по кадру пары → след {paired}. `law` — закон источника этого кадра: часы, шея, толчки и тяги; тело в мире
    (кузов, оптика, отолиты) — последний прожитый (`rt.law`)."""
    with rt._core:
        want, minded = rt.place.next_layout(), rt.thing.minded()      # что ждёт место, что держит мысль — до шага мира
    took = rt.body.take(law)                                           # одно чтение интегралов тела на шаг
    own = rt.head.feel(took, law)                                      # своё движение головы — прежде, чем глаз двинется
    rt.path.face(own)                                                  # пространство тела поворачивается с головой
    gaze, eye, saccade = rt.gaze.now(own["turn"], own["flip"])
    src, felt = rt.law, rt.body.arc(MOMENT_S)
    m = rt.vision.see(frame, frame_right, gaze, eye, saccade, own, src,
                      rt.path.rider(rt.body.flow, rt.acts.arc(felt, rt.path.horizon()), src))
    odo = rt.body.odometry()                                           # поза до шага пути
    rt.path.read(m["cells"], own["step_s"], m["field"], odo, src, m["sight"])   # что записал шаг: свидетели, горизонт, что стоит
    rt.path.lie(rt.acts.arc(felt, rt.path.horizon()), odo, src)        # путь по дуге, по которой тело идёт, ждёт исхода
    rt.body.advance(took)                                              # шаг пути — раз на миг глаза
    rt.thing.carry(m["field"].shift_at, own["step_s"], rt.gaze.fixation)   # файлы вещей едут с миром, кроме следимого
    memory(rt, m, saccade)                                             # файл вещи под глазом держит внимание
    rt.acts.moment(m, law, own["when"], float(dt))
    rt.gaze.next(m, rt.place.mismatch(m["head"], want), rt.thing.where(minded), rt.path.reading,
                 rt.acts.going(src, rt.body.flow), rt.acts.wanted(m["sight"]), own, dt)
    trace = {"paired": bool(m["paired"])}
    if law is not None and ("act" in law or "pull" in law):         # звенья, что назвал закон, — тяги наружу дверью
        trace["pulls"] = rt.acts.pulls([*(law["act"] if "act" in law else ()), *(law["pull"] if "pull" in law else ())],
                                       rt.gaze.eye)
    return trace


def memory(rt, m: dict, saccade: bool) -> "int | None":
    """Память мига под замком ядра: вещь под глазом в месте, где тело (`ThingFloor.moment`), потом место по раскладке и
    пройденному (`PlaceFloor.moment`; план мысли — читать сперва его, если потерян) — последней в окно входит самая крупная
    единица мига (место содержит вещь). → файл вещи под глазом | None."""
    rt.thing.prepare(m["view"])                                        # проектор строится вне замка: под ним только читается
    with rt._core:
        w = rt.thing.moment(m["view"], m["at"], saccade, rt.place.here(), rt.gaze.fixation)
        rt.place.moment(m["layout"], rt.body.walked, m["event"], rt.thought.plan)
    return w
