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


def eye_moment(rt, frame, frame_right, law: dict, dt: float) -> dict:
    """Миг глаза по кадру пары → след {paired, pulls}. `law` — закон источника этого кадра: часы, шея, тело в мире (кузов,
    оптика, отолиты), толчки и тяги; поза тела — на времени этого кадра (`Body.pose_at`)."""
    with rt._core:
        want = rt.place.next_layout()                                  # что ждёт место — до шага мира
    took = rt.body.take(law)                                           # одно чтение интегралов тела на шаг
    own = rt.head.feel(took, law, rt.body.flow)                        # своё движение головы — прежде, чем глаз двинется
    rt.path.face(own)                                                  # пространство тела поворачивается с головой
    gaze, eye, saccade = rt.gaze.now(own["turn"], own["flip"])
    arc = rt.acts.arc(rt.body.arc(MOMENT_S))                           # дуга, по которой тело идёт
    odo = rt.body.pose_at(own["when"])                                 # поза тела на времени кадра
    m = rt.vision.see(frame, frame_right, gaze, eye, saccade, own, law, rt.path.rider(rt.body.flow, arc, law, odo, gaze, own))
    rt.path.read(m, own, odo, law)                                     # что записал шаг: свидетели, горизонт, что стоит
    rt.body.see_pace(m["field"].travel, own["step_s"], law)            # свой ход поля держит уровень хода тела
    going = rt.acts.going(law, rt.body.flow)                           # темп своего акта; без отолитов тела нет — None
    rt.path.lie(arc, going, odo, law)                                  # путь по дуге, по которой тело идёт, ждёт исхода
    memory(rt, m)                                                      # вид под глазом — вещам, раскладка — местам
    pulls = rt.acts.moment(m, law, own["when"], float(dt), gaze)       # что сделал акт → тяги звеньев, что назвал закон
    with rt._core:
        template = rt.thing.template if rt.thing.minded() else None    # мысль вещи не держит — поле не смещено
    rt.gaze.next(m, rt.place.mismatch(m["head"], want), template, rt.path.reading, going,
                 rt.acts.wanted(m["sight"]), rt.acts.mine, own, dt)    # что держит мысль — шаблоном вида кандидатов
    return {"paired": bool(m["paired"]), "pulls": pulls}


def memory(rt, m: dict) -> None:
    """Память мига `m` под замком ядра: вид под глазом звучит вещам (`ThingFloor.moment`; держимые вещи едут
    с миром ходом стоячего поля, саккада мига начинает новый вход), потом раскладка — местам на своих часах
    (`PlaceFloor.moment`) — последней в среду входит самая крупная единица мига (место содержит вещь)."""
    rt.thing.prepare(m["view"])                                        # проекторы строятся вне замка: под ним только читаются
    rt.place.prepare(m["layout"])
    with rt._core:
        rt.thing.moment(m["view"], m["at"], m["saccade"], m["field"].shift_at)
        rt.place.moment(m["layout"], rt.body.walked, m["surprise"])
