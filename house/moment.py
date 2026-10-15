"""Миги тела — строки дома. ТОНКИЙ ТАКТ: чем он прожит (`lived_moment`: отолиты — ощущение и боль снизу, исход такта — акту
и пути, ощущение — в среду), звенья (`motor_moment`: горизонт → дуга, по которой тело идёт → путь сейчас → тяги). МИГ ГЛАЗА
(`eye_moment`): ожидание сверху → голова чувствует свой ход, пространство тела поворачивается с ней → куда смотрит глаз → глаз
⊕ стоячее поле ⊕ клетки пути одной записью (`Vision.see`) → путь читает записанное по позе тела на времени кадра и ложится по
дуге → файлы вещей едут с миром → память: вещь, потом место → что сделал акт (тяги звеньев, что назвал закон) → куда смотреть
дальше. Каждый орган — один свой миг на своих входах; закон источника мига — его аргумент; дом ставит их по порядку и ничего
не считает сам."""
from __future__ import annotations

import numpy as np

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
    own = rt.head.feel(took, law)                                      # своё движение головы — прежде, чем глаз двинется
    rt.path.face(own)                                                  # пространство тела поворачивается с головой
    gaze, eye, saccade = rt.gaze.now(own["turn"], own["flip"])
    arc = rt.acts.arc(rt.body.arc(MOMENT_S))                           # дуга, по которой тело идёт
    odo = rt.body.pose_at(own["when"])                                 # поза тела на времени кадра
    m = rt.vision.see(frame, frame_right, gaze, eye, saccade, own, law, rt.path.rider(rt.body.flow, arc, law, odo, gaze, own))
    rt.body.see_pace(rt.path.read(m, own, odo, law))                   # что записал шаг: свидетели, горизонт, что стоит, свой ход
    going = rt.acts.going(law, rt.body.flow)                           # темп своего акта; без отолитов тела нет — None
    rt.path.lie(arc, going, odo, law)                                  # путь по дуге, по которой тело идёт, ждёт исхода
    rt.thing.carry(m["field"].shift_at, own["step_s"], rt.gaze.fixation)   # файлы вещей едут с миром, кроме следимого
    memory(rt, m, own["when"])                                         # файл вещи под глазом держит внимание
    pulls = rt.acts.moment(m, law, own["when"], float(dt), gaze)       # что сделал акт → тяги звеньев, что назвал закон
    rt.gaze.next(m, rt.place.mismatch(m["head"], want), _unminded, rt.path.reading, going, rt.acts.wanted(m["sight"]),
                 rt.acts.mine, own, dt)
    return {"paired": bool(m["paired"]), "pulls": pulls}


def _unminded(codes) -> np.ndarray:
    """Шаблон мысли для взгляда, пока у вещей нет своего (шов `template(коды) → усиления`): мысль не различает видов —
    всем кандидатам усиление 1."""
    return np.ones(len(codes))


def memory(rt, m: dict, when: float) -> "int | None":
    """Память мига `m` (час мира `when`) под замком ядра: вещь под глазом там, где тело (`ThingFloor.moment`: клетка места ⊕
    сцена; саккада мига — его шаг), потом место по раскладке и пройденному (`PlaceFloor.moment`) — последней в окно входит
    самая крупная единица мига (место содержит вещь). → файл вещи под глазом | None."""
    rt.thing.prepare(m["view"])                                        # проектор строится вне замка: под ним только читается
    with rt._core:
        w = rt.thing.moment(m["view"], m["at"], m["saccade"], rt.place.where(), rt.gaze.fixation)
        rt.place.moment(m["layout"], rt.body.walked, m["surprise"], when)
    return w
