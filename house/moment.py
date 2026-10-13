"""Миг глаза — одна строка дома: ожидание → своё движение головы → куда смотрит глаз → глаз ⊕ стоячее поле ⊕ путь тела одной
записью (`Vision.see`: и всё, что едет с миром) → память: вещь, потом место → что сделал акт → куда смотреть дальше. Каждый
орган — один свой миг; дом ставит их по порядку и ничего не считает сам."""
from __future__ import annotations


def eye_moment(rt, frame, frame_right=None, law=None, dt: float = 0.18) -> dict:
    """Миг глаза по кадру пары → след {thin, paired}. `law` — закон источника этого кадра (без него — прошлый)."""
    from vision.optics import optics_of
    ex = rt.gaze._expectation()                                        # до шага мира
    neck = (law or {}).get("neck")                                     # шея этого кадра, рад; у тела без шеи ключа нет
    own = rt.head.feel(rt.body, (law or {}).get("t"), neck)           # прежде, чем глаз двинется
    gaze, eye, saccade = rt.gaze.now(own)
    m = rt.vision.see(frame, frame_right, gaze, rt.body, own, eye, saccade, neck, optics_of(rt.law or {}))
    known = memory(rt, m, saccade)
    rt.acts.moment(m, law, float(dt))
    rt.gaze.attend(known, m["view"])                                   # файл вещи под глазом держит внимание
    rt.gaze.next(m, ex, own, dt)
    return {"thin": False, "paired": bool(m["paired"])}


def memory(rt, m: dict, saccade: bool) -> dict:
    """Память мига под замком ядра: вещь под глазом (`ThingFloor.moment`), потом место по карте головы (`PlaceFloor.moment`)
    — последней в окно входит самая крупная единица мига (место содержит вещь). → миг вещи {w, key, name, conf}."""
    rt.thing.prepare(m["view"])                                        # проектор строится вне замка: под ним только читается
    with rt._core:
        known = rt.thing.moment(m["view"], m["act"], m["reach"], saccade)
        rt.place.moment(rt.place.layout(m["head"]), m["walked"], m["event"], m["cut_since"])
    return known
