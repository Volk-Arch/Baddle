"""Ночь — консолидация без языка: ночной спад долговременных ям и рёбер веры (Tononi SHY), спад гиппокампа и уха, сон
органов зрения. Зовут её давление сна и суточная фаза тела (`maybe_run`)."""
from __future__ import annotations

import math
from typing import Any

REM_TARGET_HOUR = 3.0            # середина сна
REM_TRIGGER_HOUR_WINDOW = 1.5    # ±ч вокруг цели


def in_night(timewaves: Any, target_hour: float = REM_TARGET_HOUR,
             window_hours: float = REM_TRIGGER_HOUR_WINDOW) -> bool:
    """Суточная фаза тела стоит в ночном окне."""
    hour = (float(timewaves.phases()[0]) / (2 * math.pi)) * 24.0
    delta = min(abs(hour - target_hour), abs(hour - target_hour + 24.0), abs(hour - target_hour - 24.0))
    return delta <= window_hours


def run_rem_cycle(substrate: Any, *, runtime: Any = None) -> dict:
    """Спад ям и рёбер веры → проигрыш индекса коре → спад гиппокампа → спад уха → сон органов зрения."""
    summary: dict = {}
    try:
        summary["belief"] = {"pruned": len(substrate.belief_core.rem_downscale())}
        if runtime is not None:
            summary["replay"] = runtime.thing.replay()      # индекс проигрывается коре — прежде, чем ночь его проредит
        summary["hippocampus"] = {"atrophied": substrate.hippocampus.rem_downscale()}   # не подкреплённое умирает той же ночью
        if runtime is not None:
            summary["hearing"] = {"atrophied": runtime.ear.hearing.rem_downscale()}   # экземпляры слов — тем же законом
            summary["wave_organs"] = runtime.sleep_wave_organs()
    except Exception as e:
        summary["error"] = str(e)
    return summary


def maybe_run(rt: Any, mass: float) -> bool:
    """Миг поля: ночь от давления сна ⊕ суточной фазы тела (двухпроцессная модель). В ночном окне — если с пробуждения
    что-то прибавилось, раз за ночь: пока фаза не вышла из окна, вторая ночь не приходит; масса, удвоившаяся с
    пробуждения, зовёт ночь в любой час. После ночи масса пробуждения = масса сейчас, давление — ноль. `mass` — масса всех
    хранилищ этого мига (`Runtime._mass`). ПОКА ТЕЛО ЖИВЁТ МИР, СНА НЕТ (переключатель сна и бодрствования — Saper, Scammell & Lu
    2005: бодрствование действия держит сон): мир с кадрами держит часы (`rt._drive_run`) — ночь ждёт его конца. → была ли ночь."""
    run = rt._drive_run
    if run is not None and run.running:
        return False
    night = in_night(rt.substrate.timewaves)
    if not night:
        rt._slept_tonight = False
    doubled = rt._sleep_pressure(mass) >= 1.0
    grown = mass > float(rt._mass_waking)
    if not (doubled or (grown and night and not rt._slept_tonight)):
        return False
    run_rem_cycle(rt.substrate, runtime=rt)
    rt._slept_tonight = night
    rt._mass_waking = rt._mass()
    return True
