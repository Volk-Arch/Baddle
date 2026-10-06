"""Ночь — консолидация без языка: спад ям и рёбер веры (Tononi SHY), гиппокампа и уха, сон органов зрения; зовут её
давление сна и суточная фаза тела (`maybe_run`)."""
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
    """Спад веры → индекс коре → спад гиппокампа → спад уха → сон органов зрения."""
    summary: dict = {}
    try:
        summary["belief"] = {"pruned": len(substrate.belief_core.rem_downscale())}
        if runtime is not None:
            summary["replay"] = runtime.thing.replay()      # до спада индекса
        summary["hippocampus"] = {"atrophied": substrate.hippocampus.rem_downscale()}
        if runtime is not None:
            summary["hearing"] = {"atrophied": runtime.ear.hearing.rem_downscale()}
            summary["wave_organs"] = runtime.sleep_wave_organs()
    except Exception as e:
        summary["error"] = str(e)
    return summary


def maybe_run(rt: Any, mass: float) -> bool:
    """Двухпроцессная модель: в ночном окне — раз за окно, если масса выросла с пробуждения; удвоенная — в любой час.
    `mass` — масса всех хранилищ мига (`Runtime._mass`); после ночи масса пробуждения = нынешняя, давление — ноль.
    Пока тело живёт мир (`rt._drive_run`), сна нет (Saper, Scammell & Lu 2005). → была ли ночь."""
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
