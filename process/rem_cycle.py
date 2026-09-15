"""НОЧЬ — консолидация без языка: реплей гиппокампа волной, ночной спад долговременных ям и рёбер
веры (Tononi SHY), спад гиппокампа, сон органов зрения.
⊗ 09-12: эмоциональная помпа, творческие слияния и NREM-синтез (всё через LLM) сняты — надстройки;
прунинг графа ушёл вместе с графом — слова и их рёбра спускает та же ночь ядра."""
from __future__ import annotations

import math
from typing import Any

REM_COOLDOWN_HOURS = 24.0
REM_TARGET_HOUR = 3.0            # середина сна
REM_TRIGGER_HOUR_WINDOW = 1.5    # ±ч вокруг цели


def should_run_rem(timewaves: Any, last_run_ts: float, current_ts: float,
                   cooldown_hours: float = REM_COOLDOWN_HOURS, target_hour: float = REM_TARGET_HOUR,
                   window_hours: float = REM_TRIGGER_HOUR_WINDOW) -> bool:
    """Прошло больше суток с прошлого раза и циркадная фаза стоит в ночном окне."""
    if current_ts - last_run_ts < cooldown_hours * 3600.0:
        return False
    try:
        circ_phase = float(timewaves.phases()[0])
    except Exception:
        return False
    hour_of_day = (circ_phase / (2 * math.pi)) * 24.0
    delta = min(abs(hour_of_day - target_hour), abs(hour_of_day - target_hour + 24.0),
                abs(hour_of_day - target_hour - 24.0))
    return delta <= window_hours


def run_rem_cycle(substrate: Any, state: Any, *, runtime: Any = None,
                  n_replays: int = 5, replay_ticks: int = 20) -> dict:
    """Реплей волной → спад ям и рёбер веры, резидент → спад гиппокампа → сон органов зрения."""
    summary: dict = {}
    try:
        from core.wave_replay import replay as wave_replay_fn
        summary["wave_replay"] = wave_replay_fn(
            state, substrate.phase_dynamics, substrate.phase_memory,
            n_replays=n_replays, replay_ticks=replay_ticks,
            plasticity=min(1.0, float(state.chem[3]) / 0.5),     # ACh — гейт учёбы и ночью (⊗ 09-16: «здоровье» = собранность мысли)
            phase_dim=int(state.body.shape[0] + substrate.timewaves.phases().shape[0]))   # снимки самого наблюдателя
    except Exception as e:
        summary["wave_replay"] = {"error": str(e)}
    try:
        bc = substrate.belief_core
        pruned = bc.rem_downscale()
        summary["belief"] = {"pruned": len(pruned)}          # ⊗ 09-16: резидентов больше нет — база = связи и чанки
        summary["hippocampus"] = {"atrophied": substrate.phase_memory.rem_downscale()}   # не подкреплённое умирает той же ночью
        if runtime is not None:
            summary["hearing"] = {"atrophied": runtime.hearing.rem_downscale()}   # экземпляры слов — тем же законом
        if runtime is not None and hasattr(runtime, "sleep_wave_organs"):
            summary["wave_organs"] = runtime.sleep_wave_organs()
    except Exception as e:
        summary["error"] = str(e)
    return summary


def maybe_run(rt: Any, mass: float) -> bool:
    """Миг поля: ночь приходит от ДАВЛЕНИЯ СНА ⊕ ЧАСОВ (двухпроцессная модель, 09-16). В циркадном окне (раз в сутки) —
    если с пробуждения хоть что-то прибавилось; масса, удвоившаяся с пробуждения, зовёт ночь в любой час — поле забито,
    новое сливается со старым (Игорь). После ночи масса пробуждения = масса сейчас, давление — ноль. `mass` — масса всех
    хранилищ этого мига (`Runtime._mass`, считается раз на миг). → была ли ночь.
    ⊗ Прежде — только по часам: три ночи, кулдаун сутки, безразлично к тому, что накоплено."""
    doubled = rt._sleep_pressure(mass) >= 1.0
    grown = mass > float(rt._mass_waking)
    if not (doubled or (grown and should_run_rem(rt.substrate.timewaves, rt._last_rem_run_ts, rt.loop.ts))):
        return False
    run_rem_cycle(rt.substrate, rt.loop.state, runtime=rt)
    rt._last_rem_run_ts = rt.loop.ts
    rt._mass_waking = rt._mass()
    return True
