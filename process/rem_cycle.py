"""НОЧЬ — консолидация без языка: реплей гиппокампа волной, фонемный реплей коры, ночной спад
долговременных ям веры (Tononi SHY), сон органов зрения, прунинг графа по своей медиане.
⊗ 09-12: эмоциональная помпа, творческие слияния и NREM-синтез (всё через LLM) сняты — надстройки."""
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


def run_rem_cycle(graph: Any, substrate: Any, state: Any, *, runtime: Any = None,
                  n_replays: int = 5, replay_ticks: int = 20, health_score: float = 1.0) -> dict:
    """Реплей волной → фонемный реплей → спад ям веры и резидент → сон органов зрения → прунинг."""
    summary: dict = {}
    try:
        from core.wave_replay import replay as wave_replay_fn
        summary["wave_replay"] = wave_replay_fn(
            state, substrate.phase_dynamics, substrate.phase_memory,
            n_replays=n_replays, replay_ticks=replay_ticks, couplings=substrate.couplings,
            health_score=health_score, graph=graph)
    except Exception as e:
        summary["wave_replay"] = {"error": str(e)}
    try:
        from adapters.phase_text_phonemic import PHONEMIC_DIM
        from core.wave_replay import replay_phonemic
        summary["phonemic_replay"] = replay_phonemic(
            substrate.cortical_resonator, substrate.phase_memory, phonemic_slots=(0, PHONEMIC_DIM),
            n_replays=n_replays, replay_ticks=replay_ticks)
    except Exception as e:
        summary["phonemic_replay"] = {"error": str(e)}
    try:
        bc = substrate.belief_core
        pruned = bc.rem_downscale()
        n_res = bc.consolidate_wave_resident()
        summary["belief_resident"] = {"resident": n_res, "pruned": len(pruned)}
        summary["hippocampus"] = {"atrophied": substrate.phase_memory.rem_downscale()}   # не подкреплённое умирает той же ночью
        if runtime is not None and hasattr(runtime, "sleep_wave_organs"):
            summary["wave_organs"] = runtime.sleep_wave_organs()
    except Exception as e:
        summary["belief_resident"] = {"error": str(e)}
    try:
        from process.pruning import consolidate_all
        summary["pruning"] = consolidate_all(graph)
    except Exception as e:
        summary["pruning"] = {"error": str(e)}
    return summary


def maybe_run(rt: Any) -> None:
    """Такт: раз в сутки, ночью."""
    if rt.loop.ts - rt._last_rem_run_ts < REM_COOLDOWN_HOURS * 3600.0:
        return
    if not should_run_rem(rt.substrate.timewaves, rt._last_rem_run_ts, rt.loop.ts):
        return
    rt._last_rem_summary = run_rem_cycle(rt.graph, rt.substrate, rt.loop.state, runtime=rt,
                                         health_score=rt._current_pattern_health())
    rt._last_rem_run_ts = rt.loop.ts
    import time as _t
    rt._last_rem_wall_ts = _t.time()
