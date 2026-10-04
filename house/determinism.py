"""Воспроизводимый заезд для проб-гейтов: `pin` фиксирует оба источника недетерминизма вне субстрата —
глобальный `np.random` (шум руля и газа в `_motor_emit`) и cuDNN, который выбирает алгоритм свёртки по
таймингам и потому расходится между процессами. Точной становится разница между ветками на одном шумовом
потоке, а не оценка: один сид остаётся одним сидом. Только для харнесса — в живом субстрате шум настоящий.
"""
from __future__ import annotations

import os
from house.swallow import swallowed


def pin(seed: int | None = None) -> int:
    """Пришпилить всё, что делает заезд невоспроизводимым. Возвращает применённый сид."""
    import numpy as np

    s = int(os.environ.get("DRIVE_RNG", 12345) if seed is None else seed)
    np.random.seed(s)
    # третий источник вне субстрата — часы стены: суточная волна тела рождается по часу стены (`TimeWaves`), и два прогона
    #   судьи в разное время дня расходились мыслью; у пришпиленного заезда время дня объявлено — полдень
    os.environ["BADDLE_DAY_S"] = str(12 * 3600)
    # четвёртый — рот: piper тянет шум на каждое слово, и слово учителя звучало всякий раз иначе — судья называния расходился
    #   прогон от прогона; у пришпиленного заезда рот говорит без шума
    os.environ["BADDLE_VOICE_NOISE"] = "0"
    try:
        import torch
        torch.manual_seed(s)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False          # иначе алгоритм выбирается по таймингам
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        swallowed()                                            # CPU-сборка или torch нет — numpy уже пришпилен
    return s
