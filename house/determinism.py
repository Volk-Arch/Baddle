"""Воспроизводимый заезд (только харнесс — живьём шум настоящий): `pin` фиксирует недетерминизм вне субстрата. Точной
становится разница веток на одном шумовом потоке, а не оценка: один сид остаётся одним сидом."""
from __future__ import annotations

import os
from house.swallow import swallowed


def pin(seed: int | None = None) -> int:
    """→ применённый сид."""
    import numpy as np

    s = int(os.environ.get("DRIVE_RNG", 12345) if seed is None else seed)
    np.random.seed(s)
    os.environ["BADDLE_DAY_S"] = str(12 * 3600)          # суточная волна рождается по часу стены — объявлен полдень
    os.environ["BADDLE_VOICE_NOISE"] = "0"               # piper шумит на каждое слово — рот без шума
    try:
        import torch
        torch.manual_seed(s)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False          # иначе алгоритм свёртки выбирается по таймингам
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        swallowed()
    return s
