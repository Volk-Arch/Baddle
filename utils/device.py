"""ГДЕ СЧИТАТЬ — cpu или cuda. Один ответ на весь дом.

⊗ Жил в `adapters/phase_visual`, то есть внутри ЗРИТЕЛЬНОГО органа, и его звали три модуля, из
которых к зрению относится один (`motion_field` · `video` · `voxel_field`). Выбор устройства — не
свойство глаза, а свойство машины; держать его в органе значило делать орган условием для чужой
арифметики. Дом старой сетчатки приговорён, а вопрос — нет, поэтому вопрос переезжает первым.
"""
from __future__ import annotations

import os


def resolve_device() -> str:
    """cpu | cuda. `BADDLE_VISION_DEVICE` перебивает; иначе — авто (cuda, если торч видит GPU).
    Просьба о cuda без GPU-торча тихо падает в cpu: код device-agnostic, и установка CUDA-сборки
    позже переносит счёт на карту без единой правки."""
    try:
        import torch
    except ImportError:
        return "cpu"
    want = os.environ.get("BADDLE_VISION_DEVICE", "").strip().lower()
    if want == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"
