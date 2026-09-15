"""Где считать — cpu или cuda; один ответ на весь дом (свойство машины, а не органа)."""
from __future__ import annotations

import os


def resolve_device() -> str:
    """cpu | cuda. `BADDLE_VISION_DEVICE=cpu` заставляет cpu; иначе cuda, если торч видит GPU. Без торча — cpu."""
    try:
        import torch
    except ImportError:
        return "cpu"
    want = os.environ.get("BADDLE_VISION_DEVICE", "").strip().lower()
    if want == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"
