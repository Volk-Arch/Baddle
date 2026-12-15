"""Счётчик проглоченного: `swallowed()` вместо `pass` в `except` пишет (файл, строка, тип), поток не меняя — не лог,
ничего не печатает; `report()` — какие сторожа срабатывают (несработавшие — к сносу)."""
from __future__ import annotations

import sys
from collections import defaultdict

_SEEN: "defaultdict[tuple[str, int, str], int]" = defaultdict(int)


def swallowed() -> None:
    try:
        exc = sys.exc_info()[0]
        name = exc.__name__ if exc is not None else "?"
        f = sys._getframe(1)
        _SEEN[(f.f_code.co_filename, f.f_lineno, name)] += 1
    except Exception:                      # noqa: BLE001 — прибор не смеет ронять предмет
        pass  # ⊙молчит: единственный законный `pass`


def report() -> "list[tuple[str, int, str, int]]":
    """→ [(файл, строка, тип, сколько)], частое первым."""
    return sorted(((f, ln, t, n) for (f, ln, t), n in _SEEN.items()), key=lambda r: -r[3])
