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


def report(fatal_only: bool = False) -> "list[tuple[str, int, str, int]]":
    """→ [(файл, строка, тип, сколько)], частое первым; `fatal_only` — типы, не бывающие потоком управления."""
    fatal = ("NameError", "UnboundLocalError", "AttributeError", "TypeError", "IndexError")
    rows = [(f, ln, t, n) for (f, ln, t), n in _SEEN.items()
            if not fatal_only or t in fatal]
    return sorted(rows, key=lambda r: -r[3])


def total() -> int:
    return sum(_SEEN.values())
