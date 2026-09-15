"""Счётчик проглоченного: `swallowed()` зовётся из `except` вместо `pass`.

Пишет (файл, строка, тип) каждого проглоченного исключения, не меняя поток; после любого прогона,
включая живой сервер, `report()` показывает, какие сторожа срабатывают (несработавшие — к сносу, у
сработавших тип сужается). Это не лог: ничего не печатает. Платится только на пути исключения.
"""
from __future__ import annotations

import sys
from collections import defaultdict

#: (файл, строка, тип) → сколько раз проглочено
_SEEN: "defaultdict[tuple[str, int, str], int]" = defaultdict(int)


def swallowed() -> None:
    """Записать, что и где проглочено. Поведение то же, что у `pass`: ни печати, ни исключения."""
    try:
        exc = sys.exc_info()[0]
        name = exc.__name__ if exc is not None else "?"
        f = sys._getframe(1)
        _SEEN[(f.f_code.co_filename, f.f_lineno, name)] += 1
    except Exception:                      # noqa: BLE001 — прибор не смеет ронять предмет
        pass  # ⊙молчит: единственный законный `pass`


def report(fatal_only: bool = False) -> "list[tuple[str, int, str, int]]":
    """→ [(файл, строка, тип, сколько раз)], самое частое первым.

    `fatal_only` оставляет типы, которые не бывают потоком управления: код не сошёлся сам с собой."""
    fatal = ("NameError", "UnboundLocalError", "AttributeError", "TypeError", "IndexError")
    rows = [(f, ln, t, n) for (f, ln, t), n in _SEEN.items()
            if not fatal_only or t in fatal]
    return sorted(rows, key=lambda r: -r[3])


def total() -> int:
    return sum(_SEEN.values())


def reset() -> None:
    _SEEN.clear()
