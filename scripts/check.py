"""РАЗОВАЯ ПРОВЕРКА СОСТОЯНИЯ — один запуск, много пунктов, одна таблица; код выхода — число непрошедших баров.

Секции (`scripts/checks/`): organism — рождение, мысль, имя от мира, связка туда и обратно, слух через рестарт ·
determinism — запись дважды в двух процессах с разным хэш-сидом даёт тождество · thought — среда (держимое во времени,
тишина, ёмкость, время не режется), ход мысли, тема, причина и следствие слова, мысль при пустом зрении · ear — слух от рта:
волны слов, время их звука, словоформы · static — проводка, сигнатуры вызовов, мёртвые имена, пробы на снесённом · tracts —
организм во всех трактах разом: проглоченное, умолчания, достигнутые строки.
names — вещи и места в волнах без симулятора: куда скатывается встреча, называет ли рот своё (роадмап V · 10) ·
converge — сходится ли знание: шесть кругов мира имён с ночами, три особи — строение, согласие, ошибки по кругам ·
medium — среда как физическая система: ветвление зажиганий, отклик на слово, ёмкость и мир имён при n 256 · 1024.

usage: python scripts/check.py [секция …]      (без аргументов — все; рот piper нужен thought и ear)
"""
from __future__ import annotations

import importlib
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from checks import setup_path, table  # noqa: E402

SECTIONS = ("organism", "determinism", "thought", "names", "converge", "medium", "vision", "ear", "static", "tracts")


def main() -> int:
    setup_path()
    os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
    want = [a for a in sys.argv[1:] if not a.startswith("-")] or list(SECTIONS)
    bad, t0 = 0, time.time()
    for name in want:
        if name not in SECTIONS:
            print(f"нет секции «{name}»: {', '.join(SECTIONS)}")
            return 2
        mod = importlib.import_module(f"checks.{name}")
        t1 = time.time()
        bars = mod.run({})
        bad += table(f"{name} · {time.time() - t1:.0f} с", bars)
    print(f"\n{'ВСЁ ПРОШЛО' if not bad else f'НЕ ПРОШЛО: {bad}'} · {time.time() - t0:.0f} с")
    return bad


if __name__ == "__main__":
    sys.exit(main())
