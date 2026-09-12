"""thought_walk_probe — ходит ли мысль сама (мышление по словам, 09-12): после чтения поле в холостом такте
шагает по «что за чем» от самого сильного держимого слова, шаг освежает окно, кора движется вместе с ним.
Бар назван до прогона:
  ⓐ ДЕРЖИТСЯ — через 100 холостых тактов окно не пусто (≥ 5 слов): мысль сама себя держит повтором;
  ⓑ ИДЁТ, А НЕ КРУТИТСЯ — за 300 тактов на ходу ≥ 20 разных слов (усталость узла выводит из петли);
  ⓒ КОРА ИДЁТ С НЕЙ — событий оседания (`settled`) за 300 тактов ≥ 1;
  ⓓ ГАСНЕТ, ГДЕ ПРОДОЛЖИТЬ НЕЧЕМ — свежее поле с одним прочитанным словом: шагов 0, окно пусто к 100-му такту.
Run:  python scripts/thought_walk_probe.py        (нужен piper)
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _idle(rt, n: int) -> tuple:
    bc = rt.substrate.belief_core
    trail, held_100 = [], None
    for i in range(n):
        rt.tick(1)
        top = bc.held_keys()[:1]
        if top and (not trail or trail[-1] != top[0]):
            trail.append(top[0])
        if i == 99:
            held_100 = len(bc.held_keys())
    return trail, held_100


def main() -> int:
    from process import piper_voice
    if not piper_voice.available():
        print("  [SKIP] рта нет — piper не установлен")
        return 1
    from api.runtime import Runtime
    from process.chat import read_into_field, word_of
    from scripts.theme_probe import PART2
    rt = Runtime(auto_load=False)
    rt.llm_gateway.config.api_url = ""                 # мысль здесь не озвучивается — судим ход, не рот
    for s in PART2:
        read_into_field(rt, s, "user_message")
    rt._emitted_events.clear()
    rt._thought_steps = 0
    trail, held_100 = _idle(rt, 300)
    settled = sum(1 for e in rt._emitted_events if e.get("kind") == "settled")
    distinct = len(set(trail))
    print(f"  ход: {' → '.join(word_of(k) for k in trail[:18])} …")
    print(f"  шагов {rt._thought_steps} · держится на 100-м такте {held_100} слов · разных слов {distinct} · оседаний {settled}")
    fails = []
    ok_a = (held_100 or 0) >= 5
    ok_b = distinct >= 20
    ok_c = settled >= 1
    print(f"  ⓐ держится ≥ 5: {'PASS' if ok_a else '**FAIL**'}   ⓑ разных ≥ 20: {'PASS' if ok_b else '**FAIL**'}   "
          f"ⓒ оседаний ≥ 1: {'PASS' if ok_c else '**FAIL**'}")
    if not ok_a:
        fails.append("ⓐ мысль не держит себя")
    if not ok_b:
        fails.append("ⓑ мысль крутится в петле")
    if not ok_c:
        fails.append("ⓒ кора не идёт с мыслью")

    rt2 = Runtime(auto_load=False)
    rt2.llm_gateway.config.api_url = ""
    read_into_field(rt2, "кот", "user_message")
    rt2._thought_steps = 0
    _trail2, held2 = _idle(rt2, 100)
    ok_d = rt2._thought_steps == 0 and (held2 or 0) == 0
    print(f"  ⓓ одно слово без продолжения: шагов {rt2._thought_steps}, окно на 100-м такте {held2}   {'PASS' if ok_d else '**FAIL**'}")
    if not ok_d:
        fails.append("ⓓ мысль не гаснет без продолжения")
    print("\n=== verdict ===")
    if fails:
        print("  **FAIL**")
        for f in fails:
            print(f"    ✗ {f}")
        return 1
    print("  PASS — мысль ходит сама по учёному порядку слов, держит себя, не крутится, кора идёт с ней, гаснет без продолжения.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
