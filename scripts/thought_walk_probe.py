"""thought_walk_probe — ходит ли мысль сама (мышление по словам, 09-12): после чтения поле в холостом такте
шагает по «что за чем» от самого сильного держимого слова, шаг освежает окно, и на тупике мысль оседает.

⊗ ПЕРЕ-РЕГИСТРАЦИЯ 09-13 вечер (роадмап 38): прежние 300 шагов и 48 разных слов за 300 тактов были ХОДОМ ПО ХАБАМ —
направленное чтение вело от любого слова к «и» · «не» · «у», и оттуда куда угодно; так «мысль» ходила по всему словарю.
С информацией ребра вместо его веса (специфичность) от слова ведут только ЕГО преемники, конец предложения — тупик,
и в двенадцати репликах мысль честно выдыхается на второй (`день ↔ парке`). Мысль, которой есть где ходить, живёт в
корпусе, где слова повторяются в РАЗНЫХ предложениях и цепи сцепляются: тот же корпус, что у царь-прогона — мир Меори
⊕ реплики разговора. Бар назван до прогона:
  ⓐ ЖИВА — за 300 холостых тактов ≥ 20 шагов: корпус мысль проходит один раз и гаснет (усталость), и откуда она
     стартует, решает последнее прочитанное — снимок окна на одном такте был одной выборкой (прогоны: 90 · 55 · 26 · 15
     шагов при старте из реплик разговора, чьи цепи коротки и оторваны); мир читается последним, сиды прижаты;
  ⓑ ИДЁТ, А НЕ КРУТИТСЯ — за 300 тактов на ходу ≥ 12 разных слов (усталость узла ⊕ перескок в тупике выводят из петли);
  ⓑ′ НЕ ПО ХАБАМ — доля служебных слов среди слов хода не выше 1.5× их доли среди слов корпуса (истина пробы —
     стоп-список; у органа списка нет). Ход по «что за чем» проходит через «на» и «её» там, где проходит предложение,
     — болезнь хаба была в том, что хаб оказывался ЦЕЛЬЮ всякого чтения (старый ход оседал на «я · что · тем»);
  ⓒ ОСЕДАЕТ — событий оседания (`settled`) за 300 тактов ≥ 1: мысль шла и встала, и поле объявило итог
     (⊗ 09-15: оседание читалось по скорости коры, теперь — по ходу самой мысли);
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

import numpy as np  # noqa: E402


def _idle(rt, n: int) -> tuple:
    bc = rt.substrate.belief_core
    trail, held_100 = [], None
    for i in range(n):
        rt.tick(1)
        top = bc.held_keys()[:1]
        if top and (not trail or trail[-1] != top[0]):
            trail.append(top[0])
        if i == 29:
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
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    from utils.determinism import pin
    pin()
    rt = Runtime(auto_load=False)
    rt.llm_gateway.config.api_url = ""                 # мысль здесь не озвучивается — судим ход, не рот
    for s in PART2:                                    # разговор — раньше, мир — последним: мысль стартует из держимого,
        read_into_field(rt, s, "user_message")        #   а держится последнее прочитанное, и у мира цепи сцеплены
    with open(os.path.join(root, "docs", "etalon", "world_meori.md"), encoding="utf-8") as f:
        rt.ingest_book(f.read(), source="etalon:meori", max_sentences=200)
    bc = rt.substrate.belief_core
    rt._emitted_events.clear()
    rt._thought_steps = 0
    trail, held_100 = _idle(rt, 300)
    settled = sum(1 for e in rt._emitted_events if e.get("kind") == "settled")
    words = [k for k in dict.fromkeys(trail) if str(k).startswith("слово:")]
    distinct = len(words)
    STOP = {"и", "в", "не", "я", "на", "у", "а", "что", "это", "как", "с", "по", "о", "но", "же", "то", "ли", "бы",
            "он", "она", "они", "мы", "ты", "вы", "его", "её", "их", "за", "из", "от", "до", "для", "при", "без",
            "под", "над", "тем", "чем", "там", "тут", "же", "да", "нет", "ни", "так", "уже", "ещё", "или"}
    hubs = [word_of(k) for k in words if word_of(k) in STOP]
    with open(os.path.join(root, "docs", "etalon", "world_meori.md"), encoding="utf-8") as f:
        corpus = [w for _s, ws in rt.hearing.read(f.read())[0] for w in ws] + [w for s in PART2 for _t, ws in rt.hearing.read(s)[0] for w in ws]
    corpus_share = sum(1 for w in corpus if w in STOP) / max(1, len(corpus))
    trail_share = len(hubs) / max(1, distinct)
    print(f"  ход: {' → '.join(word_of(k) for k in trail[:18])} …")
    print(f"  шагов {rt._thought_steps} · держится на 30-м такте {held_100} слов · разных слов {distinct} · оседаний {settled}"
          f" · служебных в ходе {len(hubs)}/{distinct} ({trail_share:.2f} против {corpus_share:.2f} в корпусе) {hubs[:5]}")
    fails = []
    ok_a = rt._thought_steps >= 20
    ok_b = distinct >= 12
    ok_b2 = trail_share <= 1.5 * corpus_share
    ok_c = settled >= 1
    print(f"  ⓐ жива (≥ 20 шагов): {'PASS' if ok_a else '**FAIL**'}   ⓑ разных ≥ 12: {'PASS' if ok_b else '**FAIL**'}   "
          f"ⓑ′ не по хабам (≤ 1.5× доли корпуса): {'PASS' if ok_b2 else '**FAIL**'}   ⓒ оседаний ≥ 1: {'PASS' if ok_c else '**FAIL**'}")
    if not ok_a:
        fails.append("ⓐ мысль не идёт")
    if not ok_b:
        fails.append("ⓑ мысль крутится в петле")
    if not ok_b2:
        fails.append("ⓑ′ мысль ходит по хабам")
    if not ok_c:
        fails.append("ⓒ мысль не оседает")

    rt2 = Runtime(auto_load=False)
    rt2.llm_gateway.config.api_url = ""
    read_into_field(rt2, "кот", "user_message")
    rt2._thought_steps = 0
    _trail2, held2 = _idle(rt2, 100)
    held2 = len(rt2.substrate.belief_core.held_keys())   # к 100-му такту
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
    print("  PASS — мысль ходит сама по учёному порядку слов, держит себя, не крутится и не ходит по хабам, оседает, "
          "гаснет без продолжения.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
