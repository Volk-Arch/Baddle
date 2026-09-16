"""belief_causal_probe — п.2 (Igor 2026-06-17), на СЛОВАХ (09-12): у слова есть причина (что перед
ним) и следствие (что за ним). Цепь дождь→мокро→сапоги→сухо ⊕ одинокое «кофе» — узлы общего ядра с
кодами от рта (piper через ухо), рёбра `W_asym` посажены как при чтении. `causal_completion` достраивает
обе стороны; где не может — пробел, зерно вопроса.
  · мокро  (середина) → cause=дождь, effect=сапоги — дополнено, вопроса нет.
  · дождь  (начало)   → cause=None («почему дождь?»), effect=мокро.
  · сухо   (конец)    → cause=сапоги, effect=None («а что после сухо?»).
  · кофе   (одиночка) → cause=None, effect=None — вопрос с обеих сторон.
Run:  python scripts/belief_causal_probe.py        (нужен piper)
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

CHAIN = ["дождь", "мокро", "сапоги", "сухо"]
LONE = "кофе"


def main() -> int:
    from process import piper_voice
    if not piper_voice.available():
        print("  [SKIP] рта нет — piper не установлен")
        return 1
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    bc = rt.substrate.belief_core
    ph = {w: rt.thing._word_phases(w) for w in CHAIN + [LONE]}
    if any(v is None for v in ph.values()):
        print("  [SKIP] рот не дал слова:", [w for w, v in ph.items() if v is None])
        return 1
    for w in CHAIN + [LONE]:
        bc.plant_node(f"слово:{w}", ph[w])
    for a, b in zip(CHAIN, CHAIN[1:]):
        bc.plant_edge(ph[a], ph[b], durable=(f"слово:{a}", f"слово:{b}"))      # как при чтении

    def question(comp):
        if comp["cause"] is None and comp["effect"] is None:
            return "❓ почему? и к чему? (оторвано)"
        if comp["cause"] is None:
            return "❓ почему?"
        if comp["effect"] is None:
            return "❓ к чему / что дальше?"
        return "— дополнено (причина и следствие есть)"

    print("\n  causal_completion по цепи слов (cause=назад, effect=вперёд):\n")
    print(f"   {'слово':>8} | {'cause':>14} {'effect':>14} | вопрос")
    expect = {"дождь": ("—", "мокро"), "мокро": ("дождь", "сапоги"), "сухо": ("сапоги", "—"), "кофе": ("—", "—")}
    ok = True
    for k in ("дождь", "мокро", "сухо", "кофе"):
        comp = bc.causal_completion(ph[k])
        cz = comp["cause"][0].split(":", 1)[1] if comp["cause"] else "—"
        ef = comp["effect"][0].split(":", 1)[1] if comp["effect"] else "—"
        good = (cz, ef) == expect[k]
        ok = ok and good
        print(f"   {k:>8} | {cz:>14} {ef:>14} | {question(comp)}   {'PASS' if good else '**FAIL**'}")
    print("\n=== verdict ===")
    print(f"   {'PASS' if ok else '**FAIL**'} — двустороннее достраивание по словам: где ребра нет, там вопрос.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
