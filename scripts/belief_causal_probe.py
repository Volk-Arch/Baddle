"""belief_causal_probe — п.2 (Igor 2026-06-17): a statement should have a CAUSE (почему) and an EFFECT
(что дальше). The substrate walks the causal wave around it and tries to COMPLETE both sides; where it
CAN'T complete, that's the seed of a question. belief_core.causal_completion predicts cause (backward
along learned edges) + effect (forward); a None side = a gap → a typed question.

On the chain дождь→мокро→сапоги→сухо + a lone distractor (no edges), expect:
  · мокро  (middle) → cause=дождь, effect=сапоги — BOTH complete, no question.
  · дождь  (start)  → cause=None («почему дождь?»), effect=мокро.
  · сухо   (end)    → cause=сапоги, effect=None («а что после сухо?»).
  · кофе   (lone)   → cause=None, effect=None — fully ungrounded, a question on both sides.

Run:  BADDLE_TEXT_ENCODER=api python scripts/belief_causal_probe.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("BADDLE_TEXT_ENCODER", "api")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import faulthandler
faulthandler.dump_traceback_later(300, exit=True)

import numpy as np

CHAIN = [
    ("дождь", "на улице начался сильный дождь"),
    ("мокро", "из-за дождя земля стала совсем мокрой"),
    ("сапоги", "поэтому я надел резиновые сапоги"),
    ("сухо", "благодаря сапогам ноги остались сухими"),
]
LONE = ("кофе", "я люблю пить крепкий кофе по утрам")


def main() -> None:
    from api.runtime import Runtime
    from core.belief_core import BeliefCore

    rt = Runtime(auto_load=False)
    enc = rt.text_encoder
    emb = {k: np.asarray(enc.encode(t), dtype=float) for k, t in CHAIN + [LONE]}

    bc = BeliefCore(n_units=256, gain=0.1)
    for k, _ in CHAIN:
        bc.plant_belief(k, emb[k])
    bc.plant_belief(LONE[0], emb[LONE[0]])                     # lone node, no causal edges
    for (a, _), (b, _) in zip(CHAIN, CHAIN[1:]):
        bc.plant_relation(emb[a], emb[b])                      # дождь→мокро→сапоги→сухо

    def question(comp):
        if comp["cause"] is None and comp["effect"] is None:
            return "❓ почему? и к чему? (оторвано)"
        if comp["cause"] is None:
            return "❓ почему?"
        if comp["effect"] is None:
            return "❓ к чему / что дальше?"
        return "— дополнено (причина и следствие есть)"

    print(f"\n  causal_completion on the chain (cause=backward, effect=forward):\n")
    print(f"   {'statement':>8} | {'cause':>8} {'effect':>8} | question")
    expect = {"дождь": "❓ почему?", "мокро": "—", "сухо": "❓ к чему", "кофе": "❓ почему? и к чему"}
    ok = True
    for k in ("дождь", "мокро", "сухо", "кофе"):
        comp = bc.causal_completion_embed(emb[k])
        cz = comp["cause"][0] if comp["cause"] else "—"
        ef = comp["effect"][0] if comp["effect"] else "—"
        q = question(comp)
        print(f"   {k:>8} | {str(cz):>8} {str(ef):>8} | {q}")
        ok = ok and (expect[k].split()[0] in q or (expect[k] == "—" and "дополнено" in q))

    print("\n=== verdict ===")
    print(f"   bidirectional completion {'OK' if ok else 'CHECK'}: a statement with both a learned cause")
    print("   and effect is complete (no question); a gap on either side raises the typed question —")
    print("   «иду по волне причин-следствий, не могу дополнить → спрашиваю».")


if __name__ == "__main__":
    main()
