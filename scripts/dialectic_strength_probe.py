"""Dialectic pole-strength probe — the substrate weighs an argument by its OWN
knowledge, not by the synthesis LLM's verdict.

smartdc runs thesis / antithesis / synthesis and folds them into the hypothesis
belief. The DIRECTION of that update used to come ONLY from where the synthesis
embedding leaned (`lean = sim(syn,thesis) − sim(syn,anti)`). Qwen frequently
returns a balanced «истина посередине» synthesis → lean≈0 → the belief never
moved, even when one pole clearly stood on firmer ground (Igor: «если антитезис
сильнее…»). The verdict was outsourced to one LLM reply.

Fix: DIRECTION comes from `_pole_strength` — how strongly each pole resonates
with the substrate's own belief-weighted memory (Σ sim×belief). The pole that
echoes confident knowledge is the stronger evidence; the hypothesis moves toward
it. The synthesis lean is only the COLD-MEMORY fallback (nothing resonant to
judge by → trust the deliberation).

Run from repo root:  python scripts/dialectic_strength_probe.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from api.runtime import Runtime
from process.thought_tools import _apply_dialectic_belief, _pole_strength


def _ok(cond: bool) -> str:
    return "PASS" if cond else "**FAIL**"


def _belief(node) -> float:
    t = float(node.alpha) + float(node.beta)
    return float(node.alpha) / t if t > 0 else 0.5


def main() -> None:
    rt = Runtime()
    g = rt.graph

    def add(text: str, conf: float = 0.5) -> int:
        return g.add_node(text, node_type="thought", confidence=conf)

    # ── Scenario 1: the substrate KNOWS coffee hurts its focus ──────────────
    # Belief-weighted memory all pointing AGAINST the hypothesis.
    mem = [
        add("От кофеина у меня учащается сердцебиение и накатывает тревога"),
        add("После кофеина концентрация падает, становится трудно сосредоточиться"),
        add("Кофеин делает меня нервным и рассеянным"),
    ]
    for mid in mem:
        g.bayes_update(mid, supports=True, strength=8.0)  # confident memory

    h_id = add("Кофеин всегда улучшает мою концентрацию", conf=0.5)
    thesis_id = add("Кофеин бодрит и помогает собраться")             # weak echo
    anti_id = add("Избыток кофеина вызывает тревожность и мешает концентрации")  # strong echo
    # The synthesis leans TOWARD the thesis (the LLM «sided with» the hypothesis):
    # the OLD lean-only path would push belief UP. The substrate's own knowledge
    # says the opposite — resonance must override the synthesis verdict.
    syn_id = add("Да, кофеин помогает собраться и повышает мою концентрацию")

    th = g.get_node(thesis_id)
    an = g.get_node(anti_id)
    excl = {h_id, thesis_id, anti_id, syn_id}
    t_strength = _pole_strength(g, th, excl)
    a_strength = _pole_strength(g, an, excl)

    belief_before = _belief(g.get_node(h_id))
    result = {
        "thesis_id": thesis_id, "antithesis_id": anti_id,
        "synthesis_id": syn_id, "leaning": "neutral",
        "lean": 0.0, "tension": 0.0, "resonance": 0.0,
    }
    _apply_dialectic_belief(g, h_id, result)
    belief_after = _belief(g.get_node(h_id))

    print("=== Scenario 1: memory says coffee HURTS focus, but synthesis sides FOR ===")
    print(f"  thesis ('бодрит') strength:      {t_strength:.4f}")
    print(f"  antithesis ('тревога') strength: {a_strength:.4f}")
    print(f"  synthesis lean (>0 = sides with thesis): {result['lean']:.4f}")
    print(f"  resonance differential (t−a):    {result['resonance']:.4f}")
    print(f"  belief: {belief_before:.3f} → {belief_after:.3f}  (leaning={result['leaning']})")

    a1 = a_strength > t_strength
    a2 = result["lean"] > 0.05                 # synthesis sided FOR → old path would lift belief
    a3 = belief_after < belief_before - 0.01   # knowledge overrode the synthesis: belief moved AGAINST
    a4 = result["leaning"] == "against"
    print(f"  A1 antithesis resonates stronger than thesis: {_ok(a1)}")
    print(f"  A2 synthesis sided FOR (old path: belief ↑):  {_ok(a2)}")
    print(f"  A3 knowledge overrode synthesis (belief ↓):   {_ok(a3)}")
    print(f"  A4 leaning = against:                          {_ok(a4)}")

    # ── Scenario 2: cold memory — nothing resonant → trust the synthesis ────
    g2 = Runtime().graph

    def add2(text: str, conf: float = 0.5) -> int:
        return g2.add_node(text, node_type="thought", confidence=conf)

    h2 = add2("Мицелий грибов передаёт сигналы между деревьями", conf=0.5)
    th2 = add2("Сети грибницы переносят химические сигналы между растениями")  # ~ synthesis
    an2 = add2("Деревья никак не связаны под землёй")
    syn2 = add2("Грибница действительно передаёт сигналы между деревьями")     # leans to thesis

    belief2_before = _belief(g2.get_node(h2))
    result2 = {
        "thesis_id": th2, "antithesis_id": an2,
        "synthesis_id": syn2, "leaning": "neutral",
        "lean": 0.0, "tension": 0.0, "resonance": 0.0,
    }
    _apply_dialectic_belief(g2, h2, result2)
    belief2_after = _belief(g2.get_node(h2))

    print("\n=== Scenario 2: cold memory — fall back to synthesis lean ===")
    print(f"  resonance differential (≈0):     {result2['resonance']:.4f}")
    print(f"  synthesis lean (toward thesis):  {result2['lean']:.4f}")
    print(f"  belief: {belief2_before:.3f} → {belief2_after:.3f}  (leaning={result2['leaning']})")
    b1 = abs(result2["resonance"]) <= _POLE_FLOOR_CHECK
    b2 = belief2_after > belief2_before - 0.0001  # at least did not move against; lean (if any) lifts it
    print(f"  B1 no resonant prior (resonance ≈ 0):          {_ok(b1)}")
    print(f"  B2 cold path didn't move against the hypothesis:{_ok(b2)}")

    checks = [a1, a2, a3, a4, b1, b2]
    npass = sum(bool(x) for x in checks)
    print(f"\n=== {npass}/{len(checks)} checks passed ===")
    sys.exit(0 if npass == len(checks) else 1)


# Floor the probe reads back from the module so it tracks the real threshold.
from process.thought_tools import _POLE_RESONANCE_FLOOR as _POLE_FLOOR_CHECK


if __name__ == "__main__":
    main()
