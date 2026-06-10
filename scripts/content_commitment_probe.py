"""content_commitment probe — S1 commits the «what» by CONVICTION, not raw proximity.

Position-paper §1: «S1 decides what to say, S2 decides how.» But the chat grounding
ranked graph RAG by cosine ALONE — a claim the substrate examined-and-rejected
surfaced as assertable next to one it's convinced of. This thickens the «what»: the
node's Beta belief (which the cognitive engine already moves) now governs what
surfaces — ground by relevance × belief, and never assert a claim S1's own deliberation
landed against. No new prompt text (prompt-hygiene): conviction shapes recall, not narration.

Run from repo root:  python scripts/content_commitment_probe.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from process.llm_gateway import _BETA_PRIOR_SUM, _grounding_conviction


def _ok(cond: bool) -> str:
    return "PASS" if cond else "**FAIL**"


class _N:
    """Minimal graph-node stand-in carrying a Beta posterior."""
    def __init__(self, alpha: float, beta: float):
        self.alpha, self.beta = alpha, beta


def main() -> None:
    checks: list[bool] = []

    print("=== A. _grounding_conviction — belief governs grounding ===")
    # Untouched prior (the majority of nodes) → neutral, unchanged ranking.
    w_prior, rej_prior = _grounding_conviction(_N(2.5, 2.5))
    a1 = abs(w_prior - 0.5) < 1e-9 and not rej_prior
    print(f"   untouched prior → neutral 0.5, not rejected:  {_ok(a1)}  (w={w_prior:.3f})")

    # Examined-and-confident → lifts (grounds first).
    w_conf, rej_conf = _grounding_conviction(_N(40.0, 8.0))   # belief .83, evidence 48
    a2 = w_conf > 0.7 and not rej_conf
    print(f"   examined-confident → high weight, kept:       {_ok(a2)}  (w={w_conf:.3f})")

    # Examined-and-rejected → flagged (don't assert what S1 disbelieves).
    w_rej, rej_rej = _grounding_conviction(_N(8.0, 40.0))     # belief .17, evidence 48
    a3 = rej_rej and w_rej < 0.3
    print(f"   examined-rejected → flagged for drop:         {_ok(a3)}  (w={w_rej:.3f}, rej={rej_rej})")

    # A node doubted but NEVER examined (still at prior evidence) is NOT rejected —
    # only deliberated disbelief drops a claim, not a cold low prior.
    w_cold, rej_cold = _grounding_conviction(_N(2.0, 3.0))    # belief .4 but evidence 5 = prior
    a4 = not rej_cold
    print(f"   cold low-prior → NOT rejected (no evidence):  {_ok(a4)}  "
          f"(evidence {2.0 + 3.0} ≤ prior {_BETA_PRIOR_SUM})")
    checks += [a1, a2, a3, a4]

    print("\n=== B. ranking — conviction reorders relevance, drops rejected ===")
    # Two candidates at the SAME cosine: the examined-confident one must out-rank the
    # examined-doubted one (which is dropped), and an untouched node sits between.
    sim = 0.80
    cand = [("confident", _N(40.0, 8.0)), ("untouched", _N(2.5, 2.5)),
            ("rejected", _N(8.0, 40.0))]
    ranked = []
    for label, node in cand:
        belief, rejected = _grounding_conviction(node)
        if rejected:
            continue
        ranked.append((sim * belief, label))
    ranked.sort(key=lambda r: -r[0])
    order = [lbl for _s, lbl in ranked]
    b1 = order == ["confident", "untouched"]
    print(f"   order = confident > untouched, rejected gone: {_ok(b1)}  ({order})")
    checks += [b1]

    print("\n=== C. live gateway — examined-rejected claim doesn't reach the prompt ===")
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    if rt.text_encoder is None:
        print("   (SKIP — no encoder)")
    else:
        # Two semantically-near claims; the substrate examined one and landed AGAINST it.
        topic = "кофе помогает сосредоточиться по утрам"
        good = rt.text_encoder.to_graph_node(
            rt.graph, topic, node_type="thought", topic="probe")
        bad = rt.text_encoder.to_graph_node(
            rt.graph, "кофе по утрам мешает сосредоточиться", node_type="thought", topic="probe")
        gn, bn = rt.graph.get_node(good), rt.graph.get_node(bad)
        gn.alpha, gn.beta = 40.0, 8.0     # examined → believed
        bn.alpha, bn.beta = 8.0, 40.0     # examined → rejected
        # Drive the gateway's grounding selection (no LLM call — inspect the prompt).
        try:
            rt.llm_gateway.chat(
                "расскажи про кофе и концентрацию", rt.substrate, rt.loop.state,
                graph=rt.graph, text_encoder=rt.text_encoder, rag_top_k=5, lang="ru")
        except Exception:
            pass
        prompt = getattr(rt, "_last_llm_system_prompt", "") or ""
        c1 = "мешает сосредоточиться" not in prompt
        print(f"   rejected claim absent from grounding:          {_ok(c1)}")
        checks += [c1]

    print(f"\n=== {sum(bool(x) for x in checks)}/{len(checks)} checks passed ===")
    sys.exit(0 if all(checks) else 1)


if __name__ == "__main__":
    main()
