"""Open-question probe — does a GAP surface from the WAVE (not the LLM)?

#1 core (docs/how-baddle-works.md §3b — причинность/вопрос). Proves the mechanism before wiring gap-detection
into chat or LLM verbalization: an unresolved gap stored as an `open_question` open loop
(1) auto-embeds, (2) RESONATES back when the topic returns (semantic recall — «всплыло»),
(3) carries the Zeigarnik charge (max Beta variance, pulling scout's seed), and (4)
DISCHARGES when answered. No LLM composes the question — it surfaces by the substrate's
own resonance + open-loop dynamics.

Run:  python scripts/open_question_probe.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("BADDLE_TEXT_ENCODER", "char")   # offline embedder, no LM Studio

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def _ok(c):
    return "PASS" if c else "**FAIL**"


def main() -> None:
    from api.runtime import Runtime
    from process.open_question import note_gap, open_questions, close_question
    from process.scout import _node_uncertainty

    rt = Runtime(auto_load=False)
    # A little ordinary memory so retrieval has a baseline to rank against.
    for t in ["сегодня хорошая погода", "я люблю кофе по утрам", "вчера читал книгу"]:
        rt.graph.add_node(t, node_type="user_message", topic="chat")

    print("=== 1. gap → open_question open loop (Zeigarnik α=β=1) ===")
    qid = note_gap(rt, "пользователь включил запись разговора", valence=-0.3)
    node = rt.graph.get_node(qid)
    print(f"   created: {_ok(node is not None)}   "
          f"α/β = {node.alpha}/{node.beta}  type={node.type}  status={node.extras.get('status')}")

    print("\n=== 2. auto-embedded → lives in the resonance space ===")
    emb_ok = getattr(node, "embedding", None) is not None
    print(f"   embedded on creation: {_ok(emb_ok)}")

    print("\n=== 3. SURFACES by resonance — a related topic re-floats the gap (no LLM) ===")
    probe_emb = rt.text_encoder.encode("зачем ты записываешь наш разговор")
    hits = rt.graph.retrieve_similar(probe_emb, top_k=5, min_similarity=0.0)
    rank = next((i for i, (nid, _s) in enumerate(hits) if nid == qid), None)
    top_sim = next((s for nid, s in hits if nid == qid), 0.0)
    print(f"   related query → open_question rank {rank} of {len(hits)}  sim={top_sim:.3f}  "
          f"{_ok(rank == 0)}  (the gap resurfaces on its topic)")
    # Contrast: an unrelated topic should NOT float it to the top.
    far = rt.graph.retrieve_similar(rt.text_encoder.encode("кофе утром погода"),
                                    top_k=5, min_similarity=0.0)
    far_rank = next((i for i, (nid, _s) in enumerate(far) if nid == qid), None)
    print(f"   unrelated query → open_question rank {far_rank}  "
          f"{_ok(far_rank is None or far_rank > 0)}  (doesn't surface off-topic)")

    print("\n=== 4. Zeigarnik charge — high uncertainty PULLS, answer DISCHARGES ===")
    u_open = _node_uncertainty(node)
    settled = rt.graph.get_node(rt.graph.add_node("решённый факт", node_type="user_message"))
    settled.alpha, settled.beta = 8.0, 1.0          # evidence-rich, settled
    u_settled = _node_uncertainty(settled)
    print(f"   open_question uncertainty {u_open:.4f}  vs settled node {u_settled:.4f}  "
          f"{_ok(u_open > u_settled)}  (open loop pulls harder)")
    print(f"   live open questions: {len(open_questions(rt))}  {_ok(len(open_questions(rt)) == 1)}")
    close_question(rt, qid, resolved=True)
    u_closed = _node_uncertainty(node)
    print(f"   after an answer → uncertainty {u_open:.4f} → {u_closed:.4f}  "
          f"{_ok(u_closed < u_open)}  (loop discharged), status={node.extras.get('status')}")
    print(f"   live open questions now: {len(open_questions(rt))}  {_ok(len(open_questions(rt)) == 0)}")


if __name__ == "__main__":
    main()
