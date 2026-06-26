"""role_emergence_probe — does a role-HUB emerge from live ingest, or is step-4 only embedder-similarity?

Igor 2026-06-23, relational-topology-impl.md §Лестница (role-birth; superseded by the topology carrier). Step-4 USE is wired (chat.execute): the detector
finds a role-cluster via the BACKGROUND RESONANCE of the embedder retrieval. That works when role-sentences
are LEXICALLY similar («X в центре Y» — the embedder groups them by «в центре»). `role_birth_probe` showed a
STRONGER thing in isolation: a Hebb hub pulls fillers ACROSS embedding-distance (ядро/солнце/отец cosine 0.04
→ one basin +0.935). The live path has no word-nodes, no role-kin edges, no persistent Hebb hub — so the
question is whether the STRONGER role is even needed, or the embedder already carries the abstract role.

The decisive measurement: take the SAME structural role (ЦЕНТР of a configuration) phrased DIFFERENTLY across
domains — distant fillers, NO shared «в центре» lexicon — and ask:
  · within-ROLE  cosine (different phrasings, same role) — does the embedder see the role through the words?
  · ROLE-vs-BG   cosine (role sentence to unrelated) — the floor.
  · within-LEX   cosine («X в центре Y» templated) — the control the embedder definitely catches.
  · live step-4 on a NEW-domain role input phrased differently — does `_engages_via_role` still grasp it?

Verdict:
  · within-ROLE ≫ ROLE-vs-BG  → the embedder ALREADY carries the abstract role → step-4 suffices, a learned
    hub is largely redundant (§A mostly solved by the encoder — like the offset/Hebb lesson).
  · within-ROLE ≈ ROLE-vs-BG (only within-LEX high) → the embedder catches only surface form; the abstract
    role needs a LEARNED hub (build §A) — step-4 today would miss differently-phrased analogies.

Run (real embedder):  python scripts/role_emergence_probe.py
"""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np  # noqa: E402

from api.runtime import Runtime  # noqa: E402
from process.open_question import _engages_via_role, _input_breaks_flow  # noqa: E402

# SAME role (ЦЕНТР — holds a configuration together from the middle), DIFFERENT phrasings, DISTANT fillers,
# NO shared «в центре» template — the embedder must read the ROLE through unlike words to group these.
ROLE_DIVERSE = [
    "ядро удерживает атом изнутри",
    "вокруг солнца обращаются все планеты",
    "на отце держится вся семья",
    "сердце гонит кровь по телу",
    "вождь сплачивает племя вокруг себя",
]
# control: the SAME role phrased with a shared template — the embedder catches this by lexicon alone.
ROLE_LEX = [
    "ядро в центре атома", "солнце в центре системы", "глава в центре семьи", "сердце в центре организма",
]
BG = [
    "вчера весь день шёл холодный дождь", "этот кофе слишком горький", "поезд опоздал на двадцать минут",
    "я починил старый деревянный стул", "программист закрыл сложный баг", "кошка спит на тёплом окне",
]
# a NEW-domain role input, phrased differently (not «X в центре Y»):
TEST_NEW = "вожак ведёт стаю и держит её вместе"


def _pair_mean(enc, group):
    embs = [np.asarray(enc.encode(t), dtype=float) for t in group]
    embs = [e / (np.linalg.norm(e) or 1.0) for e in embs]
    vals = [float(embs[i] @ embs[j]) for i in range(len(embs)) for j in range(i + 1, len(embs))]
    return float(np.mean(vals)), vals


def _cross_mean(enc, a, b):
    ea = [np.asarray(enc.encode(t), dtype=float) for t in a]
    eb = [np.asarray(enc.encode(t), dtype=float) for t in b]
    ea = [e / (np.linalg.norm(e) or 1.0) for e in ea]
    eb = [e / (np.linalg.norm(e) or 1.0) for e in eb]
    return float(np.mean([ea[i] @ eb[j] for i in range(len(ea)) for j in range(len(eb))]))


def main() -> None:
    rt = Runtime(auto_load=False)
    enc = rt.text_encoder
    print(f"encoder: {type(enc).__name__}\n", flush=True)

    role_within, role_vals = _pair_mean(enc, ROLE_DIVERSE)
    lex_within, _ = _pair_mean(enc, ROLE_LEX)
    role_bg = _cross_mean(enc, ROLE_DIVERSE, BG)
    print("── embedder cosine ──")
    print(f"   within-ROLE  (same role, different phrasings): {role_within:+.3f}")
    print(f"   within-LEX   (same role, «X в центре Y»):       {lex_within:+.3f}   (control — lexicon)")
    print(f"   ROLE-vs-BG   (role to unrelated):               {role_bg:+.3f}   (floor)")
    print(f"   role-margin  (within-ROLE − ROLE-vs-BG):        {role_within - role_bg:+.3f}")
    print(f"   diverse pairwise: {[round(v, 2) for v in role_vals]}")

    # live step-4: ingest the diversely-phrased role sentences as graph nodes, warm the detector, then ask it
    # to grasp a NEW-domain role input that is ALSO phrased differently (not «X в центре Y»).
    for t in ROLE_DIVERSE + BG:
        rt.graph.add_node(t, node_type="user_message", topic="chat")
    for w in ["погода для прогулки", "слушаю музыку", "купить хлеб", "матч напряжённый", "статья о космосе",
              "осенью темнеет", "телефон разряжается", "вода холодная", "соседи ремонт", "поездка три часа"]:
        _engages_via_role(rt, w); _input_breaks_flow(rt, w)
    kin = _engages_via_role(rt, TEST_NEW)
    kin_texts = [(n.text or "").strip() for n in (kin or [])]
    role_set = set(ROLE_DIVERSE)
    kin_role = [t for t in kin_texts if t in role_set]
    purity = len(kin_role) / max(1, len(kin_texts))
    print(f"\n── live step-4 on «{TEST_NEW}» ──")
    for t in kin_texts:
        print(f"   {'✓role' if t in role_set else '✗bg  '}  {t[:34]}")
    print(f"   cluster purity: {len(kin_role)}/{len(kin_texts)} role-members ({purity:.0%})")

    print("\n── verdict ──")
    margin = role_within - role_bg
    # «carries» needs BOTH a real role-margin AND a clean grasp — a marginal margin that lets the detector
    # rake in background (low purity) means the embedder does NOT cleanly separate the abstract role.
    carries = margin > 0.10 and purity >= 0.75
    print(f"   within-ROLE {role_within:+.3f}  vs within-LEX {lex_within:+.3f}  (lexicon is "
          f"{lex_within / max(role_within, 1e-6):.1f}× stronger than abstract role)")
    print(f"   embedder cleanly carries the abstract role: {carries} "
          f"(margin {margin:+.3f}, grasp purity {purity:.0%})")
    if carries:
        print("   §A LARGELY SOLVED by the encoder — step-4 grasps differently-phrased role inputs cleanly;\n"
              "   a learned word-hub is redundant for grasp. (Persistence/identity may still want it — separate.)")
    else:
        print("   SPLIT RESULT — the embedder carries the LEXICAL role strongly (within-LEX high) but the\n"
              "   ABSTRACT role weakly and unevenly (within-ROLE marginal, grasp rakes in background). So:\n"
              "   · shallow analogy (similar phrasing) — step-4 already suffices (preview сердце/солнце);\n"
              "   · deep analogy (unlike phrasing, distant fillers) — needs a LEARNED hub to bridge the gap,\n"
              "     exactly the role_birth_probe basin (0.04→0.935). §A's payoff is the DEEP case. Design the\n"
              "   hub's HOME first (no word-nodes, belief_core is per-turn) — that's the open question, not IF.")


if __name__ == "__main__":
    main()
