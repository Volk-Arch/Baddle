"""sub_role_probe — is RELATION vs ELEMENT a sub-role readable from topology? (the transfer filter)

Igor 2026-06-24. analogy_enrich showed a rich analogue transfers structure (солнце → папа: греет + земля),
but topology calls both «periphery» and the embedder won't tell metaphor-food (греет) from domain-noise
(земля). Hypothesis: a RELATION bridges CENTRES of DIFFERENT domains (греет: солнце / печь / костёр all heat),
while an ELEMENT hangs on ONE centre (земля: periphery of the solar domain). So the sub-role is topology one
level up: a relation's neighbours are CENTRES across domains; an element's neighbour is a single centre.

Metric: centre-bridging(w) = how many of w's neighbours are CENTRES (role_class == centre). A relation bridges
many centres (high); an element hangs on one (low). If relations separate from elements by this, the transfer
filter is ALSO topological — no grammar, no S2.

Run (real embedder for nothing — pure topology):  python scripts/sub_role_probe.py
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
from process.chat import ingest_text_to_wave  # noqa: E402
from process.role_topology import node_role, role_class  # noqa: E402

# three domains, each a star {centre + periphery}; RELATIONS (греет/освещает) bridge the centres across domains
CORPUS = [
    "солнце земля", "солнце земля", "солнце марс", "солнце марс", "солнце греет", "солнце освещает",
    "земля марс орбита", "земля марс орбита",
    "печь дрова", "печь дрова", "печь котёл", "печь котёл", "печь греет", "печь освещает",
    "дрова котёл огонь", "дрова котёл огонь",
    "костёр ветки", "костёр ветки", "костёр угли", "костёр угли", "костёр греет",
    "ветки угли дым", "ветки угли дым",
]
RELATIONS = {"греет", "освещает"}
ELEMENTS = {"земля", "марс", "дрова", "котёл", "ветки", "угли"}


def main() -> None:
    rt = Runtime(auto_load=False)
    for s in CORPUS:
        ingest_text_to_wave(rt, s, source="user_message")
    co = rt._word_cooc
    print(f"co-occ vocab {len(co)}\n")

    def centre_bridging(w):
        return sum(1 for n in co.get(w, {}) if role_class(rt, n) == "centre")

    print(f"{'word':<10}{'class':<11}{'centre-nb':>10}{'degree':>8}")
    rows = {}
    for w in sorted(set(RELATIONS) | set(ELEMENTS) | {"солнце", "печь", "костёр"}):
        cls = role_class(rt, w)
        cb = centre_bridging(w)
        rows[w] = (cls, cb)
        tag = "  RELATION" if w in RELATIONS else ("  element" if w in ELEMENTS else "  CENTRE")
        print(f"{w:<10}{str(cls):<11}{cb:>10}{len(co.get(w,{})):>8}{tag}")

    rel_cb = [rows[w][1] for w in RELATIONS]
    elem_cb = [rows[w][1] for w in ELEMENTS]
    print("\n── verdict ──")
    rel_m, elem_m = float(np.mean(rel_cb)), float(np.mean(elem_cb))
    print(f"   RELATIONS centre-bridging mean {rel_m:.2f}  ({sorted(RELATIONS)})")
    print(f"   ELEMENTS  centre-bridging mean {elem_m:.2f}  ({sorted(ELEMENTS)})")
    ok = rel_m > elem_m * 1.5 and min(rel_cb) > max(elem_cb)
    print("   " + (
        "SUB-ROLE EXTRACTS — a RELATION bridges many centres across domains (high centre-bridging), an\n"
        "   ELEMENT hangs on one (low). So the transfer FILTER is topological too: carry the bridging neighbours\n"
        "   (relations = metaphor food «папа греет»), drop the single-domain elements. No grammar, no S2."
        if ok else
        "NOT clean — centre-bridging doesn't separate relations from elements (overlap: "
        f"rel {sorted(rel_cb)} vs elem {sorted(elem_cb)}). The sub-role needs another cue."))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
