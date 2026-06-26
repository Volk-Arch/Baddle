"""topology_match_probe — does the role-match give analogues the embedder DOESN'T? (slice-2 validation)

Igor 2026-06-23. Slice 1 births the role from live co-occ. Slice 2 USES it in recall: input → its role →
same-role words in OTHER domains = structural analogue. This must be ORTHOGONAL to step-4 (the embedder
channel) — else it's a duplicate. Test on «папа»:
  · role_match(папа) by topology → should surface солнце / столица (same CENTRE role, other domains);
  · the embedder's top neighbours of «папа» → should be мама / сын / семья (same DOMAIN);
  · and these two sets should be DISJOINT, and the topology analogues embedding-FAR from папа.

Verdict: topology returns cross-domain role-mates that the embedder ranks far → the channel adds analogues
the embedder can't reach → slice-2 wiring is justified (not a duplicate of step-4).

Run (real embedder):  python scripts/topology_match_probe.py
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
from process.role_topology import node_role, role_match  # noqa: E402

DOMAINS = {
    "семья":   dict(centre="папа",    container="семья",   periph=["мама", "сын", "дочь"],
                    context=["дом", "ужин", "праздник"]),
    "система": dict(centre="солнце",  container="система", periph=["земля", "марс", "юпитер"],
                    context=["космос", "орбита", "галактика"]),
    "страна":  dict(centre="столица", container="страна",  periph=["город", "регион", "село"],
                    context=["граница", "народ", "история"]),
}


def build_corpus():
    sents = []
    for d in DOMAINS.values():
        for p in d["periph"]:
            sents += [f"{d['centre']} {p}"] * 3
        sents.append(f"{d['container']} {d['centre']} " + " ".join(d["periph"]))
        sents.append(f"{d['container']} {d['centre']}")
        for c in d["context"]:
            sents.append(f"{d['container']} {c}")
    return sents


def main() -> None:
    rt = Runtime(auto_load=False)
    enc = rt.text_encoder
    for s in build_corpus():
        ingest_text_to_wave(rt, s, source="user_message")
    print(f"encoder: {type(enc).__name__}, co-occ vocab {len(getattr(rt, '_word_cooc', {}))}\n")

    probe_word = "папа"
    centres = {"папа", "солнце", "столица"}
    domain_mates = {"мама", "сын", "дочь", "семья"}

    # TOPOLOGY channel — role-mates by (star, degree)
    tm = role_match(rt, probe_word, k=4)
    print(f"── TOPOLOGY: role_match(«{probe_word}») ──")
    cache = {}

    def ecos(a, b):
        for w in (a, b):
            if w not in cache:
                e = np.asarray(enc.encode(w), dtype=float)
                cache[w] = e / (np.linalg.norm(e) or 1.0)
        return float(cache[a] @ cache[b])
    for w, dist in tm:
        print(f"   {w:<9} role-dist {dist:.2f}  emb-cos(папа,{w}) {ecos(probe_word, w):+.3f}  "
              f"{'← CENTRE role-mate (other domain)' if w in centres else ''}")

    # EMBEDDER channel — what step-4 / RAG would surface (semantic neighbours)
    cand = [w for w in getattr(rt, "_word_cooc", {}) if w != probe_word]
    emb_top = sorted(cand, key=lambda w: -ecos(probe_word, w))[:4]
    print(f"\n── EMBEDDER: top semantic neighbours of «{probe_word}» ──")
    for w in emb_top:
        print(f"   {w:<9} emb-cos {ecos(probe_word, w):+.3f}  {'← DOMAIN-mate' if w in domain_mates else ''}")

    print("\n── verdict ──")
    topo_set = {w for w, _ in tm}
    role_mates_found = topo_set & centres                  # topology surfaced cross-domain centres
    disjoint = not (topo_set & set(emb_top))               # topology ≠ embedder picks
    far = all(ecos(probe_word, w) < 0.45 for w in role_mates_found) if role_mates_found else False
    print(f"   topology role-mates surfaced: {sorted(role_mates_found)}  (embedding-far: {far})")
    print(f"   embedder top: {emb_top}  → disjoint from topology: {disjoint}")
    ok = len(role_mates_found) >= 1 and disjoint and far
    print("   " + (
        "ORTHOGONAL ANALOGUES — role_match surfaces cross-domain role-mates (солнце/столица) that the embedder\n"
        "   ranks far and never picks. The topology channel ADDS what step-4 can't reach → slice-2 wiring is\n"
        "   justified: mix role-mates' nodes into recall as a structural analogue, alongside the embedder cluster."
        if ok else
        "NOT orthogonal — " + ("no cross-domain role-mate surfaced. " if not role_mates_found else "")
        + ("overlaps embedder picks. " if not disjoint else "") + ("role-mates not embedding-far. " if not far else "")))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
