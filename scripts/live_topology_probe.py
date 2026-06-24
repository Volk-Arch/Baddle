"""live_topology_probe — does a node's topological ROLE compute from the LIVE ingest path? (slice-1 validation)

Igor 2026-06-23. topology_nesting proved the roles separate on a hand-built co-occ graph. role_topology.py
now accumulates word co-occ inside ingest_text_to_wave. This drives the REAL ingest path and reads roles
back via node_role — centre (high star) / container (high degree) / periphery (low both) — to confirm the
role is born from the live stream, not just synthetic input. The recall-side match is the next slice.

Run (real embedder):  python scripts/live_topology_probe.py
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
from process.role_topology import node_role  # noqa: E402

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
    print(f"encoder: {type(rt.text_encoder).__name__}", flush=True)
    corpus = build_corpus()
    for s in corpus:
        ingest_text_to_wave(rt, s, source="user_message")     # the REAL path — accumulates co-occ inside
    print(f"ingested {len(corpus)} sentences; co-occ vocab {len(getattr(rt, '_word_cooc', {}))}\n", flush=True)

    centres = [d["centre"] for d in DOMAINS.values()]
    containers = [d["container"] for d in DOMAINS.values()]
    periphs = [d["periph"][0] for d in DOMAINS.values()]

    def show(label, words):
        rows = [(w, node_role(rt, w)) for w in words]
        stars = [r[0] for _, r in rows if r]
        degs = [r[1] for _, r in rows if r]
        for w, r in rows:
            print(f"   {label:<10} {w:<9} " + (f"star {r[0]:.2f}  degree {r[1]}" if r else "role None"))
        return (float(np.mean(stars)) if stars else 0.0), (float(np.mean(degs)) if degs else 0.0)

    print(f"── roles from LIVE co-occ ──")
    c_s, c_d = show("CENTRE", centres)
    k_s, k_d = show("CONTAINER", containers)
    p_s, p_d = show("PERIPHERY", periphs)

    print("\n── verdict ──")
    centre_by_star = c_s > k_s * 1.4 and c_s > p_s * 1.4
    container_by_degree = k_d > c_d * 1.3 and k_d > p_d * 1.3
    print(f"   CENTRE star {c_s:.2f} ≫ CONTAINER {k_s:.2f}, PERIPHERY {p_s:.2f}  → centre by star: {centre_by_star}")
    print(f"   CONTAINER degree {k_d:.1f} ≫ CENTRE {c_d:.1f}, PERIPHERY {p_d:.1f}  → container by degree: {container_by_degree}")
    ok = centre_by_star and container_by_degree
    print("   " + (
        "ROLE BORN LIVE — node_role separates centre/container/periphery from co-occ accumulated on the real\n"
        "   ingest path. The topological carrier is computable in the live substrate. Next: recall-side match."
        if ok else
        "NOT separated on the live path — co-occ too thin or the metric needs the real-stream tuning."))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
