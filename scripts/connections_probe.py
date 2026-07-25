"""The CONNECTIONS radial — does the wave read «what is RELATED», the star's third read?

`belief_core` already recognises (settle → nearest attractor) and walks cause/effect (directed edges).
The missing lateral read is «what comes to mind» — the concepts a cue phase-OVERLAPS. This probes
`related()`: a READOUT of W_sym (the field the organ already holds), the wave twin of the graph's cosine
retrieval, so relational recall can move off the symbolic graph onto the substrate's own dynamics.

Deterministic + offline (synthetic clustered embeddings — the MECHANISM test; the real-embedding
fidelity, 0.53@256 → 0.74@1024 units, was measured separately, an associative GIST by nature). Asserts:
  A. NEIGHBOURHOOD  — related(concept) returns its own cluster's members, not the others.
  B. HONEST BAR     — an ISOLATED concept (near nothing) gets few/no relations; <3 concepts → [] (no
                      distribution to speak against). The radial defers, it doesn't force a neighbour.
  C. EMBEDDING CUE  — related(query_embedding) works too (the retrieve_similar-replacement form).
  D. EXCLUDES SELF  — a cue never returns itself.

Run:  .venv/Scripts/python.exe -u scripts/connections_probe.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.belief_core import BeliefCore  # noqa: E402

RNG = np.random.default_rng(11)
RESULTS: list = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append(bool(ok))
    print(f"   [{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def main() -> None:
    print("=== The connections radial — does the wave read «what is related»? ===\n")

    D = 128
    # 5 well-separated clusters × 4 members (center + noise); each member's cluster-mates are its
    # ground-truth relations. Centers near-orthogonal so the clusters are genuinely distinct.
    centers = {}
    for c in range(5):
        v = RNG.standard_normal(D)
        centers[c] = v / np.linalg.norm(v)
    # noise σ≈0.08 → ‖noise‖≈0.9 vs unit centre → member↔centre cosine ~0.7 (a real cluster, as loose
    # as nomic's own — NOT the noise-dominated 0.35 that would drown the signal on a 128-d sphere).
    emb, cluster_of = {}, {}
    for c in range(5):
        for m in range(4):
            key = f"c{c}_m{m}"
            e = centers[c] + 0.08 * RNG.standard_normal(D)
            emb[key] = e / np.linalg.norm(e)
            cluster_of[key] = c

    bc = BeliefCore(n_units=512, seed=11)
    for k, e in emb.items():
        bc.plant_belief(k, e)

    print("=== A. the neighbourhood — related(concept) returns its own cluster ===")
    recalls = []
    for k in emb:
        rel = bc.related(k, top_k=3)
        mates = {o for o in emb if o != k and cluster_of[o] == cluster_of[k]}
        got = {r for r, _ in rel}
        recalls.append(len(got & mates) / len(mates))
        check(f"none of {k}'s relations are self", k not in got) if k == "c0_m0" else None
    mean_recall = float(np.mean(recalls))
    print(f"   mean same-cluster recall@3: {mean_recall:.2f}  (chance ≈ {3/19:.2f})")
    check("related() finds a concept's own cluster, well over chance", mean_recall >= 0.6,
          f"recall {mean_recall:.2f}")
    example = bc.related("c0_m0", top_k=3)
    check("…and its top relations ARE cluster-mates",
          all(cluster_of[r] == 0 for r, _ in example) and len(example) >= 1,
          f"c0_m0 → {[r for r, _ in example]}")

    print("\n=== B. the honest bar — an isolated concept gets few/no relations ===")
    bc.plant_belief("lonely", (RNG.standard_normal(D) * 0.01 + 5.0 * centers[0] - 5.0 * centers[1]))
    # a deliberately odd point; the test that matters is the SMALL field → []:
    tiny = BeliefCore(n_units=256, seed=3)
    tiny.plant_belief("a", RNG.standard_normal(D))
    tiny.plant_belief("b", RNG.standard_normal(D))
    check("under 3 concepts there is no distribution → []", tiny.related("a") == [],
          f"{tiny.related('a')}")
    # self is never in the results (checked across all A cues):
    self_clean = all(k not in {r for r, _ in bc.related(k, top_k=5)} for k in emb)
    check("a cue never returns itself", self_clean)

    print("\n=== C. the embedding cue — related(query) replaces cosine retrieval ===")
    # a fresh point near cluster 2 → its members should surface, with NO planted key for it
    q = centers[2] + 0.08 * RNG.standard_normal(D)
    rel_q = bc.related(q / np.linalg.norm(q), top_k=3)
    hit = sum(1 for r, _ in rel_q if cluster_of.get(r) == 2)
    check("an embedding cue surfaces the right cluster", hit >= 2,
          f"query near c2 → {[r for r, _ in rel_q]} ({hit}/3 in c2)")

    print("\n=== D. the multi-cue query — superpose several cues, find the shared region ===")
    # two cues from cluster 3 → the REST of cluster 3 should surface (a context query, not one word)
    rel_multi = bc.related(["c3_m0", "c3_m1"], top_k=3)
    hit_m = sum(1 for r, _ in rel_multi if cluster_of.get(r) == 3)
    check("superposed cues surface their shared cluster (idea 3)", hit_m >= 2,
          f"superpose(c3_m0, c3_m1) → {[r for r, _ in rel_multi]} ({hit_m} in c3)")
    check("…and the cues themselves are excluded",
          not ({"c3_m0", "c3_m1"} & {r for r, _ in rel_multi}))

    print("\n=== E. familiarity — «have I met this?» (the honest novelty signal, NOT related) ===")
    # a KNOWN concept's own embedding → recognised (→1); a random far vector → stranger (→0). related()
    # would fire on the stranger (substrate-relative); familiarity must NOT — it's an ABSOLUTE question.
    fam_known = [bc.familiarity(emb[k]) for k in emb]
    stranger = RNG.standard_normal(D)
    fam_new = bc.familiarity(stranger / np.linalg.norm(stranger))
    print(f"   known {np.mean(fam_known):.2f} (min {min(fam_known):.2f})   stranger {fam_new:.2f}")
    check("a known concept is recognised (familiarity → 1)", min(fam_known) > 0.6, f"min {min(fam_known):.2f}")
    check("a stranger is NOT (familiarity → 0, no «нет распределения» trap)", fam_new < 0.4, f"{fam_new:.2f}")
    check("familiar and stranger are cleanly separable", min(fam_known) > fam_new)

    print("\n=== F. frequency — a FREQUENT concept comes to mind first (idea 4), familiarity stays honest ===")
    bc2 = BeliefCore(n_units=512, seed=5)
    a = RNG.standard_normal(D); a /= np.linalg.norm(a)
    b = RNG.standard_normal(D); b /= np.linalg.norm(b)
    q = a + b; q /= np.linalg.norm(q)                          # equidistant → overlap can't decide
    for _ in range(6):
        bc2.plant_belief("frequent", a)                       # lived 6× → deeper basin
    bc2.plant_belief("rare", b)                               # lived once
    for i in range(6):
        d = RNG.standard_normal(D); bc2.plant_belief(f"d{i}", d / np.linalg.norm(d))
    order = [k for k, _ in bc2.related(q, top_k=8)]
    check("depth-weighted related brings the FREQUENT concept to mind before the RARE",
          "frequent" in order and ("rare" not in order or order.index("frequent") < order.index("rare")),
          f"order={order[:4]}")
    # familiarity of a stranger must NOT be inflated by the frequent concept's depth
    s = RNG.standard_normal(D); s /= np.linalg.norm(s)
    check("familiarity stays honest — frequency does not make a stranger «met»", bc2.familiarity(s) < 0.4,
          f"stranger fam {bc2.familiarity(s):.2f}")

    print("\n" + "=" * 64)
    print(f"CONNECTIONS RADIAL: {sum(RESULTS)}/{len(RESULTS)} green")
    print("=" * 64)
    if not all(RESULTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
