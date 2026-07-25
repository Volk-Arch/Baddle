"""shared_member_probe — can ONE member live in TWO chunks (Igor 07-24: «лес может входить в
разные чанки в зависимости от ситуации»)?

The forest belongs to «пейзаж» {forest, mountain, river} AND to «опасность» {forest, dark,
predator}. Mixed selectivity (Rigotti/Fusi) + Hebbian cell assemblies (Hebb 1949) say the SAME
unit participates in different assemblies by context, its own representation stable. This decides
the shape of the Hebb build: if a shared member survives in two chunks and CONTEXT disambiguates
which one activates, then member positions must stay put (migration would break sharing) and any
tightening is by COUPLING, not position. If it fails — one chunk «captures» the member — that is
where assembly-coupling is actually needed.

Built on the REAL accretion (`accrete_window` → `_chunk_aged`), no hand-planted chunks. Asks:
  1 · STRUCTURE — do two durable chunks form, with forest a member of BOTH `_chunk_src`?
  2 · SHARED RESONANCE — does forest alone resonate with BOTH chunks (in both), not just one?
  3 · CONTEXT DISAMBIGUATION (the real test) — forest⊕mountain settles to «пейзаж», forest⊕dark
      to «опасность». The same forest, different context, different chunk — or is it captured?

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/shared_member_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402
from core.belief_core import BeliefCore  # noqa: E402

TWO_PI = 2 * np.pi


def superpose(vs):
    return np.angle(np.sum([np.exp(1j * v) for v in vs], axis=0)) % TWO_PI


def main():
    rng = np.random.default_rng(11)
    n = 64
    # five DISTINCT concepts — chunks form by CO-OCCURRENCE, not similarity (_chunk_aged has no
    # membership test: «what survived the decay together is the coactive set»), so they need not be alike
    concept = {name: rng.uniform(0, TWO_PI, n)
               for name in ("forest", "mountain", "river", "dark", "predator")}
    ctxA = ["forest", "mountain", "river"]      # пейзаж
    ctxB = ["forest", "dark", "predator"]       # опасность

    bc = BeliefCore(n_units=n, seed=11)

    def live_context(members, reps=4):
        """Hold a context's members together, then age them past capacity so they compress into ONE
        chunk. Fresh 'attention' items push the context into the aged tail; a topic-jump frays it."""
        for _ in range(reps):
            for m in members:
                bc.accrete_window([(m, concept[m])], fray=1.0, capacity=2, chunk_min=3)
        # push the 3 context members into the aged tail (need held > capacity by >= chunk_min)
        for j in range(3):
            bc.accrete_window([(f"att{j}", rng.uniform(0, TWO_PI, n))], fray=1.0,
                              capacity=2, chunk_min=3)
        bc.accrete_window([("jump", rng.uniform(0, TWO_PI, n))], fray=6.0, capacity=2, chunk_min=3)

    live_context(ctxA)
    live_context(ctxB)

    # ═══ 1 · STRUCTURE ═══
    dur = bc._durable_chunks
    src = bc._chunk_src
    # a durable chunk's members are in entry[2] = list of (key, phases)
    chunk_members = {ck: {str(mk) for mk, _ in entry[2]} for ck, entry in dur.items()}
    with_forest = [ck for ck, ms in chunk_members.items() if "forest" in ms]
    print("=== 1 · structure — two chunks, forest in both? ===")
    print(f"   durable chunks: {len(dur)}")
    for ck, ms in chunk_members.items():
        print(f"     {ck[:46]:<46} members={sorted(ms)}")
    print(f"   chunks containing forest: {len(with_forest)}")
    s1 = len(with_forest) >= 2
    print(f"   {'PASS' if s1 else 'FAIL'} — forest is a member of two distinct chunks\n")
    if not s1:
        print("   INCONCLUSIVE for the context test — need forest shared across two chunks first")
        return 1

    # the two forest-chunks, and their prototypes (durable phases = entry[0])
    ckA, ckB = with_forest[0], with_forest[1]
    protoA, protoB = np.asarray(dur[ckA][0]), np.asarray(dur[ckB][0])

    def reso(q, p):
        return float(np.cos(np.asarray(q) - p).mean())

    # ═══ 2 · SHARED RESONANCE — forest is in BOTH, so it should resonate with both ═══
    fA, fB = reso(concept["forest"], protoA), reso(concept["forest"], protoB)
    print("=== 2 · shared resonance — forest resonates with BOTH chunks? ===")
    print(f"   forest · chunkA {fA:+.3f} · chunkB {fB:+.3f}")
    s2 = fA > 0.2 and fB > 0.2
    print(f"   {'PASS' if s2 else 'FAIL'} — forest lives in both, not captured by one\n")

    # ═══ 3 · CONTEXT DISAMBIGUATION — the same forest, different context, different chunk ═══
    # which chunk holds which distinctive partner
    memsA, memsB = chunk_members[ckA], chunk_members[ckB]
    partnerA = next((m for m in ("mountain", "river") if m in memsA), None)
    partnerB = next((m for m in ("dark", "predator") if m in memsB), None)
    print("=== 3 · context disambiguation (the real test) ===")
    if not partnerA or not partnerB:
        print("   INCONCLUSIVE — the chunks didn't keep distinctive partners to cue with\n")
        s3 = False
    else:
        cueA = superpose([concept["forest"], concept[partnerA]])   # forest ⊕ пейзаж-cue
        cueB = superpose([concept["forest"], concept[partnerB]])   # forest ⊕ опасность-cue
        aA, aB = reso(cueA, protoA), reso(cueA, protoB)
        bA, bB = reso(cueB, protoA), reso(cueB, protoB)
        print(f"   forest⊕{partnerA:<8} → chunkA {aA:+.3f} · chunkB {aB:+.3f} "
              f"→ {'A ✓' if aA > aB else 'B ✗'}")
        print(f"   forest⊕{partnerB:<8} → chunkA {bA:+.3f} · chunkB {bB:+.3f} "
              f"→ {'B ✓' if bB > bA else 'A ✗'}")
        s3 = aA > aB and bB > bA
        print(f"   {'PASS' if s3 else 'FAIL'} — context picks the RIGHT chunk for the same member\n")

    print("=== verdict ===")
    if s1 and s2 and s3:
        print("  ⊙ Context-dependent membership WORKS as-is: a shared member lives in two chunks,")
        print("    resonates with both, and CONTEXT disambiguates which activates. So member")
        print("    positions must stay STABLE (migration would break sharing) — the Hebb «сближать»")
        print("    is COUPLING/assembly, not position. Position-tightening is only for EXEMPLARS.")
    elif s1 and s2 and not s3:
        print("  ⊗ The member is shared but CONTEXT doesn't disambiguate — the cue can't steer the")
        print("    settle to the right chunk. THIS is where assembly-coupling is needed (bind each")
        print("    chunk's members so its context completes to ITS chunk, not the average).")
    else:
        print("  ⊗ A shared member doesn't even survive in two chunks — the structure captures it")
        print("    into one. The first thing to fix before any Hebb.")
    return 0 if (s1 and s2 and s3) else 1


if __name__ == "__main__":
    sys.exit(main())
