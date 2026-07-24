"""chunk_persistence_probe — does a crystallised ABSTRACTION survive a save/reload? Just with
concepts/thoughts (no CARLA), which is the simplest place the gap shows.

Igor 07-23: chunk-of-chunks должно СОХРАНЯТЬСЯ. Read of `BeliefCore.to_dict` (line 804: «only the
RESIDENT self-core is durable… W is NOT saved») says it does NOT: only `_resident_nodes`/`_resident_
edges` (concretes promoted by `consolidate_wave_resident`) persist; `_durable_chunks` and
`_chunk_src` — the crystallised abstractions and their unfold members — are dropped. The design bet
was «the wave rebuilds abstractions from the GRAPH», but a chunk-of-chunks is a wave-native
crystallisation with no graph text behind it, so it cannot be rebuilt and is simply lost.

This drives the REAL accretion path (`accrete_window` → `_chunk_aged` consolidates an aged coherent
cluster into `_durable_chunks`) on synthetic concept themes, forms a durable abstraction, then does
a `to_dict → from_dict` round-trip and asks two things:
  · PRESENCE — did the durable chunk + its unfold members survive the reload?
  · FUNCTION — does the reloaded core still RECOGNISE a held-out member of that theme by resonance
    (the abstraction still WORKS), and can it UNFOLD to its concretes?

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/chunk_persistence_probe.py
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


def theme(rng, centre, k, jitter=0.35):
    """k coherent variations of one concept theme — «many views of the letter А»."""
    return [(centre + rng.normal(0, jitter, centre.shape)) % TWO_PI for _ in range(k)]


def build_with_chunks(seed=7):
    """Drive the real accretion until durable chunks crystallise. Returns (core, themes)."""
    rng = np.random.default_rng(seed)
    n = 64
    bc = BeliefCore(n_units=n, seed=seed)
    centres = [rng.uniform(0, TWO_PI, n) for _ in range(3)]      # three distinct concept themes
    themes = [theme(rng, c, 6) for c in centres]
    # feed theme by theme; each theme's members age together into a coherent cluster → chunk-of-chunks
    step = 0
    for members in themes:
        for ph in members:
            step += 1
            bc.accrete_window([(f"c{step}", ph)], fray=1.0, capacity=3, chunk_min=3)
        # a topic jump frays the portrait so the just-seen theme ages as one cluster
        bc.accrete_window([(f"j{step}", rng.uniform(0, TWO_PI, n))], fray=4.0,
                          capacity=3, chunk_min=3)
    return bc, themes, centres


def main():
    bc, themes, centres = build_with_chunks()
    dur = dict(bc._durable_chunks)
    src = dict(bc._chunk_src)
    print(f"formed {len(dur)} durable chunk(s) · {len(src)} with an unfold source "
          f"(from {sum(len(t) for t in themes)} concept instances)\n")
    if not dur:
        print("  INCONCLUSIVE — no durable chunk crystallised; tune capacity/chunk_min")
        return 1

    def recognises(core, centre):
        """Does the core settle a held-out member of a theme onto SOME durable chunk (resonance)?"""
        q = (centre + np.random.default_rng(99).normal(0, 0.35, centre.shape)) % TWO_PI
        if not core._durable_chunks:
            return 0.0
        sims = [float(np.cos(q - core._durable_chunks[d][0]).mean()) for d in core._durable_chunks]
        return max(sims)

    before_reco = max(recognises(bc, c) for c in centres)
    before_unfold = sum(len(v) for v in src.values())
    print("=== BEFORE reload ===")
    print(f"   durable chunks: {len(dur)} · unfold members total: {before_unfold}")
    print(f"   best theme resonance onto a durable chunk: {before_reco:+.3f}\n")

    # ── the round-trip: save → reload, exactly as a session boundary does ──
    d = bc.to_dict()
    bc2 = BeliefCore.from_dict(d)
    dur2 = dict(bc2._durable_chunks)
    src2 = dict(bc2._chunk_src)
    after_reco = max(recognises(bc2, c) for c in centres)
    after_unfold = sum(len(v) for v in src2.values())

    print("=== AFTER save → reload ===")
    print(f"   durable chunks: {len(dur2)} · unfold members total: {after_unfold}")
    print(f"   best theme resonance onto a durable chunk: {after_reco:+.3f}\n")

    kept = len(dur2) > 0
    unfold_kept = after_unfold > 0
    works = after_reco >= before_reco - 0.05
    print("=== verdict ===")
    print(f"   chunks survived reload: {'YES' if kept else 'NO'} "
          f"({len(dur)} → {len(dur2)})")
    print(f"   unfold members survived: {'YES' if unfold_kept else 'NO'} "
          f"({before_unfold} → {after_unfold})")
    print(f"   abstraction still recognises its theme: {'YES' if works else 'NO'} "
          f"({before_reco:+.3f} → {after_reco:+.3f})")
    ok = kept and unfold_kept and works
    if not ok:
        print("\n   ⊗ The crystallised abstraction is LOST on reload — exactly Igor's gap, and it")
        print("     shows on plain concepts/thoughts, no vision needed. `to_dict` saves only the")
        print("     resident concretes; `_durable_chunks` + `_chunk_src` are dropped. A self-learned")
        print("     abstraction that vanishes at a session boundary was never really learned.")
    else:
        print("\n   ✓ Abstractions persist across a reload.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
