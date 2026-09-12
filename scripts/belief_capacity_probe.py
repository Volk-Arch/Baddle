"""belief_capacity_probe — how many nodes does BeliefCore hold before attractors interfere? Capacity vs N.

Classic Hopfield capacity is ~0.14·N. This measures it empirically for the phase form: plant K random
concepts into N units, then test recognition (a noisy version of each must settle back onto ITSELF). As
K grows past capacity, attractors merge and recognition collapses. The K where accuracy crosses ~0.9
is the usable capacity → tells us what N a real belief-core (hundreds/thousands of self-beliefs) needs,
and whether to raise N (CPU/GPU) or move to sparse coding.

Random embeddings = an OPTIMISTIC bound (orthogonal-ish); real correlated embeddings hold fewer.
Pure numpy, no api — fast.

Run:  python scripts/belief_capacity_probe.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
from core.belief_core import BeliefCore, TWO_PI

EMB_DIM = 384
NOISE = 1.5           # phase noise on the recognition cue (rad/unit) — a hard cue, far from the node


def capacity_at(n_units: int, ks: list[int], seed: int = 0) -> list[tuple[int, float]]:
    rng = np.random.default_rng(seed)
    out = []
    for K in ks:
        bc = BeliefCore(n_units=n_units, seed=seed)
        embs = rng.standard_normal((K, EMB_DIM))
        for i in range(K):
            bc.plant_node(str(i), bc._project(embs[i]))
        correct = 0
        for i in range(K):
            cue = (bc._project(embs[i]) + rng.normal(0, NOISE, n_units)) % TWO_PI
            got, _ = bc.recognize(cue, steps=40)
            correct += (got == str(i))
        out.append((K, correct / K))
    return out


def main() -> None:
    print(f"\n  BeliefCore capacity — recognition accuracy vs #nodes planted (noise σ={NOISE} rad)\n")
    KS = [50, 150, 400, 800]
    print(f"  {'N':>6} | " + "  ".join(f"K={k}" for k in KS))
    for N in (256, 512, 1024):
        ks = KS
        res = capacity_at(N, ks)
        cells = "  ".join(f"{acc:>4.2f}" for _, acc in res)
        # usable capacity = largest K with acc >= 0.9
        cap = max([k for k, acc in res if acc >= 0.9], default=0)
        print(f"  {N:>6} | {cells}   → ~{cap} nodes @≥0.9  (0.14·N={0.14*N:.0f})", flush=True)

    print("\n=== verdict ===")
    print("   Read the K where accuracy drops below ~0.9 — that's usable capacity at that N.")
    print("   If it tracks ~0.14·N, raising N (3060ti handles N~10k) buys linear headroom; if the wall")
    print("   is lower, sparse coding (fewer active units per pattern) is the lever for big cores.")


if __name__ == "__main__":
    main()
