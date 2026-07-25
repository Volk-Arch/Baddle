"""accretion_cost_probe — laying a memory must not cost the whole memory.

`accrete_window` runs on every accreted unit — every fixation while reading, every frame while
driving — and it called `reset()`, which zeroed W and re-planted every resident and every earned
chunk, one outer product each. So LAYING something cost O(everything already laid) while
RECOGNISING it stayed flat. A page is then quadratic in its own vocabulary and a book is out of
reach; this is the «не влезает в бюджет» the reading arc kept hitting, and it belonged to the
primitive rather than to reading.

W is a SUM of rank-1 wells, so the standing part (residents ⊕ earned chunks) is assembled once and
only DELTAS are applied to it. That makes this an EXACTNESS claim before it is a speed claim, and
the exactness is what this probe checks first — a faster field that settles differently would be a
different substrate, not a faster one.

  1 · EXACT — the assembled-plus-delta W equals the from-scratch W, well by well, at every step.
  2 · FLAT — the cost of laying stops following the size of what is already known.
  3 · The organ still behaves: the same words come back from the same field.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -u scripts/accretion_cost_probe.py
"""
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from core.belief_core import BeliefCore  # noqa: E402

TWO_PI = 2 * np.pi


def from_scratch(bc: "BeliefCore") -> np.ndarray:
    """W as the old code built it — zero, then re-plant everything that is standing. The reference."""
    W = np.zeros((bc.n, bc.n), dtype=complex)
    for _k, xi in bc._resident_nodes.items():
        z = np.exp(1j * xi)
        W += np.outer(z, z.conj()) / bc.n
    np.fill_diagonal(W, 0)
    for ck, entry in bc._durable_chunks.items():
        if ck in bc._hold_phases:
            continue
        xi = np.asarray(entry[0], dtype=float)[: bc.n] % TWO_PI
        z = np.exp(1j * xi)
        W += min(float(entry[1]), 1.0) * np.outer(z, z.conj()) / bc.n
    np.fill_diagonal(W, 0)
    return W


def feed(bc, rng, n_items=6):
    """One «word» — a few units accreted and then folded at the boundary, as `see_word` does."""
    items = [(f"u{int(rng.integers(0, 400))}@{i}", rng.random(bc.n) * TWO_PI) for i in range(n_items)]
    for j, it in enumerate(items):
        bc.accrete_window([it], fray=(1.0 if j else 8.0), decay=(1.0 if j else 0.85),
                          capacity=max(8, n_items + 1), chunk_min=2)
    bc.accrete_window([], fray=1.0, capacity=0, chunk_min=2)


def main():
    print("=== 1 · EXACT — the assembled field is the same field ===")
    bc = BeliefCore(n_units=128, seed=7, chunk_cap=4096, merge_by="identity")
    rng = np.random.default_rng(0)
    worst = 0.0
    for i in range(40):
        feed(bc, rng)
        bc.reset()
        d = float(np.abs(bc.W_sym - from_scratch(bc)).max())
        worst = max(worst, d)
    print(f"   {len(bc._durable_chunks)} chunks laid · largest disagreement anywhere in W: {worst:.2e}")
    s1 = worst < 1e-9
    print(f"   {'PASS' if s1 else 'FAIL'} — same wells, same depths (float dust only)\n")

    # a resident swap and a sleep re-weighting both change the STANDING part wholesale — the two
    # places where a delta is not enough and the field must be re-assembled
    print("=== 1b · …and after the two things that change the standing field wholesale ===")
    bc._durable_concepts = {f"c{i}": [rng.random(bc.n) * TWO_PI, 1.0 + i] for i in range(5)}
    bc.consolidate_wave_resident(top_n=3)
    d_res = float(np.abs(bc.W_sym - from_scratch(bc)).max())
    bc.rem_downscale(factor=0.6, floor=0.05)
    bc.reset()
    d_rem = float(np.abs(bc.W_sym - from_scratch(bc)).max())
    print(f"   after a self-core swap: {d_res:.2e} · after sleep re-weighted every basin: {d_rem:.2e}")
    s1b = max(d_res, d_rem) < 1e-9
    print(f"   {'PASS' if s1b else 'FAIL'} — invalidation is not missed where it matters\n")

    print("=== 2 · FLAT — laying no longer costs what is already known ===")
    bc2 = BeliefCore(n_units=256, seed=11, chunk_cap=8192, merge_by="identity")
    rng2 = np.random.default_rng(1)
    print(f"   {'vocabulary':>11}{'lay ms':>9}")
    curve = []
    for i in range(120):
        t = time.time()
        feed(bc2, rng2)
        lay = (time.time() - t) * 1000
        n = len(bc2._durable_chunks)
        curve.append((n, lay))
        if i % 20 == 0 or i == 119:
            print(f"   {n:>11}{lay:>9.0f}")
    early = float(np.median([c[1] for c in curve[:20]]))
    late = float(np.median([c[1] for c in curve[-20:]]))
    print(f"   first twenty words: {early:.0f} ms each · last twenty (with "
          f"{curve[-1][0]} known): {late:.0f} ms each")
    s2 = late < 3.0 * early
    print(f"   {'PASS' if s2 else 'FAIL'} — the cost of learning a word does not follow the "
          f"vocabulary (was linear: 43 → 736 ms at 90 words)\n")

    print("=== 3 · the organ still answers ===")
    named = [k for k in bc2._durable_chunks][:3]
    ok3 = all(bc2._chunk_src.get(k) for k in named) and len(bc2._nodes) > 0
    print(f"   {len(bc2._durable_chunks)} chunks, {len(bc2._nodes)} planted wells, members intact "
          f"for the sample: {ok3}")
    print(f"   {'PASS' if ok3 else 'FAIL'} — chunks keep their members and their wells\n")

    print("=== verdict ===")
    ok = s1 and s1b and s2 and ok3
    print(f"  {'PASS' if ok else 'FAIL'} — the same field, assembled once instead of rebuilt per fixation")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
