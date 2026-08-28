"""place_address_probe — a place gets an ADDRESS in the shared field: superpose of what stands in it.

The last hole is «места отрезаны от мышления», and the fix is not a new organ. `wave-operations`
already names the operation: **чанк = суперпозиция когерентного кластера → одна метаяма**, and
**«чанк — АДРЕС, не сжатие»** — the members are kept for unfolding. Two ends of ONE operation:
storage bounded (the address is a superpose), matching sharp (unfold into the specifics), because
judging «is X in this theme» against a blurred superposition cannot work.

So a place in thought needs its ADDRESS: the superpose of what stands there. The unfold half is
already built (`_place_name` reads the members).

⊙⊙ And the address needs NO TEACHER. Each episode's object half is a phase pattern in the SAME 256-d
space concepts live in, so the superpose of a place's episodes is an address the field can hold —
words optional. That removes the precondition that stopped `place_says_itself_probe`: a place can be
addressable before anything in it has a name.

⊘ Not `bind`: measured and refused (`docs/vision-laws.md` §4) — a phase SUM lets the two halves'
errors cancel, scoring +1.000 for a pair that should be a stranger. Merging needs a conjunction;
superpose is for the ADDRESS, which is a different job.

The doc also predicts how this can fail, and that is what the probe checks:

  1 · HOW MUCH does superposing blur? Report, not gate: the doc PREDICTS the blur («усреднение фаз →
      муть»), which is why sharp matching belongs on the unfold. Measured against the constituents'
      own baseline, since foveal projections already overlap ~0.5 with each other by construction.
  2 · THE GATE — is the address STABLE and DISCRIMINATIVE? Built from the training laps, does it
      match the same place's address on a held-out lap more than a different place's?
  3 · Does it resonate FOR its own members — «слот резонирует ЗА свою тему» — more than for the
      things standing elsewhere? That is what makes it an address rather than an average.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/place_address_probe.py [route]
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from api.runtime_sensors import _SCENE_UNITS  # noqa: E402
from scripts.episode_bind_probe import (DATA, OBJ_SEEDS, at_seed, bind,  # noqa: E402
                                        cross_lap, scan)


def superpose(patterns, weights=None):
    """angle(Σ w·e^{iξ}) — the wave's own «hold these at once», which IS the chunk address.
    Returns (phases, coherence): the amplitude |Σ|/Σw says how much the cluster agreed at all."""
    a = np.asarray(patterns, dtype=float)
    w = np.ones(len(a)) if weights is None else np.asarray(weights, dtype=float)
    z = (w[:, None] * np.exp(1j * a)).sum(0)
    return np.angle(z) % (2 * np.pi), float(np.abs(z).mean() / max(1e-9, w.sum()))


def overlap(a, b):
    return float(np.cos(np.asarray(a) - np.asarray(b)).mean())


def address_of(rows, seed):
    """view → (address phases, coherence, members). The members are the CRYSTALLISED episodes — what
    the place holds durably — weighted by how durable each is, not every frame that passed through."""
    cross = {}
    for j in cross_lap(bind(at_seed(rows, seed))[1]):
        if len(j["views"]) == 1:
            cross.setdefault(next(iter(j["views"])), []).append(
                (j["snap"].phases[_SCENE_UNITS:], float(j["snap"].weight)))
    out = {}
    for v, mem in cross.items():
        if len(mem) >= 2:                       # a cluster needs more than one member to superpose
            out[v] = (*superpose([m for m, _ in mem], [w for _, w in mem]), mem)
    return out


def seen_address_of(rows, seed):
    """The same read for a SINGLE lap — what the place actually shows this time round.

    ⚠ `address_of` crystallises across laps, so it returns NOTHING for a one-lap slice (a cross-lap
    episode needs two laps by definition). The first version of this probe held out one lap and asked
    `address_of` for its addresses: «too few shared places» on every fold — a probe bug that read
    exactly like the design failing. The held-out side has to be “what is standing here now”."""
    by = {}
    for r in rows:
        for o in r["by_seed"][seed]:
            by.setdefault(r["view"], []).append(o)
    return {v: (*superpose(m), m) for v, m in by.items() if len(m) >= 2}


def main():
    fp = os.path.join(DATA, "frames.npy")
    if not os.path.exists(fp):
        print(f"  [SKIP] needs a capture in {os.path.basename(DATA)}")
        return 1
    frames = np.load(fp, mmap_mode="r")
    depths = np.load(os.path.join(DATA, "depths.npy"), mmap_mode="r")
    poses = np.load(os.path.join(DATA, "poses.npy"))
    lap = poses[:, 3].astype(int)
    laps = sorted(set(lap.tolist()))
    print(f"{os.path.basename(DATA)} — {len(frames)} frames · laps {laps}\n")

    rows = scan(frames, depths, lap)
    print(f"{len(rows)} attended frames\n")

    # ═══ 1 · is the address МУТЬ? ═══
    # ⚠ Judged against the CONSTITUENTS' own baseline, not against an absolute. Foveal object
    # projections already overlap ~0.5 with each other by construction, so «addresses overlap 0.64»
    # says nothing on its own — the question is whether superposing COSTS discriminability. Reading
    # it absolutely was checklist A (an excess judged without the distribution it is excess against).
    print("=== 1 · is a superposed address МУТЬ — blurrier than what it is made of? ===")
    blur, coh, base = [], [], []
    for s in OBJ_SEEDS:
        adr = address_of(rows, s)
        ks = list(adr)
        coh.extend(adr[k][1] for k in ks)
        blur.extend(overlap(adr[a][0], adr[b][0])
                    for i, a in enumerate(ks) for b in ks[i + 1:])
        base.extend(overlap(adr[a][2][0][0], adr[b][2][0][0])
                    for i, a in enumerate(ks) for b in ks[i + 1:])
    b_m, r_m = float(np.mean(blur)), float(np.mean(base))
    print(f"   {len(blur)} pairs · ADDRESSES of different places overlap {b_m:+.3f} ± {np.std(blur):.3f}")
    print(f"   the same pairs, as raw MEMBERS:                          {r_m:+.3f}")
    print(f"   cluster coherence |Σ|/Σw: {np.mean(coh):.3f} "
          f"(1 = members identical, 0 = they cancel)")
    print(f"   ⊙ superposing DOES blur, by {b_m - r_m:+.3f} — and that is the doc's own prediction")
    print("     («усреднение фаз → муть»), not a defect. It is exactly WHY sharp judgement happens on")
    print("     the UNFOLD and never on the address: bounded storage and sharp matching are the two")
    print("     ends of one operation. The address only has to stay a usable handle — tested below.\n")

    # ═══ 2 · THE GATE — stable across laps AND discriminative ═══
    print("=== 2 · does the address hold across laps and tell places apart? (the gate) ===")
    print(f"   {'held out':>9} {'same place':>12} {'another place':>15} {'σ':>7}")
    seps = []
    for L in laps:
        tr = [r for r in rows if r["lap"] != L]
        te = [r for r in rows if r["lap"] == L]
        per = []
        for s in OBJ_SEEDS:
            a_tr, a_te = address_of(tr, s), seen_address_of(te, s)
            shared = [v for v in a_tr if v in a_te]
            if len(shared) < 3:
                continue
            same = [overlap(a_tr[v][0], a_te[v][0]) for v in shared]
            diff = [overlap(a_tr[v][0], a_te[w][0])
                    for v in shared for w in shared if v != w]
            pooled = float(np.sqrt((np.var(same) + np.var(diff)) / 2)) or 1e-9
            per.append(((np.mean(same) - np.mean(diff)) / pooled, np.mean(same), np.mean(diff)))
        if not per:
            print(f"   {'lap ' + str(L):>9}   — too few shared places")
            continue
        sep = float(np.mean([p[0] for p in per]))
        seps.append(sep)
        print(f"   {'lap ' + str(L):>9} {np.mean([p[1] for p in per]):>11.3f} "
              f"{np.mean([p[2] for p in per]):>14.3f} {sep:>6.2f}σ")
    s2 = bool(seps) and float(np.mean(seps)) >= 0.5
    if seps:
        print(f"\n   pooled: {np.mean(seps):.2f} ± {np.std(seps):.2f}σ over {len(seps)} folds")
    print(f"   {'PASS' if s2 else 'FAIL'} — a place's address is the SAME address next lap, and not "
          f"the neighbour's\n")

    # ═══ 3 · does it resonate FOR its own theme? ═══
    print("=== 3 · «слот резонирует ЗА свою тему» — address against its own members ===")
    mine, others = [], []
    for s in OBJ_SEEDS:
        adr = address_of(rows, s)
        ks = list(adr)
        for v in ks:
            ph, _, mem = adr[v]
            mine.extend(overlap(ph, m) for m, _ in mem)
            for w in ks:
                if w != v:
                    others.extend(overlap(ph, m) for m, _ in adr[w][2])
    s3 = False
    if mine and others:
        pooled = float(np.sqrt((np.var(mine) + np.var(others)) / 2)) or 1e-9
        sep = (np.mean(mine) - np.mean(others)) / pooled
        print(f"   its OWN members {np.mean(mine):+.3f} · things standing ELSEWHERE "
              f"{np.mean(others):+.3f} → {sep:+.2f}σ")
        s3 = sep > 0.5
        print(f"   {'PASS' if s3 else 'FAIL'} — the address is a handle on its theme, "
              f"not an average of everything\n")

    print("=== verdict ===")
    print(f"  holds across laps and tells places apart: {'PASS' if s2 else 'FAIL'} · "
          f"resonates for its own theme: {'PASS' if s3 else 'FAIL'}")
    print("  ⊙ No teacher anywhere in this: the address is built from episode phases, so a place")
    print("    can be addressable before anything standing in it has a name.")
    return 0 if (s2 and s3) else 1


if __name__ == "__main__":
    sys.exit(main())
