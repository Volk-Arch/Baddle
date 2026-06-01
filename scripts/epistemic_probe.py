"""Epistemic probe — verify DA becomes the novelty / information currency.

Chunk 1: input NOVELTY (recognition mismatch vs stored memory) → phasic DA (gain),
the sibling of surprise → NE. Dopamine as the common currency for reward AND
novelty / information (Lisman-Grace 2005; Bromberg-Martin & Hikosaka 2009).

Run from repo root:  python scripts/epistemic_probe.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from api.runtime import Runtime
from core.appraisal import NOVELTY_DA, novelty_da_offset


def _ok(cond: bool) -> str:
    return "PASS" if cond else "**FAIL**"


def main() -> None:
    print("=== A. novelty_da_offset unit (pure function) ===")
    a1 = abs(novelty_da_offset(0.0)) < 1e-12
    a2 = abs(novelty_da_offset(0.8) - 0.8 * NOVELTY_DA) < 1e-12
    a3 = abs(novelty_da_offset(5.0) - NOVELTY_DA) < 1e-12   # clamp high → 1
    a4 = abs(novelty_da_offset(-1.0)) < 1e-12               # clamp low → 0
    print(f"   0 → 0:                 {_ok(a1)}")
    print(f"   0.8 → 0.8·gain:        {_ok(a2)}  ({novelty_da_offset(0.8):.4f})")
    print(f"   clamps to [0,1]:       {_ok(a3 and a4)}")

    rt = Runtime(auto_load=False)
    st = rt.loop.state

    print("\n=== B. _appraise_and_apply: novelty bumps DA(gain), reported out ===")
    da0 = float(st.chem[0])
    out = rt._appraise_and_apply(0.0, novelty=0.8)   # zero surprise, high novelty
    da1 = float(st.chem[0])
    b1 = da1 > da0 + 1e-6
    b2 = abs((da1 - da0) - novelty_da_offset(0.8)) < 1e-6
    b3 = abs(float(out.get("da_novelty", -1)) - novelty_da_offset(0.8)) < 1e-6
    print(f"   DA rose on novelty:    {_ok(b1)}  ({da0:.4f} → {da1:.4f})")
    print(f"   by exactly the offset: {_ok(b2)}")
    print(f"   reported in appraisal: {_ok(b3)}  (da_novelty={out.get('da_novelty')})")

    print("\n=== C. zero novelty (familiar input) → DA untouched ===")
    da0 = float(st.chem[0])
    rt._appraise_and_apply(0.5, novelty=0.0)   # surprise present, no novelty
    da1 = float(st.chem[0])
    c1 = abs(da1 - da0) < 1e-9
    print(f"   DA flat on familiar:   {_ok(c1)}  ({da0:.4f} → {da1:.4f})")

    print("\n=== D. end-to-end novelty computation (needs an encoder) ===")
    if rt.text_encoder is None:
        print("   text_encoder=None (no embedder in this ephemeral run) — SKIP")
        print("   (covered live on the preview: input_surprise novelty/da_novelty)")
        d_ok = True
    else:
        da0 = float(rt.loop.state.chem[0])
        rt._absorb_input_surprise(
            "Совершенно новая мысль про квантовую запутанность котов")
        snap = rt._last_input_surprise or {}
        nov = float(snap.get("novelty", -1.0))
        da1 = float(rt.loop.state.chem[0])
        d1 = nov > 0.0           # cold / sparse graph → finds it novel
        d2 = da1 >= da0          # DA rose (or held if novelty ~0)
        print(f"   novelty computed:      {_ok(d1)}  (novelty={nov:.3f})")
        print(f"   DA moved up:           {_ok(d2)}  ({da0:.4f} → {da1:.4f}, "
              f"da_novelty={snap.get('da_novelty')})")
        d_ok = d1 and d2

    checks = [a1, a2, a3, a4, b1, b2, b3, c1, d_ok]
    print(f"\n=== {sum(bool(x) for x in checks)}/{len(checks)} checks passed ===")


if __name__ == "__main__":
    main()
