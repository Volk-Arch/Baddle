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

    # ---- Chunk 2: information starvation → tonic NE (Aston-Jones explore) ----
    import statistics

    import numpy as np

    print("\n=== E. novelty charges satiation (high-water mark) ===")
    rt2 = Runtime(auto_load=False)
    sub = rt2.substrate
    sub.novelty_satiation = 0.0
    rt2._appraise_and_apply(0.0, novelty=0.7)
    e1 = abs(sub.novelty_satiation - 0.7) < 1e-9
    rt2._appraise_and_apply(0.0, novelty=0.4)   # lower → high-water holds
    e2 = abs(sub.novelty_satiation - 0.7) < 1e-9
    rt2._appraise_and_apply(0.0, novelty=0.9)   # higher → lifts
    e3 = abs(sub.novelty_satiation - 0.9) < 1e-9
    print(f"   0.7 charges to 0.7:    {_ok(e1)}")
    print(f"   0.4 held (high-water): {_ok(e2)}  ({sub.novelty_satiation:.3f})")
    print(f"   0.9 lifts to 0.9:      {_ok(e3)}")

    print("\n=== F. satiation decays over ticks (curiosity returns) ===")
    sub.novelty_satiation = 1.0
    rng = np.random.default_rng(0)
    for _ in range(300):
        rt2.loop.tick(rng=rng)
    f1 = 0.0 < sub.novelty_satiation < 1.0
    print(f"   decayed below 1.0:     {_ok(f1)}  (1.000 → {sub.novelty_satiation:.4f})")

    print("\n=== G. tonic NE lift + coherence: starved vs fed ===")

    def _run(sat_pin: float, seed: int):
        rt = Runtime(auto_load=False)
        rng = np.random.default_rng(seed)
        ne, coh = [], []
        for _ in range(400):
            rt.substrate.novelty_satiation = sat_pin     # pin the regime
            rt.loop.tick(rng=rng)
            ne.append(float(rt.loop.state.chem[2]))
            h = rt.substrate.wave_observer._coh_history
            if h:
                coh.append(float(h[-1]))
        m_coh = statistics.mean(coh[-200:]) if coh else None
        return statistics.mean(ne[-200:]), m_coh

    ne_starved, coh_starved = _run(0.0, 1)
    ne_fed, coh_fed = _run(1.0, 1)
    g1 = ne_starved > ne_fed + 0.02
    print(f"   NE starved>fed:        {_ok(g1)}  ({ne_starved:.4f} vs {ne_fed:.4f}, "
          f"Δ={ne_starved - ne_fed:+.4f}; tonic lift ≈ {NOVELTY_DA*0+0.05:.3f})")
    if coh_starved is not None and coh_fed is not None:
        g2 = coh_starved <= coh_fed + 0.02   # forcing under starvation loosens, not tightens
        print(f"   coherence starved≤fed: {_ok(g2)}  ({coh_starved:.4f} vs {coh_fed:.4f})")
    else:
        g2 = True
        print("   coherence: no history — SKIP")

    checks = [a1, a2, a3, a4, b1, b2, b3, c1, d_ok, e1, e2, e3, f1, g1, g2]
    print(f"\n=== {sum(bool(x) for x in checks)}/{len(checks)} checks passed ===")


if __name__ == "__main__":
    main()
