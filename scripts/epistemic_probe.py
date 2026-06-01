"""Epistemic probe — DA tracks information GAIN (reducible uncertainty), and
sustained info-starvation drives tonic-NE exploration (Aston-Jones & Cohen).

chunk 1: novelty → DA, but weighted by the Wundt curve (`information_gain`) so pure
         noise and the redundant don't pay; substrate-relative optimum (the
         substrate's own typical novelty — cold ≈ 1 → bootstrap, sharpens as it learns).
chunk 2: `novelty_satiation` high-water mark (charged by info-GAIN, decays at
         KERNEL_DECAY ~hours); its complement tonically lifts NE → explore when starved.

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
from core.appraisal import NOVELTY_DA, information_gain, novelty_da_offset


def _ok(cond: bool) -> str:
    return "PASS" if cond else "**FAIL**"


def main() -> None:
    ig = information_gain

    print("=== A. information_gain — the Wundt curiosity curve ===")
    a1 = abs(ig(0.0, 1.0)) < 1e-9                 # redundant → 0
    a2 = abs(ig(1.0, 1.0) - 1.0) < 1e-9           # cold: peak at optimum=1 (bootstrap)
    a3 = abs(ig(0.5, 0.5) - 1.0) < 1e-9           # mature: peak at own typical novelty
    a4 = abs(ig(1.0, 0.5)) < 1e-9                 # 2×optimum → overwhelming → 0
    a5 = abs(ig(1.0, 0.3)) < 1e-9                 # mature: alien novelty=1 rejected (noise)
    a6 = ig(0.7, 1.0) > ig(0.3, 1.0)              # cold rising arm
    print(f"   redundant (0)→0:        {_ok(a1)}")
    print(f"   cold peak ig(1,1)=1:    {_ok(a2)}")
    print(f"   mature peak ig(.5,.5)=1:{_ok(a3)}")
    print(f"   overwhelm ig(1,.5)=0:   {_ok(a4)}")
    print(f"   noise ig(1,.3)=0:       {_ok(a5)}  (alien input, matured substrate)")
    print(f"   rising arm cold:        {_ok(a6)}  ({ig(0.7,1.0):.3f} > {ig(0.3,1.0):.3f})")

    print("\n=== B. novelty_da_offset = NOVELTY_DA × information_gain ===")
    b1 = abs(novelty_da_offset(1.0, 1.0) - NOVELTY_DA) < 1e-9      # cold: full reward
    b2 = abs(novelty_da_offset(1.0, 0.4)) < 1e-9                   # mature: noise → 0
    print(f"   cold full reward:       {_ok(b1)}  ({novelty_da_offset(1.0,1.0):.4f})")
    print(f"   mature noise → 0:       {_ok(b2)}")

    print("\n=== C. _appraise_and_apply: cold bootstraps, noise neither pays nor sates ===")
    rt = Runtime(auto_load=False)
    st = rt.loop.state
    rt.substrate.novelty_satiation = 0.0
    da0 = float(st.chem[0])
    out_cold = rt._appraise_and_apply(0.0, novelty=1.0, novelty_optimum=1.0)
    c1 = float(st.chem[0]) > da0 + 1e-6 and abs(out_cold["info_gain"] - 1.0) < 1e-9
    c2 = abs(rt.substrate.novelty_satiation - 1.0) < 1e-9      # real info satiates
    print(f"   cold novel → DA up, ig=1: {_ok(c1)}  (DA {da0:.3f}→{st.chem[0]:.3f})")
    print(f"   real info satiates → 1:   {_ok(c2)}")

    rt2 = Runtime(auto_load=False)
    rt2.substrate.novelty_satiation = 0.0
    da0 = float(rt2.loop.state.chem[0])
    out_noise = rt2._appraise_and_apply(0.0, novelty=1.0, novelty_optimum=0.4)
    c3 = abs(float(rt2.loop.state.chem[0]) - da0) < 1e-9 and out_noise["info_gain"] < 1e-9
    c4 = rt2.substrate.novelty_satiation < 1e-9               # noise leaves it hungry
    print(f"   noise → no DA, ig=0:      {_ok(c3)}  (DA flat {da0:.3f})")
    print(f"   noise does NOT satiate:   {_ok(c4)}  (→ stays hungry, keeps seeking)")

    print("\n=== D. novelty-mean tracking + end-to-end ===")
    rt3 = Runtime(auto_load=False)
    d1 = abs(rt3._novelty_mean - 1.0) < 1e-9                  # cold operating point
    if rt3.text_encoder is not None:
        da0 = float(rt3.loop.state.chem[0])
        rt3._absorb_input_surprise("Незнакомая тема про абиогенез в гидротермальных источниках")
        snap = rt3._last_input_surprise or {}
        d2 = float(snap.get("info_gain", -1)) > 0.5          # cold graph → high info-gain
        d3 = float(rt3.loop.state.chem[0]) >= da0            # DA engaged
        d4 = rt3._novelty_mean > 0.5                         # mean stays high (cold)
        print(f"   fresh mean = 1.0:       {_ok(d1)}")
        print(f"   cold input info_gain↑:  {_ok(d2)}  (info_gain={snap.get('info_gain')})")
        print(f"   DA engaged + mean high: {_ok(d3 and d4)}  (mean={rt3._novelty_mean:.3f})")
    else:
        d2 = d3 = d4 = True
        print(f"   fresh mean = 1.0:       {_ok(d1)}  (no encoder — e2e SKIP)")

    print("\n=== E. satiation decays over ticks (curiosity returns) ===")
    import numpy as np
    rt3.substrate.novelty_satiation = 1.0
    rng = np.random.default_rng(0)
    for _ in range(300):
        rt3.loop.tick(rng=rng)
    e1 = 0.0 < rt3.substrate.novelty_satiation < 1.0
    print(f"   decayed below 1.0:      {_ok(e1)}  (1.000 → {rt3.substrate.novelty_satiation:.4f})")

    print("\n=== F. tonic NE lift + coherence: starved vs fed ===")
    import statistics

    def _run(sat_pin: float, seed: int):
        # Isolate the deterministic tonic lift from the fresh-substrate self-RPE
        # arousal storm: with sigma=0 there is no SDE noise → no spurious self-RPE,
        # and chem mean-reverts cleanly to baseline+lift. (On a noisy substrate the
        # ±0.05 lift is real but swamped by the NE~0.9 storm — unmeasurable.)
        rt = Runtime(auto_load=False)
        rng = np.random.default_rng(seed)
        rt.loop.sigma_amp = 0.0
        for _ in range(800):                 # converge to baseline+lift
            rt.substrate.novelty_satiation = sat_pin
            rt.loop.tick(rng=rng)
        ne, coh = [], []
        for _ in range(200):
            rt.substrate.novelty_satiation = sat_pin
            rt.loop.tick(rng=rng)
            ne.append(float(rt.loop.state.chem[2]))
            h = rt.substrate.wave_observer._coh_history
            if h:
                coh.append(float(h[-1]))
        return statistics.mean(ne[-100:]), (statistics.mean(coh[-100:]) if coh else None)

    ne_s, coh_s = _run(0.0, 1)
    ne_f, coh_f = _run(1.0, 1)
    f1 = ne_s > ne_f + 0.02
    print(f"   NE starved>fed:         {_ok(f1)}  ({ne_s:.4f} vs {ne_f:.4f}, Δ={ne_s-ne_f:+.4f})")
    f2 = (coh_s is None or coh_f is None) or (coh_s <= coh_f + 0.02)
    if coh_s is not None:
        print(f"   coherence starved≤fed:  {_ok(f2)}  ({coh_s:.4f} vs {coh_f:.4f})")

    checks = [a1, a2, a3, a4, a5, a6, b1, b2, c1, c2, c3, c4, d1, d2, d3, d4, e1, f1, f2]
    print(f"\n=== {sum(bool(x) for x in checks)}/{len(checks)} checks passed ===")


if __name__ == "__main__":
    main()
