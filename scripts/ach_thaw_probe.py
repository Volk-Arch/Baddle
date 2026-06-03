"""ACh-thaw probe — the felt-sense timescale is state-dependent.

Run from repo root:  python scripts/ach_thaw_probe.py

The felt-sense decay is the universal KERNEL_DECAY_PER_TICK (~4h horizon). The
ACh-thaw makes a learning/surprise moment transiently re-open the feeling:
idle/calm mood is sticky (holds for hours), an actively-surprised one is labile.

The thaw is the phasic-ACh injection (AROUSAL_ACH·surprise) handed in by
`_appraise_and_apply` as evidence (`_pending_felt_thaw`), NOT a threshold on the
chem[3] readout. Phase 0 is the diagnostic that justifies the source: the
autonomous chem-noise on chem[3] is as large AND as inertial as a real phasic
bump, so no chem-readout gate can tell a calm drift from a jolt.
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

from core.appraisal import AROUSAL_ACH
from core.diffusion_dynamics import autonomous_baseline
from core.main_loop import MainLoop
from core.soul import Substrate
from core.suppression_posterior import KERNEL_DECAY_PER_TICK


def _baseline_ach(sub: Substrate) -> float:
    phases = sub.timewaves.phases()
    b = autonomous_baseline(
        circadian_phase=float(phases[0]), energy=sub.energy, felt=sub.felt,
        ultradian_phase=float(phases[1]), infradian_phase=float(phases[2]),
    )
    return float(b[3])


def _ok(cond: bool) -> str:
    return "PASS" if cond else "**FAIL**"


def main() -> None:
    print("=== 0. why not a chem[3]-readout gate: noise ≈ jolt, in size AND time ===")
    sub = Substrate.fresh(seed=42)
    loop = MainLoop(sub)
    rng = np.random.default_rng(0)
    for _ in range(500):
        loop.tick(rng=rng)
    calm = []
    for _ in range(8000):
        loop.tick(rng=rng)
        calm.append(float(loop.state.chem[3]) - _baseline_ach(sub))
    calm = np.array(calm)
    calm -= calm.mean()
    ac = [float(np.corrcoef(calm[:-k], calm[k:])[0, 1]) for k in (1, 5, 13, 30, 60)]
    print(f"   calm phasic-ACh std={calm.std():.4f}  "
          f"(a typical surprise=0.3 injects only AROUSAL_ACH·0.3={AROUSAL_ACH*0.3:.4f})")
    print(f"   calm autocorr lags[1,5,13,30,60]: {[round(v, 2) for v in ac]}")
    # jolt signature: half-life of a real bump's decay
    sub1 = Substrate.fresh(seed=7)
    loop1 = MainLoop(sub1)
    rng1 = np.random.default_rng(7)
    for _ in range(500):
        loop1.tick(rng=rng1)
    loop1.state.chem[3] = float(np.clip(
        loop1.state.chem[3] + AROUSAL_ACH * 1.0, 0.05, 1.45))
    peak = float(loop1.state.chem[3]) - _baseline_ach(sub1)
    jt = []
    for _ in range(80):
        loop1.tick(rng=rng1)
        jt.append(float(loop1.state.chem[3]) - _baseline_ach(sub1))
    jt = np.array(jt)
    hl = int(np.argmax(jt <= peak / 2)) if np.any(jt <= peak / 2) else len(jt)
    print(f"   jolt(surprise=1.0) phasic peak={peak:.4f}, half-life≈{hl} ticks")
    print(f"   -> noise decorrelates over ~30 ticks; jolt halves in ~{hl}. Same "
          f"size, same timescale → a chem-readout threshold can't separate them.")
    print("      That is why the thaw is taken at the appraisal source instead.")

    print("\n=== 1. wiring: _appraise_and_apply hands the thaw in; tick consumes it ===")
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt.loop._pending_felt_thaw = None
    rt._appraise_and_apply(0.6)            # a surprising input
    w1 = abs((rt.loop._pending_felt_thaw or 0.0) - AROUSAL_ACH * 0.6) < 1e-9
    print(f"   surprise=0.6 → pending thaw = AROUSAL_ACH·0.6: {_ok(w1)}  "
          f"({rt.loop._pending_felt_thaw})")
    rt.loop.tick(rng=np.random.default_rng(0))
    w2 = rt.loop._pending_felt_thaw is None
    print(f"   tick consumed + cleared the pending thaw:       {_ok(w2)}")
    rt.loop.tick(rng=np.random.default_rng(1))
    w3 = rt.loop._pending_felt_thaw is None
    print(f"   an idle tick injects no thaw (stays None):       {_ok(w3)}")

    print("\n=== 2. acceptance: idle mood is sticky, a surprised one is labile ===")
    # Agency precision is the clean probe: on idle the agency axis gets NO
    # evidence (a_ev = nan) so it only decays — the thaw shows up directly,
    # un-masked by the ambient valence/burnout evidence that re-feeds the others.
    def _prime(seed: int, n: int = 1500):
        s = Substrate.fresh(seed=seed)
        lp = MainLoop(s)
        rg = np.random.default_rng(seed)
        for _ in range(n):
            lp._pending_felt_agency = 0.6   # sustained → precision[1] climbs
            lp.tick(rng=rg)
        return s, lp, rg

    M = 3000  # ~10 min @5Hz
    subC, loopC, rngC = _prime(11)
    precC0 = float(subC.felt_precision[1])
    for _ in range(M):
        loopC.tick(rng=rngC)                # pure idle — no input, no thaw
    keptC = float(subC.felt_precision[1]) / precC0

    subS, loopS, rngS = _prime(11)
    precS0 = float(subS.felt_precision[1])
    n_ev = 0
    for i in range(M):
        if i % 150 == 0:                    # a surprising input every ~30s
            loopS._pending_felt_thaw = AROUSAL_ACH * 1.0   # what appraisal would set
            n_ev += 1
        loopS.tick(rng=rngS)
    keptS = float(subS.felt_precision[1]) / precS0

    pure = (1.0 - KERNEL_DECAY_PER_TICK) ** M
    print(f"   primed precision[1] ≈ {precC0:.0f}")
    print(f"   idle  {M} ticks: kept {keptC*100:.1f}%  (pure-decay {pure*100:.1f}%)")
    print(f"   surprised {M} ticks ({n_ev} jolts): kept {keptS*100:.1f}%")
    print(f"   -> idle stays sticky (no calm-leak, kept ≈ pure-decay): "
          f"{_ok(abs(keptC - pure) < 0.005)}")
    print(f"   -> surprise re-opens it (kept_surprised < kept_idle): "
          f"{_ok(keptS < keptC - 0.1)}")
    # effective mood half-life, to read the timescale directly
    hlC = np.log(2) / (-np.log(keptC) / M) / 5 / 3600 if keptC < 1 else float("inf")
    print(f"   idle effective mood half-life ≈ {hlC:.1f} h "
          f"(state-dependent: shorter under sustained surprise)")


if __name__ == "__main__":
    main()
