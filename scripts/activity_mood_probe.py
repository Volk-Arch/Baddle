"""activity_mood_probe — does acting ABOVE one's own level lift mood, and does the loop close? (Habr 1046820)

Igor's plan, the activity↔mood cycle. 1046820 (8000+ people, 320k ratings): physical activity ABOVE one's
PERSONAL baseline lifts mood/energy immediately, and the lifted mood drives more activity — a two-way,
self-sustaining loop, NOT intense exercise (a few hundred steps over the norm is enough). In Baddle the
«activity» is the autonomic drive firing: a drive fires only when its urge STANDS OUT over the substrate's
own recent urge baseline (`_urge_standout`, mean+kσ). That same standout (how far above the bar) now grades
a positive valence boost («движение бодрит»), closing activity → mood → DA (felt_baseline_offset lifts gain)
→ urges → activity. The mood→activity half already existed (valence → DA → urges); this adds the missing
activity→mood half. The loop self-limits: a sustained run of spikes raises the baseline → standout decays.

  A. GRADED       — a bigger activity-spike above baseline → a bigger standout → a bigger mood boost.
  B. SUBSTRATE-REL— the SAME urge is a spike on a LOW baseline (boost) but routine on a HIGH one (no boost):
                    «несколько сотен шагов СВЕРХ нормы», not an absolute level.
  C. LOOP CLOSES  — a valence boost lifts the felt-sense → felt_baseline_offset lifts gain (DA) → drive.
  D. SELF-LIMITS  — a sustained run of identical spikes raises the running baseline → standout decays to 0
                    (no runaway mania); energy cost is the other brake.

Offline char encoder — the wiring/dynamics, not semantics. Run:  python scripts/activity_mood_probe.py
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("BADDLE_TEXT_ENCODER", "char")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np

from process.autonomic import _urge_standout, _ACTIVITY_BOOST_SCALE, _ACTIVITY_BOOST_CAP, _URGE_WINDOW
from core.diffusion_dynamics import felt_baseline_offset


def _ok(c):
    return "PASS" if c else "**FAIL**"


def _seed_baseline(rt, level, n=_URGE_WINDOW):
    """Fill the urge history with a steady background at `level` (so the baseline IS that level)."""
    rt._autonomic_urge_hist = []
    for _ in range(n):
        _urge_standout(rt, level)


def _boost(surplus):
    return min(surplus, _ACTIVITY_BOOST_CAP) * _ACTIVITY_BOOST_SCALE


def main() -> None:
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    fails = []

    # ── A. graded — a bigger spike above the same baseline → a bigger standout/boost ──
    print("=== A. a bigger activity-spike above baseline → a bigger mood boost ===")
    _seed_baseline(rt, 0.30)
    s_small = _urge_standout(rt, 0.45)
    _seed_baseline(rt, 0.30)
    s_big = _urge_standout(rt, 0.70)
    print(f"   spike 0.45 → standout {s_small:.2f} boost {_boost(s_small):.3f} · "
          f"spike 0.70 → standout {s_big:.2f} boost {_boost(s_big):.3f}")
    a = s_big > s_small > 0.0
    print(f"   bigger spike lifts mood more   {_ok(a)}")
    if not a:
        fails.append(f"A: boost not graded by spike size ({s_small:.2f} vs {s_big:.2f})")

    # ── B. substrate-relative — same urge is a spike on a low baseline, routine on a high one ──
    print("\n=== B. substrate-relative — the SAME urge: a spike when idle, routine when already busy ===")
    _seed_baseline(rt, 0.30)
    s_low = _urge_standout(rt, 0.55)        # 0.55 well above a 0.30 norm → spike
    _seed_baseline(rt, 0.55)
    s_high = _urge_standout(rt, 0.55)       # 0.55 IS the norm → no standout
    print(f"   urge 0.55 on baseline 0.30 → standout {s_low:.2f} (boost {_boost(s_low):.3f}) · "
          f"on baseline 0.55 → standout {s_high:.2f}")
    b = s_low > 0.0 and s_high == 0.0
    print(f"   exceeding YOUR level boosts; matching it doesn't   {_ok(b)}")
    if not b:
        fails.append(f"B: not substrate-relative (low {s_low:.2f}, high {s_high:.2f})")

    # ── C. loop closes — a valence boost lifts felt → felt_baseline_offset lifts gain (DA) ──
    print("\n=== C. the loop closes — a mood boost lifts the DA gain baseline (→ more drive) ===")
    gain_neutral = float(felt_baseline_offset(np.zeros(3))[0])
    _seed_baseline(rt, 0.30)
    surplus = _urge_standout(rt, 0.70)
    rt.loop._pending_felt_valence = _boost(surplus)
    before = float(rt.loop.substrate.felt[0])
    rt.loop.tick(rng=np.random.default_rng(0))        # consume the evidence → felt-sense rises
    after = float(rt.loop.substrate.felt[0])
    gain_after = float(felt_baseline_offset(rt.loop.substrate.felt)[0])
    print(f"   felt valence {before:+.4f} → {after:+.4f}   DA-gain offset {gain_neutral:+.4f} → {gain_after:+.4f}")
    c = after > before and gain_after > 0.0
    print(f"   activity→mood→DA gain (loop closes)   {_ok(c)}")
    if not c:
        fails.append(f"C: the loop didn't close (felt {before:.4f}→{after:.4f}, gain {gain_after:.4f})")

    # ── D. self-limits — a sustained run of identical spikes raises the baseline → standout decays ──
    print("\n=== D. self-limiting — a sustained run of spikes raises the baseline → the boost fades ===")
    _seed_baseline(rt, 0.30)
    first = _urge_standout(rt, 0.70)
    for _ in range(_URGE_WINDOW):            # keep acting at 0.70 — it becomes the new normal
        _urge_standout(rt, 0.70)
    last = _urge_standout(rt, 0.70)
    print(f"   first 0.70 spike standout {first:.2f} → after a sustained run {last:.2f}")
    d = first > 0.0 and last < first
    print(f"   sustained activity stops boosting (no runaway)   {_ok(d)}")
    if not d:
        fails.append(f"D: boost didn't decay under sustained activity ({first:.2f} → {last:.2f})")

    print("\n=== verdict ===")
    if fails:
        print("  **FAIL** — the activity↔mood loop is off:")
        for f in fails:
            print(f"    ✗ {f}")
        sys.exit(1)
    print("  PASS — acting above one's OWN level lifts mood (graded, substrate-relative), the lift raises the")
    print("  DA gain that drives more activity (loop closes), and a sustained run self-limits. Behavioural")
    print("  activation, both spirals, no schedule — «движение бодрит» (1046820).")


if __name__ == "__main__":
    main()
