"""DISCOMFORT × OUTCOME → STAMP — the plasticity-gate (Igor 2026-07-22, «резонирует сильно»).

One principle: след = неудобство × пластичность. A tonic discomfort load lifts when the force lifts
and leaves no scar (chunk 1). But a load bound to a SURPRISING outcome — a hard corner that ended in
a crash, not one merely driven through — leaves a lasting felt-STAMP: the surprise is the plasticity
modulator (three-factor learning), so the felt-evidence deepens by surprise × load. «Всплеск,
который привёл к чему-то, оставляет больший след, чем перегрузка, которая ни к чему не привела.»

Isolated across three episodes (fresh substrate each, same seed, Δfelt[0] over the episode):
  A. a hard corner with NO outcome (surprise 0) — the tonic load lifts, leaving ≈ no stamp;
  B. an outcome on a STRAIGHT (surprise, but low load) — the baseline crash stamp;
  C. the SAME outcome mid-hard-corner (surprise × high load) — a DEEPER stamp than B.
C − B is the gate's own contribution (surprise × load); A shows load alone doesn't scar.

Run:  PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -u scripts/discomfort_stamp_probe.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from api.runtime import Runtime  # noqa: E402
from process.metadrive_world import MetaDriveWorld  # noqa: E402

DT = 0.06
RESULTS: list = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"   [{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def run_episode(hard_corner: bool, outcome: bool) -> float:
    """Fresh substrate → warm the rest-scale → one episode (a hard corner and/or a surprising
    outcome) → coast so the tonic load lifts → return the felt[0] change the episode left (the
    stamp; a tonic-only load returns ≈0, a gated one stays negative)."""
    rt = Runtime(auto_load=False)
    world = MetaDriveWorld(seed=0)
    rng = np.random.default_rng(0)
    for i in range(120):                              # warm-up: rest-scale learns the ordinary ride
        world.step(DT, steer=0.25 * math.sin(i / 8.0), throttle=0.4, driven=True)
        rt._feel_load(world.g_lat, world.g_lon)
        rt.loop.tick(dt=DT, rng=rng)
    felt0 = float(rt.substrate.felt[0])
    steer = 0.9 if hard_corner else 0.0
    for k in range(30):                              # the episode
        world.step(DT, steer=steer, throttle=0.3, driven=True)
        rt._feel_load(world.g_lat, world.g_lon)
        if outcome and k == 15:                      # the OUTCOME mid-episode — a surprising crash
            rt._appraise_and_apply(0.8)
        rt.loop.tick(dt=DT, rng=rng)
    for _ in range(80):                              # coast — the tonic load lifts
        world.step(DT, steer=0.0, throttle=0.0, driven=True)
        rt._feel_load(world.g_lat, world.g_lon)
        rt.loop.tick(dt=DT, rng=rng)
    return float(rt.substrate.felt[0]) - felt0


def main() -> None:
    print("=== DISCOMFORT × OUTCOME → STAMP (the plasticity-gate) ===\n")
    # D — control: felt drifts toward its ambient baseline every tick regardless of the episode.
    # The STAMP is Δfelt RELATIVE to this drift (the control carries the claim, not an absolute 0).
    d = run_episode(hard_corner=False, outcome=False)    # pure drift, no load, no outcome
    a = run_episode(hard_corner=True, outcome=False)     # load, NO outcome
    b = run_episode(hard_corner=False, outcome=True)     # outcome, low load
    c = run_episode(hard_corner=True, outcome=True)      # outcome × high load
    sa, sb, sc = a - d, b - d, c - d                     # stamps over the drift control
    print(f"   D  drift control             → Δfelt = {d:+.4f}")
    print(f"   A  hard corner, no outcome   → stamp = {sa:+.4f}")
    print(f"   B  outcome on a straight     → stamp = {sb:+.4f}")
    print(f"   C  outcome mid-hard-corner   → stamp = {sc:+.4f}")
    print(f"   gate contribution (C − B)    = {c - b:+.4f}\n")

    check("A. a hard corner with NO outcome leaves ≈ no stamp (tonic load lifts, doesn't scar)",
          abs(sa) < 0.0015, f"stamp={sa:+.4f} vs drift")
    check("B. an outcome leaves a stamp", sb < -0.0005, f"stamp={sb:+.4f}")
    check("C. the SAME outcome under load stamps DEEPER (surprise × load)",
          c < b - 0.0015, f"C stamp={sc:+.4f} < B stamp={sb:+.4f}")
    check("gate: the load's own contribution (C−B) exceeds the bare crash (B−D)",
          abs(c - b) > abs(sb), f"|C−B|={abs(c - b):.4f} > |B−D|={abs(sb):.4f}")

    print("\n" + "=" * 64)
    print(f"DISCOMFORT STAMP: {sum(RESULTS)}/{len(RESULTS)} green")
    print("=" * 64)
    if not all(RESULTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
