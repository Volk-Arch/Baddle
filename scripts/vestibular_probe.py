"""VESTIBULAR felt-sense — the body feels the G the eye can't see (Igor 2026-07-21).

A camera cannot feel a corner throw you sideways or a brake shove you forward — that is the
otoliths' job, and the substrate had no such sense. `DriveWorld.step` now exposes the specific
force it already computes (lateral = centripetal yaw_rate·speed, longitudinal = Δspeed/dt), and
`_feel_load` reads its magnitude as bodily load: a sustained excess over the body's OWN recent ride
is DISCOMFORT (negative valence), a sharp spike STARTLES (NE) — the same two-bar, substrate-relative
shape the offroad surface uses. Not the map's curvature: the felt throw is driven by the car's own
rotation, so it is a BODY sense, not a road reading.

The claim, isolated per frame (pending-valence evidence read before any tick consumes it):
  A. a straight ride is COMFORTABLE — g within the body's usual range lays no negative valence;
  B. a sharp turn is MORE uncomfortable than an ordinary one (excess is judged vs the own ride);
  C. a hard brake also registers — longitudinal load, not only cornering;
  D. a sharp maneuver STARTLES (NE aperture) more than the ordinary ride;
  E. valence RECOVERS on return to straight — the load was a state, not a scar.

Warm-up drives ORDINARY road first (gentle varying steer): without a realistic G distribution the
first turn would read as an infinite excess (the «no distribution → extreme» trap this project keeps
finding). Comfort is being WITHIN one's own ride, so the body must first have a ride.

Run:  PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -u scripts/vestibular_probe.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from api.runtime import Runtime  # noqa: E402
from process.drive_world import DriveWorld  # noqa: E402

NE_AXIS = 2          # chem aperture axis (see _appraise_and_apply: «aperture[NE]=2»)
DT = 0.06            # thin cadence, as drive_runner

RESULTS: list = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append(bool(ok))
    print(f"   [{'PASS' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def drive_frame(rt, world, steer: float, throttle: float):
    """One controlled step + a DIRECT vestibular read. Returns (g, v_ev, dNE) for THIS frame in
    isolation. We call `_feel_load` directly rather than through `feed_video_frame` on purpose:
    the visual path writes the SAME pending-valence from its own novelty appraisal, which would
    drown the G signal we are testing. Vision is a separate tract; the runtime wiring that hands
    world.g_lat/g_lon into `_feel_load` is verified by the code path, not measured here. Pending
    valence is zeroed first so we read the organ's own per-frame contribution; ΔNE is the startle
    (only `_feel_load`'s own appraisal touches chem on this path)."""
    rt.loop._pending_felt_valence = 0.0
    ne0 = float(rt.loop.state.chem[NE_AXIS])
    world.step(DT, steer=steer, throttle=throttle, driven=True)
    rt._feel_load(world.g_lat, world.g_lon)
    g = math.hypot(world.g_lat, world.g_lon)
    v_ev = float(rt.loop._pending_felt_valence or 0.0)
    dne = float(rt.loop.state.chem[NE_AXIS]) - ne0
    return g, v_ev, dne


def phase(rt, world, steer: float, throttle: float, n: int, label: str):
    gs, vs, nes = [], [], []
    for _ in range(n):
        g, v, dne = drive_frame(rt, world, steer, throttle)
        gs.append(g); vs.append(v); nes.append(dne)
    gs, vs, nes = np.array(gs), np.array(vs), np.array(nes)
    ne_lvl = float(rt.loop.state.chem[NE_AXIS])
    print(f"   {label:<28} G={gs.mean():.3f}  valence-ev={vs.mean():+.3f}  "
          f"ΣΔNE={nes.sum():+.3f}  NE={ne_lvl:.3f}")
    return gs, vs, nes


def main() -> None:
    print("=== VESTIBULAR felt-sense — the body feels the G the eye can't ===\n")
    rt = Runtime(auto_load=False)
    world = DriveWorld(seed=0)

    # SANITY — is the startle path (NE bump via _appraise_and_apply) even live on this cold rt?
    ne_before = float(rt.loop.state.chem[NE_AXIS])
    rt._appraise_and_apply(0.5)
    ne_after = float(rt.loop.state.chem[NE_AXIS])
    print(f"   sanity: _appraise_and_apply(0.5) moved NE {ne_before:.3f} → {ne_after:.3f} "
          f"(Δ{ne_after - ne_before:+.3f})\n")

    # WARM-UP — ordinary road: gentle varying steer builds the body's OWN G distribution so «excess»
    # has a baseline to be judged against (else the first turn = infinite excess).
    warm_g = []
    for i in range(160):
        g, _, _ = drive_frame(rt, world, 0.25 * math.sin(i / 8.0), 0.4)
        warm_g.append(g)
    warm_g = np.array(warm_g[40:])   # after the organ's own warm-up window fills
    print(f"   warm-up ordinary ride: G median={np.median(warm_g):.3f}  "
          f"MAD={np.median(np.abs(warm_g - np.median(warm_g))):.3f}  max={warm_g.max():.3f}\n")

    # PHASES — each isolated, controlled, deterministic
    _, v_straight, ne_straight = phase(rt, world, 0.0, 0.3, 30, "straight")
    _, v_gentle, _ = phase(rt, world, 0.25, 0.3, 25, "gentle turn (in-distribution)")
    _, v_sharp, ne_sharp = phase(rt, world, 0.9, 0.3, 25, "sharp turn")
    _, v_brake, _ = phase(rt, world, 0.0, -1.0, 12, "hard brake")
    _, v_return, _ = phase(rt, world, 0.0, 0.4, 40, "return to straight")

    # NOTE — the probe never ticks the loop, so NE only rises, never relaxes: after the sharp turn
    # NE pins to its 1.45 ceiling, and the brake's real startle then reads ΔNE≈0 (saturated, not
    # absent). The startle mechanism is shown live on the sharp turn (NE 0.56 → 1.45); in a real run
    # denoising relaxes NE between ticks. So D is asserted on the sharp turn, where NE has headroom.
    print("\n=== claims ===")
    check("A. a straight ride lays no G discomfort (comfortable within own range)",
          v_straight.mean() > -0.01, f"valence-ev={v_straight.mean():+.3f}")
    check("B. a sharp turn is more uncomfortable than an ordinary one",
          v_sharp.mean() < v_gentle.mean() - 0.02,
          f"sharp={v_sharp.mean():+.3f} < gentle={v_gentle.mean():+.3f}")
    check("C. a hard brake registers as bodily load (longitudinal)",
          v_brake.mean() < -0.01, f"valence-ev={v_brake.mean():+.3f}")
    check("D. a sharp maneuver startles (NE) more than the ordinary ride",
          ne_sharp.sum() > ne_straight.sum() + 0.01,
          f"sharp ΣΔNE={ne_sharp.sum():+.3f} vs straight {ne_straight.sum():+.3f}")
    check("E. valence recovers on return to straight (a state, not a scar)",
          v_return[-10:].mean() > v_sharp.mean() + 0.02,
          f"return={v_return[-10:].mean():+.3f} > sharp={v_sharp.mean():+.3f}")

    print("\n" + "=" * 64)
    print(f"VESTIBULAR: {sum(RESULTS)}/{len(RESULTS)} green")
    print("=" * 64)
    if not all(RESULTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
