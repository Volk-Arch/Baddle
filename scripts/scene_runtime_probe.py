"""scene_runtime_probe — the place memory as the RUNTIME actually runs it.

`scene_chunk_probe` and `carla_view_stream_probe` established what a view-stream needs by driving
the mechanism directly. This drives `SensorsMixin.see_place` — the live method, the one
`feed_visual_field` calls once per frame — so the thing being measured is the wiring, not a probe's
private reimplementation of it.

Ground truth is the ego's world position, which no visual feature can see: a recognised view has to
mean the car is back where that view was laid, not merely that two frames resembled each other.

Needs the two-lap capture: .venv-carla10/Scripts/python.exe scripts/carla_route_capture.py
Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/scene_runtime_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from api.runtime_sensors import SensorsMixin  # noqa: E402

DATA = os.path.join(_ROOT, "media", "carla_route")
NEAR_M = 10.0


class _Eye:
    """Just the organs `see_place` reaches for — the production method, bound to production adapters."""
    see_place = SensorsMixin.see_place
    _lay_stretch = SensorsMixin._lay_stretch   # the rung above a place — stretches of road
    _scene_layout = SensorsMixin._scene_layout

    def __init__(self):
        from adapters.phase_visual import RetinalPhaseAdapter
        from adapters.phase_chromatic import ChromaticPhaseAdapter
        self._cortical_visual_adapter = RetinalPhaseAdapter()
        self._cortical_chromatic_adapter = ChromaticPhaseAdapter()


def main():
    fp, pp = os.path.join(DATA, "frames.npy"), os.path.join(DATA, "poses.npy")
    if not (os.path.exists(fp) and os.path.exists(pp)):
        print("  [SKIP] no route capture — run scripts/carla_route_capture.py on .venv-carla10")
        return 1
    frames, poses = np.load(fp, mmap_mode="r"), np.load(pp)
    lap = poses[:, 3].astype(int)
    eye = _Eye()

    print(f"{len(frames)} frames · {int(lap.max())+1} laps × {int((lap == 0).sum())} steps "
          f"through the LIVE see_place\n")

    laid, seen = {}, []
    for i in range(len(frames)):
        r = eye.see_place(np.asarray(frames[i], dtype=float))
        v = r.get("view")
        if v is None:
            continue
        if r["known"]:
            seen.append((i, v))
        elif v not in laid:
            laid[v] = i

    lap1 = {v: i for v, i in laid.items() if lap[i] == 0}
    print("=== 1 · the runtime lays views down along the route ===")
    print(f"   views laid: {len(laid)} ({len(lap1)} on the first lap) · "
          f"recognitions: {len(seen)} ({sum(1 for i, _ in seen if lap[i] == 1)} on the second)")
    s1 = len(lap1) >= 5
    print(f"   {'PASS' if s1 else 'FAIL'} — a set of views, not a handful")

    print("\n=== 2 · a recognised view means «I am back where I saw this» ===")
    live = [(i, v) for i, v in seen if lap[i] == 1 and v in lap1]
    if not live:
        print("   FAIL — no second-lap recognition of a first-lap view")
        return 1
    dist = np.array([float(np.linalg.norm(poses[i, :2] - poses[lap1[v], :2])) for i, v in live])
    rng = np.random.default_rng(0)
    i0 = np.flatnonzero(lap == 0)
    null = np.array([float(np.linalg.norm(poses[i, :2] - poses[rng.choice(i0), :2]))
                     for i, _ in live])
    print(f"   second-lap recognitions of a first-lap view: {len(live)}")
    print(f"   distance to where it was laid: median {np.median(dist):6.1f} m · "
          f"{100*float((dist < NEAR_M).mean()):3.0f}% within {NEAR_M:.0f} m")
    print(f"   null (a random first-lap spot):  median {np.median(null):6.1f} m · "
          f"{100*float((null < NEAR_M).mean()):3.0f}% within {NEAR_M:.0f} m")
    s2 = np.median(dist) < 0.5 * np.median(null) and (dist < NEAR_M).mean() > 2 * max(
        float((null < NEAR_M).mean()), 1e-9)
    print(f"   {'PASS' if s2 else 'FAIL'} — the wired organ locates the car")

    print("\n=== verdict ===")
    ok = s1 and s2
    print(f"  {'PASS' if ok else 'FAIL'} — place memory is LIVE: one call per frame from "
          f"feed_visual_field, and what it returns means a place")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
