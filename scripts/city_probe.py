"""Run the real city loop without a browser or user memory, save, restart and verify continuity."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from api.rewind_export import export_html
from house.runtime import Runtime
from world.room import RoomRun
from world.room_link import SITES


def run(rt, site, frames):
    active = RoomRun(rt, spawn=site)
    active.start()
    deadline = time.monotonic() + 90 + frames * 5
    try:
        while active.frames < frames and active.is_alive() and time.monotonic() < deadline:
            time.sleep(.02)
    finally:
        active.stop(15)
    if active.error or active.is_alive() or not active.paired or active.frames < frames:
        raise RuntimeError(active.error_tb or active.state())
    return active


def check(site, steps, out):
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "isolated.baddle"
        first = Runtime(data_path=path, auto_load=False)
        active = run(first, site, steps)
        initial = first.world_state["physics"]
        saved = first.save()
        if not saved["ok"]:
            raise RuntimeError(saved["error"])
        with (out / "Drive.html").open("wb") as fp:
            fp.writelines(export_html(active.rewind.snapshot()))
        report = dict(site=site, steps=active.frames, range=active.rewind.limits(),
                      regions=sorted({e.region for e in active.rewind.snapshot()}),
                      stats=active.stats, ticks=initial["ticks"])
        del active, first
        import gc
        gc.collect()
        second = Runtime(data_path=path, auto_load=True)
        loaded = second.world_state["physics"]
        if loaded["ticks"] != initial["ticks"] or loaded["in_car"] != initial["in_car"]:
            raise AssertionError("Lost world state")
        for key in ("pose", "car", "hand", "target"):
            if any(abs(a-b) > 1e-5 for a,b in zip(initial[key], loaded[key])):
                raise AssertionError(key)
        continued = run(second, "continue", 20)
        ticks = second.world_state["physics"]["ticks"]
        if ticks != loaded["ticks"] + round(continued.sim_time * 60):
            raise AssertionError("Wrong simulation time after restart")
        report.update(resumed_steps=continued.frames, resumed_ticks=ticks,
                      resumed_stats=continued.stats)
        (out / "drive.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"{site} {report['steps']} + {continued.frames} steps, "
              f"{report['stats']['route']:.2f} -> {continued.stats['route']:.2f} m, "
              f"{report['stats']['updates']} updates, {len(report['regions'])} camera stations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", choices=SITES, default="track")
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    check(args.site, args.steps, args.output)
