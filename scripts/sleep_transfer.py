"""Compare spontaneous behavior from the same physical start after a saved life.

No action replay. The observer below can see contact and held objects only after
respond() has produced the next setpoint. All four branches stay plastic.
"""
from __future__ import annotations

import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from house.runtime import Runtime
from memory.night import SLEEP_S
from world.room import RoomBody
from world.room_link import PORTS, SITES, Room


def _initial_digest(frame):
    s, h = frame.senses, frame.history
    digest = sha256()
    for block in (s.left, s.right, s.pcm, h.drive, h.body):
        digest.update(block.tobytes())
    if h.loads is not None:
        digest.update(h.loads.tobytes())
    return digest.hexdigest()


def branch(checkpoint, site, steps, sleep, clear):
    rt = Runtime(auto_load=False)
    if checkpoint is not None:
        rt._load_from_file(checkpoint, activate=False)
    bc = rt.substrate.belief_core
    if sleep:
        rt.sleep(SLEEP_S)
    if clear:
        bc.MM = bc._MM_tot = None
    body = RoomBody(rt)
    command = None
    held, grasps, commands = -1, [], []
    observed = error = 0.
    with Room(site) as room:
        for i in range(steps):
            frame = room.drive(command)
            if frame.history is None:
                raise RuntimeError("Drive history required")
            s = frame.senses
            if not i:
                initial = _initial_digest(frame)
            command, _ = body.respond(s, frame.history)
            commands.append([command[k] for k in PORTS])
            if body.comparison:
                observed += body.comparison["observed"]**2
                error += body.comparison["error"]**2
            obj = frame.state["held"]
            if obj != held and obj >= 0:
                grasps.append([i + 1, obj])
            held = obj
    return dict(initial=initial, grasps=grasps, touches=body.touches, path=frame.state["route"],
                relative_mse=error / observed if observed else None,
                intent_delta_rms=float(np.sqrt(np.mean(np.diff(commands, axis=0)**2))))


def compare(checkpoint, site, steps):
    digest = sha256(checkpoint.read_bytes()).hexdigest()
    runs = {}
    for name, source, sleep, clear in (("fresh", None, False, False),
                                        ("reload", checkpoint, False, False),
                                        ("sleep", checkpoint, True, False),
                                        ("sleep_clear_mm", checkpoint, True, True)):
        runs[name] = branch(source, site, steps, sleep, clear)
        print(name, runs[name], file=sys.stderr, flush=True)
        gc.collect()
    if len({r["initial"] for r in runs.values()}) != 1:
        raise ValueError("Different starting observations, do not compare")
    if digest != sha256(checkpoint.read_bytes()).hexdigest():
        raise ValueError("Checkpoint changed")
    return dict(checkpoint=digest, site=site, steps=steps, sleep_s=SLEEP_S, runs=runs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--site", choices=SITES, default="home")
    p.add_argument("--steps", type=int, default=64)
    args = p.parse_args()
    if args.steps < 2:
        p.error("Need two or more observations")
    print(json.dumps(compare(args.checkpoint, args.site, args.steps), indent=2, allow_nan=False))
