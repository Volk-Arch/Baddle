"""External wrist, chassis and support calibration. Never starts a learner.

Run with python scripts/load_probe.py OUTPUT [--before OLD_PROBE_FOLDER].
The old folder, if supplied, is replayed from its exact snapshots and currents.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from world.room_link import DT, DUAL_PORTS, DUAL_SENSES, LOAD_SENSES, SUBSTEPS, Room, installation

CASES = ("single", "mirror", "free", "symmetric", "side-wall", "side-free", "hold", "empty")
FRONT, SIDE, RADIUS = 87.10, 2.90, .089  # Inner faces of the tables room and the palm collider, m.


def fixture(seed, case):
    """Equal initial joints apart from the mirrored/retracted hand. No contact at t=0."""
    if case not in CASES or seed.get("spawn") != "tables":
        raise ValueError("Expected the two-table chamber and a known fixture")
    s = deepcopy(seed)
    if case in ("hold", "empty"):
        # Both wrists start open. Shift only the free ball in the sham.
        geom = s["tables"]
        x, y, z = geom["a"]
        s["left_hand"] = [x, y, z+.175]
        s["left_target"] = np.subtract(s["left_hand"], s["pose"]).tolist()
        s["props"][geom["ball"]][0] = geom["a" if case == "hold" else "b"].copy()
        return s
    lateral = case.startswith("side")
    # Clear the tables even if the robot yaws. Leave a 2 mm gap before the pulse.
    if lateral:
        x = SIDE - RADIUS - .47 - .002 if case == "side-wall" else 1.45
        z = 91.50
    else:
        x = 1.65
        z = 90.70 if case == "free" else FRONT + RADIUS + .52 + .002
    s.update(pose=[x, 0., z], yaw=0., head=[0., 0., 0.])
    for prefix, sign in (("", 1), ("left_", -1)):
        active = case == "symmetric" or sign == (-1 if case == "mirror" else 1)
        dx = .47 if lateral and sign == 1 else .22 * sign
        depth = .45 if lateral else (.52 if active else .32)
        s[prefix+"target"] = [dx, .93, -depth]
        s[prefix+"hand"] = [x+dx, .93, z-depth]
    return s


def excitation(case):
    """Open-loop. No sensor value is used to adjust the commands."""
    for frame in range(28):
        u = dict.fromkeys(DUAL_PORTS, 0.)
        if case in ("hold", "empty"):
            u.update(left_slide=.04, left_reach=.57, left_lift=.744 if frame < 10 else 1.,
                     left_grip=.6 if frame < 20 else 0.)
            yield u
            continue
        u.update(lift=.56, left_lift=.56)  # Keep the wrists level with their shoulders.
        if case.startswith("side"):
            # Normal pressure, then tangential travel under load, then withdrawal.
            u.update(slide=1. if frame < 20 else -.25, reach=.26, left_reach=.26)
            if frame >= 10:
                u["lift"] = .85
        else:
            u["left_reach" if case == "mirror" else "reach"] = 1.
            if case == "symmetric":
                u["left_reach"] = 1.
            if frame >= 10:
                u["drive"] = .25
        yield u


def columns(names, rows):
    return dict(zip(names, np.concatenate(rows).T.tolist(), strict=True))


def run_case(start, commands):
    """Record current, motion and signed reactions separately on every physics tick."""
    drive, body, loads, frames = [], [], [], []
    commands = list(commands)
    with Room(dual=True, effort=True, resume=start) as room:
        for command in commands:
            frame = room.drive(command)
            h, s = frame.history, frame.state
            if (h.ticks != SUBSTEPS or h.previous_ticks or not s["servo"]["effort"]
                    or h.loads is None or h.loads.shape != (SUBSTEPS, len(LOAD_SENSES))):
                raise RuntimeError("Expected one complete effort exposure with all load channels")
            drive.append(h.drive)
            body.append(h.body)
            loads.append(h.loads)
            dx, _, dz = np.subtract(s["pose"], start["pose"])
            yaw = start["yaw"]
            ball = s["tables"]["ball"]
            frames.append(dict(t=(len(frames)+1)*DT, pose=s["pose"], yaw=s["yaw"]-yaw,
                               forward=float(-dx*math.sin(yaw)-dz*math.cos(yaw)),
                               ball=s["props"][ball][0], held=ball in (s["held"], s["left_held"]),
                               hand=s["hand"], left_hand=s["left_hand"]))
    return dict(start=start, end=s, frames=frames, commands=commands, copy=columns(DUAL_PORTS, drive),
                body=columns(DUAL_SENSES, body), loads=columns(LOAD_SENSES, loads))


def snapshot(trace, index):
    """Measured at the last physics tick of an exposure. Current and load are not speeds."""
    pose = trace["frames"][index]
    k = (index+1) * SUBSTEPS - 1
    b = trace["body"]
    return dict(t=pose["t"], forward=pose["forward"], yaw=pose["yaw"], height=pose["hand"][1],
                depth=b["reach"][k]*1.19, left_depth=b["left_reach"][k]*1.19,
                speed=b["speed"][k], touch=b["touch"][k], left_touch=b["left_touch"][k],
                bump=b["bump"][k], held=pose["held"], ball_y=pose["ball"][1],
                loads={name: v[k] for name, v in trace["loads"].items()})


def replay(before, out):
    """Preserve the old oblique approach in the comparison, distinct from the normal probes."""
    comparison = {}
    for path in sorted(before.glob("*-trace.json")):
        key = path.name.removesuffix("-trace.json")
        first = json.loads((before / f"{key}-start.json").read_bytes())
        rows = json.loads(path.read_bytes())
        current = run_case(first, [row["command"] for row in rows])
        save(out / f"repeat-{key}.json", current)
        pairs = []
        for i, row in enumerate(rows):
            old = row["instantaneous"][-1]
            new = snapshot(current, i)
            pairs.append(dict(t=row["t"], before_m=row["forward"], after_m=new["forward"],
                              before_speed=old["speed"], after_speed=new["speed"],
                              before_depth=row["depth"], after_depth=new["depth"],
                              before_touch=old["touch"], after_touch=new["touch"]))
        comparison[key] = pairs
    if not comparison:
        raise ValueError("No archived traces to compare")
    return comparison


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf8")


def sources():
    world, _ = installation()
    files = sorted(world.glob("*.gd"))
    files.extend((ROOT / "world/room_link.py", Path(__file__)))
    return {f.name: sha256(f.read_bytes()).hexdigest() for f in files}


def run(out=None, before=None, *, transfer_reach=None):
    if transfer_reach is not None and (out is None or not 0 < transfer_reach < 1):
        raise ValueError("A transfer recording needs an output directory and 0 < reach < 1")
    if out is not None:
        out.mkdir(parents=True, exist_ok=False)
    hashes = sources()
    with Room("tables", dual=True, effort=True) as sim:
        seed = sim.drive().state
    traces = {}
    for case in CASES:
        trace = run_case(fixture(seed, case), excitation(case))
        traces[case] = trace
        if out is not None:
            save(out / f"{case}.json", trace)
    if out is not None:
        if transfer_reach is not None:
            transfer = out / "transfer"
            transfer.mkdir()
            # Change one current only. Replay from each recorded start, before contact.
            for case in ("single", "free"):
                trace = traces[case]
                commands = [dict(row, reach=transfer_reach) for row in trace["commands"][:2]]
                save(transfer / f"{case}.json", run_case(trace["start"], commands))
        if before is not None:
            save(out / "comparison.json", replay(before, out))
        result = {case: [snapshot(t, i) for i in (9, 14, 18, 19, 27)] for case, t in traces.items()}
        save(out / "summary.json", dict(sources=hashes, results=result, transfer_reach=transfer_reach))
    if sources() != hashes:
        raise RuntimeError("World or recorder changed during the comparison")
    return traces


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--before", type=Path)
    parser.add_argument("--transfer-reach", type=float, help="Record a second wall/air pair in OUTPUT/transfer")
    args = parser.parse_args()
    run(args.output, args.before, transfer_reach=args.transfer_reach)
    print(args.output / "summary.json")
