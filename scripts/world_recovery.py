"""Matched perturbations of the World, with camera replay only before release.

Run python -m scripts.world_recovery scratchpad/recovery-01 --smoke.
Add --practice 72 to replay a balanced sensorimotor session before the
familiar view. The recording ends at zero drive in a separate park instance.
The observer moves the world once, before the first free exposure. No target,
state, score or corrective instruction enters the body. Tests recovery from a
familiar state, not acquisition of a preference for one state over another.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import gc
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from world.room_link import DT, DUAL_PORTS, PHYSICS_HZ, SUBSTEPS, Room


# Stimulus amplitudes in the apparatus, never in the incoming observation.
CASES = {"yaw": ("park", math.radians(15), "rad"),
         "hand": ("park", .08, "m"),
         "tilt": ("tilt", math.radians(12), "rad")}
SIGNS = {"sham": 0, "minus": -1, "plus": 1}


def rotate(vector, angle):
    x, y, z = vector
    c, s = math.cos(angle), math.sin(angle)
    return np.array([c*x + s*z, y, -s*x + c*z])


def coordinate(state, case):
    if case == "yaw":
        return state["yaw"]
    if case == "hand":
        local = rotate(np.subtract(state["hand"], state["pose"]), -state["yaw"])
        return float(local[0])
    if case == "tilt":
        return state["props"][state["tilt"]["book"]][1][2]
    raise ValueError("Unknown apparatus")


def error(value, reference, case):
    delta = value - reference
    return delta if case == "hand" else math.remainder(delta, math.tau)


def perturb(state, case, sign):
    """Change one physical coordinate, preserving posture in the base frame."""
    site, step, _ = CASES[case]
    if sign not in SIGNS.values() or state["spawn"] != site:
        raise ValueError("Invalid perturbation")
    if state["held"] >= 0 or state["left_held"] >= 0 or state["in_car"]:
        raise ValueError("Expected an unattached body")
    out = deepcopy(state)
    if not sign:
        return out
    change = step * sign
    if case == "yaw":
        out["yaw"] = math.remainder(state["yaw"] + change, math.tau)
        # Hands are world positions, targets are already in base coordinates.
        for key in ("hand", "left_hand"):
            local = np.subtract(state[key], state["pose"])
            out[key] = (state["pose"] + rotate(local, change)).tolist()
    elif case == "hand":
        out["hand"] = (state["hand"] + rotate([change, 0, 0], state["yaw"])).tolist()
        out["target"][0] += change
    else:
        i = state["tilt"]["book"]
        out["props"][i][1][2] += change
        # The other two entries are observer readouts. Godot restores props.
        out["tilt"]["angle_rad"] = coordinate(out, case)
        out["tilt"]["angle_deg"] = math.degrees(out["tilt"]["angle_rad"])
    return out


def repeated_event(active, passive):
    """Two same-sign book motions at separate contact onsets, after rest.

    Conservatively exclude the release and inertial tails. The hand contact
    channel does not identify an object, so these are candidate events only.
    """
    quiet = 0
    onset = None
    events = []
    for i in range(1, len(active)):
        now, prev = active[i], active[i-1]
        p, p0 = passive[i], passive[i-1]
        still = (abs(now["error"] - prev["error"]) <= math.radians(.1)
                 and abs(p["error"] - p0["error"]) <= math.radians(.1))
        if not now["touch"]:
            quiet = quiet + 1 if still else 0
            onset = None
            continue
        if quiet >= 3:
            onset = i-1
        quiet = 0
        if onset is None:
            continue
        travel = now["error"] - active[onset]["error"]
        if abs(p["error"] - passive[onset]["error"]) > math.radians(.5):
            onset = None
        elif abs(travel) >= math.radians(3):
            events.append(dict(onset_tick=active[onset+1]["tick"], tick=now["tick"],
                               delta_deg=math.degrees(travel)))
            onset = None
    signs = [math.copysign(1, e["delta_deg"]) for e in events]
    return dict(events=events, repeated_sign=len(set(signs)) < len(signs))


def compare(case, branches):
    """Signed response relative to both passive mechanics and spontaneous drift."""
    step = CASES[case][1]
    residual = {}
    results = {}
    for label in SIGNS:
        pair = branches[label]
        a, p = pair["active"], pair["passive"]
        if not a or [r["tick"] for r in a] != [r["tick"] for r in p]:
            raise ValueError("Unmatched physics clocks")
        active = np.array([r["error"] for r in a])
        passive = np.array([r["error"] for r in p])
        residual[label] = active - passive
        results[label] = dict(final_active=float(active[-1]), final_passive=float(passive[-1]),
                              mean_absolute_gain=float(np.mean(abs(passive)-abs(active))))
        if case == "tilt":
            results[label]["repeat"] = repeated_event(a, p)
    for label in ("minus", "plus"):
        response = -SIGNS[label] * (residual[label] - residual["sham"]) / step
        results[label]["mean_opposition"] = float(response.mean())
    return dict(branches=results,
                opposes_both=all(results[k]["mean_opposition"] > 0 for k in ("minus", "plus")),
                closer_both=all(results[k]["mean_absolute_gain"] > 0 for k in ("minus", "plus")))


def fingerprint(frame):
    digest = sha256()
    h, s = frame.history, frame.senses
    for data in (s.left, s.right, s.pcm, h.body, h.drive, h.loads, h.force, h.power):
        digest.update(data.tobytes())
    return digest.hexdigest()


def excitation(count, seed):
    """Random simultaneous pulses paired with equally long sign reversals."""
    if count < 2:
        raise ValueError("Need at least one signed pair")
    rng = np.random.default_rng(seed)
    half = count // 2
    # At least one independent direction per port when the budget permits.
    pairs = min(half, max(len(DUAL_PORTS), math.ceil(half/3)))
    rows = np.zeros((count, len(DUAL_PORTS)))
    start = 0
    for pair in range(pairs):
        width = half//pairs + int(pair < half % pairs)
        pulse = rng.uniform(-.65, .65, len(DUAL_PORTS))
        rows[start:start+width] = pulse
        rows[start+width:start+2*width] = -pulse
        start += 2*width
    return rows  # an odd final frame is neutral


def practice(count, seed):
    """Acquire once. Synchronous recording fixes all six ticks of each pulse.

    Include a leading reference and the measured release. No response from
    the learner is sent back here. Only actual recordings enter its prefix.
    """
    rows = excitation(count, seed)
    frames = []
    with Room("park", dual=True, effort=True, muscles=True, continuous=False) as room:
        frames.append(room.drive())
        for row in [*rows, np.zeros(len(DUAL_PORTS))]:
            frame = room.drive(dict(zip(DUAL_PORTS, row.tolist(), strict=True)))
            history = frame.history
            if (history.ticks != SUBSTEPS or history.previous_ticks != 0 or
                    not np.allclose(history.drive, row, atol=1e-7, rtol=0)):
                raise RuntimeError("Practice was not delivered on the requested physics ticks")
            frames.append(frame)
    return frames


def capture(site, count):
    """No motor instruction while collecting the common sensory history."""
    with Room(site, dual=True, effort=True, muscles=True, continuous=True) as room:
        room.start_stream()
        for _ in range(round(2/DT)):  # settle the mechanical rest pose
            room.exposure()
        return [room.exposure() for _ in range(count)]


def mm_state(bc):
    norm = 0. if bc.MM is None else float(bc._MM_tot.norm().item())
    return dict(mm_nonempty=norm > 0., mm_norm=norm)


def familiarise(prefix, seed, training=()):
    from house.runtime import Runtime
    from scripts.checks import NOON_S, pin
    from world.room import RoomBody

    pin(seed)
    rt = Runtime(auto_load=False)
    rt.night.entrain(NOON_S)
    rt.llm_gateway.config.api_url = ""
    bc = rt.substrate.belief_core
    rt.use_text_labels = bc._use_labels = False
    rt.speech_mode = "wave"
    body = RoomBody(rt, dual=True, effort=True)
    digest = sha256()
    def replay(sequence):
        for frame in sequence:
            command, _ = body.respond(frame.senses, frame.history)
            digest.update(np.asarray(list(command.values()), dtype="<f8").tobytes())

    replay(training)
    after_practice = mm_state(bc)
    if training:
        # The park recorder and the test room are different physical
        # sessions. Their discontinuity is not a consequence of the last
        # motor pulse. Keep learned bonds, discard waves in transit.
        bc.wake_at(rt._clock)
        body = RoomBody(rt, dual=True, effort=True)
    replay(prefix)
    for field in (bc.H, bc.expectation(), bc._motor_wave, bc._MM_tot if bc.MM is not None else None):
        if field is not None:
            digest.update(field.detach().cpu().numpy().tobytes())
    return body, digest.hexdigest(), dict(after_practice=after_practice, **mm_state(bc))


def trial(start, reference, case, count, body, wall_hz, continuous):
    """Read one stereo exposure and all its physics ticks before responding."""
    rows = []
    baseline = coordinate(reference.state, case)
    command = None
    first = None
    # Only a neutral cable and outputs from *earlier free exposures* are legal.
    issued = {(0.,) * len(DUAL_PORTS)}
    with Room(resume=deepcopy(start), dual=True, effort=True, muscles=True,
              continuous=continuous, wall_hz=wall_hz) as room:
        if continuous:
            room.start_stream()
        for i in range(count):
            frame = room.exposure() if continuous else room.drive(command)
            tick = frame.state["ticks"] - start["ticks"]
            if tick != (i+1)*SUBSTEPS or frame.history.ticks != SUBSTEPS:
                raise RuntimeError("Unexpected exposure interval")
            if not i:
                first = fingerprint(frame)
            if any(tuple(row) not in issued for row in frame.history.drive):
                raise RuntimeError("An external command reached the free interval")
            if body is not None:
                command, _ = body.respond(frame.senses, frame.history)
                issued.add(tuple(np.asarray([command[k] for k in DUAL_PORTS], dtype=np.float32)))
                if continuous and i+1 < count:
                    room.actuate(command, elapsed=None)
            elif frame.history.drive.any():
                raise RuntimeError("Powered passive control")
            # Everything below belongs to the examiner only.
            h = frame.history
            touch = any(frame.senses.body[k] > 0 for k in ("touch", "left_touch"))
            rows.append(dict(tick=tick, error=error(coordinate(frame.state, case), baseline, case),
                             image_mae=float(np.abs(np.subtract(frame.senses.left, reference.senses.left,
                                                               dtype=np.int16)).mean()),
                             touch=touch, previous_ticks=h.previous_ticks, command=command,
                             applied=h.drive.mean(0).tolist(), force=h.force.mean(0).tolist()))
    return first, rows


def write(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2), encoding="utf-8")


def run(out, cases, exposure, free, seed, continuous, wall_hz, practice_frames=0):
    out.mkdir(parents=True, exist_ok=False)
    training = practice(practice_frames, seed) if practice_frames else []
    report = dict(complete=False, continuous=continuous, seed=seed, wall_hz=wall_hz,
                  practice_frames=practice_frames, practice_recorded_frames=len(training),
                  reset_in_flight_after_practice=bool(training),
                  practice_sha256=sha256("".join(map(fingerprint, training)).encode()).hexdigest() if training else None,
                  exposure_frames=exposure, free_frames=free, physics_hz=PHYSICS_HZ, cases={})
    prefixes = {}
    for case in cases:
        site, step, units = CASES[case]
        if site not in prefixes:
            prefixes[site] = capture(site, exposure)
        prefix = prefixes[site]
        reference = prefix[-1]
        meta = dict(units=units, step=step, reference=coordinate(reference.state, case),
                    prefix_sha256=sha256("".join(map(fingerprint, prefix)).encode()).hexdigest(),
                    branches={})
        report["cases"][case] = meta
        branches = {}
        for label, sign in SIGNS.items():
            print(case, label, flush=True)
            start = perturb(reference.state, case, sign)
            p0, passive = trial(start, reference, case, free, None, wall_hz, continuous)
            body, live, memory = familiarise(prefix, seed, training)
            a0, active = trial(start, reference, case, free, body, wall_hz, continuous)
            del body
            gc.collect()
            branches[label] = dict(active=active, passive=passive)
            write(out / f"{case}-{label}.json", branches[label])
            meta["branches"][label] = dict(**memory, live_sha256=live, same_first_frame=p0 == a0,
                                            free_commands_verified=True,
                                            passive_first=p0, active_first=a0,
                                            first_output_tick=next((r["tick"] for r in active
                                                                    if any(r["applied"])), None))
            write(out/"report.json", report)
        runs = list(meta["branches"].values())
        meta["matched"] = (len({row["live_sha256"] for row in runs}) == 1
                           and all(row["same_first_frame"] for row in runs))
        meta["measurements"] = compare(case, branches)
        print(case, "matched", meta["matched"], "closer both", meta["measurements"]["closer_both"],
              "opposes both", meta["measurements"]["opposes_both"], flush=True)
    report["complete"] = True
    write(out/"report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cases", choices=CASES, nargs="+", default=list(CASES))
    parser.add_argument("--smoke", action="store_true", help="Short plumbing check, no learning claim")
    parser.add_argument("--practice", type=int, default=0, metavar="N",
                        help="N frames of paired external excitation in a separate park session, or 0")
    parser.add_argument("--exposure", type=int, help="Familiar camera frames at 10 Hz")
    parser.add_argument("--free", type=int, help="Post-intervention frames at 10 Hz")
    parser.add_argument("--wall-hz", type=int, default=24)
    parser.add_argument("--lockstep", action="store_true", help="Exact action timing control")
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()
    exposure = args.exposure if args.exposure is not None else (6 if args.smoke else 40)
    free = args.free if args.free is not None else (14 if args.smoke else 80)
    if exposure < 1 or free < 2 or not 1 <= args.wall_hz <= PHYSICS_HZ or len(set(args.cases)) != len(args.cases):
        parser.error("Expected distinct cases, positive exposure, >=2 free frames and a valid wall rate")
    if args.practice < 0 or args.practice == 1:
        parser.error("Use zero or at least two practice frames")
    run(args.out, args.cases, exposure, free, args.seed, not args.lockstep, args.wall_hz, args.practice)


if __name__ == "__main__":
    main()
