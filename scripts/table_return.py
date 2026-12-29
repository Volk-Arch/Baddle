"""Two tables, one freely moving ball. All experimental knowledge stays here.

Cross the familiar side with the physical placement at release. Replay the
same stereo, sound and encoder prefix for both continuations of each side.
The organism keeps its living state across the intervention. The observer
does not issue a command, make a reward or inject a goal.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import gc
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from api.rewind_export import export_html
from house.runtime import Runtime
from scripts.checks import NOON_S, pin
from scripts.first_person import FirstPerson, export
from scripts.life_evaluate import fingerprint
from scripts.mentor_life import ExpectationTrace
from scripts.table_observer import measure, summarize
from scripts.table_report import publish
from scripts.world_life import freeze, write
from scripts.world_recovery import excitation
from world.rewind import Rewind
from world.room import RoomBody, telemetry
from world.room_link import DT, DUAL_PORTS, PHYSICS_HZ, Room


def on_table(state, side):
    """Examiner's measurement. The centre has support and is close to rest."""
    geom = state["tables"]
    i, r = geom["ball"], geom["radius"]
    pos, _, velocity, spin, _ = state["props"][i]
    x, y, z = np.subtract(pos, geom["center_" + side])
    return bool(i not in (state["held"], state["left_held"])
                and abs(x) < geom["width"]/2 and abs(z) < geom["depth"]/2
                and abs(y-r) < .1*r and np.linalg.norm(velocity) < r
                and np.linalg.norm(spin) < 1.)


def place(state, side):
    """A physical intervention between exposures. Change only the free ball."""
    if state.get("spawn") != "tables" or side not in ("a", "b"):
        raise ValueError("Expected the two-table apparatus")
    out = deepcopy(state)
    geom = out["tables"]
    i = geom["ball"]
    if i in (out["held"], out["left_held"]):
        raise ValueError("Cannot relocate a grasped ball")
    row = out["props"][i]
    row[0] = list(geom[side])
    row[2], row[3], row[4] = [0.]*3, [0.]*3, True
    return out


def capture(initial, side, seconds):
    """Continuous stationary support, free fixations on subsequent playback."""
    frames = []
    with Room(resume=place(initial, side), dual=True, continuous=True, velocity=True) as room:
        ticks = 0
        while ticks < seconds * PHYSICS_HZ:
            sample = room.drive()
            ticks += sample.history.ticks
            if not on_table(sample.state, side):
                raise ValueError("The ball did not stay on the familiar table")
            frames.append(sample)
    return frames


def practice(count, seed):
    """A separate continuous session. Opposite pulses, no tables or targets."""
    if not count:
        return []
    pulses = excitation(count, seed)
    with Room("park", dual=True, effort=True, muscles=True, continuous=True,
              wall_hz=30, audio_channels=2) as room:
        frames = [room.drive()]
        for row in pulses:
            frames.append(room.drive(dict(zip(DUAL_PORTS, row.tolist(), strict=True))))
        frames.append(room.drive(dict.fromkeys(DUAL_PORTS, 0.)))
    return frames


def input_hash(frames):
    """Hash measurements actually delivered to the body, excluding observer data."""
    digest = sha256()
    for frame in frames:
        digest.update(fingerprint(frame.senses).encode())
        h = frame.history
        for value in (h.body, h.drive, h.loads, h.force, h.power):
            if value is not None:
                digest.update(value.tobytes())
    return digest.hexdigest()


def outcome(rows, moved):
    """Count physical return, sustained support and an actual grasp separately."""
    since = None
    stable = longest = 0.
    held = False
    for row in rows:
        held |= row["held"]
        # A single observation cannot certify the preceding camera gap.
        if not row["settled"] or row["held"]:
            since = None
        elif since is None:
            since = row["seconds"]
        stable = row["seconds"] - since if since is not None else 0.
        longest = max(longest, stable)
    return dict(grasped=held, settled_at_end=rows[-1]["settled"],
                longest_supported_s=round(longest, 5),
                returned=bool(moved and longest >= 1.-1.e-9),
                placed=bool(moved and held and stable >= 1.-1.e-9))


def over_table(position, geom):
    """Table under the ball's centre, including when carried high above it."""
    for side in ("a", "b"):
        x, y, z = np.subtract(position, geom["center_" + side])
        if y >= 0 and abs(x) < geom["width"]/2 and abs(z) < geom["depth"]/2:
            return side
    return None


def transfer_outcome(rows):
    """Free observations only. Require a sampled grasp over both tables
    in one uninterrupted hold, then a separate grasp after supported rest.
    """
    events = []
    i = 0
    while i < len(rows):
        if not rows[i]["held"]:
            i += 1
            continue
        first = i
        while i < len(rows) and rows[i]["held"]:
            i += 1
        source = rows[first-1]["support"] if first else None
        target = rows[i-1]["over"]
        if not source or rows[first]["over"] != source or not target or source == target:
            continue
        since = event = None
        while i < len(rows) and not rows[i]["held"] and rows[i]["over"] == target:
            row = rows[i]
            if row["support"] != target:
                since = None
            elif since is None:
                since = row["seconds"]
            elif row["seconds"] - since >= 1.-1.e-9 and event is None:
                event = dict(source=source, target=target, grasp_s=rows[first]["seconds"],
                             supported_since_s=since, confirmed_s=row["seconds"], regrasp_s=None)
                events.append(event)
            i += 1
        if (event and since is not None and rows[i-1]["seconds"] - since >= 1.-1.e-9
                and i < len(rows) and rows[i]["held"] and rows[i]["over"] == target):
            event["regrasp_s"] = rows[i]["seconds"]
    return dict(transferred=bool(events), reused=any(e["regrasp_s"] is not None for e in events),
                transfers=events)


def jpeg(rgb):
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=86)
    return buf.getvalue()


def trial(folder, prefix, familiar, side, seconds, memory, *, reference=None, inside=False,
          training=(), open_motor=False):
    seed = pin()
    rt = Runtime(auto_load=False)
    if memory is not None:
        rt._load_from_file(memory, activate=False)
    bc = rt.substrate.belief_core
    rt.night.entrain(NOON_S)
    rt.use_text_labels = bc._use_labels = False
    rt.speech_mode = "wave"
    body = RoomBody(rt, dual=True, effort=True)
    if training:
        for frame in training:
            body.respond(frame.senses, frame.history)
        # No change between two physical sessions can train the last motor copy.
        bc.wake_at(rt._clock)
        rt.vision.interrupt()
        body = RoomBody(rt, dual=True, effort=True)
    mm_start = float(bc._MM_tot.norm()) if bc.MM is not None else 0.
    inner = FirstPerson(body) if inside else None
    recorder = Rewind(capacity=len(prefix) + int(np.ceil(seconds / DT)) + 2)
    trace = ExpectationTrace()
    geom = prefix[-1].state["tables"]
    i = geom["ball"]
    rows, angles, exposure = [], [], []
    name = familiar + "-" + side

    def observe(frame, phase):
        # All metadata is read *after* the motor current has been issued.
        command, _ = body.respond(frame.senses, frame.history)
        world = frame.state
        position = world["props"][i][0]
        sample = measure(world, rt.gaze.eye, position, geom[familiar], radius=geom["radius"])
        goal = trace.read(bc, body.channels, body.elapsed)
        if inner is not None:
            inner.record(body, frame.senses, frame.history, command, goal, phase)
        if (phase == "exposure" and frame is prefix[-1]) or (phase == "free" and not rows):
            # Same sensor time as the motor readout. No projection flows back.
            stem = folder / (name + "-" + phase)
            stem.with_suffix(".jpg").write_bytes(jpeg(frame.senses.left))
            stem.with_suffix(".v1.jpg").write_bytes(rt.imagery.imagine_jpeg(bc.expectation(), out_size=192))
        stats = telemetry(frame, dict(zip(body.ports, frame.history.drive.mean(axis=0).tolist())), body)
        stats.update(phase=phase, ball=position, ticks=frame.history.ticks)
        recorder.push(body.steps, (frame.views[0], jpeg(frame.senses.left)), stats, pcm=frame.senses.pcm)
        row = dict(frame=body.steps, seconds=body.elapsed, position=position,
                   held=i in (world["held"], world["left_held"]), settled=on_table(world, familiar),
                   observation=sample, drive=command, gaze=rt.gaze.eye, goal=goal)
        if phase == "exposure":
            exposure.append(row)
        else:
            angles.append(sample)
            over = over_table(position, geom)
            row["over"] = over
            row["support"] = over if over and on_table(world, over) else None
            row["seconds"] -= exposure[-1]["seconds"]
            rows.append(row)
        return command

    for frame in prefix:
        observe(frame, "exposure")
    write(folder/(name+"-prefix.json"), exposure)
    # Equal pixels alone are insufficient. Reject drift in the actual
    # trajectory or the fields that can affect the first released command.
    live = sha256(json.dumps(exposure, sort_keys=True, allow_nan=False).encode())
    for field in (bc.H, bc.expectation(), bc._motor_wave, bc._imprint, bc._MA_tot, bc._ME_tot,
                  bc._MM_tot if bc.MM is not None else None, bc._front[1]):
        if field is not None:
            live.update(field.detach().cpu().numpy().tobytes())
    if reference is not None and live.hexdigest() != reference["live_sha256"]:
        raise RuntimeError("Pre-intervention state diverged. Do not compare these branches.")
    if open_motor:
        # Break only the incoming residual after the common history. Leave
        # existing momentum, delay lines, all afferents and MM learning intact.
        incident = bc._motor_incident
        bc._motor_incident = lambda rest, elastic: incident(None, elastic)
    # Same startup procedure in sham and displacement. Preserve gaze,
    # proprioception, H and active memory. No sleep or reset between phases.
    start = place(prefix[-1].state, side)
    intent = None
    with Room(resume=start, dual=True, continuous=True, effort=True, muscles=True, wall_hz=None) as room:
        while not rows or rows[-1]["seconds"] < seconds:
            frame = room.drive(intent)
            if not rows and not on_table(frame.state, side):
                raise ValueError("Unexpected ball position at release")
            if not rows:
                first = input_hash([frame])
                if "muscles" not in frame.state["servo"]:
                    raise RuntimeError("The world did not enable the muscle model")
            intent = observe(frame, "free")
    label = f"Baddle · Столы {familiar.upper()} → {side.upper()} · Свободное движение с кадра {len(prefix)+1}"
    with (folder/(name+".html")).open("wb") as player:
        player.writelines(export_html(recorder.snapshot(), caption=label, eye=True))
    write(folder/(name+".json"), rows)
    if inner is not None:
        path = folder/(name+"-inside.json")
        inner.save(path)
        export(path)
    result = dict(familiar=familiar, released_on=side, prefix_sha256=input_hash(prefix),
                  first_senses_sha256=first, mm_start=mm_start,
                  seed=seed, live_sha256=live.hexdigest(),
                  prefix_frames=len(prefix), free_frames=len(rows), seconds=rows[-1]["seconds"],
                  exposure=summarize([r["observation"] for r in exposure]), free=summarize(angles),
                  **outcome(rows, side != familiar), **transfer_outcome(rows))
    print(name, len(rows), "grasp", result["grasped"], "placed", result["placed"],
          "transfer", result["transferred"], "reuse", result["reused"], flush=True)
    return result


def run(folder, exposure_s, free_s, memory=None, *, inside=False, practice_frames=0, paired=False):
    if min(exposure_s, free_s) <= 0 or not np.isfinite([exposure_s, free_s]).all():
        raise ValueError("Intervals must be finite and positive")
    if practice_frames < 0 or practice_frames == 1:
        raise ValueError("Use zero or at least two practice pulses")
    folder.mkdir(parents=True, exist_ok=False)
    folder = folder.resolve()
    source = freeze(folder)
    training = practice(practice_frames, pin())
    with Room("tables", dual=True, velocity=True, continuous=True, audio_channels=2) as room:
        initial = room.drive().state
    runs = {}
    for dest in ([folder, folder/"open"] if paired else [folder]):
        dest.mkdir(exist_ok=True)
        write(dest/"initial.json", initial)
        runs[dest] = dict(source=source, exposure_s=exposure_s, free_s=free_s,
                          memory=None if memory is None else sha256(memory.read_bytes()).hexdigest(),
                          muscles=True, audio_channels=2, practice_frames=practice_frames,
                          practice_sha256=input_hash(training), open_motor=dest != folder,
                          results={}, complete=False)
        write(dest/"report.json", runs[dest])
    for familiar in ("a", "b"):
        prefix = capture(initial, familiar, exposure_s)
        print("Exposure", familiar, len(prefix), flush=True)
        for dest, manifest in runs.items():
            results = manifest["results"]
            for side in ("a", "b"):
                reference = runs[folder]["results"].get(familiar+"-a")
                results[familiar+"-"+side] = trial(
                    dest, prefix, familiar, side, free_s, memory, reference=reference,
                    inside=inside, training=training, open_motor=manifest["open_motor"])
                gc.collect()
                write(dest/"report.json", manifest)
            if results[familiar+"-a"]["prefix_sha256"] != results[familiar+"-b"]["prefix_sha256"]:
                raise ValueError("Different habituation signals in the two branches")
    for dest, manifest in runs.items():
        manifest["complete"] = True
        write(dest/"report.json", manifest)
        publish(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--memory", type=Path)
    parser.add_argument("--exposure", type=float, default=6.)
    parser.add_argument("--free", type=float, default=6.)
    parser.add_argument("--inside", action="store_true", help="Record binocular and body readouts")
    parser.add_argument("--practice", type=int, default=0, help="Balanced drive exposures in the park")
    parser.add_argument("--paired", action="store_true", help="Repeat from identical history with motor return open")
    args = parser.parse_args()
    run(args.folder, args.exposure, args.free, args.memory, inside=args.inside,
        practice_frames=args.practice, paired=args.paired)
