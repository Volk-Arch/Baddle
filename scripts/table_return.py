"""Two tables, one freely moving ball — Baddle-Zero (`ZeroCore` + `RoomBody`) live Godot 4.5 runner."""
from __future__ import annotations

import argparse
from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api.rewind_export import export_html
from house.runtime import Runtime
from scripts.table_observer import measure, revisit, summarize
from scripts.table_report import publish
from vision.eye import FIELD_HALF_DEG
from world.rewind import Rewind
from world.room import RoomBody, telemetry
from world.room_link import DT, PHYSICS_HZ, Room


def on_table(state, side) -> bool:
    geom = state["tables"]
    i, r = geom["ball"], geom["radius"]
    pos, _, vel, spin, _ = state["props"][i]
    x, y, z = np.subtract(pos, geom["center_" + side])
    return bool(
        i not in (state["held"], state["left_held"])
        and abs(x) < geom["width"] / 2
        and abs(z) < geom["depth"] / 2
        and abs(y - r) < 0.1 * r
        and np.linalg.norm(vel) < r
        and np.linalg.norm(spin) < 1.0
    )


def place(state, side) -> dict:
    out = deepcopy(state)
    geom = out["tables"]
    i = geom["ball"]
    row = out["props"][i]
    row[0] = list(geom[side])
    row[2], row[3], row[4] = [0.0] * 3, [0.0] * 3, True
    return out


def _jpg(rgb) -> bytes:
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=86)
    return buf.getvalue()


def run_tables(folder: Path, exposure_s: float = 4.0, free_s: float = 6.0, memory: Path | None = None) -> dict:
    if not all(np.isfinite(s) and s > 0 for s in (exposure_s, free_s)):
        raise ValueError("Expected finite positive exposure and response times")
    # Preserve receptor dimensions and muscle state across the intervention.
    physics = dict(dual=True, continuous=True, effort=True, muscles=True, audio_channels=2,
                   fov_deg=2 * FIELD_HALF_DEG)
    folder.mkdir(parents=True, exist_ok=True)
    with Room("tables", **physics) as room:
        initial = room.drive().state
    results = {}
    for familiar in ("a", "b"):
        prefix = []
        with Room(resume=place(initial, familiar), **physics) as room:
            ticks = 0
            while ticks < exposure_s * PHYSICS_HZ:
                sample = room.drive()
                ticks += sample.history.ticks
                prefix.append(sample)
        for side in ("a", "b"):
            name = f"{familiar}-{side}"
            rt = Runtime(auto_load=False)
            if memory is not None:
                loaded = rt.load(memory)
                if not loaded["ok"]:
                    raise RuntimeError(f"Cannot load {memory}: {loaded['error']}")
            born = rt.core.lived_to
            body = RoomBody(rt, dual=True, effort=True, explore=True)
            rec = Rewind(capacity=len(prefix) + int(np.ceil(free_s / DT)) + 4)
            geom = prefix[-1].state["tables"]
            bi = geom["ball"]
            for frame in prefix:
                body.respond(frame.senses, frame.history, fov_deg=room.fov_deg)
                rec.push(body.steps, (frame.views[0], _jpg(frame.senses.left)),
                         telemetry(frame, dict(zip(body.ports, frame.history.drive.mean(0).tolist())), body),
                         pcm=body.last_pcm)
            rows, angles = [], []
            intent = None
            with Room(resume=place(prefix[-1].state, side), wall_hz=None, **physics) as room:
                t0 = body.elapsed
                while not rows or (body.elapsed - t0) < free_s:
                    frame = room.drive(intent)
                    intent, _ = body.respond(frame.senses, frame.history, fov_deg=room.fov_deg)
                    pos = frame.state["props"][bi][0]
                    ang = measure(frame.state, rt.vision.eye, pos, geom[familiar], radius=geom["radius"])
                    angles.append(ang)
                    held = bi in (frame.state["held"], frame.state["left_held"])
                    rows.append({"seconds": body.elapsed - t0, "held": held, "settled": on_table(frame.state, familiar),
                                 "observation": ang, "gaze": rt.vision.eye, "fov_deg": room.fov_deg})
                    rec.push(body.steps, (frame.views[0], _jpg(frame.senses.left)),
                             telemetry(frame, dict(zip(body.ports, frame.history.drive.mean(0).tolist())), body),
                             pcm=body.last_pcm)
            if abs(rt.core.lived_to - born - body.elapsed) > 1e-6:
                raise RuntimeError("Exposure clock drifted from physics")
            (folder / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")
            with (folder / f"{name}.html").open("wb") as fh:
                fh.writelines(export_html(rec.snapshot(), caption=f"Baddle-Zero · {name.upper()}", eye=True))
            seen, back = revisit(rows)
            results[name] = {
                "frames": len(rows),
                "seconds": rows[-1]["seconds"],
                "ball_alone_s": seen,
                "look_back_s": back if side != familiar else None,
                "grasped": any(r["held"] for r in rows),
                "settled_end": rows[-1]["settled"],
                "free": summarize(angles),
            }
            print(name, results[name]["frames"], "grasp=", results[name]["grasped"],
                  "min_pinch_cm=", round(results[name]["free"]["min_pinch_m"] * 100, 1), flush=True)
    (folder / "report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    publish(folder)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--memory", type=Path, default=None)
    p.add_argument("--exposure", type=float, default=4.0)
    p.add_argument("--free", type=float, default=6.0)
    a = p.parse_args()
    run_tables(a.folder, a.exposure, a.free, a.memory)
