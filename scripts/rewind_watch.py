"""Measure visual order memory in fresh observers of one silent REWIND camera.

Only the archive's JPEG offsets and lengths select the input. A difference in
ME measures sensitivity to the sequence. Copying an action needs a separate
behavioural test.
"""
from __future__ import annotations

import argparse
import gc
from io import BytesIO
from itertools import islice
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from house.runtime import Runtime
from world.room import RoomBody
from world.room_link import DT


def clip(archive: Path, camera: int, start: int, frames: int):
    """One-based recording positions. Never select the third JPEG (the wearer's eye)."""
    if camera not in (0, 1) or start < 1 or frames < 1:
        raise ValueError("Choose camera 0 or 1 and positive start and frame count")
    spans = []
    length = (archive / "views.bin").stat().st_size
    with (archive / "timeline.jsonl").open(encoding="utf-8") as log:
        for line in islice(log, start - 1, start - 1 + frames):
            row = json.loads(line)
            offset, sizes = row["offset"], row["sizes"]
            if (type(offset) is not int or offset < 0 or not isinstance(sizes, list)
                    or len(sizes) < 2 or any(type(n) is not int or n <= 0 for n in sizes[:2])):
                raise ValueError("Invalid REWIND frame index")
            pos = offset + sum(sizes[:camera])
            if pos + sizes[camera] > length:
                raise ValueError("Truncated REWIND camera frame")
            spans.append((pos, sizes[camera]))
    if len(spans) != frames:
        raise ValueError(f"Requested {frames} frames at {start}, found {len(spans)}")
    return spans


def pixels(archive: Path, spans):
    with (archive / "views.bin").open("rb") as images:
        for pos, size in spans:
            images.seek(pos)
            with Image.open(BytesIO(images.read(size)), formats=("JPEG",)) as view:
                yield np.array(view.convert("RGB"))


def trial(images):
    """Isolated observation. No world, archive code, user bundle, action or reward."""
    rt = Runtime(auto_load=False)
    core = rt.substrate.belief_core
    order = core.ME.clone()
    motor = None if core.MM is None else core.MM.clone()
    unchanged = True
    observer = RoomBody(rt)
    for rgb in images:
        observer.watch(rgb, dt=DT)
        if motor is None or core.MM is None:
            unchanged &= motor is core.MM
        else:
            unchanged &= motor.equal(core.MM)
    return (core.ME - order).detach().cpu(), unchanged


def probe(archive: Path, camera=0, start=1, frames=16, reverse=False):
    spans = clip(archive, camera, start, frames)
    if reverse:
        spans.reverse()
    motor_checks = []

    def measure(order):
        delta, unchanged = trial(pixels(archive, order))
        motor_checks.append(unchanged)
        gc.collect()  # Release cyclic references to each observer before creating the next.
        return delta

    reference = measure(spans)
    repeat = float((reference - measure(spans)).norm())
    flipped = measure(reversed(spans))
    distance = float((reference - flipped).norm())
    result = dict(camera=camera, start=start, frames=frames, reverse=reverse, dt=DT,
                  ME_change=float(reference.norm()),
                  ME_opposite_change=float(flipped.norm()), ME_repeat_distance=repeat,
                  ME_reverse_distance=distance, reversal_exceeds_repeat=distance > repeat)
    if frames >= 4:
        # Reversing the middle keeps both the first view and the last view identical.
        middle = [spans[0], *reversed(spans[1:-1]), spans[-1]]
        result["ME_middle_reverse_distance"] = float((reference - measure(middle)).norm())
    result["MM_unchanged"] = all(motor_checks)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--camera", type=int, choices=(0, 1), default=0)
    parser.add_argument("--start", type=int, default=1, help="First recording position (one-based)")
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--reverse", action="store_true", help="Use reverse order as the reference")
    args = parser.parse_args()
    result = probe(**vars(args))
    print(json.dumps(result, allow_nan=False, indent=2))
    if not result["MM_unchanged"]:
        raise SystemExit("Watching alone changed motor memory")
