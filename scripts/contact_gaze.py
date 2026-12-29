"""Offline, per hand and exposure. Run with paths to live_session exposures.jsonl.

An onset may occur between images or several times in one interval. Count
the adjacent images once per hand, including a touch released before capture.
Held means pressure at capture. The pinch midpoint is a geometric reference,
not a measured contact point. Common gaze ignores vergence and occlusion.
"""
import argparse
import json
from math import radians
from pathlib import Path

import numpy as np

from scripts.table_observer import FOVEA_DEG, PINCH_M, palms_below_frame, project, to_local


def summarize(rows):
    if not rows:
        raise ValueError("Expected at least one exposure")
    wrists = np.array([[to_local(r["pose"], radians(r["yaw_deg"]), r[key])
                        for key in ("hand", "left_hand")] for r in rows])
    # live_session stores right-positive pan. Godot yaw is left-positive.
    head = np.radians([[-r["neck_deg"][0], r["neck_deg"][1], *r["gaze_deg"]] for r in rows])
    pinch = wrists - [0., 0., PINCH_M]
    fov_deg = [r.get("fov_deg", 90.) for r in rows]
    eyes, error = project(pinch, head, fov_deg)
    in_frame = eyes.any(axis=-1)
    below = palms_below_frame(wrists, head, fov_deg)

    def counts(mask):
        return dict(hand_frames=int(mask.sum()), palm_below_frame=int((below & mask).sum()),
                    pinch_in_frame=int((in_frame & mask).sum()),
                    pinch_foveal=int((in_frame & mask & (error <= FOVEA_DEG)).sum()))

    contacts = [[r["contacts"][key] for key in ("touch", "left_touch")] for r in rows]
    onset = np.array([[bool(c["onset_ticks"]) for c in pair] for pair in contacts])
    held = np.array([[c["held"] for c in pair] for pair in contacts], dtype=bool)
    adjacent = np.array([a["tick"] == b["tick"] - b["ticks"] for a, b in zip(rows, rows[1:])], dtype=bool)
    before = np.zeros_like(onset)
    before[:-1] = onset[1:] & adjacent[:, None]
    delays = [r["tick"] - t for r, pair in zip(rows, contacts) for c in pair for t in c["onset_ticks"]]
    tilt = None
    if onset.any():
        # Elevation from the neck pivot (body.gd), independent of current yaw.
        x, y, z = pinch[onset].T
        samples = head[onset.nonzero()[0]]
        tilt = {key: float(np.degrees(np.median(values))) for key, values in (
            ("pinch_from_neck", np.arctan2(y - 1.36, np.hypot(x, z))),
            ("neck", samples[:, 1]), ("eye_in_head", samples[:, 3]))}
    return dict(onsets=len(delays), max_onset_to_image_ticks=max(delays, default=None),
                onset_median_tilt_deg=tilt, before=counts(before), onset_image=counts(onset), held=counts(held),
                all=counts(np.ones_like(held)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    for path in parser.parse_args().paths:
        with path.open(encoding="utf-8") as f:
            print(json.dumps({str(path): summarize([json.loads(line) for line in f])}, indent=2))
