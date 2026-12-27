"""Passive stereo geometry for a world_life / mentor_life timeline.

python scripts/mentor_coordination.py data/lesson-15m --seconds 900

No renderer or learner is started. Even for older archives without a right
eye JPEG, project centres onto both calibrated cameras at the
recorded pose. A projection alone does not establish visibility or attention.
The original contact metrics use peak pressure since the last image. The
end_contact section uses only pressure measured on the tick of this image.
"""
from __future__ import annotations

import argparse
import json
from math import atan2, cos, dist, isfinite, sin
from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.mentor_report import HANDS, in_view


FOVEA_DEG = 2.5  # vision/eye.py. Compare common axes also on older runs without vergence.


class Sample(NamedTuple):
    elapsed: float
    body_s: float
    pose: list
    yaw: float
    head: tuple
    local: list
    visible: list
    contact: list
    held: list
    props: np.ndarray
    calibration_error_m: float | None
    vergence: float | None
    end_contact: list | None = None


def to_local(pose, yaw, point):
    x, y, z = (a-b for a, b in zip(point, pose, strict=True))
    return x*cos(yaw)-z*sin(yaw), y, x*sin(yaw)+z*cos(yaw)


def sample(row):
    s = row["stats"]
    b, pos, yaw = s["body"], s["pose"], s["yaw"]
    # arm.gd and the earlier body.gd encode the same local wrist coordinates.
    palms = s.get("palms")
    arms = len(palms) if palms else (2 if "left_touch" in b else 1)
    local, visible, contacts, held, errors = [], [], [], [], []
    end = s.get("end_contact")
    end_contacts = [] if end is not None else None
    for h, (_, field, sensor) in enumerate(HANDS[:arms]):
        prefix = "left_" if h else ""
        encoded = (.72*b[prefix+"slide"], 1.48*b[prefix+"lift"], -1.19*b[prefix+"reach"])
        if palms:
            point = palms[h]
            wrist = to_local(pos, yaw, point)
            errors.append(dist(wrist, encoded))
        else:
            wrist = encoded
            x, y, z = wrist
            point = pos[0]+x*cos(yaw)+z*sin(yaw), pos[1]+y, pos[2]-x*sin(yaw)+z*cos(yaw)
        local.append(wrist)
        visible.append(in_view(s, point, either_eye=True))
        contacts.append(b[sensor] > 0)
        if end is not None:
            if sensor not in end or not 0 <= end[sensor] <= 1:
                raise ValueError("Invalid end_contact pressure")
            end_contacts.append(end[sensor] > 0)
        held.append(row.get(field, s.get(field)))
    # Gaze.now sets eye for this exposure. Gaze.next updates held, not eye.
    head = (-1.4*b["pan"], 1.32*b["tilt"], *(s.get("gaze") or (np.nan, np.nan)))
    # Original life recorder used six 60 Hz ticks per exposure, without body_s.
    body_s = s.get("body_s", s.get("ticks_total", 6*row["n"])/60)
    return Sample(row["elapsed"], body_s, pos, yaw, head, local, visible, contacts,
                  held, np.asarray(row["props"], dtype=float), max(errors, default=None), s.get("vergence"),
                  end_contacts)


def stereo(local, head):
    """Arrays indexed by frame, hand (or prop), then eye. Cameras are parallel."""
    yaw, tilt = head[:, :2].T[:, :, None]
    dx, dy, dz = np.moveaxis(local, -1, 0)
    dy = dy - 1.36
    x = dx*np.cos(yaw)-dz*np.sin(yaw)
    forward = -dx*np.sin(yaw)-dz*np.cos(yaw)
    z = forward*np.cos(tilt)+dy*np.sin(tilt)-.22
    y = dy*np.cos(tilt)-forward*np.sin(tilt)
    left, right = x+.034, x-.034
    valid = (z >= .03) & (np.abs(y) <= z*9/16)
    eyes = np.stack((valid & (np.abs(left) <= z), valid & (np.abs(right) <= z)), axis=-1)
    return eyes, left, right, y, z


def project(local, head):
    eyes, left, right, y, z = stereo(local, head)
    gx, gy = head[:, 2:].T[:, :, None]
    # The model's angular chart uses atan(X/Z), atan(Y/Z). Average the
    # two horizontal bearings to compare to the common gaze, not either retina.
    ax = .5*(np.arctan2(left, z)+np.arctan2(right, z))
    error = np.degrees(np.hypot(ax-gx, np.arctan2(y, z)-gy))
    return eyes, error


def pinch_fovea(local, head, contacts, vergence):
    """Foveal disk in the angular chart of each eye. Denominator = eligible hand-frames."""
    v = np.asarray(vergence, dtype=float)
    valid = np.isfinite(v) & np.isfinite(head).all(axis=1)
    if not valid.any():
        return None
    # arm.gd sets hand.basis = base.basis. Forward is -Z in chassis coordinates.
    eyes, left, right, y, z = stereo(local - np.array([0., 0., .175]), head)
    inside = eyes.any(axis=2)
    # Invert optics.py and measure radial eccentricity as in vision/eye.py.
    dy = np.arctan2(y, z) - head[:, 3:4]
    for k, x in enumerate((left, right)):
        dx = np.arctan2(x, z) - head[:, 2:3] - (.5 if k == 0 else -.5)*v[:, None]
        eyes[:, :, k] &= np.hypot(dx, dy) <= np.radians(FOVEA_DEG)

    def summarize(mask):
        n = int(mask.sum())
        hits = eyes[mask]
        result = dict(n=n, in_frame=int(inside[mask].sum()))
        for key, values in (("left", hits[:, 0]), ("right", hits[:, 1]),
                            ("either", hits.any(axis=1)), ("both", hits.all(axis=1))):
            count = int(values.sum())
            result[key] = dict(count=count, fraction=count/n if n else None)
        return result

    def split(eligible):
        return dict(contact=summarize(eligible & contacts), no_contact=summarize(eligible & ~contacts))

    return dict(**split(valid[:, None]), valid_frames=int(valid.sum()), missing_frames=int((~valid).sum()),
                hands={name: split(valid[:, None] & (np.arange(local.shape[1]) == i))
                       for i, (name, _, _) in enumerate(HANDS[:local.shape[1]])})


def contact_metrics(seen, contacts):
    touching = int(contacts.sum())  # Count each hand separately.
    matching = int((contacts & seen).sum())
    return dict(contact_samples=touching, contact_in_view_samples=matching,
                contact_in_view=matching/touching if touching else None)


def metrics(eyes, errors, contacts, path):
    seen, binocular = eyes.any(axis=2), eyes.all(axis=2)
    frames = len(seen)
    any_n = int(seen.any(axis=1).sum())
    # Assign half the sampled chord to each endpoint. A switch into/out
    # of view is treated symmetrically. Nothing is inferred between frames.
    length = float(path.sum())
    covered = float((path*(seen[:-1].astype(float)+seen[1:])).sum()*.5)
    gaze_n = int(np.isfinite(errors).any(axis=1).sum())
    nearest = np.where(binocular & np.isfinite(errors), errors, np.inf).min(axis=1)
    offsets = nearest[np.isfinite(nearest)]
    near = int((offsets <= FOVEA_DEG).sum())
    return dict(any_in_view_frames=any_n, any_in_view=any_n/frames,
                left_eye=float(eyes[:, :, 0].any(axis=1).mean()),
                right_eye=float(eyes[:, :, 1].any(axis=1).mean()),
                both_eyes=float(binocular.any(axis=1).mean()),
                **contact_metrics(seen, contacts),
                path_m=length, path_in_view_m=covered, motion_in_view=covered/length if length else None,
                gaze_frames=gaze_n, near_gaze_frames=near, near_gaze=near/gaze_n if gaze_n else None,
                binocular_gaze_frames=len(offsets),
                mean_nearest_deg=float(offsets.mean()) if len(offsets) else None)


def controls(local, head, contacts, path, observed, shifts):
    """Circularly move the whole head trajectory, keeping its internal gaze and pose paired."""
    n = len(head)
    k = min(n-1, shifts)
    lags = [j*n//(k+1) for j in range(1, k+1)]
    tests = [metrics(*project(local, np.roll(head, lag, axis=0)), contacts, path) for lag in lags]
    result = dict(count=k)
    for key in ("any_in_view", "both_eyes", "contact_in_view", "motion_in_view", "near_gaze"):
        values = [test[key] for test in tests if test[key] is not None]
        result[key] = None
        if values and observed[key] is not None:
            low, high = np.percentile(values, [5, 95])
            avg = float(np.mean(values))
            result[key] = dict(mean=avg, p05=float(low), p95=float(high), delta=observed[key]-avg)
    return result


def closest(samples, eyes, errors, contacts):
    """REWIND bookmarks for the smallest angular offsets, without claiming recognition."""
    eligible = eyes.all(axis=2) & np.isfinite(errors)

    def find(mask):
        if not mask.any():
            return None
        i, h = np.unravel_index(np.where(mask, errors, np.inf).argmin(), mask.shape)
        return dict(n=int(i)+1, hand=HANDS[h][0], elapsed_s=samples[i].elapsed,
                    body_s=round(samples[i].body_s, 4), error_deg=float(errors[i, h]))

    return dict(nearest=find(eligible), nearest_contact=find(eligible & contacts))


def end_contact(samples, local, head, eyes, errors):
    """Keep original REWIND indices. Gaps count as neither pressure nor clear samples."""
    valid = np.asarray([s.end_contact is not None for s in samples])
    if not valid.any():
        return None
    seen = eyes.any(axis=2)
    contact = np.zeros_like(seen)
    contact[valid] = [s.end_contact for s in samples if s.end_contact is not None]
    vergence = [s.vergence if s.end_contact is not None else None for s in samples]
    return dict(valid_frames=int(valid.sum()), missing_frames=int((~valid).sum()),
                observed=contact_metrics(seen, contact),
                hands={name: contact_metrics(seen[:, i], contact[:, i])
                       for i, (name, _, _) in enumerate(HANDS[:local.shape[1]])},
                pinch_fovea=pinch_fovea(local, head, contact, vergence),
                nearest_contact=closest(samples, eyes, errors, contact)["nearest_contact"])


def grabs(samples, head, eyes):
    """Record the last strictly earlier matches, including a shared camera for both centres."""
    result, objects = [], {}
    for n in range(1, len(samples)):
        cur = samples[n]
        for h, prop in enumerate(cur.held):
            previous = samples[n-1].held[h]
            if prop is None or prop < 0 or previous is None or previous == prop:
                continue
            if prop not in objects:
                local = np.asarray([to_local(s.pose, s.yaw, s.props[prop]) for s in samples])
                objects[prop] = project(local[:, None, :], head)[0][:, 0]
            obj, palm = objects[prop], eyes[:, h]
            both = obj & palm

            def last(mask):
                hits = np.flatnonzero(mask[:n].any(axis=1))
                if not len(hits):
                    return None
                j = int(hits[-1])
                return dict(n=j+1, elapsed_s=samples[j].elapsed, body_before_s=round(cur.body_s-samples[j].body_s, 4),
                            wall_before_s=round(cur.elapsed-samples[j].elapsed, 4))

            result.append(dict(n=n+1, elapsed_s=cur.elapsed, body_s=round(cur.body_s, 4),
                               hand=HANDS[h][0], prop=prop, last_object=last(obj), last_hand=last(palm),
                               last_together=last(both), at_grab=dict(hand=bool(palm[n].any()),
                                                                     object=bool(obj[n].any()),
                                                                     together=bool(both[n].any()))))
    return result


def neck_stops(head):
    """Physical limits from body.gd. Only allow rounding of the float32 transform."""
    yaw, tilt = head[:, :2].T
    horizontal = abs(yaw) >= 1.4 - 1e-6
    vertical = (tilt >= .65 - 1e-6) | (tilt <= -atan2(.16, .125) + 1e-6)
    return dict(horizontal=float(horizontal.mean()), vertical=float(vertical.mean()),
                either=float((horizontal | vertical).mean()), both=float((horizontal & vertical).mean()))


def analyze(rows, *, shifts=99):
    if shifts < 0:
        raise ValueError("Expected a nonnegative shift count")
    samples = []
    for row in rows:
        if row["n"] != len(samples)+1:
            raise ValueError("Non-contiguous timeline")
        point = sample(row)
        if samples and (point.body_s <= samples[-1].body_s or point.elapsed < samples[-1].elapsed):
            raise ValueError("Invalid telemetry clock")
        samples.append(point)
    if not samples:
        raise ValueError("No telemetry")
    local = np.asarray([s.local for s in samples])
    head = np.asarray([s.head for s in samples])
    contacts = np.asarray([s.contact for s in samples])
    path = np.linalg.norm(np.diff(local, axis=0), axis=2)
    eyes, errors = project(local, head)
    if not np.array_equal(eyes.any(axis=2), [s.visible for s in samples]):
        raise ValueError("Stereo projection disagrees with the world-coordinate camera")
    measured = [s.calibration_error_m for s in samples if s.calibration_error_m is not None]
    observed = metrics(eyes, errors, contacts, path)
    hands = {name: metrics(eyes[:, i:i+1], errors[:, i:i+1], contacts[:, i:i+1], path[:, i:i+1])
             for i, (name, _, _) in enumerate(HANDS[:local.shape[1]])}
    return dict(frames=len(samples), elapsed_s=samples[-1].elapsed, body_s=round(samples[-1].body_s, 4),
                arms=len(hands), recorded_palm_frames=len(measured), max_encoder_error_m=max(measured, default=None),
                observed=observed, hands=hands, stops=neck_stops(head),
                pinch_fovea=pinch_fovea(local, head, contacts, [s.vergence for s in samples]),
                end_contact=end_contact(samples, local, head, eyes, errors),
                controls=controls(local, head, contacts, path, observed, shifts),
                grabs=grabs(samples, head, eyes), rewind=closest(samples, eyes, errors, contacts))


def report(folder, *, seconds=None, frames=None, shifts=99):
    """Read only the published prefix. Both optional limits are inclusive and intersect."""
    if (seconds is not None and (not isfinite(seconds) or seconds < 0)) or (frames is not None and frames < 1):
        raise ValueError("Expected nonnegative wall seconds and positive frame count")
    folder = Path(folder)
    final = folder/"end.json"
    summary = json.loads(final.read_bytes())["summary"] if final.exists() else json.loads((folder/"status.json").read_bytes())
    limit = summary["frames"] if frames is None else min(frames, summary["frames"])

    def rows():
        with (folder/"timeline.jsonl").open("rb") as stream:
            for _ in range(limit):
                row = json.loads(stream.readline())
                if seconds is not None and row["elapsed"] > seconds:
                    break
                yield row

    return analyze(rows(), shifts=shifts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--seconds", type=float, help="Maximum elapsed wall seconds")
    parser.add_argument("--frames", type=int, help="Maximum number of observations")
    parser.add_argument("--shifts", type=int, default=99)
    args = parser.parse_args()
    print(json.dumps(report(args.experiment, seconds=args.seconds, frames=args.frames, shifts=args.shifts),
                     allow_nan=False, separators=(",", ":")))
