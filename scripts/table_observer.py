"""External measurements of the two-table experiment, downstream of an exposure.

The common gaze is in the angular chart of mentor_coordination. A camera
projection does not test occlusion. Foveal coverage counts sampled frames,
not independent fixations. The origin is a fixed comparison region with the
same physical radius as the ball, even after the ball has moved.
"""
from __future__ import annotations

from itertools import product
from math import asin, degrees, dist, hypot, isfinite

import numpy as np

FOVEA_DEG = 2.5


def to_local(pose, yaw, point):
    from math import cos, sin
    x, y, z = (a - b for a, b in zip(point, pose, strict=True))
    return x * cos(yaw) - z * sin(yaw), y, x * sin(yaw) + z * cos(yaw)


def _half_width(z, fov_deg):
    """Godot KEEP_WIDTH. One horizontal field of view or one per exposure."""
    fov = np.asarray(fov_deg, dtype=float).reshape(-1, 1)
    if len(fov) not in (1, len(z)) or not np.all((0. < fov) & (fov < 180.)):
        raise ValueError("Expected a horizontal field of view between 0 and 180 degrees for each exposure")
    # Preserve the inclusive edge of legacy 90° images (tan(pi/4) rounds down).
    return z * np.where(fov == 90., 1., np.tan(np.radians(fov) / 2))


def stereo(local, head, fov_deg=90.):
    yaw, tilt = head[:, :2].T[:, :, None]
    dx, dy, dz = np.moveaxis(local, -1, 0)
    dy = dy - 1.36
    x = dx * np.cos(yaw) - dz * np.sin(yaw)
    forward = -dx * np.sin(yaw) - dz * np.cos(yaw)
    z = forward * np.cos(tilt) + dy * np.sin(tilt) - 0.22
    y = dy * np.cos(tilt) - forward * np.sin(tilt)
    left, right = x + 0.034, x - 0.034
    width = _half_width(z, fov_deg)
    valid = (z >= 0.03) & (np.abs(y) <= width * 9 / 16)
    eyes = np.stack((valid & (np.abs(left) <= width), valid & (np.abs(right) <= width)), axis=-1)
    return eyes, left, right, y, z


def project(local, head, fov_deg=90.):
    eyes, left, right, y, z = stereo(local, head, fov_deg)
    gx, gy = head[:, 2:].T[:, :, None]
    ax = 0.5 * (np.arctan2(left, z) + np.arctan2(right, z))
    error = np.degrees(np.hypot(ax - gx, np.arctan2(y, z) - gy))
    return eyes, error


PINCH_M = .175  # arm.gd, along the chassis -Z axis from each wrist
# Conservative box around a fully opened palm including the two pads (arm.gd).
HAND_CORNERS = np.array(list(product((-.149, .149), (-.073, .073), (-.207, .102))))


def palms_below_frame(wrists, head, fov_deg=90.):
    """One verdict per exposure and hand, for wrists in the chassis frame."""
    corners = wrists[:, :, None, :] + HAND_CORNERS
    _, _, _, y, z = stereo(corners.reshape(len(wrists), -1, 3), head, fov_deg)
    outside = y + _half_width(z, fov_deg) * 9 / 16 < 0
    return outside.reshape(*wrists.shape[:2], -1).all(axis=-1)


def hands_below_frame(sensors, fov_deg=90.):
    """Strict exclusion by one common frustum plane. False need not mean visible."""
    wrists = np.array([[.72*sensors[p+"slide"], 1.48*sensors[p+"lift"], -1.19*sensors[p+"reach"]]
                       for p in ("", "left_")])
    head = np.array([[-1.4*sensors["pan"], 1.32*sensors["tilt"], 0., 0.]])
    return bool(palms_below_frame(wrists[None], head, fov_deg).all())


def measure(state, gaze, ball, origin, *, radius) -> dict:
    """One frame. Positions and radius are in metres, gaze in radians, reported angles in degrees."""
    if not isfinite(radius) or radius < 0:
        raise ValueError("Expected a finite non-negative radius")
    pose, yaw = state["pose"], state["yaw"]
    tilt, pan, _ = state["head"]
    gx, gy = (np.nan, np.nan) if gaze is None else gaze
    head = np.array([[pan, tilt, gx, gy]], dtype=float)
    local = np.array([[to_local(pose, yaw, p) for p in (ball, origin)]], dtype=float)
    fov_deg = state.get("fov_deg", 90.)
    eyes, error = project(local, head, fov_deg)
    _, left, right, height, depth = stereo(local, head, fov_deg)
    row = {}
    for i, name in enumerate(("ball", "origin")):
        inside = bool(eyes[0, i].any())
        angle = float(error[0, i]) if isfinite(error[0, i]) else None
        # Angular radius of a sphere from the midpoint of the two parallel cameras.
        distance = hypot(.5 * (left[0, i] + right[0, i]), height[0, i], depth[0, i])
        size = degrees(asin(radius / max(radius, distance))) if radius else 0.
        row[name + "_deg"] = angle
        row[name + "_radius_deg"] = size
        row[name + "_in_view"] = inside
        # Conservative frame boundary: no inferred glimpse when only a rim could be in frame.
        row[name + "_center_fovea"] = None if angle is None else inside and angle <= FOVEA_DEG
        row[name + "_fovea"] = None if angle is None else inside and angle <= FOVEA_DEG + size

    gaps = {}
    for name, key in (("right", "hand"), ("left", "left_hand")):
        if key in state:
            x, y, z = to_local(pose, yaw, state[key])
            gaps[name] = dist((x, y, z - PINCH_M), local[0, 0])
    row["pinch_by_hand_m"] = gaps
    row["pinch_m"] = min(gaps.values(), default=None)
    row["ball_origin_m"] = dist(ball, origin)
    return row


def _distances(values):
    """Positive gain denotes a decrease in measured separation, irrespective of which point moved."""
    d = [v for v in values if v is not None]
    return dict(start_m=d[0] if d else None, end_m=d[-1] if d else None,
                min_m=min(d, default=None), max_m=max(d, default=None),
                gain_m=d[0] - d[-1] if d else None, best_gain_m=d[0] - min(d) if d else None)


def summarize(rows) -> dict:
    """Interval in acquisition order. Use all frames for projection and only known gazes for foveation."""
    rows = list(rows)
    gazes = [r for r in rows if r["ball_deg"] is not None]
    report = dict(frames=len(rows), gaze_frames=len(gazes))
    for name in ("ball", "origin"):
        report["min_" + name + "_deg"] = min((r[name + "_deg"] for r in gazes), default=None)
        for metric, samples in (("_in_view", rows), ("_center_fovea", gazes), ("_fovea", gazes)):
            key = name + metric
            hits = sum(r[key] for r in samples)
            report[key + "_frames"] = hits
            report[key] = hits / len(samples) if samples else None
    for name in ("ball_origin", "pinch"):
        d = _distances(r[name + "_m"] for r in rows)
        for k in ("start", "end", "min", "max"):
            report[k + "_" + name + "_m"] = d[k + "_m"]
        for k in ("gain_m", "best_gain_m"):
            report[name + "_" + k] = d[k]
    report["pinch_by_hand_m"] = {
        hand: _distances(r["pinch_by_hand_m"][hand] for r in rows if hand in r["pinch_by_hand_m"])
        for hand in ("right", "left") if any(hand in r["pinch_by_hand_m"] for r in rows)
    }
    return report


def revisit(rows):
    """Only count a look back *after* seeing the displaced ball separately.

    Holding the pre-existing gaze through the intervention is not a revisit.
    A projection covering both regions cannot establish which was attended.
    """
    first = back = None
    for row in rows:
        view = row["observation"]
        if view["ball_fovea"] and view["origin_fovea"] is False and first is None:
            first = row["seconds"]
        if first is not None and view["origin_fovea"] and view["ball_fovea"] is False:
            back = row["seconds"]
            break
    return first, back
