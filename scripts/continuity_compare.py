"""Compare completed table_return --inside studies without touching the learner.

Run python scripts/continuity_compare.py OLD NEW [--output NEW_FILE.json].
Rows are never paired by frame number between runs. Within a run, a sensor
sample and an issued command are held until the next sample, clipped at the
requested end. No command is attributed to time before the first exposure.
Peaks, recorded events and counter increments use the entire recorded branch,
including its last partial overrun. Rates use simulated time, not wall time.
Contact samples report peaks anywhere on a hand during the preceding exposure.
Unobserved values are null. The two directions are repeated measures.

early/middle/late split the free phase into three equal time intervals.
hands_below is a strict geometric exclusion from the image. A lower value
does not imply visible fingers. effect_to_arm_rms is the RMS difference
caused by the instantaneous expectation current divided by RMS command
across eight arm channels, and can exceed one if other currents oppose it.
loss_replaced is the internal supply divided by free losses since release.
The summary adds frame and event counts and averages other branch values.
"""
from __future__ import annotations

import argparse
import json
from math import isclose, isfinite
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.table_observer import hands_below_frame, revisit
from scripts.table_report import alternate, contrast


BRANCHES = ("a-a", "a-b", "b-a", "b-b")
ARMS = tuple(side + key for side in ("", "left_") for key in ("slide", "lift", "reach", "grip"))
COUNTERS = ("holding_loss", "return_energy", "confirmed_energy")


def weighted(values, dt):
    values = np.array(values, dtype=float)
    valid = np.isfinite(values) & (dt > 0.)
    return float(np.average(values[valid], weights=dt[valid])) if valid.any() else None


def arm_power(values):
    return None if values is None else sum(values[k]**2 for k in ARMS) / len(ARMS)


def activity(command, effect, hit, dt):
    # The denominator uses exactly those intervals with a measured contribution.
    joint = dt * np.isfinite(effect)
    total, part = weighted(command, joint), weighted(effect, joint)
    output = weighted(command, dt)
    return dict(ball_fovea=weighted(hit, dt), arm_rms=output**.5 if output is not None else None,
                effect_rms=part**.5 if part is not None else None, effect_sampled_s=float(joint.sum()),
                effect_to_arm_rms=(part/total)**.5 if total else None)


def energy(prefix, rows):
    # The final exposure already includes all energy spent during habituation.
    result = {}
    for key in COUNTERS:
        trace = [(r["goal"] or {}).get(key) for r in [prefix[-1], *rows]]
        change = None
        if None not in trace:
            if not all(map(isfinite, trace)) or any(b + 1.e-7 < a for a, b in zip(trace, trace[1:])):
                raise ValueError(f"Invalid or reset energy counter {key}")
            change = trace[-1] - trace[0]
        result[key] = change
        result[key + "_per_s"] = None if change is None else change / rows[-1]["seconds"]
    loss, supply = result["holding_loss"], result["return_energy"]
    result["loss_replaced"] = supply / loss if loss and supply is not None else None
    return result


def metrics(rows, inside, end):
    """Current commands are upstream of actuation. Touch is an interval peak."""
    t = np.array([r["seconds"] for r in rows], dtype=float)
    if not len(t) or not np.isfinite(t).all() or t[0] <= 0 or (np.diff(t) <= 0).any() or t[-1]+1e-8 < end:
        raise ValueError("Invalid or truncated time series")
    edges = np.append(t, t[-1])  # The last output has no measured interval.
    dt = np.diff(np.minimum(edges, end))
    obs = [r["observation"] for r in rows]
    hit = [o["ball_fovea"] for o in obs]
    below = [hands_below_frame(i["sensors"]) for i in inside]
    touch = [max(i["sensors"]["touch"], i["sensors"]["left_touch"]) > 0. for i in inside]
    command = np.array([arm_power(i["command"]) for i in inside])
    effect = np.array([arm_power(i["effect"]) for i in inside], dtype=float)
    drives = np.array([[i["command"][p] for p in ARMS] for i in inside], dtype=float)
    # The step at the last exposure took place after the observation window.
    # Count transitions between openings in force during this exact interval.
    active = drives[dt > 0.]
    variation = float(np.abs(np.diff(active, axis=0)).sum(axis=0).mean()/dt.sum()) if len(active)>1 else None
    gaps = np.array([o["pinch_m"] for o in obs], dtype=float)
    # Approach is the change of nearest pinch-to-ball separation during
    # the next interval. It can also result from chassis or ball motion.
    speed = -np.diff(gaps)/np.diff(t)
    eyes = np.array([r["gaze"] or [None, None] for r in rows], dtype=float)
    gaze_speed = np.degrees(np.linalg.norm(np.diff(eyes, axis=0), axis=1))/np.diff(t)

    def approach(seen):
        return weighted(speed, dt[:-1]*[h is seen for h in hit[:-1]])

    values = dict(
        frames=len(rows), elapsed_s=float(t[-1]), sampled_s=float(dt.sum()),
        ball_in_view=weighted([o["ball_in_view"] for o in obs], dt),
        ball_fovea_frames=sum(h is True for h in hit), gaze_frames=sum(h is not None for h in hit),
        center_fovea=weighted([o["ball_center_fovea"] for o in obs], dt),
        gaze_speed_deg_s=weighted(gaze_speed, dt[:-1]),
        hands_below=weighted(below, dt), hands_below_frames=sum(below),
        variation=variation, high_drive=weighted(np.mean(np.abs(drives)>.95, axis=1), dt),
        min_pinch_m=float(gaps.min()), final_pinch_m=float(gaps[-1]),
        approach_fovea_m_s=approach(True), approach_outside_m_s=approach(False),
        touch_frames=sum(touch), touch_while_below_frames=sum(a and b for a, b in zip(touch, below)),
        first_touch_s=next((float(v) for v, b in zip(t, touch) if b), None),
        any_touch=any(touch), grasped=any(r["held"] for r in rows))
    values.update(activity(command, effect, hit, dt))
    # Compare fixed time windows even when the number of exposures changes.
    for i, period in enumerate(("early", "middle", "late")):
        span = np.diff(np.clip(edges, i*end/3, (i+1)*end/3))
        for key, value in activity(command, effect, hit, span).items():
            values[f"{period}_{key}"] = value
    return values


def branch(folder, name, result, prefix, rows, end, geometry):
    path = folder / (name + "-inside.json")
    inside = [r for r in json.loads(path.read_bytes()) if r["phase"] == "free"]
    if (not prefix or len(prefix) != result["prefix_frames"] or len(rows) != result["free_frames"]
            or not rows or not isclose(rows[-1]["seconds"], result["seconds"])):
        raise ValueError(f"{name}: incomplete recording")
    for row, frame in zip(rows, inside, strict=True):
        if (frame["frame"] != row["frame"] or row["drive"] != frame["command"]
                or not isclose(frame["t"]-prefix[-1]["seconds"], row["seconds"], abs_tol=1.e-7)):
            raise ValueError(f"{name}: internal and external measurements differ")
    values = metrics(rows, inside, end)
    if values["grasped"] != result["grasped"]:
        raise ValueError(f"{name}: inconsistent grasp result")
    # For the no-move controls, 'origin' is occupied. Reproject the *other*
    # location from REWIND to count spontaneous glances at the empty table.
    track = rows
    if name[0] == name[2]:
        page = (folder / (name+".html")).read_text(encoding="utf8")
        record = json.loads(page.split('id="rw-record">', 1)[1].split('</script>', 1)[0])
        track = alternate(rows, record["frames"][len(prefix):], geometry, name[2])
    first, back = revisit(track)
    values.update(energy(prefix, rows), first_exclusive_ball_s=first, other_after_ball_s=back,
                  looked_back=back is not None, returned=result["returned"], placed=result["placed"],
                  longest_supported_s=result["longest_supported_s"])
    return values


def aggregate(branches):
    """Give each branch equal weight. Counts of cases are separate from means."""
    summary = {}
    for group, names in (("all", BRANCHES), ("moved", ("a-b", "b-a")), ("control", ("a-a", "b-b"))):
        samples = [branches[k] for k in names]
        item = {"branches": len(samples)}
        for key in samples[0]:
            values = [r[key] for r in samples]
            if isinstance(values[0], bool) or key.endswith("frames"):
                item[key] = sum(values)
            else:
                item[key] = None if None in values else sum(values)/len(values)
        summary[group] = item
    return summary


def study(folder):
    def read(name):
        return json.loads((folder / (name + ".json")).read_bytes())

    report = read("report")
    results = report["results"]
    if not report["complete"] or set(results) != set(BRANCHES):
        raise ValueError(f"{folder}: expected a complete four-branch study")
    geometry = read("initial")["tables"]
    protocol = {k: report[k] for k in ("memory", "exposure_s", "free_s")}
    if not all(isfinite(protocol[k]) and protocol[k] > 0 for k in ("exposure_s", "free_s")):
        raise ValueError("Invalid duration")
    protocol.update(seed=results["a-a"]["seed"], geometry=geometry)
    histories, branches, preference = {}, {}, {}
    for side, other in (("a", "b"), ("b", "a")):
        same, moved = side+"-"+side, side+"-"+other
        rows = {name: read(name) for name in (same, moved)}
        histories[side] = results[same]["prefix_sha256"]
        for name in (same, moved):
            case = results[name]
            if (case["familiar"] != side or case["released_on"] != name[2] or case["seed"] != protocol["seed"]
                    or any(case[k] != results[same][k] for k in ("prefix_sha256", "live_sha256"))):
                raise ValueError(f"{folder}: unmatched pre-intervention states for {side}")
            branches[name] = branch(folder, name, case, read(name+"-prefix"), rows[name],
                                    protocol["free_s"], geometry)
        preference[side] = contrast(rows[same], rows[moved])
    return dict(folder=str(folder.resolve()), source=report["source"], protocol=protocol, prefixes=histories,
                familiar_shift=preference, branches=branches, summary=aggregate(branches))


def compare(before, after):
    old, new = study(Path(before)), study(Path(after))
    if old["protocol"] != new["protocol"]:
        raise ValueError("Different starting memory, seed, durations or table geometry")
    matched = {k: v == new["prefixes"][k] for k, v in old["prefixes"].items()}
    change = {}
    for group, a in old["summary"].items():
        b = new["summary"][group]
        change[group] = {k: b[k]-v if v is not None and b[k] is not None else None for k, v in a.items()}
    return dict(before=old, after=new, same_inputs=matched, after_minus_before=change)


def save(result, output):
    path = Path(output).resolve()
    if any(path.is_relative_to(Path(result[k]["folder"]).resolve()) for k in ("before", "after")):
        raise ValueError("Select an output outside both recordings")
    raw = json.dumps(result, allow_nan=False, ensure_ascii=False, indent=2)
    with path.open("x", encoding="utf8") as file:
        file.write(raw + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("before", type=Path)
    cli.add_argument("after", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    result = compare(args.before, args.after)
    if args.output:
        save(result, args.output)
    print("Identical habituation inputs by side:", result["same_inputs"])
    if not all(result["same_inputs"].values()):
        print("Different recordings across versions. Interpret changes as descriptive comparisons.")
    for label in ("before", "after"):
        data = result[label]
        print(label, "first-frame familiar minus changed shift:", data["familiar_shift"])
        print("case frames fovea below armRMS effectRMS ratio nearest_m touch grasp placed supply/loss")
        for name, row in {**data["branches"], **data["summary"]}.items():
            fields = ("frames", "ball_fovea", "hands_below", "arm_rms", "effect_rms", "effect_to_arm_rms",
                      "min_pinch_m", "any_touch", "grasped", "placed", "loss_replaced")
            print(name, *("-" if row[k] is None else f"{row[k]:.5g}" for k in fields))
