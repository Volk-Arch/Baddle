"""Read a stable prefix of mentor_life telemetry. No simulator, checkpoint or GPU required.

Wall half-hours and world calendar days use interval endpoints. A day takes 1200
body seconds in this version. Grips and quoted keys are lower bounds at snapshot
resolution. touches sums contact starts across hands at physics resolution.
Per-hand contact_frames count sampled intervals with pressure, not starts.
The mentor's torso projection and changes of distance measure geometry only.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict, deque
import json
from math import ceil, cos, dist, sin
from pathlib import Path
from statistics import mean, median
from typing import NamedTuple


def stamp(row):
    return dict(n=row["n"], elapsed_s=row["elapsed"], body_s=round(row["stats"]["body_s"], 3))


def in_view(stats, point, *, either_eye=False):
    """Project onto the 384x216 rig. Midpoint by default, without an occlusion test."""
    dx, dy, dz = (a-b for a, b in zip(point, stats["pose"]))
    dy -= 1.36
    yaw = stats["yaw"] - 1.4 * stats["body"]["pan"]
    tilt = 1.32 * stats["body"]["tilt"]
    x, fwd = dx*cos(yaw) - dz*sin(yaw), -dx*sin(yaw) - dz*cos(yaw)
    depth = fwd*cos(tilt) + dy*sin(tilt) - .22
    y = dy*cos(tilt) - fwd*sin(tilt)
    lateral = min(abs(x-.034), abs(x+.034)) if either_eye else abs(x)
    return depth >= .03 and lateral <= depth and abs(y) <= depth * 9/16


def summarize(counts):
    result = {k: round(v, 4) for k, v in counts.items() if not k.startswith("sq_")}
    if "load_s" in counts and counts["body_s"] > 0:
        result["mean_effort"] = round(counts["load_s"] / counts["body_s"], 6)
    energy = counts["sq_observed"]
    for key in ("cancelled", "residual", "error"):
        result[key+"_sq_over_observed_sq"] = round(counts["sq_"+key] / energy, 7) if energy else None
    return result


def calls_report(calls, pending, gaps):
    # Distances use the adult's position when the utterance was first logged.
    gains = [c["gain_m"] for c in calls]
    report = dict(complete=len(calls), incomplete=pending, gaps=gaps, closer=sum(g > 0 for g in gains),
                  crossed_096m=sum(c["crossed"] for c in calls))
    if calls:
        report.update(mean_gain_m=round(mean(gains), 5), median_gain_m=round(median(gains), 5),
                      max_endpoint_gap_s=max(c["gap_s"] for c in calls),
                      best=max(calls, key=lambda c: c["gain_m"]))
    return report


HANDS = (("right", "held", "touch"), ("left", "left_held", "left_touch"))
WINDOW = 3 * 60  # physical ticks
SHOULDER = .864 + .455  # mentor.gd, standing torso origin plus shoulder offset


class PalmSample(NamedTuple):
    tick: int
    n: int
    elapsed: float
    heights: tuple
    wave: str | None


def palm_sample(row):
    s = row["stats"]
    adult = s["mentor"]
    wave = None
    if adult["action"] == "wave":
        # mentor.gd waves with the s<0 arm, first in snapshot(). Positions
        # already include the mentor's yaw. A blocked arm need not lift.
        hands = adult.get("hands")
        wave = "missing" if not hands else "low"
        if hands and hands[0][1] - adult["position"][1] > SHOULDER:
            wave = "in_view" if in_view(s, hands[0], either_eye=True) else "outside"
    heights = tuple(p[1]-s["pose"][1] for p in s.get("palms") or ())
    return PalmSample(s["ticks_total"], row["n"], row["elapsed"], heights, wave)


def peak_rise(series, ticks, start, *, before=False):
    """Observed maxima only. The pre-window excludes the first wave frame."""
    stop = start + WINDOW
    if start < ticks[0] or stop > ticks[-1]:
        return None
    i, j = bisect_left(ticks, start), bisect_left(ticks, stop)
    points = series[i:j if before else bisect_right(ticks, stop)]
    first_interval = i+1 if ticks[i] == start else i
    if len(points) < 2 or any(ticks[k]-ticks[k-1] >= WINDOW for k in range(first_interval, j+1)):
        return None
    baseline = points[0].heights
    if not baseline or any(len(p.heights) != len(baseline) for p in points):
        return None
    # Each hand is compared to itself. Include the starting point so that
    # an uninterrupted descent has rise zero, even if the other palm is high.
    rise, hand, peak = max(((y-baseline[h], h, p) for p in points for h, y in enumerate(p.heights)),
                           key=lambda item: item[0])
    return dict(rise_m=rise, hand=HANDS[hand][0] if rise else None, peak_n=peak.n if rise else None,
                lag_s=round((peak.tick-start)/60, 3) if rise else None, samples=len(points))


def wave_report(series):
    """Episode-level description only. Speech, posture, attention and obstacles are uncontrolled."""
    if not any(p.heights for p in series):
        return None  # older telemetry
    ticks = [p.tick for p in series]
    episodes = []
    for p in series:
        if p.wave is None:
            continue
        # Merge nearby fragments so that +/- 3 s comparison windows do not share frames.
        if not episodes or p.tick - episodes[-1][-1].tick > 2*WINDOW:
            episodes.append([])
        episodes[-1].append(p)
    groups = {"in_view": [], "outside": []}
    excluded = Counter()
    for episode in episodes:
        if any(p.wave == "missing" for p in episode):
            excluded["missing_projection"] += 1
            continue
        raised = [p for p in episode if p.wave != "low"]
        if not raised:
            excluded["no_sample_above_shoulder"] += 1
            continue
        shown = [p for p in raised if p.wave == "in_view"]
        cue = (shown or raised)[0]
        post = peak_rise(series, ticks, cue.tick)
        if post is None:
            excluded["incomplete_response"] += 1
            continue
        pre = peak_rise(series, ticks, episode[0].tick-WINDOW, before=True)
        groups[cue.wave].append(dict(**post, n=cue.n, elapsed_s=cue.elapsed, body_s=round(cue.tick/60, 3),
                                     start_n=episode[0].n, before_m=pre["rise_m"] if pre else None,
                                     raised_frames=len(raised), projected_frames=len(shown)))
    result = dict(episodes=len(episodes), excluded=excluded, window_s=WINDOW/60, shoulder_m=SHOULDER)
    for label, events in groups.items():
        rises = [e["rise_m"] for e in events]
        paired = [e for e in events if e["before_m"] is not None]
        result[label] = dict(n=len(events), mean_m=mean(rises) if rises else None,
                             median_m=median(rises) if rises else None, paired_n=len(paired),
                             mean_samples=mean(e["samples"] for e in events) if events else None,
                             paired_before_m=mean(e["before_m"] for e in paired) if paired else None,
                             paired_after_m=mean(e["rise_m"] for e in paired) if paired else None,
                             mean_after_minus_before_m=mean(e["rise_m"]-e["before_m"] for e in paired) if paired else None,
                             best=max(events, key=lambda e: e["rise_m"], default=None))
    if all(groups.values()):
        result["mean_in_minus_out_m"] = result["in_view"]["mean_m"] - result["outside"]["mean_m"]
    return result


def sample_hands(row, previous, arms, active, holds):
    """Count observed per-hand transitions. Never infer a new grab across an unknown sample."""
    s = row["stats"]
    counts = Counter(grabs=0)
    objects = []
    for hand, field, sensor in HANDS[:arms]:
        held = row.get(field, s.get(field))
        before = previous.get(field, previous["stats"].get(field)) if previous else None
        if sensor in s["body"]:
            counts[hand+"_contact_frames"] = int(s["body"][sensor] > 0)
        counts[hand+"_missing_held_frames"] = int(held is None)
        holding = held is not None and held >= 0
        counts[hand+"_held_frames"] = int(holding)
        grabbed = holding and before is not None and held != before
        counts[hand+"_grabs"] = int(grabbed)
        counts["grabs"] += int(grabbed)
        if not holding:
            active.pop(hand, None)
            continue
        objects.append(held)
        obj = row["props"][held]
        if grabbed:
            active[hand] = dict(**stamp(row), hand=hand, prop=held, in_view=in_view(s, obj), start=obj)
            holds.append(active[hand])
        if hand in active:
            event = active[hand]
            event.update(last_n=row["n"], span_s=round(s["body_s"]-event["body_s"], 3),
                         rise_m=max(event.get("rise_m", 0), obj[1]-event["start"][1]),
                         max_shift_m=max(event.get("max_shift_m", 0), dist(obj, event["start"])))
    counts["held_frames"] = int(bool(objects))
    if arms == 2:
        counts["both_held_frames"] = int(len(objects) == 2)
        counts["same_prop_frames"] = int(len(objects) == 2 and objects[0] == objects[1])
    return counts


def analyze(rows, goal, terminal=False):
    totals, zones, actions, in_frame, phrases, changes = (Counter() for _ in range(6))
    halves, days = defaultdict(Counter), defaultdict(Counter)
    marks, sleeps, holds, pending = {}, [], [], deque()
    replays, gaps = [], Counter()
    calls = {"come": [], "here": []}
    old = initial = previous = None
    arms, active = 1, {}
    palms = []
    midnight = previous_count = review = 0
    for row in rows:
        s = row["stats"]
        teacher, pos, tick = s["mentor"], s["pose"], s["ticks_total"]
        if row["n"] != totals["frames"] + 1 or (old and tick <= old["ticks_total"]):
            raise ValueError("Non-contiguous timeline or non-increasing physics clock")
        if initial is None:
            initial = pos
        if old and s["hour"] < old["hour"]:
            midnight += 1
        # Assign each interval to its ending frame, including any final overshoot.
        half = min(int(row["elapsed"] // 1800), ceil(goal / 1800)-1)
        if ("left_held" in row or "left_held" in s or s.get("arms") == 2
                or any(k.startswith("left_") for k in s["body"])):
            arms = 2
        increment = Counter(frames=1, paired=int(row["paired"]),
                            wall_s=row["elapsed"] - (previous["elapsed"] if previous else 0))
        increment.update(sample_hands(row, previous, arms, active, holds))
        palms.append(palm_sample(row))
        for key in ("body_s", "exposure_s", "route", "distance", "hits", "touches", "updates", "nights"):
            increment[key] = s[key] - (old[key] if old else 0)
        for key in ("substrate_s", "load_s"):
            if key in s:
                increment[key] = s[key] - (old[key] if old else 0.)
        zones[s["zone"]] += increment["body_s"]
        if increment["nights"]:
            sleeps.append(dict(**stamp(row), hour=s["hour"], exposure_s=round(s["exposure_s"], 3)))
        if increment["touches"]:
            marks.setdefault("touch", stamp(row))
        radius = dist(pos, initial)
        if radius > marks.get("farthest", {}).get("m", -1):
            marks["farthest"] = dict(**stamp(row), m=round(radius, 5))
        was_playing = bool(review)
        review = row["events"].get("review", review)
        increment["replay_starts"] = int(previous is not None and not was_playing and bool(review))
        if increment["replay_starts"]:
            replays.append(dict(**stamp(row), images=review))
        if previous:
            increment["sampled_path_m"] = dist(pos, old["pose"])
            for key, value in row["events"].items():
                if key in ("held", "left_held", "region", "hits"):
                    continue
                changes[key] += 1
                if value:
                    marks.setdefault(key+"="+str(value) if key == "zone" else key, stamp(row))
            for i, (a, b) in enumerate(zip(previous["props"], row["props"])):
                if a[1]-b[1] > marks.get("largest_drop", {}).get("m", 0):
                    marks["largest_drop"] = dict(**stamp(row), prop=i, m=a[1]-b[1])
        increment["comparisons"] = int(s["prediction"] is not None)
        if increment["comparisons"]:
            for key in ("observed", "error", "residual", "cancelled"):
                increment["sq_"+key] = s["prediction"][key]**2

        target = teacher["position"]
        action = teacher["action"]
        actions[action] += 1
        visible = in_view(s, (target[0], target[1]+1.11, target[2]))
        increment["torso_in_view"] = int(visible)
        if visible:
            in_frame[action] += 1
            marks.setdefault("view_"+action, stamp(row))
        count = teacher["utterances"]
        increment["utterances"] = count - previous_count
        if count < previous_count:
            raise ValueError("Utterance counter reset")
        gap_ticks = tick - (old["ticks_total"] if old else 0)
        increment["unknown_keys"] = increment["utterances"]
        if count > previous_count and s.get("phrase"):
            key = s["phrase"]
            phrases[key] += 1
            increment["unknown_keys"] -= 1
            marks.setdefault("voice_"+key, stamp(row))
            if key in calls:
                if gap_ticks > 180:
                    gaps[key] += 1
                else:
                    pending.append((key, tick+180, target, dist(pos, target), dict(**stamp(row), crossed=False)))
        previous_count = count
        # Interpolate only the endpoint at +3 s of body time, never the adult's pose.
        for key, end, anchor, before, mark in list(pending):
            if tick >= end:
                pending.popleft()
                if tick > end and gap_ticks > 180:
                    gaps[key] += 1
                    continue
                t = (end-old["ticks_total"]) / gap_ticks
                point = [a+t*(b-a) for a, b in zip(old["pose"], pos)]
                d = dist(point, anchor)
                mark["crossed"] |= d < .96 <= before
                gap = 0 if tick == end else gap_ticks/60
                calls[key].append(dict(**mark, gain_m=before-d, gap_s=round(gap, 4)))
            elif dist(pos, anchor) < .96 <= before:
                mark["crossed"] = True
        for group in (totals, halves[half], days[midnight]):
            group.update(increment)
        previous, old = row, s

    if not previous:
        raise ValueError("No complete frames")
    waves = wave_report(palms)
    if waves:
        for key in ("in_view", "outside"):
            if waves[key]["best"] and waves[key]["best"]["rise_m"] > 0:
                marks["wave_"+key] = waves[key]["best"]
    return dict(complete=terminal, arms=arms, elapsed_s=row["elapsed"], goal_s=goal, final_hour=round(s["hour"], 5),
                world_days=round(s["body_s"]/1200, 5), scheduled_sleeps=sleeps, terminal_sleep=terminal,
                totals=summarize(totals), final_displacement_m=round(dist(initial, pos), 5),
                zones_body_s={k: round(t, 3) for k, t in zones.items()}, state_changes=changes, grabs=holds,
                monitor_replays=replays,
                mentor=dict(action_frames=actions, torso_in_view_frames=in_frame, keys=phrases, wave_3s=waves,
                            unknown_keys=totals["unknown_keys"],
                            calls_3s={k: calls_report(v, sum(p[0] == k for p in pending), gaps[k])
                                      for k, v in calls.items()}),
                wall_half_hours=[dict(index=i, **summarize(x)) for i, x in halves.items()],
                calendar_days=[dict(index=i, **summarize(x)) for i, x in days.items()], rewind=marks)


def report(folder):
    end = folder / "end.json"
    done = json.loads(end.read_bytes()) if end.exists() else None
    status = done["summary"] if done else json.loads((folder/"status.json").read_bytes())
    # status is published only after flush. Ignore a partial or concurrently growing tail.
    with (folder/"timeline.jsonl").open("rb") as stream:
        rows = (json.loads(stream.readline()) for _ in range(status["frames"]))
        result = analyze(rows, status["goal"], terminal=bool(done and not done["error"] and "sleep" in done))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.experiment), allow_nan=False, separators=(",", ":")))
