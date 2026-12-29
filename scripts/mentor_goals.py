"""Read an autonomous lesson. All windows are observations, not separate trials."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from math import sqrt
from pathlib import Path
from statistics import mean, median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def moments(values):
    x = [v for v in values if v is not None]
    return dict(n=len(x), mean=mean(x), median=median(x)) if x else dict(n=0, mean=None, median=None)


def contraction(held_rms, sample):
    """Reduction in squared distance to the frozen hypothetical target x(t)+g(t).
    A projection alone misses overshoot and transverse motion.
    """
    motion = sample.get("motion_rms")
    if motion is None:
        # Early journals only stored the inner product and its cosine.
        cosine = sample["approach"]
        if not held_rms or not cosine:
            return None
        motion = sample["shift"] / (held_rms * cosine)
    return 2*sample["shift"] - motion*motion


def components(held_rms, sample):
    """Resolve the observed change along and across the original residual.
    Both lengths are measured in units of that residual. No later goal enters.
    """
    motion = sample.get("motion_rms")
    if not held_rms or motion is None:
        return None
    along = sample["shift"] / held_rms**2
    return along, sqrt(max(0., (motion / held_rms)**2 - along**2))


def summarize(frames):
    active = [g for g in frames if g is not None]
    if not active:
        raise ValueError("This journal has no expectation trace")
    windows = {}
    for k in (1, 10, 30):
        samples = [(frames[i-k], goal[str(k)]) for i, goal in enumerate(frames)
                   if i >= k and goal and str(k) in goal and frames[i-k]]
        reductions = [contraction(start["rms"], s) for start, s in samples]
        valid = [x for x in reductions if x is not None]
        axes = [v for start, s in samples if (v := components(start["rms"], s)) is not None]
        windows[str(k)] = dict(span_s=moments(s["span"] for _, s in samples),
                               persistence=moments(s["persistence"] for _, s in samples),
                               approach=moments(s["approach"] for _, s in samples),
                               contraction=moments(valid), closer=sum(x > 0 for x in valid),
                               along=moments(a for a, _ in axes),
                               transverse=moments(b for _, b in axes),
                               closer_along=sum(0. < a < 2. for a, _ in axes),
                               missed=len(samples)-len(valid))
    return dict(frames=len(frames), measured=len(active), residual=moments(g["rms"] for g in active),
                holding_power=moments(g.get("holding_power") for g in active),
                heat=moments(g.get("heat") for g in active),
                strain=moments(g.get("strain_rms") for g in active),
                recoil=moments(g.get("recoil_rms") for g in active),
                setpoint=moments(g["intent_rms"] for g in active),
                effect=moments(g["effect_rms"] for g in active), windows=windows)


def prediction_summary(pairs):
    """Compare MM against forecasting zero change on exactly the same exposures."""
    if not pairs:
        return None
    observed = sum(m["observed"]**2 for m in pairs)
    error = sum(m["error"]**2 for m in pairs)
    return dict(n=len(pairs), improved=sum(m["error"] < m["observed"] for m in pairs),
                no_change_rms=sqrt(observed / len(pairs)), error_rms=sqrt(error / len(pairs)),
                relative_rmse=sqrt(error / observed) if observed else None)


def report(folder):
    meta = json.loads((folder/"status.json").read_bytes())
    count = meta["frames"]
    goals, boundaries, fovea, predictions = [], [0], [], []
    with (folder/"timeline.jsonl").open("rb") as file:
        for i in range(count):
            row = json.loads(file.readline())
            if row["n"] != i+1:
                raise ValueError("Broken sequence")
            stats = row["stats"]
            if "goal" not in stats:
                raise ValueError("No trace in this version")
            if stats["nights"] >= len(boundaries):
                boundaries.append(i+1)
            goals.append(stats["goal"])
            if stats.get("prediction") is not None:
                predictions.append(stats["prediction"])
            if stats.get("fovea") is not None:
                fovea.append(stats["fovea"])
    blocks = [dict(first=a+1, last=b, **summarize(goals[a:b]))
              for a, b in zip(boundaries, boundaries[1:]+[count]) if any(goals[a:b])]
    # Cumulative meters restart on waking. Read their endpoints once per
    # waking interval, since a frame may cover several receptor grains.
    nights = folder / "sleep.json"
    endpoints = {s["frame"]: s["energy"] for s in json.loads(nights.read_bytes())
                 if "energy" in s} if nights.exists() else {}
    for block in blocks:
        last = endpoints.get(block["last"])
        if last is None:
            last = next(g for g in reversed(goals[block["first"]-1:block["last"]]) if g)
        for key in ("holding_loss", "return_energy", "confirmed_energy"):
            if key in last:
                block[key] = last[key]
    result = dict(complete=(folder/"end.json").is_file(), elapsed_s=meta["seconds"],
                  motor_prediction=prediction_summary(predictions),
                  **summarize(goals), waking_intervals=blocks)
    if fovea:
        result["fovea"] = {
            key: moments(r["gain"] for r in fovea if r["continuous"] == same)
            for key, same in (("within_fixation", True), ("across_jump", False))}
    return result


def clip(folder, path, first, last, title, *, eye=False, right_eye=False):
    """Standalone REWIND with both unmodified views and time-aligned PCM."""
    from api.rewind_export import export_html
    from world.rewind import Rewind
    from world.room_link import decode_pcm
    if first < 1 or last < first or last-first >= 600 or path.suffix.lower() != ".html":
        raise ValueError("Use a positive starting frame, at most 600 exposures and a separate .html file")
    limit = json.loads((folder/"status.json").read_bytes())["frames"]
    if last > limit:
        raise ValueError("Wait until both images and sound have been flushed")
    if right_eye and (eye or not (folder/"right.bin").is_file()):
        raise ValueError("Select one eye. A right-eye clip needs a stereo archive.")
    rw = Rewind()
    with (folder/"timeline.jsonl").open("rb") as file, (folder/"views.bin").open("rb") as images, \
            ((folder/"right.bin").open("rb") if right_eye else nullcontext()) as right, \
            (folder/"room.pcm").open("rb") as audio:
        for i in range(1, last+1):
            line = file.readline()
            if i < first:
                continue
            row = json.loads(line)
            s = row["stats"]
            images.seek(row["offset"])
            sizes = row["sizes"]
            first_view = images.read(sizes[0])
            if right_eye:
                if "right_offset" not in s or not s.get("right_bytes"):
                    raise ValueError(f"Missing right eye at exposure {i}")
                right.seek(s["right_offset"])
                size = s["right_bytes"]
                second = right.read(size)
            else:
                if eye:
                    images.seek(sizes[1], 1)
                size = sizes[2 if eye else 1]
                second = images.read(size)
            views = first_view, second
            audio.seek(s["audio_offset"])
            pcm = audio.read(s["audio_bytes"])
            if len(pcm) != s["audio_bytes"] or row["n"] != i or list(map(len, views)) != [sizes[0], size]:
                raise ValueError(f"Incomplete exposure {i}")
            rw.push(i, views, s, pcm=decode_pcm(pcm, s.get("audio_channels", 1)))
    with path.open("wb") as page:
        page.writelines(export_html(rw.snapshot(), caption=title, eye=eye or right_eye))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--clip", nargs=2, type=int, metavar=("FIRST", "LAST"))
    eyes = parser.add_mutually_exclusive_group()
    eyes.add_argument("--eye", action="store_true", help="Use the recorded left eye as the second camera.")
    eyes.add_argument("--right-eye", action="store_true", help="Use the recorded right eye as the second camera.")
    parser.add_argument("--title", default="Baddle · REWIND")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.clip:
        if not args.output:
            parser.error("Specify --output for the clip")
        clip(args.folder, args.output, *args.clip, args.title, eye=args.eye, right_eye=args.right_eye)
    else:
        raw = json.dumps(report(args.folder), ensure_ascii=False, indent=2, allow_nan=False)
        if args.output:
            if args.output.suffix != ".json":
                parser.error("Use a .json filename for the report")
            args.output.write_text(raw, encoding="utf-8")
        else:
            print(raw)
