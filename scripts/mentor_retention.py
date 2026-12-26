"""Read MM and probe first fixation on copies of a completed mentor_life run.

python scripts/mentor_retention.py RUN --report scratchpad/retention.json

The run already contains the terminal sleep. No training, aging or additional
sleep is performed here. Each audiovisual test gets a fresh, disposable runtime.
"""
from __future__ import annotations

import argparse
import gc
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import mentor_probe as probe
from scripts.world_life import write
from world.room_link import DUAL_PORTS, PORTS


PHASES = ("initial", "final", "after-sleep")
MODES = ("hold", "change")
VIEWS = ("test", "test2")
# Numerical screen only. The stored bond components are float16. This is
# one storage increment at zero, not an estimate of behavioral significance.
MIN_RMS = float(np.nextafter(np.float16(0), np.float16(1)))


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def responses(bc, ports=PORTS):
    """Read the two independent inputs to the same MM for every actuator."""
    channels = ["room." + p for p in ports]
    zero = np.zeros(len(channels))
    axes = np.eye(len(channels))
    return {
        "hold": np.stack([bc.motor_echo(channels, e)[1].cpu().numpy() for e in axes]),
        "change": np.stack([bc.motor_echo(channels, zero, change=e)[1].cpu().numpy() for e in axes]),
    }


def compare(before, after, min_rms=MIN_RMS):
    """Signed projection on the pre-sleep prediction and real complex cosine."""
    x, y = (np.asarray(v, dtype=np.complex128) for v in (before, after))
    if not x.size or x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Expected paired finite MM responses of equal shape")
    x2, y2 = float(np.vdot(x, x).real), float(np.vdot(y, y).real)
    a, b = (x2 / x.size)**.5, (y2 / y.size)**.5
    result = dict(final_rms=a, after_sleep_rms=b, projection=None, cosine=None)
    if min(a, b) > min_rms:
        xy = float(np.vdot(x, y).real)
        result.update(projection=xy / x2, cosine=xy / (x2*y2)**.5)
    return result


def inspect(checkpoint, *, initial_arms=1):
    rt, _ = probe.learner(checkpoint)
    bc = rt.substrate.belief_core
    if bc._labels:
        raise ValueError("Expected a label-free lesson")
    state = rt.world_state or {}
    physics = state.get("physics") or {}
    arms = physics.get("arms", 1) if physics else initial_arms
    if arms not in (1, 2):
        raise ValueError("Unsupported arm count")
    meta = dict(seed=bc.seed, units=bc.n, bonds=bc._lat.k, device=str(bc.H.device), mm_present=bc.MM is not None,
                arms=arms, has_physics=bool(physics), ticks=physics.get("ticks"), nights=state.get("nights"))
    return meta, responses(bc, DUAL_PORTS if arms == 2 else PORTS)


def motor_report(checkpoints, min_rms):
    if not np.isfinite(min_rms) or min_rms < 0:
        raise ValueError("The RMS floor must be finite and nonnegative")
    info, waves = {}, {}
    # initial.baddle predates world creation. Test the silent control with the
    # very same set of actuator axes as the completed run, including the left arm.
    for phase in ("final", "initial", "after-sleep"):
        fallback = info["final"]["arms"] if phase == "initial" else 1
        info[phase], waves[phase] = inspect(checkpoints[phase], initial_arms=fallback)
        gc.collect()
        if phase == "initial" and (info[phase]["mm_present"] or any(np.any(x) for x in waves[phase].values())):
            raise ValueError("Initial control already contains MM or responds to a motor probe")
        for key in ("seed", "units", "bonds", "device", "arms"):
            if info[phase][key] != info["final"][key]:
                raise ValueError(f"Checkpoint mismatch in {key}")
    if any(info["final"][k] != info["after-sleep"][k] for k in ("ticks", "nights")):
        raise ValueError("World time changed between final and after-sleep")
    ports = DUAL_PORTS if info["final"]["arms"] == 2 else PORTS
    result = dict(checkpoints={p: info[p] for p in PHASES}, min_rms=min_rms, initial_silent=True)
    for mode in MODES:
        x, y = waves["final"][mode], waves["after-sleep"][mode]
        by_port = {p: compare(x[i], y[i], min_rms) for i, p in enumerate(ports)}
        result[mode] = dict(pooled=compare(x, y, min_rms), ports=by_port)
    return result


def gaze_trials(checkpoint, images, sounds):
    """The observer knows the objects. The learner receives only pixels and PCM."""
    rows = []
    for view in VIEWS:
        for sign in (1, -1):
            angles = [-sign * probe.OFFSET, sign * probe.OFFSET]
            frame = probe.scene(zip(images[view], angles))
            for speaker in probe.SPEAKERS:
                for asked, pcm in zip(probe.TOYS, sounds[speaker], strict=True):
                    gc.collect()
                    first, tick, path = probe.trial(checkpoint, frame, pcm, angles)
                    rows.append(dict(view=view, speaker=speaker, ball_left=sign == 1, asked=asked,
                                     first=probe.TOYS[first] if first is not None else None,
                                     tick=tick, path_deg=path))
    return rows


def scores(rows):
    """Two different words on an identical scene. One fixed preference scores half."""
    pairs = {}
    for r in rows:
        key = (r["view"], r["ball_left"], r["speaker"])
        answers = pairs.setdefault(key, {})
        if r["asked"] in answers:
            raise ValueError("Duplicate fixation trial")
        answers[r["asked"]] = r["first"]
    counts = dict(both_correct=0, both_reversed=0, same_object=0, incomplete=0)
    for answers in pairs.values():
        if answers.keys() != set(probe.TOYS):
            raise ValueError("Missing paired word")
        if None in answers.values():
            counts["incomplete"] += 1
        elif len(set(answers.values())) == 1:
            counts["same_object"] += 1
        elif all(word == toy for word, toy in answers.items()):
            counts["both_correct"] += 1
        else:
            counts["both_reversed"] += 1
    return dict(**probe.summarize(rows), pairs=counts)


def paired_scores(gaze, speaker):
    """Count the *same* correct trials on both sides of sleep, also in whole word pairs."""
    scenes = {(view, side) for view in VIEWS for side in (True, False)}
    expected = {(view, side, word) for view, side in scenes for word in probe.TOYS}
    hits, pairs = [], []
    for phase in PHASES:
        rows = [r for r in gaze[phase]["trials"] if r["speaker"] == speaker]
        answers = {(r["view"], r["ball_left"], r["asked"]): r["first"] for r in rows}
        if len(rows) != len(expected) or answers.keys() != expected:
            raise ValueError(f"Unpaired gaze trials for {phase}, {speaker}")
        hits.append({k for k, answer in answers.items() if k[2] == answer})
        pairs.append({s for s in scenes if all((*s, w) in hits[-1] for w in probe.TOYS)})

    def counts(total, initial, final, wake):
        return dict(total=total, correct_before_sleep=len(final), still_correct=len(final & wake),
                    new_correct_before_sleep=len(final - initial),
                    new_still_correct=len((final - initial) & wake))

    return dict(trials=counts(len(expected), *hits), both_words=counts(len(scenes), *pairs))


def run(folder, target, stimuli, *, min_rms=MIN_RMS, mm_only=False, equal_rms=False):
    if target.suffix.lower() != ".json":
        raise ValueError("Use a separate .json report")
    snapshots = {phase: folder / f"{phase}.baddle" for phase in PHASES}
    hashes = {name: digest(p) for name, p in snapshots.items()}
    target.parent.mkdir(exist_ok=True, parents=True)
    report = dict(checkpoint_sha256=hashes, mm=motor_report(snapshots, min_rms),
                  complete=mm_only, gaze={})
    write(target, report)
    if mm_only:
        return
    images, sounds = probe.inputs(stimuli)
    files = [f"{toy}_{view}.png" for toy in probe.TOYS for view in VIEWS]
    files += [f"{speaker}_{toy}.wav" for speaker in probe.SPEAKERS for toy in probe.TOYS]
    report.update(stimulus_sha256={name: digest(stimuli / name) for name in files},
                  active_rms=probe.match_levels(sounds) if equal_rms else None,
                  frame_s=probe.DT, fov_deg=probe.FOV, offset_deg=probe.OFFSET)
    for phase, checkpoint in snapshots.items():
        trials = gaze_trials(checkpoint, images, sounds)
        speakers = {s: scores([r for r in trials if r["speaker"] == s]) for s in probe.SPEAKERS}
        report["gaze"][phase] = dict(speakers=speakers, trials=trials)
        print(phase, speakers, flush=True)
        write(target, report)
    report["paired_gaze"] = {s: paired_scores(report["gaze"], s) for s in probe.SPEAKERS}
    if hashes != {name: digest(p) for name, p in snapshots.items()}:
        raise ValueError("Checkpoint changed during evaluation")
    report["complete"] = True
    write(target, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path, help="Directory produced by scripts/mentor_life.py")
    parser.add_argument("--images", type=Path, default=ROOT/"scratchpad"/"mentor_stimuli",
                        help="Existing paired RGB and WAV recordings from mentor_probe.py --prepare")
    parser.add_argument("--report", type=Path, help="Output JSON (default under scratchpad)")
    parser.add_argument("--min-rms", type=float, default=MIN_RMS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mm-only", action="store_true", help="Skip the 48 first-fixation tests")
    mode.add_argument("--equal-rms", action="store_true", help="Match active speech power")
    args = parser.parse_args()
    suffix = "-mm" if args.mm_only else "-rms" if args.equal_rms else ""
    out = args.report or ROOT/"scratchpad"/f"{args.experiment.resolve().name}-retention{suffix}.json"
    run(args.experiment, out, args.images, min_rms=args.min_rms, mm_only=args.mm_only, equal_rms=args.equal_rms)
    print("Report", out)
