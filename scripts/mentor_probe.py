"""Can a spoken word change the first fixation after distraction and a night?

Run scripts/mentor_probe.py --prepare once for the local Godot and speech stimuli.
Run scripts/mentor_probe.py to measure fresh learners, never the user's saved one.
Use --equal-rms --primary-only for a second run matching active recording power.

The apparatus controls the pictures and voice. Runtime sees RGB and PCM only.
The main comparison is new_voice_and_views after sleep in both branches.
The two words share each scene, so these are paired trials. Choosing one toy
regardless of the word earns 50%. Check individual fixation paths for this bias.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hearing.stream import SoundStream
from house.runtime import Runtime
from memory.night import SLEEP_S
from scripts.bench_stream import FOV, OFFSET, contact, scene
from world.mentor_voice import RATE, render
from world.room_link import DT, installation


TOYS = ("ball", "cube")
SPEAKERS = ("irina", "pavel")
VIEWS = ("train", "test", "test2")
BLOCK = round(DT * RATE)
BLANK = scene([])


def prepare(folder):
    """Generate stimuli offline in a separate process from the test."""
    folder.mkdir(exist_ok=True, parents=True)
    world, godot = installation()
    subprocess.run([godot, "--path", str(world), "--minimized", "--audio-driver", "Dummy",
                    "--script", str(Path(__file__).with_name("mentor_frames.gd").resolve()),
                    "--", str(folder.resolve())], check=True, cwd=world, timeout=45)
    for speaker in SPEAKERS:
        for toy, text in zip(TOYS, ("мяч", "кубик")):
            rate, sound = render(text, speaker)
            wavfile.write(folder / f"{speaker}_{toy}.wav", rate, (28500 * sound).astype("<i2"))


def inputs(folder):
    images, voices = {}, {}
    for view in VIEWS:
        pair = []
        for toy in TOYS:
            path = folder / f"{toy}_{view}.png"
            rgb = cv2.imread(str(path))
            if rgb is None or not np.ptp(rgb):
                raise ValueError(f"Missing or empty {path}. Run with --prepare.")
            pair.append(cv2.resize(rgb, (52, 52), interpolation=cv2.INTER_AREA)[:, :, ::-1])
        images[view] = pair
    for speaker in SPEAKERS:
        pair = []
        for toy in TOYS:
            path = folder / f"{speaker}_{toy}.wav"
            rate, pcm = wavfile.read(path)
            if rate != RATE or pcm.dtype != np.int16 or pcm.ndim != 1 or not pcm.any():
                raise ValueError(f"Expected non-silent {RATE} Hz mono PCM16 in {path}")
            pair.append(pcm.astype(np.float32) / 32768.)
        voices[speaker] = pair
    return images, voices


def match_levels(voices):
    """Optional loudness control on the external clips. Keep every sample and pause."""
    clips = [s for pair in voices.values() for s in pair]
    peaks = [float(np.max(abs(s))) for s in clips]
    levels = []
    for x, peak in zip(clips, peaks):
        active = np.flatnonzero(abs(x) >= peak * .05)
        levels.append(float(np.sqrt(np.mean(x[active[0]:active[-1] + 1] ** 2))))
    # One common active RMS, set by the recording needing the most peak headroom.
    target = min(level / peak for level, peak in zip(levels, peaks)) * max(peaks)
    for clip, level in zip(clips, levels):
        clip *= target / level
    return target


def schedule(seed, repeats, shuffled):
    """Counterbalance both image order and exposure to each word per image."""
    if repeats < 2 or repeats % 2:
        raise ValueError("Use an even number of repetitions per toy")
    rng = np.random.default_rng(seed)
    pictures = rng.permutation([0, 1] * repeats)
    words = pictures.copy()
    if shuffled:
        for i in (0, 1):
            words[pictures == i] = rng.permutation([0, 1] * (repeats // 2))
    return list(zip(pictures.tolist(), words.tolist()))


def learner(checkpoint=None):
    rt = Runtime(auto_load=False)
    rt.use_text_labels = False
    if checkpoint:
        rt._load_from_file(checkpoint, activate=False)
    rt.speech_mode = "wave"
    bc = rt.substrate.belief_core
    bc._use_labels = False
    rt.night.entrain(12 * 3600)  # keep spontaneous night boundaries out of a short trial
    rt.gaze.eye = (0., 0.)  # identical initial fixation, no later positioning
    return rt, SoundStream(bc, RATE)


def expose(rt, ear, frame, pcm):
    rt.hear_stream(ear, pcm, source="room", live_out=False, exposure=DT)
    vision = rt.see(frame, None, dict(fov_deg=FOV), DT, defer_gaze=True)
    rt.live(DT)
    vision["next_gaze"]()
    if rt.substrate.belief_core._labels:
        raise RuntimeError("This experiment must have no text labels")
    return np.degrees(rt.gaze.eye)


def blocks(pcm, count, lead=0):
    samples = np.zeros(count * BLOCK, np.float32)
    samples[lead * BLOCK:lead * BLOCK + len(pcm)] = pcm
    return samples.reshape(count, BLOCK)


def teach(rt, ear, images, sounds, plan):
    # Identical slot lengths and screen sequence in both conditions.
    show_for = 2 + max((len(s) + BLOCK - 1) // BLOCK for s in sounds)
    for image, word in plan:
        frame = scene([(images[image], 0.)])
        for i, pcm in enumerate(blocks(sounds[word], show_for + 5, lead=2)):
            expose(rt, ear, frame if i < show_for else BLANK, pcm)


def distract(rt, ear, seed):
    # Unrelated pictures and unlabelled sounds. Neither word or toy is replayed.
    rng = np.random.default_rng(seed)
    for _ in range(4):
        texture = rng.integers(32, 224, size=(52, 52, 3), dtype=np.uint8)
        noise = rng.normal(0., .025, BLOCK * 4)
        for i, pcm in enumerate(blocks(noise, 10)):
            expose(rt, ear, scene([(texture, (i - 5) * .9)]), pcm)


def read_gaze(path, angles):
    """Only the observer knows the centers. Count abstentions in the denominator."""
    hits = contact(np.asarray(path), np.asarray(angles))
    frames = np.flatnonzero(hits.any(axis=1))
    if not len(frames):
        return None, None
    frame = int(frames[0])
    return int(hits[frame].argmax()), frame


def trial(checkpoint, frame, signal, angles):
    # A disposable clone per cue and side. Test-time plasticity cannot leak.
    rt, ear = learner(checkpoint)
    path = []
    for i, pcm in enumerate(blocks(signal, 18)):
        eye = expose(rt, ear, BLANK if i < 4 else frame, pcm)
        if i >= 4:
            path.append(eye)
            if read_gaze(path, angles)[0] is not None:
                break
    first, tick = read_gaze(path, angles)
    return first, tick, np.round(path, 4).tolist()


def evaluate(rt, checkpoint, images, sounds):
    saved = rt.save(checkpoint, activate=False)
    if not saved["ok"]:
        raise RuntimeError(saved["error"])
    rows = []
    for view, pair in images.items():
        for flip in (1, -1):
            angles = [-OFFSET * flip, OFFSET * flip]
            frame = scene(zip(pair, angles))
            for speaker, words in sounds.items():
                for asked, signal in enumerate(words):
                    gc.collect()
                    first, tick, path = trial(checkpoint, frame, signal, angles)
                    rows.append(dict(view=view, speaker=speaker, asked=TOYS[asked],
                                     ball_left=flip == 1, first=TOYS[first] if first is not None else None,
                                     tick=tick, path_deg=path))
        print(view, summarize(rows), flush=True)
    return rows


def summarize(rows):
    return dict(total=len(rows), correct=sum(r["asked"] == r["first"] for r in rows),
                missed=sum(r["first"] is None for r in rows),
                ball=sum(r["first"] == "ball" for r in rows),
                left=sum(r["first"] is not None and (r["first"] == "ball") == r["ball_left"] for r in rows))


def run(args):
    images, sounds = inputs(args.images)
    level = match_levels(sounds) if args.equal_rms else None
    display = {k: v for k, v in images.items() if k != "train"} if args.primary_only else images
    cues = {"pavel": sounds["pavel"]} if args.primary_only else sounds
    report = dict(seed=args.seed, repeats=args.repeats, sleep_s=SLEEP_S, frame_s=DT, fov_deg=FOV,
                  offset_deg=OFFSET, active_rms=level, primary_only=args.primary_only, branches={})
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.report.parent) as tmp:
        checkpoint = Path(tmp) / "probe.baddle"
        for name in ("aligned", "shuffled"):
            plan = schedule(args.seed, args.repeats, name == "shuffled")
            branch = dict(plan=plan)
            report["branches"][name] = branch
            rt, ear = learner()
            print(name, plan, flush=True)
            teach(rt, ear, images["train"], sounds["irina"], plan)
            for phase in ("before", "after"):
                if phase == "after":
                    distract(rt, ear, args.seed)
                    branch["night"] = rt.sleep(SLEEP_S)
                print(phase, flush=True)
                rows = evaluate(rt, checkpoint, display, cues)
                held_out = [r for r in rows if r["speaker"] == "pavel" and r["view"] != "train"]
                branch[phase] = dict(all=summarize(rows), new_voice_and_views=summarize(held_out), trials=rows)
                print(name, phase, "unfamiliar voice and objects", summarize(held_out), flush=True)
                args.report.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
            del ear, rt
            gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare", action="store_true", help="Only render and synthesize the local stimuli")
    p.add_argument("--images", type=Path, default=ROOT / "scratchpad" / "mentor_stimuli",
                   help="Folder with paired toy images and speech PCM")
    p.add_argument("--report", type=Path, help="Where to save the observer's JSON report")
    p.add_argument("--seed", type=int, default=137)
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--equal-rms", action="store_true", help="Match the active RMS of all recordings")
    p.add_argument("--primary-only", action="store_true", help="Test just the unfamiliar voice and novel views")
    args = p.parse_args()
    if args.prepare:
        prepare(args.images)
    else:
        if args.report is None:
            name = "mentor_probe_rms.json" if args.equal_rms else "mentor_probe.json"
            args.report = ROOT / "scratchpad" / name
        run(args)
