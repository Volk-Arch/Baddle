"""Timed, observational Baddle World run. No scripted motor commands, resets or operator interventions."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from house.runtime import Runtime
from world.room import RoomRun
from world import mentor_voice
from world.room_link import installation, PHYSICS_HZ, SITES


def parse_life_args(parser, argv=None):
    """The world and mentor recorders use the same physics clock options."""
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--continuous", action="store_true", default=True,
                      help="Keep the drives running between observations (default).")
    mode.add_argument("--lockstep", action="store_false", dest="continuous",
                      help="Advance a single exposure per observation.")
    pace = parser.add_mutually_exclusive_group()
    pace.add_argument("--wall-hz", type=int, metavar="HZ",
                      help=f"Maximum physics ticks per wall second (1–{PHYSICS_HZ}, default {PHYSICS_HZ}).")
    pace.add_argument("--adaptive", action="store_true",
                      help="Adjust the wall clock to the learner's processing time.")
    args = parser.parse_args(argv)
    if not args.continuous and (args.adaptive or args.wall_hz is not None):
        parser.error("--lockstep cannot be combined with --adaptive or --wall-hz")
    if args.wall_hz is not None and not 1 <= args.wall_hz <= PHYSICS_HZ:
        parser.error(f"--wall-hz must be between 1 and {PHYSICS_HZ}")
    if args.continuous and not args.adaptive and args.wall_hz is None:
        args.wall_hz = PHYSICS_HZ
    return args


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write(path, data):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    # On Windows a concurrent status reader may briefly deny delete sharing.
    # Keep publication atomic, and surface persistent or unrelated failures.
    deadline = time.monotonic() + 1.
    while True:
        try:
            os.replace(tmp, path)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32) or time.monotonic() >= deadline:
                raise
            time.sleep(.02)


def freeze(out):
    # The observation run uses private copies of code and scene. No runtime settings, user files or bundles.
    scene, godot = installation()
    dest = out / "source"
    dest.mkdir()
    for name in ("body", "vision", "world", "hearing", "memory", "house", "speech"):
        for p in (ROOT / name).rglob("*.py"):
            local = dest / p.relative_to(ROOT)
            local.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(p, local)
    shutil.copyfile(__file__, dest / "world_life.py")
    private = dest / "Baddle_World"
    private.mkdir()
    for p in scene.iterdir():
        if p.suffix in (".gd", ".godot", ".tscn"):
            shutil.copyfile(p, private / p.name)
    shutil.copytree(scene / "media", private / "media")
    hashes = {p.relative_to(dest).as_posix(): sha256(p.read_bytes()).hexdigest()
              for p in sorted(dest.rglob("*")) if p.is_file()}
    write(out / "source.json", hashes)
    os.environ.update(BADDLE_WORLD=str(private), BADDLE_GODOT=str(godot))
    return sha256((out / "source.json").read_bytes()).hexdigest()


class ObservedLife(RoomRun):
    """The observer never writes to the learner's state or action."""
    def __init__(self, rt, site, out, seconds, frames, log, *, continuous=True, velocity=None,
                 wall_hz=PHYSICS_HZ):
        # Both clocks use the same servos. Lockstep advances exactly six ticks per frame.
        super().__init__(rt, spawn=site, continuous=continuous, velocity=velocity, wall_hz=wall_hz)
        self.output, self.duration = out, seconds
        self.video, self.log = frames, log
        self.started = None
        self.next_save = 0
        self.cues = {}
        self.summary = {}
        self.checkpoints = []
        self.writes = []
        self.events = []
        self.last_visual = {}
        self.milestones = set()
        self.saved_time = 0.
        self.last_status = -10.
        self.stop_after = None

    def read_cues(self, n):
        bc = self.rt.substrate.belief_core
        values = {str(k): list(bc.motor_read(self.learner.channels, cue).values())
                  for k, cue in self.cues.items()}
        self.checkpoints.append(dict(frame=n, at=stamp(), motor=values))
        write(self.output / "measurements.json", self.checkpoints)

    def _tick_done(self, frame, sim_dt):
        super()._tick_done(frame, sim_dt)
        n = self.frames
        bc = self.rt.substrate.belief_core
        if self.started is None:
            self.started = time.monotonic()
            self.began = stamp()
            self.next_save = min(180, self.duration)
        elapsed = time.monotonic() - self.started
        p = self.rt.world_state["physics"]
        stats = self.stats
        exposure = self.rewind.exposure(n)
        eye = BytesIO()
        Image.fromarray(frame).save(eye, "JPEG", quality=85)
        images = (*exposure.views, eye.getvalue())
        offset = self.video.tell()
        for jpg in images:
            self.video.write(jpg)
        if n in (1, 2, 3, 4, 5, 8, 12, 18, 24, 32, 48, 64):
            self.cues[n] = bc.H.detach().clone()
            np.savez(self.output / "cues.npz", **{str(i): a.cpu().numpy() for i, a in self.cues.items()})
        if n in (1, 4, 5, 10, 20, 40, 64, 100, 200, 500, 1000):
            self.read_cues(n)
        grips = {k: p[k] for k in ("held", "left_held") if k in p}
        changes = {k: p[k] for k in ("radio","lamp","door","drawer_target","review","page",
                                      "query","web","in_car","zone","region","hits")}
        changes.update(grips)
        changes["door"] = int(changes["door"] > .5)
        if "desktop" in self.rt.world_state:
            changes.update(self.terminal.counters())
        physics = {k: changes[k] for k in changes if self.last_visual.get(k) != changes[k]}
        if physics:
            self.events.append(dict(n=n, elapsed=elapsed, changes=physics))
        self.last_visual = changes
        row = dict(n=n, elapsed=round(elapsed,3), offset=offset, sizes=list(map(len,images)),
                   paired=self.paired, stats=stats, assemblies=bc._m, imagery=len(self.rt.imagery._seen_keys),
                   events=physics, **grips, props=[v[0] for v in p["props"]])
        self.log.write(json.dumps(row, separators=(",",":"), allow_nan=False)+"\n")
        if n <= 64:
            write(self.output / ("state-%03d.json" % n), p)
        finished = elapsed>=self.duration or (self.stop_after is not None and n>=self.stop_after)
        if n==1 or n%30==0 or finished or elapsed >= self.last_status+12:
            self.video.flush()
            self.log.flush()
            self.last_status = elapsed
            self.summary = dict(start=self.began, now=stamp(), seconds=round(elapsed,3), goal=self.duration,
                                frames=n, stats=stats, assemblies=bc._m, imagery=len(self.rt.imagery._seen_keys),
                                paired=self.paired, events=len(self.events), saves=self.writes)
            write(self.output / "status.json", self.summary)
        if finished:
            self.stop_event.set()
        elif elapsed >= self.next_save:
            self.read_cues(n)
            target = self.output / "rolling.baddle"
            for mark in (1800, 3600, 5400):
                if elapsed >= mark and mark not in self.milestones:
                    self.milestones.add(mark)
                    target = self.output / f"at-{mark}.baddle"
                    break
            self.writes.append(dict(frame=n, seconds=elapsed, result=self.rt.save(target)))
            write(self.output / "events.json", self.events)
            self.next_save = elapsed + 300
            print(n, round(elapsed), stats["zone"], round(stats["route"],2), stats["updates"],
                  self.writes[-1]["result"]["ok"], flush=True)


def main(out, seconds, site, web, *, resume=None, limit=None, feed=False, continuous=True, wall_hz=PHYSICS_HZ):
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.environ["BADDLE_WORLD_WEB"] = "1" if web else "0"
    os.environ["BADDLE_WORLD_FEED"] = "1" if feed and web else "0"
    rt = Runtime(auto_load=False, data_path=out / "final.baddle")
    parent=None
    if resume is not None:
        source=resume.resolve()
        parent=sha256(source.read_bytes()).hexdigest()
        rt._load_from_file(source,activate=False)
        if not rt.world_state:
            raise ValueError("A saved world is required for a branch")
        site="continue"
    spawn = rt.world_state["physics"].get("spawn") if resume is not None else site
    if spawn in mentor_voice.SITES:
        mentor_voice.prepare(installation()[0])
    digest = freeze(out)
    write(out / "run.json", dict(started=stamp(), seconds=seconds, site=site, web=web, source=digest,
                                  control="reciprocal-mm", parent=parent, limit=limit, feed=feed,
                                  continuous=continuous, wall_hz=wall_hz if continuous else None))
    initial = rt.save(out / "initial.baddle",activate=False)
    if not initial["ok"]:
        raise RuntimeError(initial["error"])
    with (out / "views.bin").open("xb") as video, (out / "timeline.jsonl").open("x", encoding="utf8") as log:
        run = ObservedLife(rt, site, out, seconds, video, log, continuous=continuous, wall_hz=wall_hz)
        run.stop_after=limit
        run.start()
        run.thread.join()
        if run.frames:
            run.read_cues(run.frames)
        result = rt.save()
        write(out / "events.json", run.events)
        write(out / "end.json", dict(now=stamp(), frames=run.frames, error=run.error_tb,
                                      summary=run.summary, result=result))
        if run.error or not result["ok"]:
            raise RuntimeError(run.error_tb or result["error"])
        print("Finished", run.frames, run.summary, flush=True)


def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seconds", type=int, default=7200)
    parser.add_argument("--site", choices=SITES, default="home")
    parser.add_argument("--web", action="store_true", help="Enable public HTTPS at the library keyboards")
    parser.add_argument("--feed",action="store_true",help="Start automatic educational programming with --web.")
    parser.add_argument("--resume",type=Path,help="Branch from a trusted bundle with an existing world.")
    parser.add_argument("--steps",type=int,help="Also stop after this many observations.")
    args = parse_life_args(parser, argv)
    if args.seconds < 1:
        parser.error("--seconds must be positive")
    if args.steps is not None and args.steps<1:
        parser.error("--steps must be positive")
    if args.feed and not args.web:
        parser.error("--feed requires --web")
    main(args.out, args.seconds, args.site, args.web, resume=args.resume, limit=args.steps,
         feed=args.feed, continuous=args.continuous, wall_hz=args.wall_hz)


if __name__ == "__main__":
    cli()
