"""REWIND of a short session. Fresh memory, no network, no interventions in the learner."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from api.rewind_export import export_html
from world.mentor_voice import OUTDOOR, SITES
from world.rewind import Rewind
from world.room import RoomRun, telemetry
from world.room_link import Room, DT


class Session(RoomRun):
    def __init__(self, rt, site, frames):
        super().__init__(rt, spawn=site, continuous=False)
        self.limit = frames

    def _tick_done(self, frame, sim_dt):
        super()._tick_done(frame, sim_dt)
        if self.frames >= self.limit:
            self.stop_event.set()


def observe(site, frames, passive, *, save=None, fork=None, invite=True):
    if passive:
        archive = Rewind()
        with Room(site, dual=True) as room:
            for _ in range(frames):
                sample = room.drive()
                applied = dict(zip(room.ports, sample.history.drive.mean(0).tolist(), strict=True))
                archive.push(sample.seq, sample.views, telemetry(sample, applied), pcm=sample.senses.pcm)
                speech = sample.state["lesson"]
                if speech["key"] and speech["pos"] < 4410:
                    print(sample.seq, speech["key"], flush=True)
        return archive.snapshot()
    from house.runtime import Runtime
    rt = Runtime(auto_load=False)
    if fork:
        rt._load_from_file(fork, activate=False)
        # Only the demonstrator changes. Retain the actual drives and learned state.
        rt.world_state["physics"]["mentor"]["beckon"] = invite
        site = "continue"
    rt.speech_mode = "wave"
    rt.use_text_labels = False
    rt.substrate.belief_core._use_labels = False
    run = Session(rt, site, frames)
    run.start()
    run.thread.join()
    if run.error:
        raise RuntimeError(run.error_tb)
    if save:
        result = rt.save(save, activate=False)
        if not result["ok"]:
            raise RuntimeError(result["error"])
    return run.rewind.snapshot()


def summary(frames):
    """Hold each invitation point fixed, so a walking adult earns no displacement."""
    result = []
    active = None
    for f in frames:
        info = f.telemetry["mentor"]
        if info["action"] not in ("invite", "waiting"):
            active = None
            continue
        if active is None:
            target = info["position"]
            active = dict(start=f.seq, mode=info["action"], target=target,
                          initial=info["distance"], closest=info["distance"])
            result.append(active)
        d = math.dist(f.telemetry["pose"], target)
        active.update(end=f.seq, closest=min(d, active["closest"]), final=d)
    last = frames[-1].telemetry
    return dict(frames=len(frames), seconds=round(len(frames)*DT, 3), route=last["route"],
                speech=last["mentor"]["utterances"], invitations=result)


def write_replay(base, frames, title, report):
    with base.with_suffix(".html").open("wb") as file:
        file.writelines(export_html(frames, caption=title))
    base.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    base.with_suffix(".jpg").write_bytes(frames[min(58, len(frames)-1)].views[0])
    print(report, flush=True)


def compare(out):
    """One shared life to the last exposure before the adult stops, two continuations."""
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        checkpoint = Path(tmp)/"before.baddle"
        prefix = observe("lesson", 119, False, save=checkpoint)
        if any(f.telemetry["mentor"]["action"] == "invite" for f in prefix):
            raise RuntimeError("The invitation already started. Check the scene timing.")
        for invite in (True, False):
            follow = observe("lesson", 151, False, fork=checkpoint, invite=invite)
            # Each Godot session starts its camera counter at 1. Re-index the
            # *observer's* archive, leaving all actual images and PCM intact.
            archive = Rewind()
            for i, frame in enumerate(prefix + follow, 1):
                pcm = np.frombuffer(frame.pcm, dtype="<i2").astype(np.float32) / 32768.
                archive.push(i, frame.views, frame.telemetry, pcm=pcm)
            full = archive.snapshot()
            name = "invite" if invite else "wait"
            title = "Общая память до 11,9 с · " + ("жест и голос" if invite else "без приглашения")
            report = dict(condition=name, shared_frames=len(prefix), **summary(full))
            write_replay(out/("branch-"+name), full, title, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", choices=SITES, default="lesson")
    parser.add_argument("--passive", action="store_true", help="Parked body for a demonstration of the world alone.")
    parser.add_argument("--compare", action="store_true", help="Two continuations from the same pre-invitation save.")
    parser.add_argument("--seconds", type=int, default=28, choices=range(1, 61), metavar="1..60")
    parser.add_argument("--out", type=Path, default=ROOT/"scratchpad")
    args = parser.parse_args()
    os.environ["BADDLE_WORLD_WEB"] = "0"
    os.environ["BADDLE_WORLD_FEED"] = "0"
    args.out.mkdir(parents=True, exist_ok=True)
    if args.compare:
        if args.passive or args.site != "lesson":
            parser.error("--compare requires the autonomous lesson")
        return compare(args.out)
    frames = observe(args.site, round(args.seconds/DT), args.passive)
    title = "Показ воспитателя · робот неподвижен" if args.passive else "Самостоятельный запуск · новая память"
    if args.site in OUTDOOR:
        title += " · прогулка и вождение"
    if args.site in ("walk", "outing_quiet"):
        title += " · без приглашения"
    report = dict(site=args.site, passive=args.passive, **summary(frames))
    base = args.out/(args.site+("-demo" if args.passive else "-live"))
    write_replay(base, frames, title, report)


if __name__ == "__main__":
    main()
