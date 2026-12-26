"""Replay the same short prefix with a series of readouts. No runtime or learning in the replay."""
from __future__ import annotations

import argparse
from pathlib import Path
import os
import sys

from life_evaluate import ROOT, verify, fixed_history, read


def measure(out):
    if read(out/"run.json").get("control") == "reciprocal-mm":
        raise ValueError("This probe replays legacy step commands. Use skill_probe.py --servo for held setpoints.")
    digest=verify(out)
    baseline=read(out/"evaluation-initial.json")
    if not baseline["source"]==digest:
        raise ValueError("Control comes from a different run")
    sys.path[:0]=[str(out/"source"),str(ROOT)]
    exe=ROOT.parent/"Baddle_World"/".engine"/"Godot_v4.5.1-stable_win64.exe"
    if exe.is_file():
        os.environ.setdefault("BADDLE_GODOT",str(exe))
    os.environ["BADDLE_WORLD"]=str(out/"source"/"Baddle_World")
    import json
    destination=out/"retention.json"
    recorded=read(destination) if destination.is_file() else {}
    for checkpoint in read(out/"measurements.json"):
        if "4" not in checkpoint["motor"]:
            continue
        frame=str(checkpoint["frame"])
        motors=checkpoint["motor"]["4"]
        if frame in recorded and recorded[frame]["motors"]==motors:
            item=recorded[frame]
        else:
            item=fixed_history(out,motors)
        if item["prior"]!=baseline["branch"]["prior"]:
            raise ValueError(f"Unmatched control at {frame}")
        recorded[frame]=item
        temp=destination.with_suffix(".part")
        temp.write_text(json.dumps(recorded,indent=2,allow_nan=False),encoding="utf8")
        temp.replace(destination)
        print("probe",frame,round(item["after"],4),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("experiment",type=Path)
    measure(cli.parse_args().experiment.resolve())
