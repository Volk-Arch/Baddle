"""Read-only branch tests on a trusted local world_life archive, separate from the autonomous session."""
from __future__ import annotations

import argparse
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Predeclared sites, noise and horizons. No hand-written targets, paths or reward in evaluation.
TRIALS = (("home", 311), ("home", 312), ("school", 121), ("library", 482),
          ("lab", 740), ("garage", 919), ("street", 112), ("workshop", 283))
HORIZON = 24


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def verify(folder):
    manifest=folder/"source.json"
    digest=sha256(manifest.read_bytes()).hexdigest()
    if digest != read(folder/"run.json")["source"]:
        raise ValueError("Unexpected source manifest")
    for name,expected in read(manifest).items():
        if sha256((folder/"source"/name).read_bytes()).hexdigest()!=expected:
            raise ValueError("Changed source: "+name)
    return digest


def fingerprint(obs):
    digest=sha256()
    for a in (obs.left,obs.right,obs.pcm,np.array(list(obs.body.values()),dtype="<f4")):
        digest.update(a.tobytes())
    return digest.hexdigest()


def fixed_history(out, motor):
    from world.room_link import PORTS, Room
    with Room(read(out/"run.json")["site"]) as room, (out/"timeline.jsonl").open(encoding="utf8") as log:
        for _ in range(4):
            action=json.loads(next(log))["stats"]["motors"]
            frame=room.step(**action)
        result=room.step(**dict(zip(PORTS,motor)))
        return dict(prior=fingerprint(frame.senses), motors=list(motor),
                    before=frame.senses.body["touch"], after=result.senses.body["touch"],
                    change=[b-a for a,b in zip(frame.state["hand"],result.state["hand"])])


def trial(rt,location,seed):
    from world.room import RoomBody
    from world.room_link import Room
    body=RoomBody(rt)
    core=rt.substrate.belief_core
    rng=np.random.default_rng(seed)

    def policy(channels,cue=None,reward=0.,explore=.48):
        if reward:
            return dict.fromkeys(channels,0.)
        # Freeze the learned motor matrix. Match noise exactly across both branches.
        pulls=core.motor_read(channels,cue)
        return {key:float(np.clip(value+rng.normal(0,explore),-1,1)) for key,value in pulls.items()}

    rt.motor_step=policy
    action={}
    grips=bump_frames=contact_frames=0
    held=-1
    height=peak=0.
    commands=[]
    with Room(location) as room:
        for n in range(HORIZON+1):
            frame=room.step(**action)
            if n==0:
                initial=fingerprint(frame.senses)
            if n < HORIZON:
                action,_=body.respond(frame.senses)
                commands.append(list(action.values()))
            p=frame.state
            contact_frames+=int(frame.senses.body["touch"]>0)
            bump_frames+=int(frame.senses.body["bump"]>.05)
            code=p["held"]
            if code>=0:
                z=p["props"][code][0][1]
                if code!=held:
                    grips+=1
                    height=z
                peak=max(z-height,peak)
            held=code
    return dict(site=location,seed=seed,initial=initial,commands=commands,contacts=contact_frames,
                grips=grips,peak=peak,bumps=bump_frames,length=p["route"],end=p["pose"])


def test(out,tag,skip_trials):
    if read(out/"run.json").get("control") == "reciprocal-mm":
        raise ValueError("Historical step trials cannot replay servo data. Use skill_probe.py --servo and life_report.py.")
    # Load frozen packages in this process only. Treat archives like executable code.
    digest=verify(out)
    godot=ROOT.parent/"Baddle_World"/".engine"/"Godot_v4.5.1-stable_win64.exe"
    if godot.is_file():
        os.environ.setdefault("BADDLE_GODOT",str(godot))
    os.environ.update(BADDLE_WORLD=str(out/"source"/"Baddle_World"),BADDLE_AUTO_LOAD="0",BADDLE_WORLD_WEB="0")
    sys.path[:0]=[str(out/"source"),str(ROOT)]
    from house.runtime import Runtime
    from world.room_link import PORTS
    bundle=out/(tag+".baddle")
    memory_digest=sha256(bundle.read_bytes()).hexdigest()
    rt=Runtime(auto_load=False)
    rt._load_from_file(bundle,activate=False)
    core=rt.substrate.belief_core
    channels=["room."+p for p in PORTS]
    with np.load(out/"cues.npz",allow_pickle=False) as cues:
        pulls={k:list(core.motor_read(channels,cues[k]).values()) for k in cues}
    measurements=read(out/"measurements.json")
    results=dict(source=digest,checkpoint=tag,sha256=memory_digest,cues=pulls,horizon=HORIZON,trials=[])
    if tag=="initial":
        if any(any(values) for values in pulls.values()):
            raise ValueError("Initial motor readout is not zero")
        results["immediate"]=fixed_history(out,next(m["motor"]["4"] for m in measurements if m["frame"]==5))
    else:
        if tag=="final":
            end=read(out/"end.json")
            n=end["frames"]
            results["seconds"]=end["summary"]["seconds"]
        else:
            item=next(s for s in read(out/"status.json")["saves"] if Path(s["result"]["path"]).name==bundle.name)
            results["seconds"]=item["seconds"]
            n=item["frame"]
        expected=next(m["motor"] for m in reversed(measurements) if m["frame"]==n)
        results["reload_max_error"]=max(float(np.max(np.abs(np.subtract(pulls[k],v)))) for k,v in expected.items())
    results["branch"]=fixed_history(out,pulls["4"])
    print(tag,"same-prefix",results["branch"]["after"],"reload",results.get("reload_max_error"),flush=True)
    dest=out/("evaluation-"+tag+".json")
    del core
    if not skip_trials:
        for site,seed in TRIALS:
            rt._load_from_file(bundle,activate=False)
            row=trial(rt,site,seed)
            results["trials"].append(row)
            print(site,seed,"touch",row["contacts"],"grips",row["grips"],"bump",row["bumps"],flush=True)
            gc.collect()
    if sha256(bundle.read_bytes()).hexdigest()!=memory_digest:
        raise ValueError("Checkpoint changed during evaluation")
    if tag=="final" and not skip_trials:
        control=read(out/"evaluation-initial.json")
        results["matched"]=(digest==control["source"] and results["horizon"]==control["horizon"] and
                          results["branch"]["prior"]==control["branch"]["prior"]==control["immediate"]["prior"] and
                          all((a["site"],a["seed"],a["initial"])==(b["site"],b["seed"],b["initial"])
                              for a,b in zip(control["trials"],results["trials"],strict=True)))
    dest.write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("bundle",choices=("initial","at-1800","at-3600","at-5400","final"))
    parser.add_argument("--skip-trials",action="store_true",help="Recheck readout and first touch only.")
    args=parser.parse_args()
    test(args.directory.resolve(),args.bundle,args.skip_trials)
