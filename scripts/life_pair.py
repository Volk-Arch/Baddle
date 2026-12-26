"""A synchronised two-branch replay, with a common clock and identical map scales."""
from __future__ import annotations

import argparse
import base64
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path

from PIL import Image

ROOT=Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def lane(directory):
    meta=read(directory/"run.json")
    end=read(directory/"end.json")
    if not end["result"]["ok"] or end["error"] or end["frames"]!=meta["limit"]:
        raise ValueError("Incomplete branch")
    start=read(directory/"state-001.json")
    seen=set()
    track=[]
    start_xy=start["pose"][::2]
    far=0.
    path=0.
    held=set()
    previous=start_xy
    seq=None
    with (directory/"views.bin").open("rb") as video,(directory/"timeline.jsonl").open(encoding="utf8") as log:
        for line in log:
            row=json.loads(line)
            obs=row["stats"]
            video.seek(row["offset"])
            view=video.read(row["sizes"][0])
            if seq is None:
                eye=video.read(sum(row["sizes"][1:]))
                seq=sha256(view+eye).hexdigest()
            with Image.open(BytesIO(view)) as im, BytesIO() as buf:
                im.resize((512,288),Image.Resampling.LANCZOS).save(buf,"JPEG",quality=78)
                encoded=base64.b64encode(buf.getvalue()).decode("ascii")
            p=obs["pose"][::2]
            seen.add(tuple(math.floor(v*2) for v in p))
            path+=math.dist(p,previous)
            previous=p
            far=max(far,math.dist(p,start_xy))
            if row["held"]>=0:
                held.add(row["held"])
            track.append([round(p[0],3),round(p[1],3),round(path,2),len(seen),round(far,2),
                          obs["touches"],obs["hits"]-start["hits"],obs["surprises"],obs.get("decisions",row["n"]),encoded])
    stats=dict(start=start_xy,cells=len(seen),distance=round(path,2),furthest=round(far,2),
               touches=obs["touches"],hits=obs["hits"]-start["hits"],surprises=obs["surprises"],
               decisions=obs.get("decisions",row["n"]),held=sorted(held))
    return dict(meta=meta,track=track,stats=stats,signature=seq,state=start)


def build(a,b,dest):
    lanes=[lane(a),lane(b)]
    control,probe=lanes
    assert not control["meta"]["wander"] and probe["meta"]["wander"]
    for k in ("source","parent","limit","web"):
        if control["meta"][k] is None or control["meta"][k]!=probe["meta"][k]:
            raise ValueError("Branch mismatch: "+k)
    if control["state"]!=probe["state"] or control["signature"]!=probe["signature"]:
        raise ValueError("The initial physics or images do not match")
    last=control["meta"]["limit"]
    matched=0
    for l,r in zip(control["track"],probe["track"],strict=True):
        if l[:8]!=r[:8] or l[9]!=r[9]:
            break
        matched+=1
    meta=dict(parent=control["meta"]["parent"],source=control["meta"]["source"],frames=last,
              same_prefix=matched,initial_images=control["signature"],stats=[lane["stats"] for lane in lanes])
    print(meta["stats"],"identical",matched)
    dest.with_suffix(".json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    template=(ROOT/"api/templates/pair.html").read_text(encoding="utf8")
    data=json.dumps(dict(meta,lanes=[lane["track"] for lane in lanes]),separators=(",",":"))
    dest.write_text(template.replace("/*STYLE*/",(ROOT/"api/static/life.css").read_text(encoding="utf8")).replace(
        "<!--PAIR-->",data.replace("<","\\u003c")),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a",type=Path)
    parser.add_argument("b",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    build(args.a,args.b,args.output)
