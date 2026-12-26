"""Build a self-contained local replay. No network and no writes to the source life or bundles."""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from io import BytesIO
import json
import math
from pathlib import Path
import sys

from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from world.room_link import PORTS, DUAL_PORTS

LEFT_PORTS=DUAL_PORTS[len(PORTS):]

NAMES={"home":"Дом","street":"Улица","car":"Автомобиль","garage":"Гараж","lab":"Лаборатория",
       "school":"Школа","park":"Парк","library":"Библиотека","workshop":"Мастерская","track":"Автодром",
       "bench":"Сервисный стол","terminal":"Компьютер"}
OBJECTS=["красный кубик","оранжевый мяч","синий цилиндр","фиолетовый кубик","бирюзовый мяч",
         "большой мяч","синий кубик"]
DEVICES={"radio":"Радио","lamp":"Лампа","drawer_target":"Ящик","review":"Повтор на экране",
         "page":"Книга","query":"Клавиатура","web":"Поиск","in_car":"Автомобиль",
         "presses":"Терминал","requests":"Запрос в сеть","received":"Получен ответ",
         "voices":"Чтение вслух","screenings":"Запуск видео"}


def read(path,default=None):
    return json.loads(path.read_text(encoding="utf8")) if path.is_file() else default


def rounded(values):
    return [round(a,3) for a in values]


def prediction(rows):
    """Compare squared residuals to predicting zero change on the same exposures."""
    measured = [row[16] for row in rows if row[16] is not None]
    baseline = math.fsum(p[0]**2 for p in measured)
    error = math.fsum(p[2]**2 for p in measured)
    result = dict(samples=len(measured), ratio=error/baseline if baseline else None)
    # A post-exposure measurement cannot count as an earlier forecast.
    if measured and all(len(p) == 6 for p in measured):
        residual = math.fsum(p[4]**2 for p in measured)
        result["interference"] = dict(contacts=sum(p[3] > 0 for p in measured),
                                      removed=1-residual/baseline if baseline else None)
    return result


def summarize(out):
    run=read(out/"run.json")
    reciprocal=run.get("control")=="reciprocal-mm"
    end=read(out/"end.json")
    status=end["summary"] if end else read(out/"status.json")
    limit=end["frames"] if end else status["frames"]
    stopped=read(out/"stop.json")
    data=[]
    highlights=[]
    episodes=[]
    activities=Counter()
    zones=Counter()
    zone_seconds=Counter()
    regions=set()
    seen=set()
    distances=[]
    held={}
    pressure=[]
    bumps=paired=0
    previous=None
    nights=0
    origin=read(out/"state-001.json") if run["site"]=="continue" else None
    inherited_hits=origin["hits"] if origin else 0
    inherited_route=origin["route"] if origin else 0.
    inherited_nights=0
    first_contact=None
    last_press=0
    with (out/"timeline.jsonl").open(encoding="utf8") as f:
        terminal={}
        for n in range(1,limit+1):
            a=json.loads(next(f))
            if n!=a["n"]:
                raise ValueError("Non-contiguous archive")
            stats=a["stats"]
            if n==1 and origin:
                inherited_nights=stats["nights"]
            body=stats["body"]
            if n==1:
                dual=reciprocal and "left_touch" in body
            change=a["events"]
            for key in ("presses","requests","received","voices","screenings","provider","feed_requests","feed_received"):
                if key in change:
                    terminal[key]=change[key]
            zone=stats["zone"]
            pose=stats["pose"]
            zones[zone]+=1
            regions.add(stats["region"])
            paired+=int(a["paired"])
            if previous is not None:
                distances.append(math.dist(previous,pose))
            previous=pose
            pressure.append(body["touch"]>0 or body.get("left_touch",0)>0)
            bumps+=int(body["bump"]>.05)
            if first_contact is None and stats["touches"]>0:
                first_contact=n
                highlights.append([n,"Касание","Первый переход к контакту",1])
            if zone not in seen:
                highlights.append([n,NAMES.get(zone,zone),"Начало" if n==1 else "Первый вход в зону",3])
                seen.add(zone)
            if stats["nights"]-inherited_nights!=nights:
                highlights.append([n,"Ночь","Консолидация памяти",2])
                nights=stats["nights"]-inherited_nights
            if n>1:
                for key in change:
                    activities[key]+=1
                    if key in DEVICES and activities[key] <= 2:
                        highlights.append([n,DEVICES[key],"Смена состояния в мире",2])
                    if key=="presses":
                        if last_press and n-last_press>=60:
                            highlights.append([n,"Снова у экрана","Возобновление нажатий",3])
                        last_press=n
                if change.get("door") and activities["door"]==1:
                    highlights.append([n,"Дверь","Автоматика реагирует на приближение",1])
            for hand,key in (("right","held"),("left","left_held")):
                code=a.get(key,-1)
                if hand in held and code!=held[hand]["code"]:
                    held.pop(hand)["release"]=n
                if code<0:
                    continue
                p=a["props"][code]
                if hand not in held:
                    name=OBJECTS[code] if code<len(OBJECTS) else f"предмет №{code}"
                    held[hand]=dict(hand=hand,code=code,name=name,start=n,origin=p,
                                    peak=0.,distance=0.,travel=0.,release=None)
                    episodes.append(held[hand])
                grip=held[hand]
                grip["last"]=n
                grip["end"]=p
                grip["peak"]=max(grip["peak"],p[1]-grip["origin"][1])
                grip["distance"]=math.dist(p,grip["origin"])
                grip["travel"]=max(grip["travel"],grip["distance"])
            # Keep the original positions for archive playback. Column 16 is
            # either the legacy novelty count or this interval's unrounded norms.
            if reciprocal:
                sample=stats.get("prediction")
                metric=None if sample is None else [sample[k] for k in ("observed","expected","error")]
                if sample and "residual" in sample:
                    metric.extend(sample[k] for k in ("cancelled","residual","unmet"))
            else:
                metric=stats["surprises"]
            row=[a["elapsed"],a["offset"],*a["sizes"],zone,*rounded([pose[0],pose[2],stats["yaw"],stats["hour"],
                 body["touch"],body["bump"],stats["route"]-inherited_route]),stats["touches"],stats["updates"],stats["hits"]-inherited_hits,
                 metric,a["assemblies"],a["imagery"],a["held"],stats["nights"]-inherited_nights,
                 *rounded([stats["motors"].get(k,0.) for k in PORTS])]
            if reciprocal:
                body_s=round(stats["body_s"],6)
                zone_seconds[zone]+=body_s-(data[-1][29] if data else 0.)
                row.extend([body_s,round(stats["exposure_s"],6),rounded(stats["intent"])])
                # Append at 32. Both clocks and the full setpoint stay at 29–31.
                if dual:
                    row.append(dict(left_motors=rounded([stats["motors"][k] for k in LEFT_PORTS]),
                                    left_held=a["left_held"],left_touch=round(body["left_touch"],3),
                                    grip=round(body["grip"],3),left_grip=round(body["left_grip"],3)))
            data.append(row)
    # Separate these simulator labels from the video-only assembly evidence.
    def span(e):
        if reciprocal:
            return data[(e["release"] or e["last"])-1][29]-data[e["start"]-1][29]
        return (e["last"]+1-e["start"])/10
    for e in sorted(episodes,key=span,reverse=True)[:8]:
        duration=f" ≈ {span(e):.1f} с" if reciprocal and span(e)>0 else ""
        if not reciprocal:
            duration=f" {span(e):.1f} с"
        side={"right":" правой рукой","left":" левой рукой"}[e["hand"]] if dual else ""
        highlights.append([e["start"],e["name"].capitalize(),
                           f'Захват{side}{duration} · смещение {e["distance"]*100:.0f} см',4])
    if not reciprocal and first_contact==5 and (out/"evaluation-initial.json").exists():
        highlights.append([4,"Развилка","Один и тот же момент перед касанием",2])
    highlights.append([limit,"Финиш" if end else "Сейчас","Последний кадр",3])
    highlights.sort()
    distant=max(range(len(data)),key=lambda i: math.dist(data[0][6:8],data[i][6:8]))
    distance=math.dist(data[0][6:8],data[distant][6:8])
    if distance>3 and all(abs(h[0]-distant)>40 for h in highlights):
        highlights.append([distant+1,"Дальняя точка",f"{distance:.1f} м от старта",1])
        highlights.sort()
    total_size=sum(data[-1][1:5])
    part=limit//4 or 1
    intervals=[]
    for i in range(4):
        j=i*part
        k=(i+1)*part if i<3 else limit
        if j>=limit or k<=j:
            continue
        def change_at(col):
            return round(data[k-1][col]-(data[j-1][col] if j else 0),2)
        segment=data[j:k]
        interval=dict(start=j+1,end=k,seconds=change_at(0),touch=change_at(13),hits=change_at(15),
                      updates=change_at(14),travel=change_at(12),
                      pressure=sum(pressure[j:k]),bump=sum(v[11]>.05 for v in segment))
        if reciprocal:
            interval.update(prediction=prediction(segment),body_s=change_at(29),exposure_s=change_at(30))
        else:
            interval["novel"]=change_at(16)
        intervals.append(interval)
    facts=dict(frames=limit,seconds=data[-1][0],goal=status["goal"],source=run["source"],site=run["site"],
               stopped=bool(stopped and end and end["result"]["ok"] and stopped["frames"]==limit),
               web=run["web"],start=status["start"],complete=bool(end and not end.get("error") and
               end["result"]["ok"] and (status["seconds"]>=status["goal"] or
               (run.get("limit") and limit>=run["limit"]))),total_size=total_size,
               paired=paired,zones=zones,regions=len(regions),activities=activities,contact=sum(pressure),bumps=bumps,
               arms=2 if dual else 1,
               parent=run.get("parent"),feed=run.get("feed",False),wander=run.get("wander",False),
               furthest=round(distance,3),route=round(sum(distances),3),max_step=round(max(distances,default=0),3),
               highlights=highlights,episodes=episodes,quarters=intervals,terminal=terminal,summary=stats)
    if reciprocal:
        facts.update(control=run["control"],prediction=prediction(data),body_s=data[-1][29],
                     exposure_s=data[-1][30],zone_seconds=zone_seconds)
    return data,facts


def compare(out):
    checks={}
    for label in ("initial","at-1800","at-3600","at-5400","final"):
        result=read(out/f"evaluation-{label}.json")
        if result:
            checks[label]=result
    if "initial" not in checks:
        return None
    initial=checks["initial"]
    ref=initial["branch"]["prior"]
    matching=all(r["branch"]["prior"]==ref for r in checks.values()) and initial["immediate"]["prior"]==ref
    snapshots=[["Старт",initial["branch"]],["После касания",initial["immediate"]]]
    times={Path(s["result"]["path"]).stem:s["seconds"] for s in read(out/"status.json")["saves"]}
    for label in ("at-1800","at-3600","at-5400","final"):
        if label in checks:
            m=checks[label]
            snapshots.append(["Итог" if label=="final" else f'≈ {times[label]/60:.0f} мин',m["branch"]])
    trials=[]
    final=checks.get("final")
    if final and final.get("matched"):
        for b,a in zip(initial["trials"],final["trials"],strict=True):
            diff=[abs(v-u) for rowa,rowb in zip(a["commands"],b["commands"]) for v,u in zip(rowa,rowb)]
            trials.append([a["site"],a["seed"],*[v for k in ("contacts","grips","bumps","length")
                          for v in (b[k],a[k])],round(sum(diff)/len(diff),4)])
    retention=read(out/"retention.json",{})
    if final:
        retention[str(read(out/"end.json")["frames"])]=final["branch"]
    probes=[[int(frame),item["after"],item["motors"]] for frame,item in retention.items()
            if item["prior"]==ref]
    return dict(matching=matching,snapshots=snapshots,trials=trials,probes=probes,horizon=initial["horizon"],
                matched=final.get("matched") if final else None,reload=final.get("reload_max_error") if final else None,
                cues=len(initial["cues"]),bundle=final["sha256"] if final else None)


def choose(facts,count):
    limit=facts["frames"]
    ids={1,limit}
    ids.update(range(1,limit+1,max(1,limit//count)))
    for n,title,detail,weight in facts["highlights"]:
        ids.add(n)
        start=n-(15 if weight>=3 else 4)
        stop=n+(30 if weight>=3 else 6)
        ids.update(range(max(start,1),min(limit,stop)+1))
    for ep in sorted(facts["episodes"],key=lambda e:e["travel"],reverse=True)[:3]:
        ids.update(range(max(ep["start"]-10,1),min(limit,ep["last"]+14,ep["start"]+150)+1))
    return sorted(ids)


def jpg(raw,bound):
    with Image.open(BytesIO(raw)) as image:
        image.thumbnail((bound,bound*9//16),Image.Resampling.LANCZOS)
        with BytesIO() as buf:
            image.save(buf,"JPEG",quality=78)
            return base64.b64encode(buf.getvalue()).decode("ascii")


def dump(obj):
    return json.dumps(obj,separators=(",",":"),ensure_ascii=False,allow_nan=False).replace("<","\\u003c")


def report(out,dest,count):
    data,facts=summarize(out)
    # The legacy evaluation replays fixed velocity commands around frame 5.
    evaluation=None if facts.get("control")=="reciprocal-mm" else compare(out)
    facts["evaluation"]=evaluation
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.with_suffix(".json").write_text(json.dumps(facts,ensure_ascii=False,indent=2),encoding="utf8")
    ids=choose(facts,count)
    if evaluation:
        ids=sorted(set(ids).union(v[0] for v in evaluation["probes"] if v[0]<=len(data)))
    template=(ROOT/"api/templates/life.html").read_text(encoding="utf8")
    head,tail=template.split("<!--ARCHIVE-->")
    style=(ROOT/"api/static/life.css").read_text(encoding="utf8")
    code=(ROOT/"api/static/life.js").read_text(encoding="utf8")
    with dest.with_suffix(".part").open("w",encoding="utf8") as page, (out/"views.bin").open("rb") as file:
        page.write(head.replace("/*STYLE*/",style))
        page.write(dump(dict(facts=facts,labels=NAMES,rows=data,ids=ids))[:-1]+',"images":{')
        for k,n in enumerate(ids):
            entry=data[n-1]
            file.seek(entry[1])
            images=[jpg(file.read(size),bound) for size,bound in zip(entry[2:5],(640,560,384))]
            page.write(("," if k else "")+dump(str(n))+":"+dump(images))
        page.write("}}"+tail.replace("/*PLAYER*/",code))
    dest.with_suffix(".part").replace(dest)
    print("frames",len(data),"previews",len(ids),"MiB",round(dest.stat().st_size/1048576,1),
          "grips",len(facts["episodes"]),"finished",facts["complete"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("html",type=Path)
    parser.add_argument("--count",type=int,default=360)
    args=parser.parse_args()
    report(args.source,args.html,max(10,args.count))
