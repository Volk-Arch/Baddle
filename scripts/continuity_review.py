"""Offline measurements and original camera frames from completed city lives."""
from __future__ import annotations

import argparse
from base64 import b64decode, b64encode
from hashlib import sha256
import json
from math import dist, isclose
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.mentor_coordination import FOVEA_DEG, pinch_fovea, project, sample, stereo, to_local
from scripts.continuity_compare import study
from scripts.table_observer import PINCH_M


def retinal_angles(hands, head, vergence):
    """One signed vergence correction per eye in the retina's angular chart."""
    visible, left, right, y, z = stereo(hands, head)
    vertical = np.arctan2(y, z) - head[:, 3:4]
    result = []
    for i, (x, side) in enumerate(((left, 1), (right, -1))):
        horizontal = np.arctan2(x, z) - head[:, 2:3] - side*vergence[:, None]/2
        error = np.degrees(np.hypot(horizontal, vertical))
        result.append(np.where(visible[:, :, i] & np.isfinite(error), error, np.inf))
    return np.stack(result, axis=2)


def shifted_gaze(hands, head, vergence, observed):
    """Descriptive time-shift control. Adjacent shifts are not independent."""
    counts = []
    for i in range(1, len(head)):
        angles = retinal_angles(hands, np.roll(head, i, axis=0), np.roll(vergence, i))
        counts.append(int((angles <= FOVEA_DEG).any(axis=(1, 2)).sum()))
    return dict(shifts=len(counts), at_least_observed=sum(n >= observed for n in counts),
                mean=sum(counts)/len(counts) if counts else None)


def read(path):
    return json.loads(path.read_bytes())


def city(folder):
    end = read(folder / "end.json")
    logs = [json.loads(line) for line in (folder / "timeline.jsonl").read_bytes().splitlines()]
    if end["error"] or not logs or end["frames"] != len(logs):
        raise ValueError(f"Missing observations in {folder}")
    samples = [sample(r) for r in logs]
    head = np.array([s.head for s in samples])
    hands = np.array([s.local for s in samples])
    contact = np.array([s.contact for s in samples])
    vergence = np.asarray([s.vergence for s in samples], float)
    eyes, offsets = project(hands, head)
    seen = eyes.any(axis=2)
    offsets = np.where(seen & np.isfinite(offsets), offsets, np.inf)
    nearest = offsets.min(axis=1)
    best = int(nearest.argmin()) if np.isfinite(nearest).any() else 0
    angles = retinal_angles(hands, head, vergence)
    hits = angles <= FOVEA_DEG
    motors = sorted(logs[0]["stats"]["motors"])
    drive = np.array([[r["stats"]["motors"][k] for k in motors] for r in logs])
    retained = read(folder / "retention.json")["mm"]
    final = logs[-1]["stats"]
    times = np.asarray([s.body_s for s in samples])
    if len(logs) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("Nonmonotone or too short recording")
    # Variation per second of the applied history averages. The regulator
    # and its mechanical acceleration cannot be recovered from these alone.
    variation = float(np.abs(np.diff(drive, axis=0)).sum(axis=0).mean() / (times[-1]-times[0]))
    metrics = dict(frames=len(logs), seconds=final["body_s"], route=final["route"],
                   contacts=final["touches"], grasp_frames=sum(any(v is not None and v >= 0 for v in s.held)
                                                               for s in samples),
                   wrist_frames=int(seen.any(axis=1).sum()),
                   wrist_fovea=int((nearest <= FOVEA_DEG).sum()),
                   eye_hits=[[int(i+1), int(w), int(e), float(angles[i,w,e])]
                             for i, w, e in np.argwhere(hits)],
                   eye_contact=int((hits.any(axis=2) & contact).any(axis=1).sum()),
                   either_frames=int(hits.any(axis=(1, 2)).sum()),
                   both_frames=int(hits.all(axis=2).any(axis=1).sum()),
                   pinch=pinch_fovea(hands, head, contact, vergence),
                   wrist_contact_frames=int((seen & contact).any(axis=1).sum()),
                   min_angle=float(nearest[best]) if np.isfinite(nearest[best]) else None,
                   variation=variation, high_fraction=float((np.abs(drive) > .95).mean()),
                   retained={mode: retained[mode]["pooled"]["projection"] for mode in ("hold", "change")})
    metrics["control"] = shifted_gaze(hands, head, vergence, metrics["either_frames"])
    frames = []
    with (folder / "views.bin").open("rb") as f, (folder / "right.bin").open("rb") as right:
        for i, r in enumerate(logs):
            s = r["stats"]
            f.seek(r["offset"] + sum(r["sizes"][:2]))
            jpg = f.read(r["sizes"][2])
            right.seek(s["right_offset"])
            second = right.read(s["right_bytes"])
            if (not jpg.startswith(b"\xff\xd8") or len(jpg) != r["sizes"][2] or
                    not second.startswith(b"\xff\xd8") or len(second) != s["right_bytes"]):
                raise ValueError("Incomplete eye frame")
            # Only archived pixels and observer readings. No inferred depth.
            frames.append(dict(n=r["n"], t=s["body_s"], gaze=s["gaze"], verge=s["vergence"],
                               touch=bool(contact[i].any()), wrist=bool(seen[i].any()),
                               angle=float(nearest[i]) if np.isfinite(nearest[i]) else None,
                               eyes=[float(a) if np.isfinite(a) else None for a in angles[i].min(axis=0)],
                               right=b64encode(second).decode("ascii"),
                               image=b64encode(jpg).decode("ascii")))
    return dict(metrics=metrics, frames=frames, best=best, link=folder.name+"/rewind.html")


def closest(rows, frames):
    """Freeze only the winning wrist in chassis coordinates, keeping actual pose and ball."""
    if len(rows) != len(frames) or not rows:
        raise ValueError("Missing REWIND frames")
    idx = min(range(len(rows)), key=lambda i: rows[i]["observation"]["pinch_m"])
    row, record = rows[idx], frames[idx]
    sample = record["telemetry"]
    obs = row["observation"]
    gaps = obs["pinch_by_hand_m"]
    hand = min(gaps, key=gaps.get)
    prefix = "left_" if hand == "left" else ""
    ball = to_local(sample["pose"], sample["yaw"], row["position"])

    def gap(body):
        pinch = (.72*body[prefix+"slide"], 1.48*body[prefix+"lift"], -1.19*body[prefix+"reach"]-PINCH_M)
        return dist(pinch, ball)

    if (dist(sample["ball"], row["position"]) > 1.e-5 or
            not isclose(gap(sample["body"]), obs["pinch_m"], abs_tol=1.e-5)):
        raise ValueError("REWIND and recorded geometry disagree")
    last = next((r["seconds"] for r in reversed(rows[:idx+1]) if r["observation"]["ball_in_view"]), None)
    return dict(n=row["frame"], t=row["seconds"], gap=obs["pinch_m"], hand=hand,
                frozen=gap(frames[0]["telemetry"]["body"]), fovea=obs["ball_fovea"],
                unseen=None if last is None else row["seconds"]-last,
                outside=record["views"][0], eye=record["views"][1])


def replay(folder, name):
    rows = read(folder / (name+".json"))
    page = (folder / (name+".html")).read_text(encoding="utf8")
    frames = json.loads(page.split('id="rw-record">', 1)[1].split('</script>', 1)[0])["frames"]
    return closest(rows, frames[len(read(folder / (name+"-prefix.json"))):])


def publish(root):
    runs = {name: city(root / name) for name in ("school", "school-joint", "school-load", "street", "street-load")}
    for name, run in runs.items():
        if not (root / run["link"]).exists():
            raise FileNotFoundError(run["link"])
        frame = run["frames"][run["best"]]
        if run["metrics"]["min_angle"] is not None:
            (root / name / "closest.jpg").write_bytes(b64decode(frame["image"]))
            (root / name / "closest-right.jpg").write_bytes(b64decode(frame["right"]))
    stats = {name: run["metrics"] for name, run in runs.items()}
    (root / "city.json").write_text(json.dumps(stats, indent=2, allow_nan=False), encoding="utf8")
    control, loaded = (read(root / filename) for filename in ("control.json", "loaded.json"))
    data = dict(runs=runs, fovea=FOVEA_DEG,
                tables=[study["summary"] for study in (control["before"], control["after"], loaded["after"])],
                matched=all(all(r["same_inputs"].values()) for r in (control, loaded)))
    transfer = root / "transfer"
    if (transfer / "report.json").exists() and read(transfer / "report.json")["complete"]:
        result = study(transfer)
        after = loaded["after"]
        protocol = result["protocol"].copy()
        with (root / "school-load" / "after-sleep.baddle").open("rb") as checkpoint:
            digest = sha256()
            for block in iter(lambda: checkpoint.read(2**20), b""):
                digest.update(block)
        if protocol["memory"] != digest.hexdigest():
            raise ValueError("Different memory in transfer experiment")
        protocol["memory"] = None
        if protocol != after["protocol"] or result["source"] != after["source"]:
            raise ValueError("Different protocol or source in transfer experiment")
        data["transfer"] = dict(matched=result["prefixes"] == after["prefixes"])
        data["approaches"] = {name: replay(transfer, name) for name in ("a-a", "a-b", "b-b", "b-a")}
        data["tables"].append(result["summary"])
        (root / "transfer.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    content = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    (root / "index.html").write_text(template.replace("/*CITY*/", content), encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    publish(cli.parse_args().root)
