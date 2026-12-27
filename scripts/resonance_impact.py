"""Compare two archived interruption studies without running a crystal.

python scripts/resonance_impact.py OLD NEW --output comparison.json

Each directory contains trained.json, cold.json (--cycles 0), passive.json
(--passive) from interruption_probe and recall.json from interruption_recall.
The motor sign in those records is already relative to the learned direction.
All differences pair the same seed, actuator wiring and cue. Four conditions
from one seed are repeated measures, not four independent initialisations.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
from statistics import fmean


RUNS = ("trained", "passive", "cold", "recall")
ACTIVE = ("before", "after", "distracted", "delayed")
RECALL = ("held", "reset", "onset", "recall")
CASES = ("interrupted", "complete", "unrelated")
FIELDS = ("visual", "outlet", "without", "effect", "fresh", "fresh_effect")


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def index_trials(report, run, seeds):
    """Reject incomplete or unpaired designs. Never rely on aggregate scores."""
    phases = RECALL if run == "recall" else ACTIVE
    cases = (*CASES, "absent") if run == "recall" else CASES
    expected = set(product(range(report["seeds"]), (-1, 1), (-1, 1), cases))
    records = {}
    for row in report["trials"]:
        key = row["seed"], row["wiring"], row["side"], row["case"]
        if any(type(i) is not int for i in key[:3]) or key not in expected:
            raise ValueError(f"{run}: unexpected or duplicate condition {key}")
        expected.remove(key)
        trace = row["trace"]
        for point in phases:
            if not all(number(trace.get(point, {}).get(k)) for k in FIELDS):
                raise ValueError(f"{run}: missing or nonfinite reading at {key} {point}")
            t = trace[point]
            if not math.isclose(t["outlet"] - t["without"], t["effect"], abs_tol=1.e-12):
                raise ValueError(f"{run}: inconsistent contribution at {key} {point}")
            if point == "reset" and any(t[k] != 0 for k in FIELDS):
                raise ValueError(f"{run}: residual activity after reset at {key}")
        if run != "recall":
            if not all(number(row.get(k)) for k in ("observed", "predicted", "error")):
                raise ValueError(f"{run}: invalid pulse at {key}")
            if not math.isclose(row["observed"], float(key[-1] != "interrupted"), abs_tol=1.e-5):
                raise ValueError(f"{run}: unmatched stimulus strength at {key}")
        if key[0] < seeds:
            records.setdefault(key[:3], {})[key[3]] = row
    if expected:
        raise ValueError(f"{run}: missing condition {min(expected)}")
    return records


def load(folder, seeds=None):
    raw = {name: (folder / (name + ".json")).read_bytes() for name in RUNS}
    data = {name: json.loads(content) for name, content in raw.items()}
    trained = data["trained"]
    n = trained["seeds"]
    if seeds is None:
        seeds = n
    if type(n) is not int or type(seeds) is not int or not 0 < seeds <= n:
        raise ValueError("Requested seed prefix is not available")
    if type(trained["cycles"]) is not int or trained["cycles"] <= 0:
        raise ValueError("Expected positive training cycles")
    protocol = dict(seeds=seeds, cycles=trained["cycles"], delay_s=trained["delay_s"],
                    distractor_s=trained["distractor_s"], cue_s=data["recall"]["cue_s"])
    if not all(number(v) and v > 0 for v in protocol.values()) or protocol["delay_s"] <= protocol["distractor_s"]:
        raise ValueError("Invalid protocol intervals")
    runs = {}
    for name, report in data.items():
        recall = name == "recall"
        if (report["seeds"] != n or report["delay_s"] != protocol["delay_s"]
                or report["groups" if recall else "triplets"] != 4*n
                or report["cycles"] != (0 if name == "cold" else protocol["cycles"])
                or (not recall and (report["passive"] is not (name == "passive")
                                    or report["distractor_s"] != protocol["distractor_s"]))):
            raise ValueError(f"{name}: inconsistent control settings")
        runs[name] = index_trials(report, name, seeds)
    for key, events in runs["trained"].items():
        for case, event in events.items():
            for run in ("trained", "passive", "cold"):
                group = runs[run][key]
                if (group[case]["trace"]["before"] != group["complete"]["trace"]["before"]
                        or group[case]["predicted"] != group["complete"]["predicted"]):
                    raise ValueError(f"{run}: branches differ before the outcome at {key}")
            passive = runs["passive"][key][case]
            if (passive["trace"]["before"] != event["trace"]["before"]
                    or any(passive[k] != event[k] for k in ("observed", "predicted", "error"))):
                raise ValueError(f"Passive pulse differs at {key}")
            if event["trace"]["delayed"] != runs["recall"][key][case]["trace"]["held"]:
                raise ValueError(f"Pre-reset histories differ at {key}")
    hashes = {run: sha256(content).hexdigest() for run, content in raw.items()}
    return protocol, runs, hashes


def paired(old, new):
    """The values are sorted in blocks of four per seed, two wirings × two cues."""
    changes = [y - x for x, y in zip(old, new, strict=True)]
    per_seed = [fmean(changes[i:i+4]) for i in range(0, len(changes), 4)]

    def stats(values):
        return dict(mean=fmean(values), rms=math.sqrt(fmean(x*x for x in values)),
                    positive=sum(x > 0 for x in values))

    return dict(old=stats(old), new=stats(new), mean_change=fmean(changes),
                increased=sum(x > 0 for x in changes), decreased=sum(x < 0 for x in changes),
                change_by_seed=per_seed)


def direction(points):
    """A sign change counts only when both readings are nonzero."""
    return dict(correct=sum(p["outlet"] > 0 for p in points),
                silent=sum(p["outlet"] == 0 for p in points),
                towards=sum(p["outlet"] > 0 > p["without"] for p in points),
                away=sum(p["outlet"] < 0 < p["without"] for p in points),
                both_wirings={field: sum(points[i][field] > 0 and points[i+2][field] > 0
                                          for i in range(len(points)) if i % 4 < 2)
                              for field in ("outlet", "effect", "fresh")})


def compare_point(left, right, point):
    """Recompute all contrasts from paired single-trial values on each side."""
    keys = sorted(left)
    sets = [{case: [run[key][case]["trace"][point] for key in keys] for case in run[keys[0]]}
            for run in (left, right)]
    output = dict(direction={label: direction(s["interrupted"]) for label, s in zip(("old", "new"), sets)})
    for metric in FIELDS:
        values = [{case: [p[metric] for p in points] for case, points in s.items()} for s in sets]
        for v in values:
            for case in tuple(v):
                if case != "interrupted":
                    v["interrupted_minus_" + case] = [a - b for a, b in zip(v["interrupted"], v[case])]
        output[metric] = {case: paired(values[0][case], values[1][case]) for case in values[0]}
    return output


def compare(baseline, candidate, seeds=None):
    design, old, a = load(baseline, seeds)
    other, new, b = load(candidate, seeds)
    if design != other:
        raise ValueError("Different protocols. Use --seeds N only for a shared initial seed prefix.")
    result = {}
    for name in RUNS:
        points = RECALL if name == "recall" else ACTIVE
        result[name] = {p: compare_point(old[name], new[name], p) for p in points}
    return dict(protocol=design, matched=4*design["seeds"], wiring_pairs=2*design["seeds"],
                sources=dict(old=a, new=b), results=result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("baseline", type=Path)
    cli.add_argument("candidate", type=Path)
    cli.add_argument("--seeds", type=int, help="compare the same first N seeds of both archives")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if any(args.output.resolve() == (folder / (k + ".json")).resolve()
           for folder in (args.baseline, args.candidate) for k in RUNS):
        cli.error("Output would overwrite a source file")
    report = compare(args.baseline, args.candidate, args.seeds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf-8")
    print(f"{report['protocol']['seeds']} seeds, {report['matched']} matched triples")
    for name, point in (("trained", "delayed"), ("passive", "delayed"), ("cold", "delayed"), ("recall", "recall")):
        data = report["results"][name][point]
        print(f"{name}.{point}")
        for cohort in ("old", "new"):
            visual = data["visual"]["interrupted_minus_complete"][cohort]
            effect = data["effect"]["interrupted"][cohort]
            outlet = data["outlet"]["interrupted"][cohort]
            signs = data["direction"][cohort]
            print(f"  {cohort} visual gap {visual['mean']:+.7f} ({visual['positive']} positive), "
                  f"effect RMS {effect['rms']:.7f}, outlet RMS {outlet['rms']:.7f}, "
                  f"correct {signs['correct']}, flips towards {signs['towards']}, away {signs['away']}")
