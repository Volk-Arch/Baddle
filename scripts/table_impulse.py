"""Read completed table_return series and optional paired open/ controls.

python scripts/table_impulse.py scratchpad/impulse/base [another-series ...]

RMS uses sampled commands, not a clock reconstructed between exposures.
Applied values are window means from REWIND. The expectation effect is a
one-step projection. Only the recorded geometry describes actual motion.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.table_observer import revisit
from scripts.table_report import alternate, contrast


NAMES = ("a-a", "a-b", "b-a", "b-b")
IDENTITY = ("seed", "prefix_sha256", "live_sha256")
SETUP = ("source", "memory", "muscles", "audio_channels", "practice_frames", "practice_sha256")


def rms(values):
    squares = [v*v for v in values]
    return math.sqrt(math.fsum(squares) / len(squares)) if squares else None


def command_difference(a, b):
    """RMS of paired differences, never the difference of two RMS values."""
    if (a["gaze"] != b["gaze"] or abs(a["seconds"] - b["seconds"]) > 1.e-8
            or a["drive"].keys() != b["drive"].keys()):
        return None
    return rms(v - b["drive"][k] for k, v in a["drive"].items())


def branch(rows, result, track, frames):
    effects = [r["goal"]["effect_rms"] for r in rows if r.get("goal") is not None]
    applied = [f["telemetry"]["motors"] for f in frames]
    first, back = revisit(track)
    side = result["released_on"]
    carried = any(e["source"] == side and e["target"] != side for e in result["transfers"])
    free = result["free"]
    return dict(seconds=rows[-1]["seconds"], frames=len(rows), first_s=rows[0]["seconds"],
                mm_start=result.get("mm_start"),
                first_command_rms=rms(rows[0]["drive"].values()),
                command_rms=rms(x for r in rows for x in r["drive"].values()),
                applied_window_mean_rms=rms(x for m in applied for x in m.values()),
                projected_effect_rms=rms(effects), effect_frames=len(effects),
                pinch_m={k: free[k+"_pinch_m"] for k in ("start", "min", "end")},
                best_gain_m=free["pinch_best_gain_m"], ball_fovea_frames=free["ball_fovea_frames"],
                gaze_frames=free["gaze_frames"], ball_alone_s=first, then_opposite_s=back,
                grasped=result["grasped"], transferred=carried,
                returned_and_stayed=carried and side != result["familiar"] and result["placed"])


def study(folder):
    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    report = read("report.json")
    if not report["complete"]:
        raise ValueError(f"Incomplete study: {folder}")
    results = report["results"]
    geometry = read("initial.json")["tables"]
    rows, branches, pairs = {}, {}, {}
    for name in NAMES:
        result = results[name]
        rows[name] = read(name+".json")
        if (name != result["familiar"]+"-"+result["released_on"] or len(rows[name]) != result["free_frames"]
                or abs(rows[name][-1]["seconds"] - result["seconds"]) > 1.e-8):
            raise ValueError(f"Inconsistent trial: {folder} {name}")
        player = (folder / (name+".html")).read_text(encoding="utf-8")
        record = json.loads(player.split('id="rw-record">', 1)[1].split('</script>', 1)[0])
        frames = record["frames"][result["prefix_frames"]:]
        track = alternate(rows[name], frames, geometry, name[2])
        branches[name] = branch(rows[name], result, track, frames)
        branches[name]["exposure_s"] = read(name+"-prefix.json")[-1]["seconds"]
    for side, other in ("ab", "ba"):
        sham, moved = side+"-"+side, side+"-"+other
        if any(results[sham][k] != results[moved][k] for k in IDENTITY):
            raise ValueError(f"Unmatched exposure: {folder} {side}")
        a, b = rows[sham], rows[moved]
        shift = contrast(a, b)
        pairs[side] = dict(familiar_minus_displaced_shift=shift,
                           first_command_difference_rms=command_difference(a[0], b[0]) if shift is not None else None)
    out = {k: report.get(k) for k in (*SETUP, "open_motor")}
    out.update(path=str(folder), seed=results["a-a"]["seed"], branches=branches, first_input=pairs)
    return out, results, rows


def control(a, b, live, opened):
    """First readout is paired. Later trajectories have independent clocks."""
    matched = all(a[k] == b[k] for k in IDENTITY)
    key = "first_senses_sha256"
    senses = a.get(key) == b.get(key) if a.get(key) or b.get(key) else None
    delta = command_difference(live[0], opened[0]) if matched and senses is True else None
    other = {round(r["seconds"], 8): r for r in opened}
    common = [(r, other[t]) for r in live if (t := round(r["seconds"], 8)) in other]
    gaps = [(r["seconds"], r["observation"]["pinch_m"] - s["observation"]["pinch_m"])
            for r, s in common] if delta is not None else []
    signed = None if delta is None else {k: v-opened[0]["drive"][k] for k, v in live[0]["drive"].items()}
    return dict(same_start=matched, same_first_senses=senses, first_command_difference_rms=delta,
                first_command_difference=signed,
                common_frames=len(gaps), common_s=gaps[-1][0] if gaps else None,
                live_minus_open_pinch_m=gaps[-1][1] if gaps else None,
                max_abs_pinch_difference_m=max((abs(d) for _, d in gaps), default=None))


def direction(x, y):
    """Cosine of two effects, aligned by physical port."""
    if x is None or y is None or x.keys() != y.keys():
        return None
    norm = math.hypot(*x.values()) * math.hypot(*y.values())
    return math.fsum(v*y[k] for k, v in x.items()) / norm if norm else None


def placement_response(effects, first_input):
    """Remove the common response within each history. Always subtract A from B."""
    change = {}
    for h in ("a", "b"):
        a, b = effects[h+"-a"], effects[h+"-b"]
        if (first_input[h]["first_command_difference_rms"] is None or
                a is None or b is None or a.keys() != b.keys()):
            return None
        change[h] = {port: b[port] - a[port] for port in a}
    return dict(b_minus_a=change, rms={h: rms(v.values()) for h, v in change.items()},
                cosine=direction(change["a"], change["b"]))


def compare(folder):
    out, results, rows = study(folder)
    if (folder / "open" / "report.json").is_file():
        opened, controls, other = study(folder / "open")
        if out["open_motor"] or not opened["open_motor"] or any(out[k] != opened[k] for k in SETUP):
            raise ValueError(f"Unexpected control configuration: {folder}")
        out["open"] = opened
        out["paired"] = {k: control(results[k], controls[k], rows[k], other[k]) for k in NAMES}
        effects = {k: pair["first_command_difference"] for k, pair in out["paired"].items()}
        out["placement_response"] = placement_response(effects, out["first_input"])
        out["effect_direction_cosine"] = {
            "same_history_a": direction(effects["a-a"], effects["a-b"]),
            "same_history_b": direction(effects["b-b"], effects["b-a"]),
            "opposite_moves": direction(effects["a-b"], effects["b-a"]),
        }
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    folders = [p for root in args.paths for p in
               ([root] if (root/"report.json").exists() else sorted(f.parent for f in root.glob("*/report.json")))]
    if not folders:
        parser.error("No table_return series found")
    print(json.dumps([compare(p) for p in folders], ensure_ascii=False, allow_nan=False, indent=2))
