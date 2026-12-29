"""Long-running autonomous Baddle-Zero session in Baddle_World with checkpoints and timelapse."""
from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import sys
import time
from math import degrees
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from house.runtime import Runtime
from vision.eye import FIELD_HALF_DEG
from world.room import RoomBody
from world.room_link import Room


def _progress(site, state, start_pose):
    dz = state["pose"][2] - start_pose[2]
    if site == "cradle":
        return float(state.get("cradle", {}).get("progress_z", dz))
    return -float(dz)


def _exposure(sample, body, previous, wall_s, prog_m):
    """Observer only. World positions in metres, eye in head and neck in body (+right, +up)."""
    state, history = sample.state, sample.history
    tick = int(state["ticks"])
    first = tick - history.ticks + 1
    contacts = {}
    for key in body.contacts:
        pressure = history.body[:, body.senses.index(key)].tolist()
        # As in RoomBody, a contact already present on the first sample has no known onset.
        before = previous[key] if previous is not None else pressure[0]
        onsets = [first + i for i, p in enumerate(pressure) if p > 0 and (pressure[i - 1] if i else before) == 0]
        contacts[key] = dict(pressure=pressure, onset_ticks=onsets, held=pressure[-1] > 0)

    def mean_effort(values):
        return dict(zip(body.channels, values.mean(axis=0).tolist(), strict=True))

    tilt, yaw, _ = state["head"]
    row = dict(step=body.steps, wall_s=round(wall_s, 4), sim_s=round(body.elapsed, 6),
               tick=tick, ticks=history.ticks, previous_ticks=history.previous_ticks,
               pose=state["pose"], yaw_deg=degrees(state["yaw"]), prog_m=prog_m, fov_deg=state.get("fov_deg", 90.),
               gaze_deg=list(map(degrees, body.rt.vision.eye)), neck_deg=[-degrees(yaw), degrees(tilt)],
               hand=state["hand"], left_hand=state["left_hand"], contacts=contacts,
               applied=mean_effort(history.drive), next_action=body.last_motor_effort,
               expectation_effect=body.last_expectation_effect, mismatch_rms=body.last_mismatch_rms)
    if history.force is not None:
        row["force"] = mean_effort(history.force)
    if state.get("spawn") == "cradle":
        cradle = state.get("cradle", {})
        row.update({key: cradle[key] for key in ("gate1_gap", "gate2_gap") if key in cradle})
    return row


def _tile(sample, label: str) -> np.ndarray:
    v0 = np.asarray(Image.open(io.BytesIO(sample.views[0])).convert("RGB"))
    v1 = np.asarray(Image.open(io.BytesIO(sample.views[1])).convert("RGB"))
    eye = np.asarray(Image.fromarray(sample.senses.left).resize((v0.shape[1], v0.shape[0])))
    cat = np.concatenate([v0, v1, eye], axis=1)
    im = Image.fromarray(cat)
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, cat.shape[1], 24], fill=(12, 16, 22))
    dr.text((8, 5), label, fill=(240, 240, 240))
    return np.asarray(im)


def _render_mp4(frames_dir: Path, out_mp4: Path, fps: int = 12) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not list(frames_dir.glob("frame_*.jpg")):
        return
    cmd = [ffmpeg, "-y", "-framerate", str(fps), "-i", str(frames_dir / "frame_%05d.jpg"),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", str(out_mp4)]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--site", default="cradle")
    ap.add_argument("--seconds", type=float, default=1800.0)
    ap.add_argument("--memory", type=Path, default=None)
    ap.add_argument("--snap-every", type=float, default=5.0)
    ap.add_argument("--fov-deg", type=float, default=2 * FIELD_HALF_DEG, help="Horizontal lens angle in degrees")
    args = ap.parse_args()

    out = args.out_dir.resolve()
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    log_path, tl_path = out / "run.log", out / "timeline.jsonl"

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    rt = Runtime(auto_load=False)
    if args.memory is not None:
        loaded = rt.load(args.memory)
        if not loaded["ok"]:
            raise RuntimeError(f"Cannot load {args.memory}: {loaded['error']}")
        log(f"Loaded memory {args.memory}")
    body = RoomBody(rt, dual=True, effort=True)
    t_start = time.monotonic()
    last_report = last_save = t_start
    last_snap = t_start - args.snap_every
    snap_idx = step = nights = rail_hits = rail_total = 0
    prev_hour = start_pose = action = last_sample = None
    max_prog = 0.0
    step_ms: list[float] = []

    log(f"Starting Baddle-Zero: site={args.site}, duration={args.seconds:.0f}s, n={rt.core.n}, k={rt.core.k}")
    try:
        with (Room(args.site, dual=True, continuous=True, effort=True, muscles=True, audio_channels=2,
                   fov_deg=args.fov_deg) as room,
              (out / "exposures.jsonl").open("a", encoding="utf-8", buffering=1) as trace):
            while (elapsed := time.monotonic() - t_start) < args.seconds:
                t0 = time.perf_counter()
                sample = room.drive(action)
                wall_s = time.monotonic() - t_start
                previous = body.prev
                action, _ = body.respond(sample.senses, sample.history, fov_deg=room.fov_deg)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                step += 1
                last_sample = sample
                step_ms = (step_ms + [dt_ms])[-200:]
                vals = np.fromiter(action.values(), dtype=np.float32)
                rail_hits += int((np.abs(vals) > 0.9).sum())
                rail_total += int(vals.size)

                pose = sample.state["pose"]
                if start_pose is None:
                    start_pose = list(pose)
                prog = _progress(args.site, sample.state, start_pose)
                max_prog = max(max_prog, prog)
                exposure = _exposure(sample, body, previous, wall_s, prog)
                exposure["vergence_deg"] = degrees(rt.vision._sight.verge)
                now = time.monotonic()
                if now - last_snap >= args.snap_every:
                    exposure["snapshot"] = f"frame_{snap_idx:05d}.jpg"
                trace.write(json.dumps(exposure, separators=(",", ":"), allow_nan=False) + "\n")

                cur_hour = sample.state["hour"]
                if prev_hour is not None and prev_hour < 23 <= cur_hour:
                    rt.sleep()
                    nights += 1
                    log(f"Night #{nights} consolidated at step={step}")
                prev_hour = cur_hour

                if "snapshot" in exposure:
                    last_snap = now
                    pan_d, tilt_d = exposure["neck_deg"]
                    eye_pan, eye_tilt = exposure["gaze_deg"]
                    lbl = (f"Baddle-Zero {args.site.upper()} {elapsed/60:4.1f}m | step={step} | "
                           f"touch={body.touches} | route={sample.state['route']:.1f}m | "
                           f"prog={prog:+.2f}m | neck={pan_d:+.0f},{tilt_d:+.0f} eye={eye_pan:+.0f},{eye_tilt:+.0f} deg | {dt_ms:.0f}ms")
                    Image.fromarray(_tile(sample, lbl)).save(frames_dir / exposure["snapshot"], quality=84)
                    snap_idx += 1

                if now - last_report >= 30.0 or step == 10:
                    last_report = now
                    vram = torch.cuda.memory_allocated() / 1e6 if torch.cuda.is_available() else 0.0
                    row = dict(wall_s=round(elapsed, 1), sim_s=round(body.elapsed, 1), step=step,
                               zone=sample.state["zone"], pose=[round(float(v), 2) for v in pose],
                               prog_m=round(prog, 2), max_prog_m=round(max_prog, 2),
                               route_m=round(float(sample.state["route"]), 2), hits=int(sample.state["hits"]),
                               touches=int(body.touches), nights=nights,
                               rail_pct=round(100.0 * rail_hits / max(rail_total, 1), 2),
                               step_ms_med=round(float(np.median(step_ms)), 1),
                               W_norm=round(float(rt.core.W_tot.norm()), 1), vram_mb=round(vram, 1))
                    with tl_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    log(f"wall={row['wall_s']:6.1f}s sim={row['sim_s']:6.1f}s step={step:5d} | "
                        f"zone={row['zone']} route={row['route_m']:5.1f}m prog={row['prog_m']:+.2f}m(max {row['max_prog_m']:+.2f}m) | "
                        f"touch={row['touches']} hits={row['hits']} rail={row['rail_pct']:.1f}% | "
                        f"{row['step_ms_med']:.1f}ms W={row['W_norm']:.0f} VRAM={row['vram_mb']:.0f}MB")

                if now - last_save >= 300.0:
                    last_save = now
                    rt.save(out / "latest.baddle")
    except KeyboardInterrupt:
        log("Interrupted.")
    finally:
        sv = rt.save(out / "final.baddle")
        summary = dict(site=args.site, wall_s=round(time.monotonic() - t_start, 1), sim_s=round(body.elapsed, 1),
                       steps=step, touches=int(body.touches), nights=nights, max_prog_m=round(max_prog, 2),
                       route_m=round(float(last_sample.state["route"]), 2) if last_sample else 0.0,
                       hits=int(last_sample.state["hits"]) if last_sample else 0.0,
                       zone_end=last_sample.state["zone"] if last_sample else "",
                       rail_pct=round(100.0 * rail_hits / max(rail_total, 1), 2),
                       step_ms_med=round(float(np.median(step_ms)), 1) if step_ms else 0.0,
                       W_norm=round(float(rt.core.W_tot.norm()), 1), saved_ok=bool(sv["ok"]),
                       saved_bytes=int(sv["bytes"]), timelapse_frames=snap_idx)
        (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        _render_mp4(frames_dir, out / "timelapse.mp4", fps=12)
        log(f"Finished! {json.dumps(summary, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
