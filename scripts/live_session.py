"""Long-running autonomous Baddle-Zero session in Baddle_World with checkpoints and timelapse."""
from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from house.runtime import Runtime
from world.room import RoomBody
from world.room_link import Room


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
        with Room(args.site, dual=True, continuous=True, effort=True, muscles=True, audio_channels=2) as room:
            while (elapsed := time.monotonic() - t_start) < args.seconds:
                t0 = time.perf_counter()
                sample = room.drive(action)
                action, _ = body.respond(sample.senses, sample.history)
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
                prog = float(start_pose[2] - pose[2])
                max_prog = max(max_prog, prog)

                cur_hour = sample.state["hour"]
                if prev_hour is not None and prev_hour < 23 <= cur_hour:
                    rt.sleep()
                    nights += 1
                    log(f"Night #{nights} consolidated at step={step}")
                prev_hour = cur_hour

                now = time.monotonic()
                if now - last_snap >= args.snap_every:
                    last_snap = now
                    pan_d = np.degrees(sample.senses.body["pan"] * 1.4)
                    tilt_d = np.degrees(sample.senses.body["tilt"] * 1.32)
                    lbl = (f"Baddle-Zero {args.site.upper()} {elapsed/60:4.1f}m | step={step} | "
                           f"touch={body.touches} | route={sample.state['route']:.1f}m | "
                           f"prog={prog:+.2f}m | pan={pan_d:+4.0f} tilt={tilt_d:+4.0f} | {dt_ms:.0f}ms")
                    Image.fromarray(_tile(sample, lbl)).save(frames_dir / f"frame_{snap_idx:05d}.jpg", quality=84)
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
