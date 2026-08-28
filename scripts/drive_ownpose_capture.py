"""drive_ownpose_capture — the substrate DRIVES CARLA itself, and we log its OWN signals for path-
integration: efference (the pace it commands) + heading (egomotion dx) + the held BEV field. The forward
speed vision couldn't give (parallax) comes here from EFFERENCE — the substrate's own throttle lever, which
is what proprioception is: you know your pace from the command, not from watching the world zoom.

Runs FreeRun (engine carla10) headless against the already-running CARLA, polls the live drive, saves a log
the offline own-pose map reads. Short duration by arg for a smoke test.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/drive_ownpose_capture.py [seconds]
"""
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

OUT = os.path.join(_ROOT, "media", "carla_live")
DURATION = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
W, H = 256, 144


def main():
    os.makedirs(OUT, exist_ok=True)
    from api.runtime import Runtime
    from process.drive_runner import FreeRun

    rt = Runtime(auto_load=False)
    # GT pose for own-pose validation — the spawned carla_host inherits this env and logs ego x,y,yaw
    os.environ["BADDLE_POSE_LOG"] = os.path.join(OUT, "gt_pose.csv")
    run = FreeRun(rt, frame_dt=0.18, thin_dt=0.06,
                  world_kw={"engine": "carla10", "carla_port": 2000, "spawn": None},
                  fps=20.0, render_scale=3)
    rt._drive_run = run
    run.start()

    # wait for the world + first frames (numpy import ~1s in the host, CARLA connect + spawn a few s)
    t0 = time.time()
    while time.time() - t0 < 60 and not (run.running and int(getattr(run, "frames", 0)) > 3):
        if getattr(run, "error", False):
            print(f"[drive] host error before frames · frames={getattr(run,'frames',0)}")
            run.stop()
            return 1
        time.sleep(1.0)
    print(f"[drive] running={run.running} frames={getattr(run,'frames',0)} after {time.time()-t0:.0f}s", flush=True)
    if not run.running:
        print("[drive] never started")
        run.stop()
        return 1

    samples, held_stack, held_ts, frame_stack = [], [], [], []
    t0 = time.time()
    while time.time() - t0 < DURATION:
        try:
            st = run.state(with_pov=False)
            thr = float(st.get("motor", {}).get("throttle", 0.0))
            vs = getattr(rt, "_video_stream", None)
            seq, dx = getattr(getattr(vs, "body", None), "pub", (0, 0.0)) if vs is not None else (0, 0.0)
            fld = getattr(vs, "_last_field", None) if vs is not None else None
            held = None if (fld is None or getattr(fld, "_held", None) is None) else fld._held[0].copy()
            frame = getattr(vs, "_prev_frame", None) if vs is not None else None   # retina for the layout signature
            now = time.time() - t0
            steer = float(st.get("motor", {}).get("steer", 0.0))   # the STEER efference — the turn commanded
            samples.append((now, thr, float(seq), float(dx), float(st.get("sim_time", 0.0)), steer))
            if held is not None:
                held_stack.append(held.astype(np.uint8))
                held_ts.append(now)
                fr = np.asarray(frame) if frame is not None else None
                frame_stack.append(fr[:, :, :3].astype(np.uint8) if (fr is not None and fr.ndim == 3
                                   and fr.shape[:2] == (H, W)) else np.zeros((H, W, 3), np.uint8))
        except Exception as e:
            print(f"  sample err: {e}", flush=True)
        time.sleep(0.2)

    frames_done = int(getattr(run, "frames", 0))
    run.stop()
    time.sleep(0.5)
    samples = np.array(samples, dtype=np.float64)
    held = np.array(held_stack, dtype=np.uint8) if held_stack else np.empty((0,))
    frames = np.array(frame_stack, dtype=np.uint8) if frame_stack else np.empty((0,))
    np.savez_compressed(os.path.join(OUT, "live_log.npz"), samples=samples,
                        held=held, held_ts=np.array(held_ts, dtype=np.float64), frames=frames)
    thr = samples[:, 1] if len(samples) else np.array([0.0])
    print(f"[drive] {len(samples)} samples · {len(held_stack)} held snapshots · {frames_done} world frames")
    print(f"[drive] throttle-lever range {thr.min():+.2f}..{thr.max():+.2f} (mean {thr.mean():+.2f}) "
          f"→ commanded pace {(1+thr.mean())*0.5*8.3:.1f} m/s mean")
    print(f"→ media/carla_live/live_log.npz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
