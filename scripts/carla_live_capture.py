"""carla_live_capture — the LIVING world recorded the way the body lives it (09-12).

Igor: «может надо carla нормально записать в 30 кадров секунду». The body grew on `carla_full` — 5 frames a second, a
pose difference standing in for the gyro, an open 340 m route teleported back to its start each lap — while the world
it is judged in lives 20 frames a second with a real gyro and never drives the same way twice. What shows only live
(the window's cost, 09-11) was invisible offline, and every live question cost a 28-minute run. A record of the living
world gives what the live world cannot: the same frames twice, for two forms of an organ.

The same as the live host (`process/carla_host`): the pair — one body camera `CAM` in the 16:9 frame of `drive_runner`,
the right eye `CARLA_BASELINE_M` to the right, each yawed outward by `CARLA_TOE_DEG`, both rigid at `CAM_X_M` / `CAM_Z_M`;
the world's tick (`FPS`, synchronous); the IMU as the body feels it, the samples of the two warm-up ticks withheld; the
Traffic Manager drives from the host's own start (the lane nearest the world's origin, or the spawn point `CAP_SPAWN`),
snapped to the lane centre.
Different, and why: the Traffic Manager takes the same turn at every junction (`set_route`), so the car circles one
block — a CLOSED loop driven continuously, a revisit is a real revisit without a teleport (09-12: 383 · 391 m a lap
from that spawn); lights are OBEYED by default since 09-13 (`CAP_LIGHTS=0` ignores them — the stops are what the live
world has and the 09-12 record lacked, roadmap 3); no depth,
semantics or wide eye — the live world has none.

Records per tick: frames.npy · frames_right.npy (uint8 H×W×3) · poses.npy (`utils.recording.POSE_COLS`; the lap by
return to the start, the IMU in g_lat · g_lon · yaw_rate) · times.npy (the world time of the frame: a per-tick record
declares its step by it, and `Recording` feels its canals from the sensor, as the live body does); once: optics.npy (the
pair's field ⊕ toe, degrees — the record's own optics law).

`CAP_W` — the pair's width in pixels (the body's camera `CAM` by default; 09-27: a 2048 record for the small cells'
fixation — the step-55 identity was capped by the source's pixel floor, σ = 2 px).

⚠ Runs on .venv-carla10:  CAP_SET=carla_live20 CAP_LAPS=3 .venv-carla10/Scripts/python.exe scripts/carla_live_capture.py
"""
from __future__ import annotations

import math
import os
import queue
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from adapters.eye import CAM  # noqa: E402
from process.carla_host import CAM_X_M, CAM_Z_M, CARLA_BASELINE_M, CARLA_FOV_DEG, CARLA_TOE_DEG  # noqa: E402
from process.drive_runner import _FRAME_ASPECT  # noqa: E402
from utils.recording import POSE_COLS, POSE_N  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "media",
                   os.environ.get("CAP_SET", "carla_live20"))
LAPS = int(os.environ.get("CAP_LAPS", 3))
SPAWN = int(os.environ["CAP_SPAWN"]) if os.environ.get("CAP_SPAWN") else None   # the second route: a spawn point of the map
TURN = os.environ.get("CAP_TURN", "Right")          # the same turn at every junction ⇒ one block, circled
FPS = 20.0                                          # the live world's tick (`lived_judge_probe`: FreeRun at 20)
MAX_S = float(os.environ.get("CAP_MAX_S", 300.0))   # world seconds — the buffer is preallocated on disk
LIGHTS = os.environ.get("CAP_LIGHTS", "1") != "0"    # ⊙ 09-13 (роадмап 3): по умолчанию светофоры ДЕРЖАТ, как живьём —
#                                                     стоянка и есть то, чего у прежней записи не было; CAP_LIGHTS=0 — прежняя
W = int(os.environ.get("CAP_W", CAM[0]))
H = W * _FRAME_ASPECT[1] // _FRAME_ASPECT[0]
LAP_R, LAP_AWAY, LAP_MIN_M = 8.0, 50.0, 100.0      # back within LAP_R of the start (heading within 30°), after
#                                                     having been LAP_AWAY from it and LAP_MIN_M of path since


def main() -> int:
    import carla

    os.makedirs(OUT, exist_ok=True)
    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(60.0)
    world = client.get_world()
    original = world.get_settings()
    tm = client.get_trafficmanager(8000)
    actors = []
    try:
        s = world.get_settings()
        s.synchronous_mode = True
        s.fixed_delta_seconds = 1.0 / FPS
        world.apply_settings(s)
        tm.set_synchronous_mode(True)          # ⚠ the world is synchronous — without it the TM does not keep time
        for a in world.get_actors().filter("*"):
            if getattr(a, "attributes", {}).get("role_name", "").startswith("baddle_"):
                try:
                    a.destroy()
                except Exception:
                    pass
        bp = world.get_blueprint_library()
        cmap = world.get_map()
        spawns = cmap.get_spawn_points()

        first = 0 if SPAWN is None else SPAWN
        vbp = (bp.filter("vehicle.dodge.charger") or bp.filter("vehicle.*"))[0]
        vbp.set_attribute("role_name", "baddle_live_capture")
        ego = at = None
        for k in range(len(spawns)):
            at = spawns[(first + k) % len(spawns)]
            ego = world.try_spawn_actor(vbp, at)
            if ego is not None:
                break
        if ego is None:
            print("[live] no free spawn point", flush=True)
            return 1
        actors.append(ego)
        half = float(ego.bounding_box.extent.y)          # полуширина кузова, м — закон тела записи (`body.npy`)
        # the host's start: no spawn asked — the lane nearest the world's origin (the block of every live record); an
        # index — that spawn point's own lane (⊗ `ego.get_location()` before the first tick is the origin)
        wp = cmap.get_waypoint(carla.Location() if SPAWN is None else at.location, project_to_road=True,
                               lane_type=carla.LaneType.Driving)
        if wp is not None:                     # the host snaps to the lane centre, aligned along it
            tf = wp.transform
            tf.location.z += 0.3
            ego.set_transform(tf)

        def cam(y, yaw):
            cb = bp.find("sensor.camera.rgb")
            cb.set_attribute("image_size_x", str(W))
            cb.set_attribute("image_size_y", str(H))
            cb.set_attribute("fov", str(CARLA_FOV_DEG))
            a = world.spawn_actor(cb, carla.Transform(carla.Location(x=CAM_X_M, y=y, z=CAM_Z_M), carla.Rotation(yaw=yaw)),
                                  attach_to=ego, attachment_type=carla.AttachmentType.Rigid)
            actors.append(a)
            q: "queue.Queue" = queue.Queue()
            a.listen(q.put)
            return a, q

        cam_l, q_l = cam(0.0, -CARLA_TOE_DEG)
        _cam_r, q_r = cam(CARLA_BASELINE_M, CARLA_TOE_DEG)
        imu_latest = {"ax": 0.0, "ay": 0.0, "gz": 0.0}
        imu_from = {"frame": float("inf")}
        imu = world.spawn_actor(bp.find("sensor.other.imu"), carla.Transform(), attach_to=ego)
        actors.append(imu)

        def _imu(m):
            if m.frame > imu_from["frame"]:
                imu_latest.update(ax=float(m.accelerometer.x), ay=float(m.accelerometer.y), gz=float(m.gyroscope.z))
        imu.listen(_imu)
        world.tick()                           # the host's warm-up: the snap and the sensors' attachment live here
        imu_from["frame"] = int(world.tick())
        for q in (q_l, q_r):
            while not q.empty():
                q.get_nowait()
        ego.set_autopilot(True, tm.get_port())
        tm.set_route(ego, [TURN] * 256)
        tm.ignore_lights_percentage(ego, 0.0 if LIGHTS else 100.0)
        print(f"[live] {cmap.name} · spawn {first} · pair {W}×{H} at {CARLA_FOV_DEG:.0f}° "
              f"toe ±{CARLA_TOE_DEG:.0f}° · base {CARLA_BASELINE_M} m · "
              f"eye x {CAM_X_M} z {CAM_Z_M} · {FPS:.0f} ticks/s · route «{TURN}» × {LAPS} laps · lights {'obeyed' if LIGHTS else 'ignored'}", flush=True)

        cap = int(MAX_S * FPS) + 8
        tmp = os.path.join(OUT, ".tmp")
        os.makedirs(tmp, exist_ok=True)

        def _alloc(name, shape, dtype):
            return np.lib.format.open_memmap(os.path.join(tmp, name + ".npy"), mode="w+", dtype=dtype, shape=shape)

        frames = _alloc("frames", (cap, H, W, 3), np.uint8)
        rights = _alloc("frames_right", (cap, H, W, 3), np.uint8)
        poses = _alloc("poses", (cap, POSE_N), np.float64)
        times = _alloc("times", (cap,), np.float64)
        k, lap, far, start, s_at, travelled, prev = 0, 0, False, None, 0.0, 0.0, None
        t0 = time.time()
        while k < cap and lap < LAPS:
            fid = int(world.tick())
            img = q_l.get(timeout=20.0)
            while img.frame < fid:
                img = q_l.get(timeout=20.0)
            imr = q_r.get(timeout=20.0)
            while imr.frame < img.frame:       # the pair is two frames of ONE tick (the host's rule, 09-10)
                imr = q_r.get(timeout=20.0)
            tf = ego.get_transform()
            loc = tf.location
            v = ego.get_velocity()
            speed = math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)
            p = (loc.x, loc.y, tf.rotation.yaw)
            if prev is not None:
                travelled += math.hypot(p[0] - prev[0], p[1] - prev[1])
            prev = p
            if start is None and travelled > 5.0:
                start, s_at = p, travelled
            if start is not None:
                d = math.hypot(p[0] - start[0], p[1] - start[1])
                far = far or d > LAP_AWAY
                if (far and d < LAP_R and abs((p[2] - start[2] + 180.0) % 360.0 - 180.0) < 30.0
                        and travelled - s_at > LAP_MIN_M):
                    print(f"[live] lap {lap}: {travelled - s_at:.0f} m, frame {k}, {time.time() - t0:.0f} s wall",
                          flush=True)
                    lap, s_at, far = lap + 1, travelled, False
            ctl = ego.get_control()
            _cz = float(cam_l.get_transform().location.z)
            _wp = cmap.get_waypoint(loc)
            _eh = _cz - float(_wp.transform.location.z) if _wp is not None else 0.0
            frames[k] = np.frombuffer(img.raw_data, np.uint8).reshape(H, W, 4)[:, :, [2, 1, 0]]
            rights[k] = np.frombuffer(imr.raw_data, np.uint8).reshape(H, W, 4)[:, :, [2, 1, 0]]
            poses[k] = (loc.x, loc.y, tf.rotation.yaw, min(lap, LAPS - 1), speed, tf.rotation.pitch, tf.rotation.roll,
                        _eh, float(ctl.steer), float(ctl.throttle) - float(ctl.brake),
                        imu_latest["ay"], imu_latest["ax"], imu_latest["gz"])
            times[k] = float(img.timestamp)
            k += 1
            if k % 400 == 0:
                print(f"[live] frame {k} · {travelled:.0f} m · lap {lap} · {time.time() - t0:.0f} s wall", flush=True)
        assert tuple(POSE_COLS[-3:]) == ("g_lat", "g_lon", "yaw_rate"), POSE_COLS

        def _finalise(name, arr, n):
            dst = np.lib.format.open_memmap(os.path.join(OUT, name + ".npy"), mode="w+", dtype=arr.dtype,
                                            shape=(int(n),) + arr.shape[1:])
            for _s in range(0, int(n), 64):
                _e = min(_s + 64, int(n))
                dst[_s:_e] = arr[_s:_e]
            dst.flush()
            del dst

        for name, arr in (("frames", frames), ("frames_right", rights), ("poses", poses), ("times", times)):
            _finalise(name, arr, k)
        np.save(os.path.join(OUT, "optics.npy"), np.asarray((CARLA_FOV_DEG, CARLA_TOE_DEG), dtype=float))   # закон оптики записи
        np.save(os.path.join(OUT, "body.npy"), np.asarray((half,), dtype=float))
        dts = np.diff(np.asarray(times[:k]))
        del frames, rights, poses, times
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"[live] {k} frames · {lap} laps · {travelled:.0f} m · step {np.median(dts):.4f} s "
              f"(min {dts.min():.4f}, max {dts.max():.4f}) → {os.path.abspath(OUT)}", flush=True)
        return 0 if lap >= LAPS else 1
    finally:
        for a in actors:
            try:
                if getattr(a, "is_listening", False):
                    a.stop()
            except Exception:
                pass
        for a in reversed(actors):
            try:
                a.destroy()
            except Exception:
                pass
        try:
            tm.set_synchronous_mode(False)
            world.apply_settings(original)
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
