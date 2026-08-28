"""carla_wander_capture — a LONG autopilot free-roam WITH DEPTH, for heading-different revisits.

The route captures deliberately EXCLUDE what this arc needs. A scripted route revisits a place at the
SAME heading so a directional layout can recognise it; carla_route_capture was built precisely to avoid
the autopilot's «came back the other way». But the completion arc needs the OPPOSITE — the same place
met from a DIFFERENT heading («смотрел налево, потом направо, но знал что это одно место») — which is
exactly what autopilot wandering produces and the route was made to exclude.

The 90 s autopilot capture (media/carla_drive) HAD the phenomenon but only at ONE loop-closure region
(~5 correlated spots, measured) and carried NO depth. This drives the autopilot long enough to revisit
MANY DISTINCT junctions from different approaches — a grid town's ~30 intersections, each crossed several
times going different ways — and records depth so the allocentric frame has metric to register against.

Keeps moving (ignore lights) so the stream is the world sliding past, not a queue at a red.
Records per frame: rgb · depth (metres) · x, y, yaw, speed (m/s). Checkpoints every 500 frames so a
CARLA death (UE5 is fragile) keeps most of the drive.

⚠ Runs on .venv-carla10 (py3.12 wheel ABI):
    .venv-carla10/Scripts/python.exe scripts/carla_wander_capture.py [seconds]
"""
from __future__ import annotations

import os
import sys

import numpy as np

# ⊙ РАСКЛАДКА `poses.npy` ОБЪЯВЛЕНА ОДИН РАЗ И ЗДЕСЬ ЧИТАЕТСЯ, а не повторяется: под этим
# именем жили ЧЕТЫРЕ разные раскладки, и читатель брал столбец 3 как номер круга у всех.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.recording import POSE_COLS, POSE_N  # noqa: E402


OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "media", "carla_wander")
W, H, FOV = 256, 144, 90.0
FPS = 10.0
SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 600.0   # 10 min default — many distinct revisits
CAPTURE_EVERY = 3                                              # → ~3.3 Hz frames, ~2000 over 600 s


def _save(k, frames, depths, poses):
    np.save(os.path.join(OUT, "frames.npy"), frames[:k])
    np.save(os.path.join(OUT, "depths.npy"), depths[:k])
    np.save(os.path.join(OUT, "poses.npy"), poses[:k])


def main() -> int:
    import carla
    import queue
    import numpy as _np

    os.makedirs(OUT, exist_ok=True)
    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(60.0)
    world = client.get_world()
    print(f"[wander] map: {world.get_map().name}", flush=True)
    original = world.get_settings()
    actors = []
    try:
        s = world.get_settings()
        s.synchronous_mode = True
        s.fixed_delta_seconds = 1.0 / FPS
        world.apply_settings(s)
        tm = client.get_trafficmanager()
        tm.set_synchronous_mode(True)

        bp = world.get_blueprint_library()
        for a in world.get_actors().filter("*"):
            if getattr(a, "attributes", {}).get("role_name", "").startswith("baddle_"):
                try:
                    a.destroy()
                except Exception:
                    pass
        vbp = (bp.filter("vehicle.dodge.charger") or bp.filter("vehicle.*"))[0]
        vbp.set_attribute("role_name", "baddle_wander_probe")
        veh = None
        for sp in world.get_map().get_spawn_points():
            veh = world.try_spawn_actor(vbp, sp)
            if veh is not None:
                break
        if veh is None:
            print("[wander] nowhere to spawn")
            return 1
        actors.append(veh)
        veh.set_autopilot(True, tm.get_port())
        # KEEP MOVING — a standing camera at a red light answers nothing about a view-STREAM, and it
        # wastes the drive: we want coverage, so it never queues. Random turns at junctions are the
        # traffic manager's default, which is exactly what fans the approaches out across headings.
        tm.ignore_lights_percentage(veh, 100.0)
        tm.ignore_signs_percentage(veh, 100.0)
        tm.vehicle_percentage_speed_difference(veh, -20.0)

        cam_bp = bp.find("sensor.camera.rgb")
        dep_bp = bp.find("sensor.camera.depth")
        for b in (cam_bp, dep_bp):
            b.set_attribute("image_size_x", str(W))
            b.set_attribute("image_size_y", str(H))
            b.set_attribute("fov", str(FOV))
        eye = carla.Transform(carla.Location(x=1.4, z=1.5))
        cam = world.spawn_actor(cam_bp, eye, attach_to=veh)
        dep = world.spawn_actor(dep_bp, eye, attach_to=veh)
        actors += [cam, dep]
        q, qd = queue.Queue(), queue.Queue()
        cam.listen(q.put)
        dep.listen(qd.put)

        # spawn points to CYCLE through — the autopilot gets stuck (a junction it can't resolve,
        # a collision), and a stuck camera captures nothing. On a stall, or every SEG_TICKS for
        # coverage, teleport to the next spawn point and drive on. Re-spawn cuts are fine: see_place
        # segments on fray, and revisits are read from poses, not from stream continuity. Cycling the
        # 155 points is what makes the SAME junction get crossed from DIFFERENT approaches.
        spawns = list(world.get_map().get_spawn_points())
        _np.random.default_rng(3).shuffle(spawns)
        si = 0
        STUCK_WIN, STUCK_DIST, SEG_TICKS = 50, 3.0, 350      # 5 s / 3 m stall · ~35 s segments

        ticks = int(FPS * SECONDS)
        cap = ticks // CAPTURE_EVERY + 2
        frames = _np.zeros((cap, H, W, 3), dtype=_np.uint8)
        depths = _np.zeros((cap, H, W), dtype=_np.float32)
        poses = _np.zeros((cap, POSE_N), dtype=_np.float64)  # раскладка — `utils.recording.POSE_COLS`
        k, recent, seg, respawns = 0, [], 0, 0
        for t in range(ticks):
            world.tick()
            img, idp = q.get(timeout=20.0), qd.get(timeout=20.0)
            tr = veh.get_transform()
            v = veh.get_velocity()
            if t % CAPTURE_EVERY == 0 and k < cap:
                frames[k] = _np.frombuffer(img.raw_data, dtype=_np.uint8).reshape(H, W, 4)[..., :3][..., ::-1]
                raw = _np.frombuffer(idp.raw_data, dtype=_np.uint8).reshape(H, W, 4).astype(_np.float64)
                depths[k] = ((raw[..., 2] + raw[..., 1] * 256.0 + raw[..., 0] * 65536.0)
                             / 16777215.0 * 1000.0).astype(_np.float32)
                _c = veh.get_control()          # ⊙ КОМАНДА автопилота, а не её следствие
                poses[k] = (tr.location.x, tr.location.y, tr.rotation.yaw, 0.0,
                            float(_np.linalg.norm([v.x, v.y, v.z])),
                            tr.rotation.pitch, tr.rotation.roll, 0.0,
                            float(_c.steer), float(_c.throttle) - float(_c.brake))
                k += 1
                if k % 500 == 0:
                    _save(k, frames, depths, poses)
                    ext = float(_np.hypot(*(poses[:k, :2].max(0) - poses[:k, :2].min(0))))
                    print(f"  {k} frames · pos ({poses[k-1][0]:7.1f},{poses[k-1][1]:7.1f}) · "
                          f"{3.6*poses[k-1][POSE_COLS.index('speed')]:4.0f} km/h · extent {ext:.0f} m · {respawns} respawns", flush=True)
            recent.append((tr.location.x, tr.location.y))
            if len(recent) > STUCK_WIN:
                recent.pop(0)
            seg += 1
            stuck = (len(recent) >= STUCK_WIN
                     and _np.hypot(recent[-1][0] - recent[0][0], recent[-1][1] - recent[0][1]) < STUCK_DIST)
            if stuck or seg >= SEG_TICKS:
                veh.set_transform(spawns[si % len(spawns)])
                veh.set_target_velocity(carla.Vector3D(0, 0, 0))
                si += 1
                respawns += 1
                recent.clear()
                seg = 0
                for _ in range(3):                      # let the drop settle, don't capture the teleport
                    world.tick()
                    q.get(timeout=20.0)
                    qd.get(timeout=20.0)
        _save(k, frames, depths, poses)
        ext = float(_np.hypot(*(poses[:k, :2].max(0) - poses[:k, :2].min(0))))
        path = float(_np.hypot(*_np.diff(poses[:k, :2], axis=0).T).sum())
        print(f"[wander] {k} frames over {SECONDS:.0f}s · extent {ext:.0f} m · path {path:.0f} m "
              f"→ media/carla_wander/", flush=True)
        return 0
    finally:
        for a in reversed(actors):
            try:
                a.destroy()
            except Exception:
                pass
        try:
            world.apply_settings(original)
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
