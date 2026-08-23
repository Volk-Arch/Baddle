"""carla_drive_capture — a CONTINUOUS driven stream: retina frames ⊕ world position.

The scene-view probes so far fed 10 frames per scene, and view formation came out SPARSE (a
durable view for 3 of 5 scenes). That may be the probe, not the substrate: on a real stream a
place occupies dozens of consecutive frames, not ten. This captures what the eye actually gets —
autopilot drives, every frame is kept with the ego's world position, so a «place» can be defined
by POSITION (ground truth, independent of any visual descriptor) when the stream is analysed.

⚠ Runs on .venv-carla10 (py3.12, the carla wheel's ABI):
    .venv-carla10/Scripts/python.exe scripts/carla_drive_capture.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

# ⊙ РАСКЛАДКА `poses.npy` ОБЪЯВЛЕНА ОДИН РАЗ И ЗДЕСЬ ЧИТАЕТСЯ, а не повторяется: под этим
# именем жили ЧЕТЫРЕ разные раскладки, и читатель брал столбец 3 как номер круга у всех.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.recording import POSE_COLS, POSE_N  # noqa: E402


OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "media", "carla_drive")
W, H, FOV = 256, 144, 90.0
FPS, SECONDS = 10.0, 90.0


def main() -> int:
    import carla
    import queue

    os.makedirs(OUT, exist_ok=True)
    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(60.0)
    world = client.get_world()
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
        vbp.set_attribute("role_name", "baddle_drive_probe")
        veh = None
        for sp in world.get_map().get_spawn_points():
            veh = world.try_spawn_actor(vbp, sp)
            if veh is not None:
                break
        if veh is None:
            print("[drive] nowhere to spawn")
            return 1
        actors.append(veh)
        veh.set_autopilot(True, tm.get_port())
        # KEEP MOVING. The first capture spent 486 of 900 frames stationary at a light, and a
        # standing camera answers nothing about a view-STREAM — 486 near-identical frames would
        # form one view trivially. We want the stream the eye gets while the world slides past.
        tm.ignore_lights_percentage(veh, 100.0)
        tm.ignore_signs_percentage(veh, 100.0)
        tm.vehicle_percentage_speed_difference(veh, -30.0)

        cam_bp = bp.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(W))
        cam_bp.set_attribute("image_size_y", str(H))
        cam_bp.set_attribute("fov", str(FOV))
        cam = world.spawn_actor(cam_bp, carla.Transform(carla.Location(x=1.4, z=1.5)), attach_to=veh)
        actors.append(cam)
        q = queue.Queue()
        cam.listen(q.put)

        n = int(FPS * SECONDS)
        frames = np.zeros((n, H, W, 3), dtype=np.uint8)
        poses = np.zeros((n, POSE_N), dtype=np.float64)  # раскладка — `utils.recording.POSE_COLS`
        for k in range(n):
            world.tick()
            img = q.get(timeout=20.0)
            frames[k] = np.frombuffer(img.raw_data, dtype=np.uint8).reshape(H, W, 4)[..., :3][..., ::-1]
            tr = veh.get_transform()
            poses[k] = (tr.location.x, tr.location.y, tr.rotation.yaw, 0.0, 0.0,
                        tr.rotation.pitch, tr.rotation.roll, 0.0)
            if k % 100 == 0:
                sp = veh.get_velocity()
                print(f"  {k:4d}/{n} · pos ({poses[k][0]:7.1f}, {poses[k][1]:7.1f}) · "
                      f"{3.6*float(np.linalg.norm([sp.x, sp.y, sp.z])):5.1f} km/h")
        np.save(os.path.join(OUT, "frames.npy"), frames)
        np.save(os.path.join(OUT, "poses.npy"), poses)
        travel = float(np.abs(np.diff(poses[:, :2], axis=0)).sum())
        print(f"[drive] {n} frames over {SECONDS:.0f}s, ~{travel:.0f} m of path → media/carla_drive/")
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
