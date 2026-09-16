"""carla_route_capture — the SAME route driven several times, so a revisit is a real revisit.

The autopilot capture produced 230 «revisits» and not one of them shared a heading: over 90 s the
car never drove the same street the same way twice, it came back the other way. A view is
directional — the opposite carriageway shows the opposite hemifield — so any «do you recognise
this place» test on that data was unpassable by construction, and the sparse-formation verdict it
produced said nothing about the substrate.

Here the ego is walked along a fixed waypoint route at ~1.5 m steps and the route is run several
times, every lap after the first laterally and angularly jittered. Same places, same headings, never the same frame.
Position is recorded per frame so «is the car back where this view was laid» stays ground truth.

⊙ FOUR laps and a DEPTH channel (Igor 07-20): landmarks cannot appear in one pass — they self-select
through a loop (expect → look → bind → predict better), so learning needs repeats; and «how near is
that thing» decides whether it is worth attending at all, since a far house is visible from many
places and localises none of them.

⚠ Runs on .venv-carla10:  .venv-carla10/Scripts/python.exe scripts/carla_route_capture.py
"""
from __future__ import annotations

import os
import sys
import math

import numpy as np

# ⊙ РАСКЛАДКА `poses.npy` ОБЪЯВЛЕНА ОДИН РАЗ И ЗДЕСЬ ЧИТАЕТСЯ, а не повторяется: под этим
# именем жили ЧЕТЫРЕ разные раскладки, и читатель брал столбец 3 как номер круга у всех.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.recording import POSE_COLS, POSE_N  # noqa: E402


OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "media", "carla_route")
W, H, FOV = 256, 144, 90.0
STEP_M, ROUTE_M, LAPS = 1.5, 340.0, 4
JITTER_LAT, JITTER_YAW = 0.7, 4.0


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
        s.fixed_delta_seconds = 0.05
        world.apply_settings(s)
        bp = world.get_blueprint_library()
        for a in world.get_actors().filter("*"):
            if getattr(a, "attributes", {}).get("role_name", "").startswith("baddle_"):
                try:
                    a.destroy()
                except Exception:
                    pass
        cmap = world.get_map()

        # a ROUTE: walk the road graph forward, preferring to go straight so the lap covers
        # distinct street rather than circling one block
        wp = cmap.get_waypoint(cmap.get_spawn_points()[0].location, project_to_road=True)
        route, travelled = [wp], 0.0
        while travelled < ROUTE_M:
            nxt = route[-1].next(STEP_M)
            if not nxt:
                break
            pick = nxt[0]
            if len(nxt) > 1:                       # at a fork keep the straightest continuation
                cur = route[-1].transform.rotation.yaw
                pick = min(nxt, key=lambda w: abs((w.transform.rotation.yaw - cur + 180) % 360 - 180))
            travelled += route[-1].transform.location.distance(pick.transform.location)
            route.append(pick)
        print(f"[route] {len(route)} waypoints, {travelled:.0f} m", flush=True)

        cam_bp = bp.find("sensor.camera.rgb")
        dep_bp = bp.find("sensor.camera.depth")
        for b in (cam_bp, dep_bp):
            b.set_attribute("image_size_x", str(W))
            b.set_attribute("image_size_y", str(H))
            b.set_attribute("fov", str(FOV))
        vbp = (bp.filter("vehicle.dodge.charger") or bp.filter("vehicle.*"))[0]
        vbp.set_attribute("role_name", "baddle_route_probe")
        veh = world.try_spawn_actor(vbp, route[0].transform)
        if veh is None:
            print("[route] spawn blocked")
            return 1
        actors.append(veh)
        eye = carla.Transform(carla.Location(x=1.4, z=1.5))
        cam = world.spawn_actor(cam_bp, eye, attach_to=veh)
        dep = world.spawn_actor(dep_bp, eye, attach_to=veh)
        actors += [cam, dep]
        q, qd = queue.Queue(), queue.Queue()
        cam.listen(q.put)
        dep.listen(qd.put)

        rng = np.random.default_rng(11)
        n = len(route) * LAPS
        frames = np.zeros((n, H, W, 3), dtype=np.uint8)
        depths = np.zeros((n, H, W), dtype=np.float32)   # metres — «how near is that thing»
        poses = np.zeros((n, POSE_N), dtype=np.float64)  # раскладка — `utils.recording.POSE_COLS`
        k = 0
        for lap in range(LAPS):
            for wpt in route:
                tr = wpt.transform
                yaw = tr.rotation.yaw
                loc = carla.Location(x=tr.location.x, y=tr.location.y, z=tr.location.z + 0.3)
                rot = carla.Rotation(pitch=0.0, yaw=yaw, roll=0.0)
                if lap > 0:                              # a second lap, not a second playback
                    lat = float(rng.uniform(-JITTER_LAT, JITTER_LAT))
                    loc.x += lat * math.cos(math.radians(yaw + 90.0))
                    loc.y += lat * math.sin(math.radians(yaw + 90.0))
                    rot.yaw += float(rng.uniform(-JITTER_YAW, JITTER_YAW))
                veh.set_transform(carla.Transform(loc, rot))
                world.tick()
                while not q.empty():
                    q.get()
                while not qd.empty():
                    qd.get()
                world.tick()
                img, idp = q.get(timeout=20.0), qd.get(timeout=20.0)
                frames[k] = np.frombuffer(img.raw_data, dtype=np.uint8).reshape(H, W, 4)[..., :3][..., ::-1]
                raw = np.frombuffer(idp.raw_data, dtype=np.uint8).reshape(H, W, 4).astype(np.float64)
                depths[k] = ((raw[..., 2] + raw[..., 1] * 256.0 + raw[..., 0] * 65536.0)
                             / 16777215.0 * 1000.0).astype(np.float32)
                # ⚠ КОМАНДЫ ЗДЕСЬ НЕТ ПО ПОСТРОЕНИЮ: этот захват НЕ ВЕДЁТ машину, а ТЕЛЕПОРТИРУЕТ
                # её по путевым точкам (`veh.set_transform` выше). Руля и педали не существует, и
                # писать нули значило бы соврать судье вождения — пишется `nan`, то есть «не было».
                poses[k] = (loc.x, loc.y, rot.yaw, lap, 0.0, rot.pitch, rot.roll, 0.0,
                            float("nan"), float("nan"),
                            float("nan"), float("nan"), float("nan"))   # инерциалки у ведомой машины нет — «не было»
                k += 1
            print(f"[route] lap {lap} captured ({k} frames)", flush=True)
        np.save(os.path.join(OUT, "frames.npy"), frames[:k])
        np.save(os.path.join(OUT, "depths.npy"), depths[:k])
        np.save(os.path.join(OUT, "poses.npy"), poses[:k])
        print(f"[route] {k} frames over {LAPS} laps → media/carla_route/", flush=True)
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
