"""carla_scene_capture — grab RGB ⊕ ground-truth DEPTH at N places, twice each.

Feeds `scripts/carla_scene_depth_probe.py`, which asks whether a place is better told by its
LAYOUT measured directly (depth) than by layout inferred from a 2D Gabor arrangement — and
re-tests the driving negative of the old spatial-cognition §8 (now `docs/eye.md` §8: «вид дороги сливается, общая
компонента асфальта/неба топит ориентир») against the possibility that it was an artefact of
GLOBAL pooling rather than a property of road views.

A «revisit» is the same pose JITTERED (a couple of metres along the road, a few degrees of yaw) —
the honest model of meeting a place again, never the identical frame.

⚠ Runs on .venv-carla10 (py3.12, the carla wheel's ABI), numpy only — saves .npy for the main venv:
    .venv-carla10/Scripts/python.exe scripts/carla_scene_capture.py
"""
from __future__ import annotations

import os
import sys
import math

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "media", "carla_scenes")
W, H, FOV = 256, 144, 90.0
N_PLACES, VISITS = 16, 2
JITTER_M, JITTER_DEG = 2.5, 6.0
MAX_DEPTH_M = 1000.0        # CARLA's raw depth encoding spans 0..1000 m


def decode_depth(raw: np.ndarray) -> np.ndarray:
    """CARLA raw depth is BGRA; metres = (R + G·256 + B·256²) / (256³−1) · 1000."""
    b, g, r = raw[..., 0].astype(np.float64), raw[..., 1].astype(np.float64), raw[..., 2].astype(np.float64)
    norm = (r + g * 256.0 + b * 65536.0) / (16777215.0)
    return norm * MAX_DEPTH_M


def main() -> int:
    import carla

    os.makedirs(OUT, exist_ok=True)
    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(60.0)
    world = client.get_world()
    original = world.get_settings()
    actors = []
    try:
        s = world.get_settings()
        s.synchronous_mode = True
        s.fixed_delta_seconds = 1.0 / 20.0
        world.apply_settings(s)

        bp = world.get_blueprint_library()
        cmap = world.get_map()
        spawns = cmap.get_spawn_points()
        # well-SEPARATED places: greedily take the point farthest from everything chosen so far,
        # so «different place» means different, not «20 m down the same street».
        chosen = [spawns[0]]
        while len(chosen) < N_PLACES:
            best, bestd = None, -1.0
            for sp in spawns:
                d = min(sp.location.distance(c.location) for c in chosen)
                if d > bestd:
                    best, bestd = sp, d
            chosen.append(best)
        # KIND of place, from the MAP — junction vs open road, and how wide the lane runs. Recorded
        # from CARLA's own road graph, never from the depth map: the whole point is to ask whether
        # depth codes the KIND of place, and a kind label derived from depth would be circular.
        kinds = []
        for sp in chosen:
            wp = cmap.get_waypoint(sp.location, project_to_road=True)
            kinds.append((1.0 if (wp is not None and wp.is_junction) else 0.0,
                          float(wp.lane_width) if wp is not None else 0.0))
        np.save(os.path.join(OUT, "kinds.npy"), np.array(kinds, dtype=np.float64))
        print(f"[capture] kinds from the map: {int(sum(k[0] for k in kinds))} junction / "
              f"{len(kinds)-int(sum(k[0] for k in kinds))} open road · lane width "
              f"{min(k[1] for k in kinds):.1f}–{max(k[1] for k in kinds):.1f} m")
        print(f"[capture] {len(chosen)} places, min separation "
              f"{min(a.location.distance(b.location) for i, a in enumerate(chosen) for b in chosen[i+1:]):.0f} m")

        cam_bp = bp.find("sensor.camera.rgb")
        dep_bp = bp.find("sensor.camera.depth")
        for b in (cam_bp, dep_bp):
            b.set_attribute("image_size_x", str(W))
            b.set_attribute("image_size_y", str(H))
            b.set_attribute("fov", str(FOV))

        vbp = (bp.filter("vehicle.dodge.charger") or bp.filter("vehicle.*"))[0]
        vbp.set_attribute("role_name", "baddle_scene_probe")
        veh = world.try_spawn_actor(vbp, chosen[0])
        if veh is None:
            print("[capture] spawn blocked — is an orphan ego parked there?")
            return 1
        actors.append(veh)
        eye = carla.Transform(carla.Location(x=1.4, z=1.5))
        cam = world.spawn_actor(cam_bp, eye, attach_to=veh)
        dep = world.spawn_actor(dep_bp, eye, attach_to=veh)
        actors += [cam, dep]

        import queue
        qc, qd = queue.Queue(), queue.Queue()
        cam.listen(qc.put)
        dep.listen(qd.put)

        rng = np.random.default_rng(7)
        meta = []
        for visit in range(VISITS):
            for i, sp in enumerate(chosen):
                t = carla.Transform(
                    carla.Location(x=sp.location.x, y=sp.location.y, z=sp.location.z),
                    carla.Rotation(pitch=sp.rotation.pitch, yaw=sp.rotation.yaw,
                                   roll=sp.rotation.roll))
                if visit > 0:                        # a revisit is the same place, not the same frame
                    yaw = math.radians(t.rotation.yaw)
                    d = float(rng.uniform(-JITTER_M, JITTER_M))
                    t.location.x += d * math.cos(yaw)
                    t.location.y += d * math.sin(yaw)
                    t.rotation.yaw += float(rng.uniform(-JITTER_DEG, JITTER_DEG))
                t.location.z += 0.3
                veh.set_transform(t)
                for _ in range(6):                   # let physics + streaming settle at the new pose
                    world.tick()
                    if not qc.empty():
                        qc.get()
                    if not qd.empty():
                        qd.get()
                world.tick()
                ic, idp = qc.get(timeout=20.0), qd.get(timeout=20.0)
                rgb = np.frombuffer(ic.raw_data, dtype=np.uint8).reshape(H, W, 4)[..., :3][..., ::-1]
                raw = np.frombuffer(idp.raw_data, dtype=np.uint8).reshape(H, W, 4)
                dm = decode_depth(raw)
                np.save(os.path.join(OUT, f"p{i}_v{visit}_rgb.npy"), np.ascontiguousarray(rgb))
                np.save(os.path.join(OUT, f"p{i}_v{visit}_depth.npy"), dm.astype(np.float32))
                finite = np.isfinite(dm)
                meta.append((i, visit, float(np.median(dm[finite])), float(dm[finite].min()),
                             float(np.percentile(dm[finite], 95))))
                print(f"  place {i} visit {visit}: depth median {meta[-1][2]:7.1f} m · "
                      f"near {meta[-1][3]:6.2f} · p95 {meta[-1][4]:7.1f}")
        np.save(os.path.join(OUT, "meta.npy"), np.array(meta, dtype=np.float64))
        print(f"[capture] wrote {VISITS*len(chosen)} RGB+depth pairs to media/carla_scenes/")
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
