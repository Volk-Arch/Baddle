"""ЧТО МИР ЗНАЕТ ПРО СВОЮ ПОЗУ — спрошено, а не угадано (знак здесь молчащий)."""
import sys, math
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np
from utils.determinism import pin
from process.metadrive_world import MetaDriveWorld, _SENSOR_HPR, _SENSOR_OFFSET
pin()
w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
print(f"_SENSOR_HPR {_SENSOR_HPR} · _SENSOR_OFFSET {_SENSOR_OFFSET}")
for i in range(12):
    w.step(0.06, steer=0.0, throttle=0.3)
    a = w.env.agent
    hpr = tuple(round(float(v), 4) for v in a.origin.getHpr())
    try:
        eng_g = w.env.engine.physics_world.dynamic_world.getGravity()
        g = tuple(round(float(v), 3) for v in eng_g)
    except Exception as e:
        g = f"— ({type(e).__name__})"
    if i in (0, 5, 11):
        print(f"  тик {i:2d}  hpr {hpr}  g_lon {w.g_lon:+.3f}  g_lat {w.g_lat:+.3f}"
              f"  v {w.speed:.2f}  гравитация {g}")
print(f"горизонт мерен детектором: {w._horizon_frac}")
f_n = 0.5 * w.w / math.tan(math.radians(w.fov_deg()) * 0.5)
print(f"  ⇒ tan_pitch = {(0.5 - w._horizon_frac) * w.h / f_n:+.5f}"
      f"  ({math.degrees(math.atan((0.5 - w._horizon_frac) * w.h / f_n)):+.2f}°)")
print(f"  объявленный наклон посадки: {-_SENSOR_HPR[1]:+.2f}° (вниз положителен)")
