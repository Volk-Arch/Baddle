"""ХОДИТ ЛИ ГЛАЗ — и покупается ли им спад остроты к периферии.
Величина: сколько РАЗНЫХ направлений глаз посетил и какова доля кадров со сменой места."""
import os, sys, inspect as _insp, math
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np
from utils.determinism import pin
pin()
from api.runtime import Runtime
from process.metadrive_world import MetaDriveWorld
rt = Runtime(auto_load=False); w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
acc = set(_insp.signature(rt.feed_video_frame).parameters); st = th = 0.0
G = []
for i in range(int(os.environ.get("N", 60))):
    w.step(0.06, steer=st, throttle=th); fr = w.render()
    crashed, cspeed, kinds = w.take_hits(); thin = (i % 3 != 0)
    kw = dict(semantic=w.semantic, nav=float(w.nav_hint()), depth_law=w.depth_law(),
              crashed=crashed, crash_speed=cspeed, crash_kinds=kinds, g_lat=float(w.g_lat),
              g_lon=float(w.g_lon), offroad=bool(w.offroad), skip_recall=True, dt=0.06, thin=thin)
    if not thin:
        kw["frame_right"] = w.render_right()
    tr = rt.feed_video_frame(fr, **{k: v for k, v in kw.items() if k in acc})
    w.sway(float((tr.get("motor") or {}).get("sway", 0.0)))
    st = float(np.clip(float(w.nav_hint()) + float(w.car_x), -1.0, 1.0)); th = 0.3
    gz = getattr(getattr(rt, "_video_stream", None), "_gaze", None)
    if gz is not None and i >= 4:
        G.append((round(float(gz[0]), 4), round(float(gz[1]), 4)))
u = sorted(set(G)); mv = sum(1 for a, b in zip(G, G[1:]) if a != b)
law = w.depth_law(); law = dict(law) if not isinstance(law, dict) else law
f = 0.5 / max(math.tan(math.radians(float(law.get("fov_deg", 60.0))) * 0.5), 1e-9)
hf, vf = float(law.get("heading_frac", 0.5)), float(law.get("horizon_frac", 0.5))
print(f"кадров {len(G)} · РАЗНЫХ мест {len(u)} · смен места {mv} ({100*mv/max(len(G)-1,1):.0f}% кадров)")
for p in u[:10]:
    ax = math.degrees(math.atan((p[0]-hf)/f)); ay = math.degrees(math.atan((p[1]-vf)*0.5625/f))
    print(f"   {p}  →  {ax:+6.2f}° {ay:+6.2f}°   ({G.count(p)} кадров)")
