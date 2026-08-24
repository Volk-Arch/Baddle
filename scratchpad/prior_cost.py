"""ЦЕНА ПРИОРА: сколько чисел он стои́т — по КЛЕТКАМ или по ПОВЕРХНОСТЯМ."""
import os, sys, inspect as _insp
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np
from utils.determinism import pin
pin()
from api.runtime import Runtime
from process.metadrive_world import MetaDriveWorld
rt = Runtime(auto_load=False); w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
acc = set(_insp.signature(rt.feed_video_frame).parameters); st = th = 0.0
CELLS, SURF, COV = [], [], []
for i in range(int(os.environ.get("N", 40))):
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
    sc = getattr(getattr(rt, "_video_stream", None), "_scene", None)
    if sc is None or getattr(sc, "regions", None) is None or i < 8:
        continue
    lab = np.asarray(sc.regions)
    n = int(np.nanmax(lab)) if np.isfinite(np.nanmax(lab)) else 0
    qm = getattr(sc, "q_model", None)
    CELLS.append(int(np.size(sc.q))); SURF.append(n)
    COV.append(float(np.mean(np.isfinite(qm))) if qm is not None else 0.0)
print(f"кадров {len(CELLS)}")
print(f"  ПРИОР ПО КЛЕТКАМ: медиана {int(np.median(CELLS))} чисел")
print(f"  ПРИОР ПО ПОВЕРХНОСТЯМ: кусков медиана {np.median(SURF):.0f} × 3 = {np.median(SURF)*3:.0f} чисел"
      f"  ⇒ дешевле в {np.median(CELLS)/max(np.median(SURF)*3,1):.0f}×")
print(f"  ОХВАТ порождённого приора: {100*np.mean(COV):.1f}% клеток (остальным отвечает плоскость пола)")
