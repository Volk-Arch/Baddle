"""ЖИВ ЛИ `priority_map` — и чем именно кормится взгляд на живом пути."""
import sys, inspect as _insp, collections
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np
from utils.determinism import pin
pin()
from api.runtime import Runtime
from process.metadrive_world import MetaDriveWorld
import process.saccade as SA
import process.video as _V

cnt = collections.Counter()
_pm = SA.priority_map
def pm(*a, **k):
    cnt["priority_map СЧИТАН"] += 1
    f = _insp.currentframe().f_back
    who = []
    for _ in range(4):
        if f is None: break
        who.append(f"{f.f_code.co_name}:{f.f_lineno}")
        f = f.f_back
    cnt[("КТО", " <- ".join(who))] += 1
    return _pm(*a, **k)
SA.priority_map = pm
if hasattr(_V, "priority_map"):
    _V.priority_map = pm

_gp = _V.VideoStream._gaze_priority
def gp(self, *a, **k):
    out = _gp(self, *a, **k)
    cnt["_gaze_priority зван"] += 1
    cnt["угловой приоритет ЕСТЬ" if out is not None else "угловой приоритет NONE"] += 1
    return out
_V.VideoStream._gaze_priority = gp

rt = Runtime(auto_load=False)
w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
acc = set(_insp.signature(rt.feed_video_frame).parameters)
st = th = 0.0
for i in range(24):
    w.step(0.06, steer=st, throttle=th); fr = w.render()
    c, cs, k = w.take_hits(); thin = (i % 3 != 0)
    kw = dict(semantic=w.semantic, nav=float(w.nav_hint()), depth_law=w.depth_law(), crashed=c,
              crash_speed=cs, crash_kinds=k, g_lat=float(w.g_lat), g_lon=float(w.g_lon),
              offroad=bool(w.offroad), skip_recall=True, dt=0.06, thin=thin)
    if not thin: kw["frame_right"] = w.render_right()
    rt.feed_video_frame(fr, **{k2: v for k2, v in kw.items() if k2 in acc})
    st = th = 0.3 if i else 0.0
print(f"\nкадров 24")
for k in ("_gaze_priority зван", "угловой приоритет ЕСТЬ", "угловой приоритет NONE",
          "priority_map СЧИТАН"):
    print(f"  {k:26s} {cnt[k]}")
print()
for k, v in cnt.items():
    if isinstance(k, tuple) and k[0] == "КТО":
        print(f"  x{v:3d}  {k[1]}")
