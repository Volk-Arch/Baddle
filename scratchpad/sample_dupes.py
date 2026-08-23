"""СЧИТАЕТСЯ ЛИ ЧТО-ТО ДВАЖДЫ — по ВХОДУ выборки, а не по имени вызывающего.

`_sample_angles` зовётся 7 раз на толстый тик, каждый раз `map_coordinates` по всему кадру.
Два вызова с ОДНОЙ картой и ОДНИМИ углами суть один расчёт, сделанный дважды.
"""
import sys, inspect as _insp, collections, hashlib
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np
from utils.determinism import pin
pin()
from api.runtime import Runtime
from process.metadrive_world import MetaDriveWorld
import process.video as _V

per_tick = []
cur = collections.Counter()
_orig = _V._sample_angles
def spy(arr, law, th_y, th_x, order=1):
    a = np.asarray(arr)
    k = (a.shape, float(np.nansum(a[::7, ::7].astype(float))), id(th_y), id(th_x), order,
         round(float(law.get("horizon_frac", 0)), 9))
    cur[k] += 1
    who = []
    f = _insp.currentframe().f_back
    for _ in range(3):
        if f is None: break
        who.append(f"{f.f_code.co_name}:{f.f_lineno}")
        f = f.f_back
    cur[("КТО", k)] = cur.get(("КТО", k)) or " ← ".join(who)
    return _orig(arr, law, th_y, th_x, order)
_V._sample_angles = spy

rt = Runtime(auto_load=False)
w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
acc = set(_insp.signature(rt.feed_video_frame).parameters)
st = th = 0.0
for i in range(16):
    w.step(0.06, steer=st, throttle=th); fr = w.render()
    c, cs, k = w.take_hits(); thin = (i % 3 != 0)
    kw = dict(semantic=w.semantic, nav=float(w.nav_hint()), depth_law=w.depth_law(), crashed=c,
              crash_speed=cs, crash_kinds=k, g_lat=float(w.g_lat), g_lon=float(w.g_lon),
              offroad=bool(w.offroad), skip_recall=True, dt=0.06, thin=thin)
    if not thin: kw["frame_right"] = w.render_right()
    cur = collections.Counter()
    rt.feed_video_frame(fr, **{k2: v for k2, v in kw.items() if k2 in acc})
    st = th = 0.3 if i else 0.0
    if i >= 10 and not thin:
        per_tick.append(cur)

print(f"\nтолстых тиков собрано: {len(per_tick)}")
for t, c in enumerate(per_tick[:2]):
    calls = {k: v for k, v in c.items() if not (isinstance(k, tuple) and k and k[0] == "КТО")}
    print(f"\n  тик {t}: вызовов {sum(calls.values())} · РАЗНЫХ входов {len(calls)}")
    for k, v in sorted(calls.items(), key=lambda x: -x[1]):
        mark = "  ⊗ ДУБЛЬ ×%d" % v if v > 1 else ""
        print(f"     форма {k[0]} order={k[4]}  ×{v}{mark}")
        print(f"        {c.get(('КТО', k))}")
