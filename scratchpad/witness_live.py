"""ЖИВ ЛИ ТРЕТИЙ СВИДЕТЕЛЬ (ход/параллакс) НА ЖИВОМ ПУТИ — и какова его доля веса в смеси."""
import sys, inspect as _insp, collections
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np
from utils.determinism import pin
pin()
from api.runtime import Runtime
from process.metadrive_world import MetaDriveWorld
import process.video as _V

cnt = collections.Counter()
_ed = _V._earned_disparity
def spy(left, right, with_conf=False, gaze=None, witness=None, verge=None):
    cnt["вызовов"] += 1
    cnt["с ХОДОМ" if witness is not None else "БЕЗ хода"] += 1
    cnt["с приором-поверхностью" if verge is not None else "без приора"] += 1
    return _ed(left, right, with_conf=with_conf, gaze=gaze, witness=witness, verge=verge)
_V._earned_disparity = spy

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
    rt.feed_video_frame(fr, **{k2: v for k2, v in kw.items() if k2 in acc})
    st = th = 0.3 if i else 0.0
for k, v in cnt.most_common():
    print(f"  {k:26s} {v}")
