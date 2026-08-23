"""ЖИВЫ ЛИ ВЕТВИ, КОТОРЫЕ ЧИТАЮТ `Z_MAX` — счётчиком, а не чтением.
⊙ Ноль без самопроверки ничего не значит ⇒ считаем И заходы в орган, и заходы в ветвь."""
import sys, inspect as _insp, collections
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np
from utils.determinism import pin
pin()
from api.runtime import Runtime
from process.metadrive_world import MetaDriveWorld
import process.eye_field as EF
import process.scene as SC

cnt = collections.Counter()
_g = EF.EyeField._grid
def grid(self, h, w, fov_deg, horizon_frac=0.5, heading_frac=0.5, law_fovea_deg=0.0):
    cnt["_grid зван"] += 1
    cnt["_grid УГЛОВАЯ ветвь" if getattr(self, "_angular", False) else "_grid КАДРОВАЯ ветвь"] += 1
    return _g(self, h, w, fov_deg, horizon_frac, heading_frac, law_fovea_deg)
EF.EyeField._grid = grid

_fs = SC.Scene.feed_sampled
def feed_sampled(self, q, *a, **k):
    out = _fs(self, q, *a, **k)
    z = np.asarray(self.z, float)
    fin = np.isfinite(z)
    cnt["клеток сцены"] += int(fin.sum())
    cnt["уперлись в Z_MAX"] += int((fin & (z >= SC.Z_MAX - 1e-6)).sum())
    cnt["уперлись в Z_MIN"] += int((fin & (z <= SC.Z_MIN + 1e-6)).sum())
    return out
SC.Scene.feed_sampled = feed_sampled

rt = Runtime(auto_load=False)
w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
acc = set(_insp.signature(rt.feed_video_frame).parameters)
st = th = 0.0
for i in range(14):
    w.step(0.06, steer=st, throttle=th); fr = w.render()
    c, cs, k = w.take_hits(); thin = (i % 3 != 0)
    kw = dict(semantic=w.semantic, nav=float(w.nav_hint()), depth_law=w.depth_law(), crashed=c,
              crash_speed=cs, crash_kinds=k, g_lat=float(w.g_lat), g_lon=float(w.g_lon),
              offroad=bool(w.offroad), skip_recall=True, dt=0.06, thin=thin)
    if not thin: kw["frame_right"] = w.render_right()
    rt.feed_video_frame(fr, **{k2: v for k2, v in kw.items() if k2 in acc})
    st = th = 0.3 if i else 0.0
print(f"\nZ_MAX = {SC.Z_MAX} высот · при 2.043 м это {SC.Z_MAX*2.043:.0f} м")
for k in ("_grid зван", "_grid УГЛОВАЯ ветвь", "_grid КАДРОВАЯ ветвь"):
    print(f"  {k:24s} {cnt[k]}")
n = max(cnt["клеток сцены"], 1)
print(f"  клеток сцены             {cnt['клеток сцены']}")
print(f"  УПЁРЛИСЬ В ДАЛЬНИЙ ЗАЖИМ {cnt['уперлись в Z_MAX']}  ({cnt['уперлись в Z_MAX']/n:.2%})")
print(f"  упёрлись в ближний       {cnt['уперлись в Z_MIN']}  ({cnt['уперлись в Z_MIN']/n:.2%})")
