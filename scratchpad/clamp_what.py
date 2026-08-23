"""ЧТО ИМЕННО УПИРАЕТСЯ В ДАЛЬНИЙ ЗАЖИМ — и врёт ли он там."""
import sys, inspect as _insp
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np
from utils.determinism import pin
pin()
from api.runtime import Runtime
from process.metadrive_world import MetaDriveWorld
import process.video as _V
from process.scene import Z_MAX, Z_MIN
rt = Runtime(auto_load=False)
w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
acc = set(_insp.signature(rt.feed_video_frame).parameters)
st = th = 0.0
A = []
for i in range(20):
    w.step(0.06, steer=st, throttle=th); fr = w.render()
    c, cs, k = w.take_hits(); thin = (i % 3 != 0)
    kw = dict(semantic=w.semantic, nav=float(w.nav_hint()), depth_law=w.depth_law(), crashed=c,
              crash_speed=cs, crash_kinds=k, g_lat=float(w.g_lat), g_lon=float(w.g_lon),
              offroad=bool(w.offroad), skip_recall=True, dt=0.06, thin=thin)
    if not thin: kw["frame_right"] = w.render_right()
    rt.feed_video_frame(fr, **{k2: v for k2, v in kw.items() if k2 in acc})
    st = th = 0.3 if i else 0.0
    sc = getattr(getattr(rt, "_video_stream", None), "_scene", None)
    if sc is None or sc.z is None or i < 10:
        continue
    law = w.depth_law()
    zt = _V._sample_angles(np.asarray(w._depth_m(), float), law, sc.th_y, sc.th_x)
    zh = np.asarray(sc.z, float)
    ty = np.tan(np.asarray(sc.th_y, float))[:, None] * np.ones((1, zh.shape[1]))
    hit = np.isfinite(zh) & (zh >= Z_MAX - 1e-6)
    A.append((hit, zt, ty))
hit = np.concatenate([a[0].ravel() for a in A])
zt = np.concatenate([a[1].ravel() for a in A])
ty = np.concatenate([a[2].ravel() for a in A])
eh = 2.043
print(f"\nклеток {hit.size} · на зажиме {hit.mean():.2%} (Z_MAX = {Z_MAX} высот = {Z_MAX*eh:.0f} м)\n")
s = hit & np.isfinite(zt)
print(f"  из них У МИРА ЕСТЬ ИСТИНА:  {s.sum()/max(hit.sum(),1):.1%}")
if s.sum():
    q = np.percentile(zt[s], [10, 50, 90])
    print(f"     истинная дальность, м:   p10 {q[0]:.1f} · медиана {q[1]:.1f} · p90 {q[2]:.1f}")
    print(f"     ⇒ зажим объявляет {Z_MAX*eh:.0f} м там, где на деле медиана {q[1]:.1f} м"
          f"  (ошибка {Z_MAX*eh/max(q[1],1e-9)-1:+.0%})")
    print(f"     доля ДАЛЬШЕ зажима по истине: {(zt[s] > Z_MAX*eh).mean():.1%}")
print(f"  ВЫШЕ ГОРИЗОНТА (θy ≤ 0, пол на бесконечности): {(hit & (ty <= 0)).sum()/max(hit.sum(),1):.1%}")
print(f"  НИЖЕ горизонта:                                {(hit & (ty > 0)).sum()/max(hit.sum(),1):.1%}")
