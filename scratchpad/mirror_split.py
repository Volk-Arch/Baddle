"""ДВА ДЕРЖАТЕЛЯ ОПТИКИ — расходятся ли. Закон против зеркала `phase_visual._STATE`, покадрово."""
import sys, inspect as _insp
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np
from utils.determinism import pin
pin()
from api.runtime import Runtime
from process.metadrive_world import MetaDriveWorld
import adapters.phase_visual as PV

rt = Runtime(auto_load=False)
w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
acc = set(_insp.signature(rt.feed_video_frame).parameters)
st = th = 0.0
rows = []
for i in range(16):
    w.step(0.06, steer=st, throttle=th); fr = w.render()
    c, cs, k = w.take_hits(); thin = (i % 3 != 0)
    law = w.depth_law()
    kw = dict(semantic=w.semantic, nav=float(w.nav_hint()), depth_law=law, crashed=c,
              crash_speed=cs, crash_kinds=k, g_lat=float(w.g_lat), g_lon=float(w.g_lon),
              offroad=bool(w.offroad), skip_recall=True, dt=0.06, thin=thin)
    if not thin: kw["frame_right"] = w.render_right()
    rt.feed_video_frame(fr, **{k2: v for k2, v in kw.items() if k2 in acc})
    st = th = 0.3 if i else 0.0
    try:
        rows.append((thin, law["horizon_frac"], PV.horizon_frac(),
                     law["eye_h"], PV.eye_h(), law["fov_deg"], PV.fov_deg(),
                     law["baseline"], PV.baseline()))
    except KeyError as e:
        rows.append((thin, float("nan"),) + (float("nan"),) * 7)
a = np.asarray([r[1:] for r in rows], float)
thin = np.asarray([r[0] for r in rows], bool)
print("\n  величина      max|закон − зеркало|   расходится в кадрах")
for j, nm in ((0, "горизонт "), (2, "высота   "), (4, "поле зр. "), (6, "база     ")):
    d = np.abs(a[:, j] - a[:, j + 1])
    print(f"  {nm}     {np.nanmax(d):.6f}            {int((d > 1e-9).sum())} из {len(a)}")
print(f"\n  ⊙ из них ТОНКИХ тиков: {int(thin.sum())} — зеркало обновляет только ТОЛСТЫЙ?")
d0 = np.abs(a[:, 0] - a[:, 1])
print(f"  горизонт: расходится на тонких {int((d0[thin] > 1e-9).sum())}/{int(thin.sum())}"
      f" · на толстых {int((d0[~thin] > 1e-9).sum())}/{int((~thin).sum())}")
print(f"  ⊙ сам горизонт гуляет по кадрам на {np.nanmax(a[:,0])-np.nanmin(a[:,0]):.6f} доли кадра")
