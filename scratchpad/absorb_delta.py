"""Насколько съехало ПОГЛОЩЕНИЕ при смене веса: figure×conf → figure×resolv(figure, fig_sigma).
Обе величины читаются у ЖИВОЙ сцены (публикуемые поля), органа рядом не строится."""
import os, sys
_ROOT = r"C:\git\Baddle"
sys.path.insert(0, _ROOT)
import numpy as np
from utils.determinism import pin
pin()
from api.runtime import Runtime
from process.metadrive_world import MetaDriveWorld
from process.retina_ops import resolvability

rt = Runtime(auto_load=False)
w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
st = th = 0.0
import inspect as _insp
acc = set(_insp.signature(rt.feed_video_frame).parameters)
A, B, F, Z = [], [], [], []
for i in range(int(os.environ.get("N", 40))):
    w.step(0.06, steer=st, throttle=th)
    fr = w.render()
    crashed, cspeed, kinds = w.take_hits()
    thin = (i % 3 != 0)
    kw = dict(semantic=w.semantic, nav=float(w.nav_hint()), depth_law=w.depth_law(),
              crashed=crashed, crash_speed=cspeed, crash_kinds=kinds,
              g_lat=float(w.g_lat), g_lon=float(w.g_lon), offroad=bool(w.offroad),
              skip_recall=True, dt=0.06, thin=thin)
    if not thin:
        kw["frame_right"] = w.render_right()
    tr = rt.feed_video_frame(fr, **{k: v for k, v in kw.items() if k in acc})
    m = (tr.get("motor") or {})
    w.sway(float(m.get("sway", 0.0)))
    st = float(np.clip(float(w.nav_hint()) + float(w.car_x), -1.0, 1.0)); th = 0.3
    vs = getattr(rt, "_video_stream", None); sc = getattr(vs, "_scene", None)
    if sc is None or sc.figure is None or i < 8:
        continue
    fg = np.clip(np.nan_to_num(sc.figure, nan=0.0), 0.0, 1.0)
    nz = getattr(sc, "_noise", None); fs = getattr(sc, "fig_sigma", None)
    if nz is None or fs is None or np.shape(fs) != np.shape(fg):
        continue
    old = fg * resolvability(np.asarray(sc.q, float), np.asarray(nz, float))   # figure × conf
    _fs = np.asarray(fs, float)
    if not np.isfinite(_fs).all():
        _mm = float(np.nanmedian(_fs[np.isfinite(_fs)])) if np.isfinite(_fs).any() else 0.0
        _fs = np.where(np.isfinite(_fs), _fs, _mm)
    new = fg * resolvability(np.nan_to_num(sc.figure, nan=0.0), _fs)
    A.append(old.ravel()); B.append(new.ravel()); F.append(fg.ravel())
    Z.append(np.asarray(sc.z, float).ravel())
a, b, f, zz = (np.concatenate(x) for x in (A, B, F, Z))
print(f"клеток {a.size} · кадров {len(A)}")
print(f"  ПРЕЖНЕЕ figure×conf   медиана {np.median(a):.4f} · среднее {a.mean():.4f} · >0.5 {100*np.mean(a>0.5):.1f}%")
print(f"  НОВОЕ   figure×resolv медиана {np.median(b):.4f} · среднее {b.mean():.4f} · >0.5 {100*np.mean(b>0.5):.1f}%")
print(f"  |Δ| медиана {np.median(np.abs(a-b)):.4f} · p90 {np.quantile(np.abs(a-b),0.9):.4f} · "
      f"ранг(a,b) {np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0,1]:.3f}")
for nm, sel in (("пол   (figure<0.05)", f < 0.05), ("торчит (figure>0.25)", f > 0.25)):
    if sel.sum() > 100:
        print(f"    {nm}: было {np.median(a[sel]):.4f} → стало {np.median(b[sel]):.4f}  ({int(sel.sum())})")
print("  ПО ДАЛЬНОСТИ, только ТОРЧАЩЕЕ (figure>0.25) — гаснет ли поглощение вдали:")
for lo, hi in ((2,5),(5,10),(10,20),(20,38)):
    sel = (f > 0.25) & (zz >= lo) & (zz < hi)
    if sel.sum() > 100:
        print(f"    {lo:3d}…{hi:3d} высот: было {np.median(a[sel]):.4f} → стало {np.median(b[sel]):.4f}"
              f"   ({int(sel.sum())})")
