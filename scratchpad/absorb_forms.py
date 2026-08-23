"""ЧЕТЫРЕ ФОРМЫ ВЕСА ПОГЛОЩЕНИЯ, ОДНИ И ТЕ ЖЕ КАДРЫ — гаснет ли поглощение вдали и как.
Все читаются у ЖИВОЙ сцены; органа рядом не строится."""
import os, sys, inspect as _insp
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np
from utils.determinism import pin
pin()
from api.runtime import Runtime
from process.metadrive_world import MetaDriveWorld
from process.retina_ops import resolvability

rt = Runtime(auto_load=False); w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
acc = set(_insp.signature(rt.feed_video_frame).parameters); st = th = 0.0
COLS = ("A прежнее figure×conf", "B figure×resolv(RAW fig)", "C figure×resolv(ЗАЖАТ fig)", "D голая figure")
ACC = {k: [] for k in COLS}; F, Z = [], []
for i in range(int(os.environ.get("N", 30))):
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
    if sc is None or sc.figure is None or i < 8:
        continue
    raw = np.nan_to_num(np.asarray(sc.figure, float), nan=0.0)
    c = np.clip(raw, 0.0, 1.0)
    nz, fs = getattr(sc, "_noise", None), getattr(sc, "fig_sigma", None)
    if nz is None or fs is None or np.shape(fs) != np.shape(c):
        continue
    fsx = np.asarray(fs, float)
    if not np.isfinite(fsx).all():
        _m = float(np.nanmedian(fsx[np.isfinite(fsx)])) if np.isfinite(fsx).any() else 0.0
        fsx = np.where(np.isfinite(fsx), fsx, _m)
    vals = (c * resolvability(np.asarray(sc.q, float), np.asarray(nz, float)),
            c * resolvability(raw, fsx), c * resolvability(c, fsx), c)
    for k, v in zip(COLS, vals):
        ACC[k].append(v.ravel())
    F.append(c.ravel()); Z.append(np.asarray(sc.z, float).ravel())
f, zz = np.concatenate(F), np.concatenate(Z)
M = {k: np.concatenate(v) for k, v in ACC.items()}
print(f"клеток {f.size}")
print(f"{'форма':<28}" + "".join(f"{lo:>3d}-{hi:<7d}" for lo, hi in ((2,5),(5,10),(10,20),(20,38)))
      + "   пол")
for k in COLS:
    row = []
    for lo, hi in ((2,5),(5,10),(10,20),(20,38)):
        sel = (f > 0.25) & (zz >= lo) & (zz < hi)
        row.append(np.median(M[k][sel]) if sel.sum() > 100 else np.nan)
    _fl = f < 0.05
    print(f"{k:<28}" + "".join(f"{r:>10.3f}" for r in row) +
          f"{np.median(M[k][_fl]):>8.4f}")
