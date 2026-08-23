"""СВОЁ ДВИЖЕНИЕ ИЗ ПОТОКА — есть ли третья оценка вовсе (V13 ⑥, замер ДО стройки).
Для точки ПОЛА `q = 1/z` и `dq/dt = v·q²` ⇒ `v = flow/q²`, безмасштабно, в высотах глаза в секунду.
Сравнивается с ТЕЛОМ (интеграл g_lon) и с ИСТИНОЙ мира."""
import os, sys, inspect as _insp
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np
from utils.determinism import pin
pin()
from api.runtime import Runtime
from process.metadrive_world import MetaDriveWorld
rt = Runtime(auto_load=False); w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
acc = set(_insp.signature(rt.feed_video_frame).parameters); st = th = 0.0
ROWS = []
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
    vs = getattr(rt, "_video_stream", None); sc = getattr(vs, "_scene", None)
    if sc is None or getattr(sc, "flow", None) is None or i < 10:
        continue
    q = np.asarray(sc.q, float); fl = np.asarray(sc.flow, float)
    fg, fsg = getattr(sc, "figure", None), getattr(sc, "fig_sigma", None)
    if fg is None or fsg is None or np.shape(fg) != q.shape:
        continue
    floor = (np.isfinite(fg) & np.isfinite(fsg) & (np.abs(fg) < np.asarray(fsg, float))
             & np.isfinite(q) & (q > 1e-3) & np.isfinite(fl))
    if floor.sum() < 50:
        continue
    v_flow = float(np.nanmedian(fl[floor] / (q[floor] ** 2)))
    eh = float(dict(w.depth_law()).get("eye_h", 1.5)) if not isinstance(w.depth_law(), dict) else float(w.depth_law().get("eye_h", 1.5))
    v_body = float(getattr(vs, "_v_body", 0.0)) / max(eh, 1e-6)
    v_true = float(getattr(w, "speed", 0.0)) / max(eh, 1e-6)
    ROWS.append((v_flow, v_body, v_true))
a = np.asarray(ROWS)
print(f"кадров {len(a)}   (высот глаза в секунду)")
if len(a) > 4:
    for nm, k in (("ПОТОК v = flow/q²", 0), ("ТЕЛО (интеграл g_lon)", 1), ("ИСТИНА мира", 2)):
        print(f"  {nm:24s} медиана {np.median(a[:,k]):7.3f} · p10 {np.quantile(a[:,k],0.1):7.3f} · p90 {np.quantile(a[:,k],0.9):7.3f}")
    for nm, k in (("ПОТОК", 0), ("ТЕЛО", 1)):
        e = np.abs(a[:,k] - a[:,2]) / np.maximum(np.abs(a[:,2]), 1e-6)
        print(f"  |ошибка| {nm:6s} против истины: медиана {100*np.median(e):5.1f}%")
    print(f"  РАСХОЖДЕНИЕ поток↔тело: медиана {100*np.median(np.abs(a[:,0]-a[:,1])/np.maximum(np.abs(a[:,2]),1e-6)):5.1f}% истины")
