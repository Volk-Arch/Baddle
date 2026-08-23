"""ДВА НАЧАЛА ЭКСЦЕНТРИСИТЕТА — цена в градусах и в шаге сетки.
Плотность углов строится вокруг КУРСА (retina_angles), фовея и окно сводки — вокруг ВЗГЛЯДА.
Спрашивается: далеко ли взгляд уходит от оси и во сколько раз там грубее сетка."""
import os, sys, inspect as _insp, math
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np
from utils.determinism import pin
pin()
from api.runtime import Runtime
from process.metadrive_world import MetaDriveWorld

rt = Runtime(auto_load=False); w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
acc = set(_insp.signature(rt.feed_video_frame).parameters); st = th = 0.0
G, STEP = [], []
for i in range(int(os.environ.get("N", 60))):
    w.step(0.06, steer=st, throttle=th); fr = w.render()
    crashed, cspeed, kinds = w.take_hits(); thin = (i % 3 != 0)
    kw = dict(semantic=w.semantic, nav=float(w.nav_hint()), depth_law=w.depth_law(),
              crashed=crashed, crash_speed=cspeed, crash_kinds=kinds, g_lat=float(w.g_lat),
              g_lon=float(w.g_lon), offroad=bool(w.offroad),
              skip_recall=(os.environ.get("SKIP_RECALL", "1") == "1"), dt=0.06, thin=thin)
    if not thin:
        kw["frame_right"] = w.render_right()
    tr = rt.feed_video_frame(fr, **{k: v for k, v in kw.items() if k in acc})
    w.sway(float((tr.get("motor") or {}).get("sway", 0.0)))
    st = float(np.clip(float(w.nav_hint()) + float(w.car_x), -1.0, 1.0)); th = 0.3
    vs = getattr(rt, "_video_stream", None); sc = getattr(vs, "_scene", None)
    gz = getattr(vs, "_gaze", None)
    if sc is None or sc.th_x is None or gz is None or i < 8:
        continue
    law = dict(w.depth_law()) if not isinstance(w.depth_law(), dict) else w.depth_law()
    # ⊙ ВЗГЛЯД ОБЪЯВЛЕН В ДОЛЯХ КАДРА — переводим в УГОЛ тем же законом, что и всё остальное
    fov = float(law.get("fov_deg", 60.0)); hf = float(law.get("heading_frac", 0.5))
    vf = float(law.get("horizon_frac", 0.5))
    f = 0.5 / max(math.tan(math.radians(fov) * 0.5), 1e-9)          # фокус в ДОЛЯХ ширины
    gx_deg = math.degrees(math.atan((float(gz[0]) - hf) / f))
    ar = float(np.shape(fr)[0]) / float(np.shape(fr)[1])
    gy_deg = math.degrees(math.atan((float(gz[1]) - vf) * ar / f))
    G.append((gx_deg, gy_deg))
    if len(G) <= 4:
        print(f"    кадр {i}: gaze={tuple(round(float(v),4) for v in gz)}  → {gx_deg:6.2f}° {gy_deg:6.2f}°")
    # ⊙ ШАГ СЕТКИ у оси и у взгляда — из самих углов, а не из формулы
    tx = np.asarray(sc.th_x, float); ty = np.asarray(sc.th_y, float)
    d_ax = float(np.min(np.abs(np.diff(tx))))
    j = int(np.argmin(np.abs(tx - math.radians(gx_deg))))
    j = min(max(j, 1), len(tx) - 2)
    d_gz = float(abs(tx[j + 1] - tx[j]))
    STEP.append((d_ax, d_gz))
g = np.asarray(G); s = np.asarray(STEP)
print(f"кадров {len(G)}")
print(f"  ВЗГЛЯД от оси, градусы:  |x| медиана {np.median(np.abs(g[:,0])):5.2f} · p90 {np.quantile(np.abs(g[:,0]),0.9):5.2f} · макс {np.abs(g[:,0]).max():5.2f}")
print(f"                            |y| медиана {np.median(np.abs(g[:,1])):5.2f} · p90 {np.quantile(np.abs(g[:,1]),0.9):5.2f}")
print(f"  ШАГ СЕТКИ: у оси {math.degrees(np.median(s[:,0])):.4f}° · У ВЗГЛЯДА {math.degrees(np.median(s[:,1])):.4f}°"
      f"  ⇒ грубее в {np.median(s[:,1]/np.maximum(s[:,0],1e-12)):.2f}×  (p90 {np.quantile(s[:,1]/np.maximum(s[:,0],1e-12),0.9):.2f}×)")
