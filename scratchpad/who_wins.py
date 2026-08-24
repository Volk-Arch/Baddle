"""КТО ВЛАДЕЕТ ОТВЕТОМ — СТЕРЕО ИЛИ ПЛОСКОСТЬ. Доля веса в смеси, поклеточно.
⊙ Прибор нужен затем, что дорожный судья по построению НАГРАЖДАЕТ победу плоскости:
  на полу она права, и «улучшение дальности» может означать «стерео замолчало»."""
import sys, inspect as _insp
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np, torch
from utils.determinism import pin
pin()
from api.runtime import Runtime
from process.metadrive_world import MetaDriveWorld
import process.video as _V

acc_share, acc_sig = [], []
_src = _V._earned_disparity.__wrapped__ if hasattr(_V._earned_disparity, "__wrapped__") else None
import types, re
_code = None
# перехватываем через torch: подменим `torch.where` нельзя — цепляемся к triangulate и к floor-весу
_t = _V.triangulate
def tri(a, b, base_m, prior=None, gaze=None):
    got = _t(a, b, base_m, prior=prior, gaze=gaze)
    if got is not None:
        d, coh, sig = got
        acc_sig.append(float(torch.nanmedian(sig)))
    return got
_V.triangulate = tri

rt = Runtime(auto_load=False)
w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
acc = set(_insp.signature(rt.feed_video_frame).parameters)
st = th = 0.0
zs = []
for i in range(14):
    w.step(0.06, steer=st, throttle=th); fr = w.render()
    c, cs, k = w.take_hits(); thin = (i % 3 != 0)
    kw = dict(semantic=w.semantic, nav=float(w.nav_hint()), depth_law=w.depth_law(), crashed=c,
              crash_speed=cs, crash_kinds=k, g_lat=float(w.g_lat), g_lon=float(w.g_lon),
              offroad=bool(w.offroad), skip_recall=True, dt=0.06, thin=thin)
    if not thin: kw["frame_right"] = w.render_right()
    rt.feed_video_frame(fr, **{k2: v for k2, v in kw.items() if k2 in acc})
    st = th = 0.3 if i else 0.0
    sc = getattr(getattr(rt, "_video_stream", None), "_scene", None)
    if sc is None or sc.z is None or i < 8:
        continue
    # ⊙ ЗАЖИМ БЕЗ ОРГАНА: насколько ответ сцены ОТЛИЧИМ от чистой плоскости пола
    q = np.asarray(sc.q, float)
    fl = np.asarray(sc._floor_q if hasattr(sc, "_floor_q") else np.nan, float) \
        if hasattr(sc, "_floor_q") else None
    ty = np.tan(np.asarray(sc.th_y, float))[:, None] * np.ones((1, q.shape[1]))
    m = np.isfinite(q) & (ty > 0.02)
    if m.sum() > 200:
        zs.append(float(np.median(np.abs(q[m] - ty[m]) / np.maximum(np.abs(ty[m]), 1e-9))))
print(f"\n  σ канала наружу, медиана: {np.median(acc_sig):.4f} px источника")
print(f"  |q_ответа − q_ПЛОСКОСТИ| / q_плоскости, медиана: {np.median(zs):.4f}")
print("  ⊙ ноль значит «ответ ЕСТЬ плоскость»: стерео в смесь не входит вовсе")
