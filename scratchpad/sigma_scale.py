"""В КАКИХ ЧИСЛАХ ЖИВУТ СВИДЕТЕЛИ — σ стерео, σ плоскости, σ смеси, и что видит `figure`."""
import sys, inspect as _insp
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np, torch
from utils.determinism import pin
pin()
from api.runtime import Runtime
from process.metadrive_world import MetaDriveWorld
import process.video as _V

seen = {}
_orig = _V._earned_disparity
def spy(left, right, with_conf=False, gaze=None, witness=None, verge=None):
    import process.video as V
    out = _orig(left, right, with_conf=with_conf, gaze=gaze, witness=witness, verge=verge)
    return out
_V._earned_disparity = spy

_t = _V.triangulate
def tri(a, b, base_m, prior=None, gaze=None):
    got = _t(a, b, base_m, prior=prior, gaze=gaze)
    if got is not None:
        d, coh, sig = got
        seen.setdefault("d", []).append(float(torch.nanmedian(d.abs())))
        seen.setdefault("coh", []).append(float(torch.nanmedian(coh)))
        seen.setdefault("sig", []).append(float(torch.nanmedian(sig)))
    return got
_V.triangulate = tri

rt = Runtime(auto_load=False)
w = MetaDriveWorld(lights=[], city=True, seed=0, traffic=0.4)
acc = set(_insp.signature(rt.feed_video_frame).parameters)
st = th = 0.0
nz = []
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
    if sc is not None and getattr(sc, "_noise", None) is not None and i >= 8:
        _n = np.asarray(sc._noise, float)
        nz.append(float(np.nanmedian(_n[np.isfinite(_n)])))
        _f, _fs = sc.figure, sc.fig_sigma
        if _f is not None and _fs is not None:
            _m = np.isfinite(_f) & np.isfinite(_fs)
            seen.setdefault("fig", []).append(float(np.nanmedian(np.asarray(_f)[_m])))
            seen.setdefault("fig_sigma", []).append(float(np.nanmedian(np.asarray(_fs)[_m])))
            seen.setdefault("торчит доля", []).append(float((np.asarray(_f)[_m] > np.asarray(_fs)[_m]).mean()))
print(f"\n  паспорт фазы σ₀ = {_V.phase_noise_px():.4f} px")
for k in ("d", "coh", "sig", "fig", "fig_sigma", "торчит доля"):
    v = seen.get(k)
    if v: print(f"  {k:14s} медиана {np.median(v):.5f}")
print(f"  Scene._noise (в q) медиана {np.median(nz):.6f}")
