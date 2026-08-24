"""ШИРИНА ПОПУЛЯЦИИ — ЭТО ШИРИНА ЛЕПЕСТКА ИЛИ РАЗНОГЛАСИЕ СЛЕДА? Разводится одним замером."""
from __future__ import annotations
import inspect as _insp, math, os, sys
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np
import process.retina_ops as _RO

SET, N = os.environ.get("RT_SET", "carla_truth"), int(os.environ.get("N", 6))
SEEN = []

_orig = _RO.gather_angles
def spy(field, law, th_y, th_x, weight=None, prior=None, span=None, tune=None):
    a = np.asarray(field, np.float32)
    _s = (np.asarray(weight, float) if weight is not None else None)
    _sig = None
    if _s is not None and np.isfinite(_s).any():
        _sig = float(np.nanmedian(1.0 / np.sqrt(np.maximum(_s[np.isfinite(_s) & (_s > 0)], 1e-12))))
    step = max(_sig or 1.0, 1e-9)
    tw = 0.0 if tune is None else float(tune) / step
    nb = 24 if (span is None or not np.isfinite(span) or span <= 0) else int(
        np.clip(round(2.0 * float(span) / step), 3, 4096))
    got = _orig(field, law, th_y, th_x, weight=weight, prior=prior, span=span, tune=tune)
    if got is not None and got[1] is not None:
        s = np.asarray(got[1], float); s = s[np.isfinite(s)]
        if s.size:
            SEEN.append((step, tw, nb, float(np.median(s)), s.copy()))
    return got
_RO.gather_angles = spy

def main() -> int:
    from utils.determinism import pin
    from api.runtime import Runtime
    from utils.recording import Recording
    import process.video as _V
    _V.gather_angles = spy
    pin()
    rec = Recording(SET, n=N); rt = Runtime(auto_load=False)
    acc = set(_insp.signature(rt.feed_video_frame).parameters)
    for i in range(rec.n):
        fk = rec.feed_kwargs(i)
        kw = dict(depth_law=fk.get("law"), skip_recall=True, dt=0.06, thin=False)
        if fk.get("frame_right") is not None:
            kw["frame_right"] = fk["frame_right"]
        rt.feed_video_frame(rec.frame(i), **{k: v for k, v in kw.items() if k in acc})
    if not SEEN:
        print("  ⊘ ни одного вызова"); return 1
    print(f"\n  вызовов `gather_angles` с шириной: {len(SEEN)}")
    step, tw, nb, med, s = SEEN[-1]
    print(f"  шаг предпочтений step = {step:.6g} (единица q)")
    print(f"  полуширина лепестка _tw = {tw:.3f} корзин · корзин nb = {nb}")
    print(f"  медиана отданной ширины = {med:.6g}")
    # ⊙ ширина ПРИ ПОЛНОСТЬЮ ПЛОСКОМ населении внутри лепестка — чистая геометрия лепестка
    b = np.arange(-int(tw), int(tw) + 1, dtype=float)
    w = 0.5 * (1.0 + np.cos(np.pi * b / tw)) if tw >= 1 else np.ones(1)
    var_lobe = float((w * b ** 2).sum() / w.sum())
    print(f"  ⊙ ширина, какую даёт ОДИН ЛЕПЕСТОК на плоском населении: "
          f"step·√(var+1/12) = {step*math.sqrt(var_lobe+1/12):.6g}  (var_lobe={var_lobe:.3f})")
    uniq, cnt = np.unique(np.round(s, 9), return_counts=True)
    print(f"  ⊙ уникальных значений ширины: {uniq.size} из {s.size}; "
          f"на САМОЕ ЧАСТОЕ приходится {100.0*cnt.max()/s.size:.1f}% клеток")
    print(f"  ⊙ доля клеток в пределах ±2% от медианы: "
          f"{100.0*np.mean(np.abs(s-med) <= 0.02*med):.1f}%")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
