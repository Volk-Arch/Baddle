"""ПОЧЕМУ σ ПЛОСКА — разложить её на слагаемые ЗАМЕРОМ, а не чтением.

σ сцены = sqrt(ширина популяции² + σ канала²). Оба конца печатаются здесь, и вместе с ними
когерентность — та величина, из которой σ канала целиком и состоит вне пола.
"""
from __future__ import annotations
import inspect as _insp, os, sys
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np

SET = os.environ.get("RT_SET", "carla_truth")
N = int(os.environ.get("N", 12))

def pct(name, a, unit=""):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    if a.size == 0:
        print(f"  {name:<26} ⊘ пусто"); return
    p = np.percentile(a, [5, 25, 50, 75, 95])
    print(f"  {name:<26} n={a.size:>8}  p5={p[0]:.5g} p25={p[1]:.5g} МЕД={p[2]:.5g} "
          f"p75={p[3]:.5g} p95={p[4]:.5g}  разброс p95/p5={p[4]/max(p[0],1e-12):.2f}{unit}")

def main() -> int:
    from utils.determinism import pin
    from api.runtime import Runtime
    from utils.recording import Recording
    import process.video as _V
    import process.retina_ops as _RO

    pin()
    rec = Recording(SET, n=N)
    rt = Runtime(auto_load=False)
    acc = set(_insp.signature(rt.feed_video_frame).parameters)

    # ⊙ перехват: `triangulate` отдаёт (d, coh, vouch) — берём КОГЕРЕНТНОСТЬ как она есть
    COH, VOUCH = [], []
    _tri = _V.triangulate
    def tri(*a, **k):
        got = _tri(*a, **k)
        if got is not None:
            COH.append(got[1].detach().cpu().numpy().ravel()[::37].copy())
            VOUCH.append(got[2].detach().cpu().numpy().ravel()[::37].copy())
        return got
    _V.triangulate = tri

    # ⊙ перехват: `gather_angles` отдаёт (величина, ШИРИНА ПОПУЛЯЦИИ) — второй конец σ
    HOLD = []
    _ga = _V.gather_angles if hasattr(_V, "gather_angles") else _RO.gather_angles
    def ga(*a, **k):
        got = _ga(*a, **k)
        if got is not None and got[1] is not None:
            HOLD.append(np.asarray(got[1], float).ravel()[::7].copy())
        return got
    if hasattr(_V, "gather_angles"):
        _V.gather_angles = ga
    _RO.gather_angles = ga

    DN, DNOISE = [], []
    for i in range(rec.n):
        fk = rec.feed_kwargs(i)
        kw = dict(depth_law=fk.get("law"), skip_recall=True, dt=0.06, thin=False)
        if fk.get("frame_right") is not None:
            kw["frame_right"] = fk["frame_right"]
        rt.feed_video_frame(rec.frame(i), **{k: v for k, v in kw.items() if k in acc})
        vs = getattr(rt, "_video_stream", None)
        sc = getattr(vs, "_scene", None)
        dn = getattr(vs, "_depth_noise", None)
        if dn is not None:
            DN.append(np.asarray(dn, float).ravel()[::37].copy())
        if sc is not None and getattr(sc, "_noise", None) is not None:
            DNOISE.append(np.asarray(sc._noise, float).ravel()[::7].copy())

    law = rec.feed_kwargs(0).get("law") or {}
    print(f"\n  {SET} · кадров {rec.n}")
    s0 = _V.phase_noise_px()
    print(f"  паспорт канала `phase_noise_px()` = {s0:.5f} px")
    _w = np.shape(rec.frame(0))[1]
    kq = _RO.q_per_px(_w)
    print(f"  `q_per_px({_w})` = {kq:.6g}   ⇒ паспорт в единицах q = **{s0*kq:.5f}**")
    print()
    pct("КОГЕРЕНТНОСТЬ coh", np.concatenate(COH) if COH else [])
    pct("ручательство vouch", np.concatenate(VOUCH) if VOUCH else [])
    pct("`_depth_noise` (q)", np.concatenate(DN) if DN else [])
    pct("ширина популяции (q)", np.concatenate(HOLD) if HOLD else [])
    pct("σ сцены `_noise` (q)", np.concatenate(DNOISE) if DNOISE else [])
    if DN:
        d = np.concatenate(DN); d = d[np.isfinite(d)]
        print(f"\n  ⭐ `_depth_noise` / паспорт: медиана {np.median(d)/(s0*kq):.3f} · "
              f"p95/p5 {np.percentile(d,95)/max(np.percentile(d,5),1e-12):.3f}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
