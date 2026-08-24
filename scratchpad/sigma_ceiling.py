"""ПОТОЛОК ВАЛЮТЫ: насколько прожитая ошибка ВООБЩЕ различна по клеткам.

⊘ Зачем: если σ дать честный бит, она сможет разниться ровно настолько, насколько разнится сама
ошибка. Меряется децилями лучшего найденного предсказателя (расхождение с соседями 9×9).
"""
from __future__ import annotations
import inspect as _insp, os, sys
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np
from scipy.ndimage import uniform_filter

SET, N = os.environ.get("RT_SET", "carla_truth"), int(os.environ.get("N", 40))

def main() -> int:
    from utils.determinism import pin
    from api.runtime import Runtime
    from utils.recording import Recording
    import process.video as _V
    pin()
    rec = Recording(SET, n=N); rt = Runtime(auto_load=False)
    acc = set(_insp.signature(rt.feed_video_frame).parameters)
    D, E, ZT = [], [], []
    for i in range(rec.n):
        thick = (i % 3 == 0)
        fk = rec.feed_kwargs(i)
        kw = dict(depth_law=fk.get("law"), skip_recall=True, dt=0.06, thin=not thick)
        if thick and fk.get("frame_right") is not None:
            kw["frame_right"] = fk["frame_right"]
        rt.feed_video_frame(rec.frame(i), **{k: v for k, v in kw.items() if k in acc})
        if i < 8:
            continue
        vs = getattr(rt, "_video_stream", None); sc = getattr(vs, "_scene", None)
        if sc is None or sc.z is None:
            continue
        law = fk.get("law") or {}; eh = float(law.get("eye_h", 1.5))
        q = np.asarray(sc.q, float)
        zt = _V._sample_angles(np.asarray(rec.metres(i), float), law, sc.th_y, sc.th_x)
        th_y = np.asarray(sc.th_y, float)
        if th_y.ndim == 1:
            th_y = th_y[:, None] * np.ones((1, q.shape[1]))
        with np.errstate(divide="ignore", invalid="ignore"):
            zf = eh / np.maximum(np.tan(np.maximum(th_y, 1e-6)), 1e-6)
        off = ~(np.isfinite(zf) & (np.abs(zt - zf) < 0.15 * zf))
        zh = np.asarray(sc.z, float) * eh
        e = np.abs(1.0 / zh - 1.0 / zt) * eh
        qn = np.where(np.isfinite(q), q, 0.0); ok = np.isfinite(q).astype(float)
        d = np.abs(q - uniform_filter(qn, 9) / np.maximum(uniform_filter(ok, 9), 1e-9))
        m = (off & np.isfinite(zt) & (zt > 2.0) & (zt < 60.0) & np.isfinite(zh) & (zh > 0)
             & np.isfinite(e) & np.isfinite(d))
        if m.sum() < 200:
            continue
        D.append(d[m]); E.append(e[m]); ZT.append(zt[m])
    d, e, zt = np.concatenate(D), np.concatenate(E), np.concatenate(ZT)
    print(f"\n  {SET} · ВНЕ ПОЛА · клеток {e.size}")
    print(f"  {'полоса':<10}{'клеток':>9}{'СКО в лучшем дециле':>22}{'в худшем':>11}{'РАЗМАХ':>9}")
    for lo, hi, nm in ((3, 15, "3-15 м"), (15, 30, "15-30 м"), (30, 60, "30-60 м"), (2, 60, "ВСЁ")):
        b = (zt >= lo) & (zt < hi)
        if b.sum() < 2000:
            print(f"  {nm:<10}{int(b.sum()):>9}  ⊘ мало"); continue
        dd, ee = d[b], e[b]
        qs = np.percentile(dd, np.arange(0, 101, 10))
        r = []
        for j in range(10):
            m2 = (dd >= qs[j]) & ((dd <= qs[j + 1]) if j == 9 else (dd < qs[j + 1]))
            if m2.sum() > 100:
                r.append(float(np.sqrt(np.mean(ee[m2] ** 2))))
        if r:
            print(f"  {nm:<10}{int(b.sum()):>9}{r[0]:>22.5f}{r[-1]:>11.5f}{r[-1]/max(r[0],1e-12):>8.1f}x")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
