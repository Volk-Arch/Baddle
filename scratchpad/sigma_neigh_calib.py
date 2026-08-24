"""ДИАГРАММА НАДЁЖНОСТИ ДЛЯ σ-ИЗ-СОСЕДЕЙ — есть ли у неё, кроме порядка, ШКАЛА.

σ_кандидат = √( (|q − ⟨q⟩_9×9|·k)² + σ_канала² ) — «расхождение с соседями» ⊕ собственный паспорт.
Печатается и подбор k, при котором прожитое СКО в корзинах ложится на объявленное.
"""
from __future__ import annotations
import inspect as _insp, os, sys
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np
from scipy.ndimage import uniform_filter

SET, N = os.environ.get("RT_SET", "carla_truth"), int(os.environ.get("N", 40))
Z_LO, Z_HI = 3.0, 40.0

def main() -> int:
    from utils.determinism import pin
    from api.runtime import Runtime
    from utils.recording import Recording
    import process.video as _V
    pin()
    rec = Recording(SET, n=N); rt = Runtime(auto_load=False)
    acc = set(_insp.signature(rt.feed_video_frame).parameters)
    D, S0, E, ZT = [], [], [], []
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
        s0 = np.asarray(getattr(vs, "_depth_noise", None), float)
        s0 = np.full(q.shape, 0.00413) if s0 is None or s0.shape != q.shape else s0
        m = (off & np.isfinite(zt) & (zt > Z_LO) & (zt < Z_HI) & np.isfinite(zh) & (zh > 0)
             & np.isfinite(e) & np.isfinite(d))
        if m.sum() < 200:
            continue
        ZT.append(zt[m]); D.append(d[m]); S0.append(s0[m] if s0.shape == q.shape else np.full(int(m.sum()), 0.00413))
        E.append(e[m])
    if not E:
        print("  ⊘"); return 1
    d, s0, e = np.concatenate(D), np.concatenate(S0), np.concatenate(E)
    rms = float(np.sqrt(np.mean(e ** 2)))
    print(f"\n  {SET} · клеток {e.size} · прожитое СКО |Δq| = {rms:.5f}")
    print(f"  σ_канала (паспорт): медиана {np.median(s0):.5f}")
    print(f"  расхождение с соседями: медиана {np.median(d):.5f}")
    ZTA = np.concatenate(ZT)
    print(f"
  ⊙ ПОТОЛОК: прожитое СКО по ДЕЦИЛЯМ расхождения с соседями (что вообще можно узнать)")
    for lo, hi, nm in ((3, 15, "3-15 м"), (15, 30, "15-30 м"), (30, 60, "30-60 м"), (3, 60, "ВСЁ")):
        bb = (ZTA >= lo) & (ZTA < hi)
        if bb.sum() < 2000:
            continue
        dd, ee = d[bb], e[bb]
        qs = np.percentile(dd, np.arange(0, 101, 10))
        r = []
        for j in range(10):
            m2 = (dd >= qs[j]) & (dd <= qs[j+1] if j == 9 else dd < qs[j+1])
            if m2.sum() > 100:
                r.append(np.sqrt(np.mean(ee[m2] ** 2)))
        if r:
            print(f"     {nm:<8} клеток {int(bb.sum()):>7} · СКО от {r[0]:.4f} до {r[-1]:.4f} "
                  f"· РАЗМАХ ×{r[-1]/max(r[0],1e-12):.1f}")
    for k in (1.0, 3.0):
        s = np.sqrt((d * k) ** 2 + s0 ** 2)
        tot = rms / max(float(np.median(s)), 1e-12)
        print(f"\n  ⊙ k = {k}:  медиана σ = {np.median(s):.5f} · СКО|e|/медиана σ = {tot:.2f}"
              f" · corr = {float(np.corrcoef(s, e)[0,1]):+.3f}")
        qs = np.percentile(s, [0, 20, 40, 60, 80, 100])
        line = "     корзины (σ → прожитое СКО): "
        for j in range(5):
            b = (s >= qs[j]) & (s <= qs[j + 1] if j == 4 else s < qs[j + 1])
            if b.sum() < 200:
                continue
            line += f"{np.median(s[b]):.4f}→{np.sqrt(np.mean(e[b]**2)):.4f}  "
        print(line)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
