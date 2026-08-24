"""ЛЕСТНИЦА МАСШТАБОВ: видна ли ОБЩАЯ ошибка окрестности как расхождение с БОЛЬШЕЙ окрестностью.

⊘ ПРЕ-РЕГИСТРАЦИЯ: невязка с окрестностью видит только НЕЗАВИСИМУЮ часть ошибки; общая часть
окрестности ей невидима по построению. Если общая часть видна следующим масштабом, шкала
поправится БЕЗ подобранного числа. Мера — отношение прожитого СКО к объявленной σ в НИЖНЕЙ корзине
(сейчас 3.24 при 1.20 в верхней).
"""
from __future__ import annotations
import inspect as _insp, math, os, sys
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np
from process.retina_ops import _box_sum

SET, N = os.environ.get("RT_SET", "carla_truth"), int(os.environ.get("N", 40))
K = math.sqrt(math.pi / 2.0)

def mean_at(q, ok, n):
    return _box_sum(np.where(ok, q, 0.0), n) / np.maximum(_box_sum(ok.astype(float), n), 1.0)

def main() -> int:
    from utils.determinism import pin
    from api.runtime import Runtime
    from utils.recording import Recording
    import process.video as _V
    pin()
    rec = Recording(SET, n=N); rt = Runtime(auto_load=False)
    acc = set(_insp.signature(rt.feed_video_frame).parameters)
    VAR = {}; E = []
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
        q = np.asarray(sc.q, float); ok = np.isfinite(q)
        zt = _V._sample_angles(np.asarray(rec.metres(i), float), law, sc.th_y, sc.th_x)
        th_y = np.asarray(sc.th_y, float)
        if th_y.ndim == 1:
            th_y = th_y[:, None] * np.ones((1, q.shape[1]))
        with np.errstate(divide="ignore", invalid="ignore"):
            zf = eh / np.maximum(np.tan(np.maximum(th_y, 1e-6)), 1e-6)
        off = ~(np.isfinite(zf) & (np.abs(zt - zf) < 0.15 * zf))
        zh = np.asarray(sc.z, float) * eh
        e = np.abs(1.0 / zh - 1.0 / zt) * eh
        m = (off & np.isfinite(zt) & (zt > 2.0) & (zt < 60.0) & np.isfinite(zh) & (zh > 0)
             & np.isfinite(e) & ok)
        if m.sum() < 200:
            continue
        mus = {n: mean_at(q, ok, n) for n in (17, 31, 51, 81, 151)}
        s1 = K * np.abs(q - mus[17])
        s2 = K * np.abs(mus[17] - mus[51])
        s3 = K * np.abs(mus[51] - mus[151])
        s0 = np.asarray(getattr(vs, "_depth_noise", None), float)
        s0 = s0 if np.shape(s0) == q.shape else np.full(q.shape, 0.00413)
        cand = {f"ОДНО окно {n}": np.sqrt((K*np.abs(q-mus[n]))**2 + s0**2)
                for n in (17, 31, 51, 81, 151)}
        cand["лестница 17⊕51"] = np.sqrt(s1**2 + s2**2 + s0**2)
        for k, v in cand.items():
            VAR.setdefault(k, []).append(v[m])
        E.append(e[m])
    e = np.concatenate(E)
    print(f"\n  {SET} · ВНЕ ПОЛА · клеток {e.size} · прожитое СКО {np.sqrt(np.mean(e**2)):.5f}")
    print(f"\n  {'кандидат':<18}{'corr':>8}{'мед σ':>9}{'СКО/σ':>8}   отношение по корзинам (низ→верх)")
    for k, v in VAR.items():
        v = np.concatenate(v); mm = np.isfinite(v) & np.isfinite(e)
        qs = np.percentile(v[mm], [0, 20, 40, 60, 80, 100])
        rr = []
        for j in range(5):
            b = (v >= qs[j]) & ((v <= qs[j+1]) if j == 4 else (v < qs[j+1])) & mm
            if b.sum() > 200:
                rr.append(np.sqrt(np.mean(e[b]**2)) / max(np.median(v[b]), 1e-12))
        print(f"  {k:<18}{float(np.corrcoef(v[mm], e[mm])[0,1]):>+8.3f}{np.median(v[mm]):>9.5f}"
              f"{np.sqrt(np.mean(e[mm]**2))/max(np.median(v[mm]),1e-12):>8.2f}   "
              + " ".join(f"{x:.2f}" for x in rr))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
