"""КАКАЯ ОКРЕСТНОСТЬ — развёртка по радиусу, чтобы число было МЕРЕНЫМ, а не выбранным."""
from __future__ import annotations
import inspect as _insp, os, sys
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np
from scipy.ndimage import uniform_filter

SET, N = os.environ.get("RT_SET", "carla_truth"), int(os.environ.get("N", 40))
RADII = (3, 5, 7, 9, 13, 17, 25)

def _auc(score, pos):
    s, p = np.asarray(score, float), np.asarray(pos, bool)
    m = np.isfinite(s); s, p = s[m], p[m]
    if p.sum() < 20 or (~p).sum() < 20:
        return float("nan")
    r = np.argsort(np.argsort(s)) + 1.0
    n1 = p.sum()
    return float((r[p].sum() - n1 * (n1 + 1) / 2.0) / (n1 * (~p).sum()))

def main() -> int:
    from utils.determinism import pin
    from api.runtime import Runtime
    from utils.recording import Recording
    import process.video as _V
    pin()
    rec = Recording(SET, n=N); rt = Runtime(auto_load=False)
    acc = set(_insp.signature(rt.feed_video_frame).parameters)
    C = {r: [] for r in RADII}; C["sd9"] = []; E = []; ZT = []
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
        m = (off & np.isfinite(zt) & (zt > 2.0) & (zt < 60.0) & np.isfinite(zh) & (zh > 0)
             & np.isfinite(e) & np.isfinite(q))
        if m.sum() < 200:
            continue
        qn = np.where(np.isfinite(q), q, 0.0); ok = np.isfinite(q).astype(float)
        for r in RADII:
            mu = uniform_filter(qn, r) / np.maximum(uniform_filter(ok, r), 1e-9)
            C[r].append(np.abs(q - mu)[m])
        mu9 = uniform_filter(qn, 9) / np.maximum(uniform_filter(ok, 9), 1e-9)
        C["sd9"].append(np.sqrt(np.maximum(
            uniform_filter(qn ** 2, 9) / np.maximum(uniform_filter(ok, 9), 1e-9) - mu9 ** 2, 0))[m])
        E.append(e[m]); ZT.append(zt[m])
    e = np.concatenate(E); tail = e > np.percentile(e, 75)
    print(f"\n  {SET} · ВНЕ ПОЛА · клеток {e.size}")
    print(f"  {'окрестность':<20}{'corr':>9}{'AUC':>9}")
    for k in list(RADII) + ["sd9"]:
        v = np.concatenate(C[k]); mm = np.isfinite(v)
        nm = f"|q − <q>| {k}x{k}" if k != "sd9" else "местное СКО 9x9"
        print(f"  {nm:<20}{float(np.corrcoef(v[mm], e[mm])[0,1]):>+9.3f}{_auc(v[mm], tail[mm]):>9.3f}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
