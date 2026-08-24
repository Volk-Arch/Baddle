"""ВТОРАЯ ПАНЕЛЬ: чем именно знает НЕВЯЗКА — приором КУСКА, простой ШЕРОХОВАТОСТЬЮ или ПЕРЕНОСОМ.

⊘ ПРЕ-РЕГИСТРАЦИЯ: если местная шероховатость `|q − сглаженное q|` бьёт приор куска, значит куски
не нужны и σ есть местная негладкость. Если приор куска бьёт — работает ПРЕДСКАЗАНИЕ, а не фильтр.
Если временная невязка (перенос прошлого) бьёт обоих — σ рождается в самом законе поля.
"""
from __future__ import annotations
import inspect as _insp, os, sys
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np
from scipy.ndimage import uniform_filter, median_filter

SET, N = os.environ.get("RT_SET", "carla_truth"), int(os.environ.get("N", 40))
Z_LO, Z_HI = 3.0, 40.0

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
    cols, E = {}, []
    prev_q, prev_th = None, None
    for i in range(rec.n):
        thick = (i % 3 == 0)
        fk = rec.feed_kwargs(i)
        kw = dict(depth_law=fk.get("law"), skip_recall=True, dt=0.06, thin=not thick)
        if thick and fk.get("frame_right") is not None:
            kw["frame_right"] = fk["frame_right"]
        rt.feed_video_frame(rec.frame(i), **{k: v for k, v in kw.items() if k in acc})
        vs = getattr(rt, "_video_stream", None); sc = getattr(vs, "_scene", None)
        if sc is None or sc.z is None:
            continue
        q = np.asarray(sc.q, float)
        th = (np.asarray(sc.th_y, float).copy(), np.asarray(sc.th_x, float).copy())
        law = fk.get("law") or {}; eh = float(law.get("eye_h", 1.5))
        if i >= 8:
            zt = _V._sample_angles(np.asarray(rec.metres(i), float), law, sc.th_y, sc.th_x)
            th_y = np.asarray(sc.th_y, float)
            if th_y.ndim == 1:
                th_y = th_y[:, None] * np.ones((1, q.shape[1]))
            with np.errstate(divide="ignore", invalid="ignore"):
                zf = eh / np.maximum(np.tan(np.maximum(th_y, 1e-6)), 1e-6)
            off_floor = ~(np.isfinite(zf) & (np.abs(zt - zf) < 0.15 * zf))
            zh = np.asarray(sc.z, float) * eh
            e = np.abs(1.0 / zh - 1.0 / zt) * eh
            m = (off_floor & np.isfinite(zt) & (zt > Z_LO) & (zt < Z_HI)
                 & np.isfinite(zh) & (zh > 0) & np.isfinite(e))
            if m.sum() >= 200:
                qn = np.where(np.isfinite(q), q, 0.0); ok = np.isfinite(q).astype(float)
                sm5 = uniform_filter(qn, 5) / np.maximum(uniform_filter(ok, 5), 1e-9)
                sm9 = uniform_filter(qn, 9) / np.maximum(uniform_filter(ok, 9), 1e-9)
                med5 = median_filter(qn, 5)
                cand = {
                    "|q − приор КУСКА|": (None if getattr(sc, "q_model", None) is None
                                          else np.abs(q - np.asarray(sc.q_model, float))),
                    "|q − среднее 5×5|": np.abs(q - sm5),
                    "|q − среднее 9×9|": np.abs(q - sm9),
                    "|q − медиана 5×5|": np.abs(q - med5),
                    "местное СКО 5×5": np.sqrt(np.maximum(
                        uniform_filter(qn ** 2, 5) / np.maximum(uniform_filter(ok, 5), 1e-9) - sm5 ** 2, 0)),
                    "|q − ПРОШЛОЕ (перенос)|": (
                        None if prev_q is None or np.shape(prev_q) != np.shape(q)
                        or not (np.array_equal(prev_th[0], th[0]) and np.array_equal(prev_th[1], th[1]))
                        else np.abs(q - prev_q)),
                }
                for k, v in cand.items():
                    if v is None or np.shape(v) != np.shape(zh):
                        cols.setdefault(k, []).append(np.full(int(m.sum()), np.nan))
                        continue
                    cols.setdefault(k, []).append(np.asarray(v, float)[m])
                E.append(e[m])
                for k in list(cols):
                    if len(cols[k]) != len(E):
                        cols[k].append(np.full(int(m.sum()), np.nan))
        prev_q, prev_th = q.copy(), th
    if not E:
        print("  ⊘ не набралось"); return 1
    e = np.concatenate(E); tail = e > np.percentile(e, 75)
    print(f"\n  {SET} · клеток {e.size} · ВНЕ ПОЛА · хвост = верхняя четверть |Δq|")
    print(f"\n  {'кандидат':<30}{'corr':>9}{'AUC':>9}{'охват':>9}")
    rows = []
    for k, v in cols.items():
        v = np.concatenate(v); mm = np.isfinite(v) & np.isfinite(e)
        if mm.sum() < 500:
            print(f"  {k:<30} ⊘ охват {mm.sum()}"); continue
        rows.append((_auc(v[mm], tail[mm]), k, float(np.corrcoef(v[mm], e[mm])[0, 1]),
                     100.0 * mm.sum() / e.size))
    for a, k, c, cov in sorted(rows, reverse=True):
        print(f"  {k:<30}{c:>+9.3f}{a:>9.3f}{cov:>8.0f}%")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
