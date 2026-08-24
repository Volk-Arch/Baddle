"""СКОЛЬКО В ПРОЖИТОЙ ОШИБКЕ КАНАЛА — СМЕЩЕНИЯ, А СКОЛЬКО РАЗБРОСА.

⊘ ЗАЧЕМ. σ обязана быть СТАНДАРТНЫМ ОТКЛОНЕНИЕМ. Если |Δq| в основном СМЕЩЕНИЕ, то никакая σ его
не предскажет по построению, и «калибровать σ» бессмысленно, пока смещение живо.
⊘ ПРЕ-РЕГИСТРАЦИЯ: доля смещения в СКО > 50% ⇒ порядок лестницы §13 обязан смениться.
"""
from __future__ import annotations
import inspect as _insp, os, sys
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np

SET, N = os.environ.get("RT_SET", "carla_truth"), int(os.environ.get("N", 40))

def main() -> int:
    from utils.determinism import pin
    from api.runtime import Runtime
    from utils.recording import Recording
    import process.video as _V
    pin()
    rec = Recording(SET, n=N); rt = Runtime(auto_load=False)
    acc = set(_insp.signature(rt.feed_video_frame).parameters)
    Q, QT, ZT, FL = [], [], [], []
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
        zt = _V._sample_angles(np.asarray(rec.metres(i), float), law, sc.th_y, sc.th_x)
        th_y = np.asarray(sc.th_y, float)
        q = np.asarray(sc.q, float)
        if th_y.ndim == 1:
            th_y = th_y[:, None] * np.ones((1, q.shape[1]))
        with np.errstate(divide="ignore", invalid="ignore"):
            zf = eh / np.maximum(np.tan(np.maximum(th_y, 1e-6)), 1e-6)
        floor = np.isfinite(zf) & (np.abs(zt - zf) < 0.15 * zf)
        zh = np.asarray(sc.z, float) * eh
        m = np.isfinite(zt) & (zt > 2.0) & (zt < 60.0) & np.isfinite(zh) & (zh > 0)
        Q.append((eh / zh)[m]); QT.append((eh / zt)[m]); ZT.append(zt[m]); FL.append(floor[m])
    q, qt, zt, fl = (np.concatenate(x) for x in (Q, QT, ZT, FL))
    print(f"\n  {SET} · клеток {q.size} (пол {100*fl.mean():.0f}%) · величина q = h/Z")
    for name, sel in (("ВНЕ ПОЛА", ~fl), ("ПОЛ", fl)):
        print(f"\n  -- {name} --")
        print(f"  {'полоса, м':<12}{'клеток':>9}{'СМЕЩЕНИЕ':>11}{'РАЗБРОС':>10}{'СКО':>10}"
              f"{'доля смещ':>11}{'завышение Z':>13}")
        for lo, hi in ((3, 8), (8, 15), (15, 30), (30, 60), (3, 60)):
            b = sel & (zt >= lo) & (zt < hi)
            if b.sum() < 300:
                continue
            d = q[b] - qt[b]
            bias, sd = float(np.mean(d)), float(np.std(d))
            rms = float(np.sqrt(np.mean(d ** 2)))
            over = float(np.median(qt[b] / np.maximum(q[b], 1e-9)) - 1.0)   # МЕДИАННОЕ отношение
            print(f"  {f'{lo}-{hi}':<12}{int(b.sum()):>9}{bias:>+11.5f}{sd:>10.5f}{rms:>10.5f}"
                  f"{(bias**2/max(rms**2,1e-18)):>10.0%}{over:>+12.1%}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
