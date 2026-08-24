"""sigma_scale_probe — СОВПАДАЕТ ЛИ ОБЪЯВЛЕННАЯ σ С ПРОЖИТОЙ ОШИБКОЙ, или честен только ПОРЯДОК.

⊗⊗⊗⊗ ЗАЧЕМ, И ЧЕМ ЭТО ОТЛИЧАЕТСЯ ОТ `honesty_probe`. Тот спрашивает, знает ли величина, ГДЕ она врёт,
и отвечает AUC — то есть про ПОРЯДОК: ранжирует ли притязание клетки по их ошибке. На тракте он даёт
0.78-0.83, порядок честен. Но `1/σ²` складывает НЕ ПОРЯДКИ, А ЧИСЛА: если σ ранжирует верно, а по
величине занижена вдвое, всякий вес в доме перекошен вдвое, и AUC этого не увидит НИКОГДА.

⊙ Мерено 08-25 сбоку (`cue_correlation_probe`): у САМОДЕЛЬНОГО оценщика на сетке прожитая медиана
|e| была 4.0σ, а полосное смещение до 25.7σ. Тот оценщик — не тракт, и вопрос остался открытым
ровно про тракт. Здесь он и задаётся.

## Как

Диаграмма надёжности: разложить клетки по ОБЪЯВЛЕННОЙ σ и в каждой корзине сравнить с ПРОЖИТОЙ
ошибкой против истины мира. Калибровано — прожитое СКО в корзине равно её σ, отношение 1.0 по всем.

    отношение > 1   σ ЗАНИЖЕНА (величина переуверена — вес в сшивке завышен)
    отношение < 1   σ завышена (недоверие своему же честному свидетелю)

⚠ Пол вырезан геометрией: на нём отвечает ПЛОСКОСТЬ, а не канал, и дорожный прибор награждает
молчание стерео. Судится то же, что судит `channel_truth` — канал ВНЕ пола.

    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/sigma_scale_probe.py
"""
from __future__ import annotations

import inspect as _insp
import os
import sys

sys.path.insert(0, r"C:\git\Baddle")

import numpy as np  # noqa: E402

SET = os.environ.get("RT_SET", "carla_truth")
N = int(os.environ.get("N", 40))
Z_LO, Z_HI = 3.0, 40.0


def main() -> int:
    from utils.determinism import pin
    from api.runtime import Runtime
    from utils.recording import Recording
    import process.video as _V

    pin()
    rec = Recording(SET, n=N)
    rt = Runtime(auto_load=False)
    acc = set(_insp.signature(rt.feed_video_frame).parameters)
    S, E, Z = [], [], []

    for i in range(rec.n):
        thick = (i % 3 == 0)
        fk = rec.feed_kwargs(i)
        kw = dict(depth_law=fk.get("law"), skip_recall=True, dt=0.06, thin=not thick)
        if thick and fk.get("frame_right") is not None:
            kw["frame_right"] = fk["frame_right"]
        rt.feed_video_frame(rec.frame(i), **{k: v for k, v in kw.items() if k in acc})
        if i < 8:
            continue
        vs = getattr(rt, "_video_stream", None)
        sc = getattr(vs, "_scene", None)
        if sc is None or sc.z is None:
            continue
        nz = getattr(sc, "_noise", None)
        if nz is None:
            continue
        law = fk.get("law") or {}
        eh = float(law.get("eye_h", 1.5))
        zt = _V._sample_angles(np.asarray(rec.metres(i), float), law, sc.th_y, sc.th_x)
        th_y = np.asarray(sc.th_y, float)
        if th_y.ndim == 1:
            th_y = th_y[:, None] * np.ones((1, np.asarray(sc.z).shape[1]))
        with np.errstate(divide="ignore", invalid="ignore"):
            zf = eh / np.maximum(np.tan(np.maximum(th_y, 1e-6)), 1e-6)
        off_floor = ~(np.isfinite(zf) & (np.abs(zt - zf) < 0.15 * zf))
        zh = np.asarray(sc.z, float) * eh          # ⊙ канал живёт в высотах глаза → в метры
        s = np.asarray(nz, float)
        m = (off_floor & np.isfinite(zt) & (zt > Z_LO) & (zt < Z_HI)
             & np.isfinite(zh) & (zh > 0) & np.isfinite(s) & (s > 0))
        if m.sum() < 200:
            continue
        # ⊙ ошибка и σ — в ОДНОЙ величине: обратной дальности `q`, которой канал и живёт
        S.append(s[m]); E.append(np.abs(1.0 / zh[m] - 1.0 / zt[m]) * eh); Z.append(zt[m])

    if not S:
        print("  ⊘ клеток не набралось (σ не публикуется?)"); return 1
    s, e = np.concatenate(S), np.concatenate(E)
    print(f"\n  {SET} · клеток {s.size} · величина: обратная дальность в высотах глаза")
    print(f"  объявленная σ: медиана {np.median(s):.5f} · [{np.percentile(s,5):.5f}, {np.percentile(s,95):.5f}]")
    print(f"  прожитая |e| : медиана {np.median(e):.5f}")
    print(f"\n  {'корзина по ОБЪЯВЛЕННОЙ σ':<28}{'клеток':>10}{'σ':>10}{'прожитая':>11}{'отношение':>11}")
    qs = np.percentile(s, [0, 20, 40, 60, 80, 100])
    for k in range(5):
        b = (s >= qs[k]) & (s < qs[k + 1] if k < 4 else s <= qs[k + 1])
        if b.sum() < 200:
            continue
        sd, ld = float(np.median(s[b])), float(np.sqrt(np.mean(e[b] ** 2)))
        print(f"  {f'{qs[k]:.4f}-{qs[k+1]:.4f}':<28}{int(b.sum()):>10}{sd:>10.5f}{ld:>11.5f}"
              f"{ld/max(sd,1e-12):>11.2f}")
    tot = float(np.sqrt(np.mean(e ** 2))) / max(float(np.median(s)), 1e-12)
    print(f"\n  ⭐ ЦЕЛИКОМ: прожитое СКО / объявленная медиана σ = **{tot:.2f}**")
    print("     1.0 = калибровано · > 1 = σ ЗАНИЖЕНА (переуверенность) · < 1 = завышена")
    # ⊙ и отдельно — растёт ли прожитое ВМЕСТЕ с объявленным (это и есть то, что видит AUC)
    print(f"  ⊙ порядок: corr(объявленная σ, |e|) = {float(np.corrcoef(s, e)[0,1]):+.3f}"
          f"   ← его `honesty_probe` и меряет; шкалу он не видит")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
