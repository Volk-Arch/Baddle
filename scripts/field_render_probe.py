"""field_render_probe — ЧТО ВИДИТ ПРОЕКТ: стоячее поле `InnerEye.V` нарисовано обратно в картинку.

Поле держит 22 кольца × 25 спиц × 8 ориентаций комплексных мод (Игорь 09-12: «реконструкция того, что видит проект
на основе inner_eye»). Мода клетки есть отклик её габора (`Eye._gather`: `resp = patch @ ker.T`), и обратный ход — тот
же оператор, сопряжённый: `patch ≈ Re Σ_o conj(ker_o) · v_o`, положенный в центр клетки на её же октаве; поправка
несущей на дробный центр берётся с обратным знаком. Никакого второго кода: центры, σ и октавы клеток спрашиваются у
`Eye._grid`, ядра — у `Eye._kernels`, как при взгляде.

Четыре панели на кадр, слева направо:
    КАДР      серый кадр острой камеры (что дала запись)
    ГЛАЗ      синтез `Sight.z` прямого взгляда этого шага — что глаз ИЗМЕРИЛ (после делительной нормировки: контраст
              выпал, остался узор; фовея резкая, периферия грубая — это и есть сетчатка: 22 кольца на 75°)
    ЖДАЛО     синтез ПРЕДСКАЗАНИЯ `P = transport(V_prev, rot, delta)` — что поле ждало увидеть ДО этого взгляда
              (само `V` после шага равно взгляду по построению там, где глаз видел: `A = P + mu·E`)
    НЕОБЪЯСН. `mu` шага по клеткам: где перенос не объяснил мир (1 — предсказание бесполезно)
    ⊕ на ЖДАЛО — крест оси головы и кружки меток осмотра (`acts`, торможение возврата).

Файлы: `media/field_render/<set>/f%05d.png` (media вне git). Смотреть глазами; числа ниже — сторожа, не вердикт.

⚠ ПРЕ-РЕГИСТРАЦИЯ (09-12, вторая редакция — первая судила не то, см. ниже):
  ⓐ рисовальщик честен: ГЛАЗ СМОТРИТ НА СВОЙ СИНТЕЗ — `eye.look(synth(z))` отдаёт `z'`, и комплексная корреляция
     `|Σ z'·z̄| / (|z|·|z'|)` по клеткам, которые видели оба, — медиана ≥ 0.5. Синтез есть сопряжённый оператор;
     повторный анализ его и проверяет, а не чужая мера;
  ⓑ поле держит мир: corr(ЖДАЛО, ГЛАЗ) — медиана ≥ 0.3, и на кадрах-событиях (`_world_event`) ниже, чем на прочих.
     Предсказание, не похожее на взгляд, мир не держит.
  ⊗ Первая редакция: ⓐ сравнивала |синтез| с |∇кадра| — 0.11 при явном сходстве глазом (нормировка стирает контраст,
     октавы — фактуру: прибор врал); ⓑ сравнивала поле ПОСЛЕ шага с глазом — 0.988 на всех кадрах и на событиях
     тоже, потому что `V ← P + mu·E` там, где глаз видел, есть сам взгляд. Оба числа были о приборе, не о поле.

usage: RT_SET=carla_live20 [N_FRAMES=600] [FR_EVERY=25] PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/field_render_probe.py
"""
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
os.environ.setdefault("RT_SET", "carla_live20")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()
from adapters.eye import _grey, paint as synth, blobs, smooth_box as _box, half_res as _half, to_grey8 as _grey8  # noqa: E402
from utils.recording import open_set  # noqa: E402


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = a.ravel().astype(np.float64) - float(a.mean())
    b = b.ravel().astype(np.float64) - float(b.mean())
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 1e-12 else 0.0


def main() -> int:
    from PIL import Image, ImageDraw
    rec = open_set()
    if rec is None:
        print(f"  [SKIP] no recording media/{os.environ['RT_SET']}")
        return 1
    n = min(rec.n, int(os.environ.get("N_FRAMES", 600)))
    every = max(1, int(os.environ.get("FR_EVERY", 25)))
    out_dir = os.path.join(_ROOT, "media", "field_render", rec.name)
    os.makedirs(out_dir, exist_ok=True)
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt._parvo_owns_scan = True
    fov = float(rec.law["fov_deg"])
    print(f"{rec.name}: {n} of {rec.n} frames · every {every} → {out_dir}", flush=True)
    t0 = time.time()
    rows: list = []
    V_prev = None
    for i in range(n):
        fk = rec.feed_kwargs(i)
        vs = getattr(rt, "_video_stream", None)
        if vs is not None:
            rec.drive(vs.body, i)
        frame = rec.frame(i)
        ie = rt._inner_field()
        V_prev = ie.V.copy()                                    # поле ДО этого взгляда — из него ждало
        rt.feed_video_frame(frame, frame_right=fk.get("frame_right"), depth_law=fk.get("law"),
                            dt=rec.dt, parvo=True)
        if i % every:
            continue
        sight = ie._s0
        if sight is None or ie._mu0 is None or ie.n < 2:
            continue
        eye = ie.eye
        g = _grey(frame)
        shape = g.shape
        gaze = ie._g0
        z = np.asarray(sight.z)
        P = ie._transport(V_prev, ie._rot, ie._d0)              # то же предсказание, что стояло в `step`
        eye_img = synth(eye, z, shape, fov, gaze)
        exp_img = synth(eye, P, shape, fov, gaze)
        mu_img = blobs(eye, ie._mu0, shape, fov, gaze)
        # ⓐ глаз смотрит на свой синтез: комплексная корреляция мод там, где видели оба
        again = eye.look(eye_img, gaze=gaze, fov_deg=fov)
        both = np.asarray(sight.seen, dtype=bool) & np.asarray(again.seen, dtype=bool)
        z2 = np.asarray(again.z)
        num = abs(complex((z2[both] * np.conj(z[both])).sum()))
        den = float(np.sqrt((np.abs(z[both]) ** 2).sum() * (np.abs(z2[both]) ** 2).sum()))
        c_ren = num / den if den > 1e-12 else 0.0
        c_fld = _corr(_half(exp_img), _half(eye_img))
        w = rt._inner_world or {}
        rows.append((i, c_ren, c_fld, float(w.get("explained", float("nan"))), bool(rt._world_event)))
        print(f"  f{i:05d}  ren {c_ren:.3f}  ждало~глаз {c_fld:+.3f}  explained {w.get('explained', float('nan')):.3f}"
              f"{'  EVENT' if rt._world_event else ''}  · {time.time() - t0:.0f} s", flush=True)
        # полоса из четырёх панелей, каждая вдвое меньше кадра; перед уменьшением — сглаживание (λ фовеи 4 px)
        pans = [_grey8(_half(g) / 255.0, signed=False), _grey8(_half(_box(eye_img, 1)), True),
                _grey8(_half(_box(exp_img, 1)), True), _grey8(_half(mu_img), False)]
        strip = Image.fromarray(np.concatenate(pans, axis=1))
        d = ImageDraw.Draw(strip)
        ph, pw = pans[0].shape
        f_px = float(sight.focal_px) * 0.5                      # фокус на половинной панели
        ox, oy = 2 * pw + pw * 0.5, ph * 0.5                    # панель ЖДАЛО
        d.line([(ox - 6, oy), (ox + 6, oy)], fill=255)
        d.line([(ox, oy - 6), (ox, oy + 6)], fill=255)
        for a in ie.acts:                                       # метки осмотра — направления головы, рад
            ax = ox + f_px * np.tan(float(a[0]) - float(gaze[0]))
            ay = oy - f_px * np.tan(float(a[1]) - float(gaze[1]))
            rr = 3 + 6 * float(a[2])
            d.ellipse([ax - rr, ay - rr, ax + rr, ay + rr], outline=255)
        for j, name in enumerate(("frame", "eye", "expected", "unexplained")):   # шрифт PIL без кириллицы
            d.text((j * pw + 4, 2), name, fill=255)
        strip.save(os.path.join(out_dir, f"f{i:05d}.png"))
    if not rows:
        print("  [SKIP] nothing rendered")
        return 1
    ren = np.array([r[1] for r in rows])
    fld = np.array([r[2] for r in rows])
    ev = np.array([r[4] for r in rows])
    med_ren, med_fld = float(np.median(ren)), float(np.median(fld))
    ev_fld = float(np.median(fld[ev])) if ev.any() else float("nan")
    rest_fld = float(np.median(fld[~ev])) if (~ev).any() else float("nan")
    print("=" * 96)
    ok_a = med_ren >= 0.5
    ok_b = med_fld >= 0.3 and (not ev.any() or ev_fld < rest_fld)
    print(f"ⓐ рисовальщик честен: медиана corr(z, глаз на синтезе) = {med_ren:.3f}  (бар ≥ 0.5)  {'PASS' if ok_a else 'FAIL'}")
    print(f"ⓑ поле держит мир: медиана corr(ждало, глаз) = {med_fld:.3f}  (бар ≥ 0.3), события {ev_fld:.3f} "
          f"против прочих {rest_fld:.3f}  {'PASS' if ok_b else 'FAIL'}")
    print(f"   кадров нарисовано {len(rows)} · {out_dir}")
    print("=" * 96)
    return 0 if (ok_a and ok_b) else 1


if __name__ == "__main__":
    sys.exit(main())
