"""СУДЬЯ ВНУТРЕННЕГО ГЛАЗА — копится ли образ фиксациями, и несёт ли адрес бит.

⚠ ПРЕ-РЕГИСТРАЦИЯ. Три вопроса, у каждого мера у САМОГО ПОЛЯ или честный соперник:

  ⓐ ПОКРЫТИЕ    доля клеток тела, в которые хоть одна фиксация написала. Одна фиксация острой
                камеры (90°) поле тела (150°) покрыть не может — если покрытие не растёт со
                сканом, образ не копится.
  ⓑ ОСТАТОК     доля измерения, которой поле ЕЩЁ НЕ ДЕРЖАЛО. Считается ПОРОЗНЬ:
                  · на СВЕЖЕЙ клетке он равен единице ТОЖДЕСТВЕННО (|held| = 0) — это проверка
                    самого прибора, а не результат;
                  · на ПОВТОРНОЙ и есть ответ: фиксация пришла туда, куда уже писали С ДРУГОГО
                    ВЗГЛЯДА, — много ли она находит нового?
  ⓒ СОПЕРНИК    тот же остаток против ПЕРЕМЕШАННОГО поля (клетки переставлены). Если «держит»
                есть просто похожесть любых двух кусков сцены, перемешивание её не убьёт.

⊗ ЗДЕСЬ СТОЯЛ ЧЕТВЁРТЫЙ ВОПРОС И ОН БЫЛ ПОСТАВЛЕН НЕВЕРНО: «согласие амплитуды поля с амплитудой
эталонного взгляда». Ответить он не может по построению — скан меряет направление ФОВЕЕЙ (σ мала),
эталон меряет то же направление ПЕРИФЕРИЕЙ (σ велика), а габоры разных масштабов отвечают на разные
пространственные частоты. Сравнивались две разные величины под одним именем.

БАР ЗАДОМ НАПЕРЁД: копится — покрытие РАСТЁТ, остаток на повторных МЕНЬШЕ, чем у перемешанного.

⊙ Взгляды берутся у САККАДНОГО ЛАНДШАФТА самого глаза (сильнейшие клетки ⊕ возвратное торможение),
а не назначаются сеткой: гейт обязан идти тем же путём, что живой тракт.

Запуск: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/inner_eye_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
os.environ.setdefault("BADDLE_VISION_DEVICE", "cpu")

import numpy as np                                                        # noqa: E402

from adapters.eye import Eye                                              # noqa: E402
from adapters.inner_eye import InnerEye                                   # noqa: E402
from utils.recording import Recording                                     # noqa: E402

N_FIX = 12
FRAMES = (120, 480, 840, 1200)


def scan_targets(sight, k: int):
    """ВЗГЛЯДЫ ИЗ САККАДНОГО ЛАНДШАФТА, с возвратным торможением по клеткам — не сетка."""
    sal = np.asarray(sight.salience, dtype=float).copy()
    sal[~np.asarray(sight.seen, dtype=bool)] = 0.0
    out = []
    for _ in range(k):
        if not np.any(sal > 0):
            break
        r, sp = np.unravel_index(int(np.argmax(sal)), sal.shape)
        out.append((int(r), int(sp)))
        rr = np.arange(sal.shape[0])[:, None]
        ss = np.arange(sal.shape[1])[None, :]
        dsp = np.abs(((ss - sp + sal.shape[1] // 2) % sal.shape[1]) - sal.shape[1] // 2)
        sal[(np.abs(rr - r) <= 2) & (dsp <= 2)] = 0.0        # возвратное торможение
    return out


def main():
    rec, eye = Recording("carla_full"), Eye()
    rng = np.random.default_rng(3)
    print(f"поле тела: {eye.rings}×{eye.spokes} = {eye.rings * eye.spokes} клеток, "
          f"полуполе {np.degrees(eye.ext):.1f}°   фиксаций в скане: {N_FIX}")
    print(f"запись: carla_full, кадры {FRAMES} — на каждом скан СТОЯЧИЙ (тело не едет)\n")

    cov, fresh_r, revis_r, shuf_r = [], [], [], []
    for fi in FRAMES:
        kw = rec.feed_kwargs(fi)
        fov = float(kw["law"]["fov_deg"])
        L = np.asarray(rec.frame(fi), dtype=np.uint8)
        R = np.asarray(kw["frame_right"], dtype=np.uint8)
        fr = eye.frames(L, R, fov_deg=fov)
        first = eye.look(fr, gaze=(0.0, 0.0))
        inner = InnerEye(eye)
        row = []
        for r, sp in scan_targets(first, N_FIX):
            # ⊙ ВЗГЛЯД В КЛЕТКУ ЕСТЬ ЕЁ СОБСТВЕННОЕ НАПРАВЛЕНИЕ, в радианах и без посредников.
            g = (float(first.ecc[r]) * np.cos(float(first.alpha[sp])),
                 float(first.ecc[r]) * np.sin(float(first.alpha[sp])))
            s = eye.look(fr, gaze=g)
            ring, spoke, inside, _o = inner._address(s.gaze)
            take = np.asarray(s.seen, dtype=bool) & inside
            if take.any():
                rr2, ss2 = ring[take], spoke[take]
                was = inner.n[rr2, ss2] > 0
                zz = np.asarray(s.z)[take]
                held = inner.V[rr2, ss2]
                mu = np.clip(np.abs(zz - held).sum(1)
                             / (np.abs(zz).sum(1) + np.abs(held).sum(1) + 1e-12), 0, 1)
                flat = inner.V.reshape(-1, inner.V.shape[2])
                perm = flat[rng.permutation(flat.shape[0])].reshape(inner.V.shape)[rr2, ss2]
                ms = np.clip(np.abs(zz - perm).sum(1)
                             / (np.abs(zz).sum(1) + np.abs(perm).sum(1) + 1e-12), 0, 1)
                if was.any():
                    revis_r.append(mu[was]); shuf_r.append(ms[was])
                if (~was).any():
                    fresh_r.append(mu[~was])
            inner.write(s)
            row.append(inner.coverage)
        cov.append(row)

    n = min(len(c) for c in cov)
    C = np.array([c[:n] for c in cov])
    F = np.concatenate(fresh_r); Rv = np.concatenate(revis_r); Sh = np.concatenate(shuf_r)
    print(f"{'фиксация':>9} {'ПОКРЫТИЕ':>10}")
    for k in range(n):
        print(f"{k + 1:>9d} {C[:, k].mean() * 100:>9.1f}%")
    print()
    print(f"ⓐ ПОКРЫТИЕ   {C[:, 0].mean() * 100:.1f}% → {C[:, -1].mean() * 100:.1f}%   "
          f"{'РАСТЁТ — образ копится' if C[:, -1].mean() > C[:, 0].mean() + 0.02 else '⊗ НЕ РАСТЁТ'}")
    print(f"ⓑ ОСТАТОК    свежие {F.mean():.4f} (n={F.size}) — проверка прибора, обязан быть 1.0000")
    print(f"             ПОВТОРНЫЕ {Rv.mean():.4f} (n={Rv.size})")
    print(f"ⓒ СОПЕРНИК   поле ПЕРЕМЕШАНО {Sh.mean():.4f}")
    d = Sh.mean() - Rv.mean()
    print(f"⇒ адрес несёт бит на {d:+.4f}   "
          f"{'ДЕРЖИТ' if d > 0.02 else '⊗ НЕ ДЕРЖИТ — адрес бита не несёт'}")


if __name__ == "__main__":
    main()
