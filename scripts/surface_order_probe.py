# -*- coding: utf-8 -*-
"""⭐ КАКОГО ПОРЯДКА ОТНОШЕНИЕ «МЫ С ТОБОЙ ОДНА ПОВЕРХНОСТЬ»?  (08-20, пред-регистрировано)

Рамка Игоря: мир есть непрерывные поверхности произвольного поворота; вещь ЕСТЬ набор таких
поверхностей. Тогда «одна поверхность» есть отношение ПЕРВОГО порядка (мой наклон ПРЕДСКАЗЫВАЕТ
твою диспаритетность), а не НУЛЕВОГО (та же дальность), как у Марра·Поджио.

    A (нулевой)   |d_j − d_i|
    B (первый)    |d_j − (d_i + g_i·Δ)|,   g_i — локальный наклон диспаритета

Судья: AUC предсказания «i и j одного класса истины». ⚠ Бар задом наперёд: сломанный тест даёт ОБА ≈0.5.

ВЫВОД (см. `planning/roadmap.md`, узел «ОРГАН ПЛОСКОСТИ» §①bis): первый порядок выигрывает РОВНО на
земле (дорога 0.912 → 0.992) и проигрывает РОВНО на вещах (здания 0.973 → 0.909), потому что у вещи
граница есть СТУПЕНЬКА и нулевой порядок её уже берёт. ⇒ клетка берёт ТОТ ПОРЯДОК, ЗА КОТОРЫЙ РУЧАЕТСЯ.
"""
import numpy as np

SUB, F_PX, B_M = 4, 1024.0, 0.12
FRAMES = (0, 20, 40, 60, 80, 100)
SKY, FLOOR = 11, {1, 24, 25}          # road + roadline + ground = ODNA fizicheskaya ploskost
R = 2                                  # radius okna dlya gradienta (v kletkah po SUB px)

dep = np.load('media/carla_truth_2048/depths.npy', mmap_mode='r')
sem = np.load('media/carla_truth_2048/semantic.npy', mmap_mode='r')

def shift(a, dy, dx):
    o = np.full_like(a, np.nan)
    ys, yd = (slice(dy, None), slice(None, -dy or None)) if dy >= 0 else (slice(None, dy), slice(-dy, None))
    xs, xd = (slice(dx, None), slice(None, -dx or None)) if dx >= 0 else (slice(None, dx), slice(-dx, None))
    o[yd, xd] = a[ys, xs]
    return o

def grad(d):
    """LS-naklon lokalnoy ploskosti po oknu (2R+1)^2, nan-terpimo."""
    sw = np.zeros_like(d); syy = np.zeros_like(d); sxx = np.zeros_like(d)
    sy = np.zeros_like(d); sx = np.zeros_like(d)
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            v = shift(d, dy, dx); m = np.isfinite(v); vv = np.where(m, v, 0.0)
            sw += m; sy += vv * dy; sx += vv * dx; syy += m * dy * dy; sxx += m * dx * dx
    ok = sw >= (2 * R + 1) ** 2 * 0.6
    gy = np.where(ok & (syy > 0), sy / np.maximum(syy, 1e-9), np.nan)
    gx = np.where(ok & (sxx > 0), sx / np.maximum(sxx, 1e-9), np.nan)
    return gy, gx

def auc(score, same):
    """P(score_same < score_diff). Nizhe = "odna poverhnost"."""
    m = np.isfinite(score); score, same = score[m], same[m]
    n1, n0 = int(same.sum()), int((~same).sum())
    if n1 < 50 or n0 < 50: return float('nan'), n1, n0
    r = np.empty(score.size); r[np.argsort(-score, kind='stable')] = np.arange(1, score.size + 1)
    return float((r[same].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)), n1, n0

OFF = [(2, 0), (4, 0), (8, 0), (0, 4), (4, 4)]
for sigma in (0.0, 0.37):
    print("\n=== shum kanala sigma = %.2f px ===" % sigma)
    print("  %-9s %6s %6s %6s | %6s %6s %6s | %6s %6s" % ("offset", "A_all", "B_all", "gain", "A_pol", "B_pol", "gain", "A_np", "B_np"))
    rng = np.random.default_rng(7)
    for dy, dx in OFF:
        acc = {k: [] for k in ("A", "B", "same", "fl")}
        for f in FRAMES:
            Z = np.asarray(dep[f], np.float32)[::SUB, ::SUB]
            S = np.asarray(sem[f])[::SUB, ::SUB]
            good = (S != SKY) & (Z < 300.0) & (Z > 0.5)
            d = np.where(good, F_PX * B_M / np.maximum(Z, 1e-3), np.nan)
            if sigma > 0: d = d + rng.normal(0.0, sigma, d.shape)
            lab = np.where(np.isin(S, list(FLOOR)), 1, S.astype(np.int32) + 100)
            gy, gx = grad(d)
            dj, lj = shift(d, dy, dx), shift(lab.astype(np.float64), dy, dx)
            A = np.abs(dj - d)
            B = np.abs(dj - (d + gy * dy + gx * dx))
            ok = np.isfinite(A) & np.isfinite(B) & np.isfinite(lj) & good
            acc["A"].append(A[ok]); acc["B"].append(B[ok])
            acc["same"].append((lab[ok] == lj[ok]))
            acc["fl"].append(np.isin(S, list(FLOOR))[ok])
        A = np.concatenate(acc["A"]); B = np.concatenate(acc["B"])
        sm = np.concatenate(acc["same"]); fl = np.concatenate(acc["fl"])
        aA, _, _ = auc(A, sm); aB, n1, n0 = auc(B, sm)
        fA, _, _ = auc(A[fl], sm[fl]); fB, _, _ = auc(B[fl], sm[fl])
        pA, _, _ = auc(A[~fl], sm[~fl]); pB, _, _ = auc(B[~fl], sm[~fl])
        print("  dy=%d dx=%-4d %6.3f %6.3f %+6.3f | %6.3f %6.3f %+6.3f | %6.3f %6.3f   (par %d/%d)"
              % (dy, dx, aA, aB, aB - aA, fA, fB, fB - fA, pA, pB, n1, n0))
