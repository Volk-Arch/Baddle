"""contour_bind_probe — ЕСТЬ ЛИ У ЭТОГО ГЛАЗА СУБСТРАТ ДЛЯ КОЛЛИНЕАРНОГО ОБЛЕГЧЕНИЯ.

⚠⚠ ЭТА ПРОБА ЕСТЬ ИСПРАВЛЕНИЕ МОЕЙ ОШИБКИ. Облегчение (association field, Field–Hayes–Hess) было
построено и объявлено отвергнутым по замеру на вопросе **«различить две вещи»** — а там смазывание
отклика клетки откликами соседей есть ЧИСТАЯ ЦЕНА по построению. Его собственный вопрос другой:
**контур не детектируется, он РЕЗОНИРУЕТ** — куски одного контура обязаны сложиться в гребень, а
такие же куски шума погасить друг друга. Здесь задан он.

⭐⭐⭐⭐⭐ И ОТВЕТ ВЫШЕЛ СТРУКТУРНЫМ, А НЕ ПРО ИДЕЮ: **у этого глаза облегчению НЕ С КЕМ СВЯЗЫВАТЬСЯ.**
Сетчатка — 16 колец × 16 спиц, 256 клеток на ВСЁ поле 90°, и в собственной длине волны клетки
(λ = 2σ, единственная длина, которой она владеет) лежит:

    кольцо  0   λ 0.45°   ближайшая 0.02°   соседей в λ  47   ← но это ОДНО И ТО ЖЕ поле, зажатое
    кольцо  3   λ 0.45°   ближайшая 0.24°   соседей в λ  13     в `_SIGMA_MIN`; `indep` их уже и
    кольцо  6   λ 0.76°   ближайшая 0.63°   соседей в λ   1     обесценивает как НЕ независимые
    кольцо  9   λ 2.04°   ближайшая 1.61°   соседей в λ   1   ← там, где живёт структура, сосед ОДИН
    кольцо 12   λ 5.47°   ближайшая 4.12°   соседей в λ   1
    кольцо 15   λ 17.66°  ближайшая 10.55°  соседей в λ   5

Три четверти веса строки ядра ложатся ДАЛЬШЕ собственной длины волны — то есть это уже не
облегчение вдоль линии, а дальнобойное размытие. У Филда–Хейза–Хесса механизм живёт в V1, где
клеток порядка миллиона и у каждой сотни соседей на её же линии; здесь их 256 на всё поле.
⇒ **Отвергнут не механизм, а его применимость к ЭТОЙ сетчатке.** Что изменит вердикт — не правка
ядра, а более плотная сетчатка, то есть ДРУГОЙ глаз; и тогда пробу гнать заново.
⊙ Замер на своём вопросе это подтверждает: доля клеток, поднявшихся от согласованности штрихов,
**0.0154 ±0.031 и БЕЗ облегчения, и С НИМ — тождественно**. Оно не портит и не помогает: ему нечего
складывать.
"""
from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from adapters.eye import ORIENTS, Eye                                     # noqa: E402

W, H, FOV = 1024, 576, 90.0
FOCAL = (W * 0.5) / np.tan(np.radians(FOV) * 0.5)


def _assoc(eye: Eye, shape, fov_deg: float, gaze):
    """ЯДРО СВЯЗЫВАНИЯ — одна линейная проекция, ни одного свободного числа.

        K(i→j) = exp(−|x_j − x_i|² / 2s_i²) · cos²(∠(x_j − x_i) − θ_o),   та же ориентация

    дальность связи `s_i` — СОБСТВЕННАЯ длина волны клетки (λ = 2σ), единственная длина, которой
    клетка владеет; строка нормирована своей суммой, поэтому облегчение стои́т ровно столько же,
    сколько собственный отклик (`z + K̂z`); торможения поперёк нет отдельной строкой — оно уже
    стои́т делительной нормировкой глаза."""
    _, _, sigma, _, ecc, _, foc, _ = eye._grid(shape, fov_deg, gaze)
    ca, sa = np.cos(eye._alpha), np.sin(eye._alpha)
    px = (ecc[:, None] * ca[None, :]).ravel()
    py = (ecc[:, None] * sa[None, :]).ravel()
    srad = np.repeat(2.0 * sigma / max(foc, 1e-9), eye.spokes)
    dx, dy = px[None, :] - px[:, None], py[None, :] - py[:, None]
    near = np.exp(-(dx * dx + dy * dy) / (2.0 * srad[:, None] ** 2))
    np.fill_diagonal(near, 0.0)
    ang = np.arctan2(dy, dx)
    ker = np.empty((ORIENTS, px.size, px.size), dtype=np.float32)
    for o, th in enumerate(eye._theta):
        k = near * (np.cos(ang - th) ** 2)
        ker[o] = (k / np.maximum(k.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)
    return ker


def stimulus(eye: Eye, seed: int, flank: str, ecc_deg: float = 10.0, n: int = 7):
    """ПОЛАТ–САГИ В ЕДИНИЦАХ САМОЙ КЛЕТКИ: цель одна и та же, меняются только соседи.

    ⚠⚠ ТРИ РЕДАКЦИИ ЭТОЙ ПРОБЫ СПРАШИВАЛИ НЕ ТО, И КАЖДАЯ ВЫДАЛА СЕБЯ ЧИСЛОМ.
    ① Дуга слева против россыпи справа — сравнение ЭКСЦЕНТРИСИТЕТОВ, а не согласованности (обе
      колонки ниже 0.5). ② Энергия читалась как Σ|z| ПО ВСЕМ ОРИЕНТАЦИЯМ — мешанина зажигает
      больше каналов, чем линия. ③ Фланкеры ставились в ПИКСЕЛЯХ (46 px) — а у этой сетчатки клетка
      сама есть масштаб: на 4° от фовеи это девять её длин волн, и соседи просто не существовали
      друг для друга (все три условия дали ОДНО число до четвёртого знака).
    ⇒ Здесь всё меряется ЕЮ САМОЙ: цель садится в клетку на `ecc_deg`, штрих длиной с её λ, соседи
    на 2λ вдоль ориентации цели. Тогда «сосед на своей линии» значит то, что значит."""
    rng = np.random.default_rng(seed)
    _, _, sigma, _, ecc, _, foc, _ = eye._grid((H, W), FOV, (0.0, 0.0))
    r = int(np.argmin(np.abs(np.degrees(ecc) - ecc_deg)))
    lam = 2.0 * float(sigma[r])                            # λ клетки В ПИКСЕЛЯХ источника
    dash = max(4.0, lam)
    gap = 2.0 * lam
    th = float(rng.uniform(0, np.pi))
    px = W * 0.5 + foc * np.tan(float(ecc[r]))             # цель — на своём эксцентриситете
    py = H * 0.5
    img = Image.fromarray((rng.random((H, W)) * 30.0 + 110.0).astype(np.uint8), "L")
    d = ImageDraw.Draw(img)

    def stroke(x, y, a):
        ux, uy = np.cos(a), np.sin(a)
        d.line([(x - ux * dash / 2, y - uy * dash / 2), (x + ux * dash / 2, y + uy * dash / 2)],
               fill=25, width=max(2, int(round(dash / 6))))
    stroke(px, py, th)
    if flank != "нет":
        ux, uy = np.cos(th), np.sin(th)
        for m in range(1, n // 2 + 1):
            for sgn in (-1, 1):
                stroke(px + sgn * m * gap * ux, py + sgn * m * gap * uy,
                       th if flank == "коллинеарные" else float(rng.uniform(0, np.pi)))
    return np.repeat(np.asarray(img, dtype=np.uint8)[:, :, None], 3, axis=2), (px, py), th


def _target(eye: Eye, a, pt, th, fac: bool) -> float:
    """Отклик КАНАЛА, СМОТРЯЩЕГО НА ЦЕЛЬ, в клетке, куда цель попала."""
    fr = eye.frames(a)
    cx, cy, sigma, oct_i, ecc, indep, foc, edge = eye._grid(fr.shape, FOV, (0.0, 0.0))
    zl, _ = eye._gather(fr.grey, cx, cy, sigma, oct_i)
    if fac:
        ker = _assoc(eye, fr.shape, FOV, (0.0, 0.0))
        flat = zl.reshape(-1, zl.shape[2])
        out = np.empty_like(flat)
        for o in range(zl.shape[2]):
            out[:, o] = ker[o] @ flat[:, o]
        zl = (zl + out.reshape(zl.shape)).astype(np.complex64)
    z = eye._decorrelate(zl) * indep[:, None, None]
    d2 = (cx - pt[0]) ** 2 + (cy - pt[1]) ** 2
    r, sp = np.unravel_index(int(np.argmin(d2)), d2.shape)
    o = int(np.argmin(np.abs(((eye._theta - th + np.pi / 2) % np.pi) - np.pi / 2)))
    return float(np.abs(z[r, sp, o]))


def run(seeds: int = 8) -> dict:
    eye = Eye()
    out: dict = {}
    for fac in (False, True):
        for flank in ("нет", "случайные", "коллинеарные"):
            v = []
            for s in range(seeds):
                a, pt, th = stimulus(eye, 2000 + s, flank)
                v.append(_target(eye, a, pt, th, fac))
            out[(fac, flank)] = (float(np.mean(v)), float(np.std(v)))
    return out


def main():
    r = run()
    print("=" * 78)
    print("ПОЛАТ–САГИ — одна и та же ЦЕЛЬ, меняются только соседи (8 сидов)")
    print("  отклик КАНАЛА, СМОТРЯЩЕГО НА ЦЕЛЬ")
    print(f"  {'соседи':<16}{'клетка КАК ЕСТЬ':>22}{'С ОБЛЕГЧЕНИЕМ':>22}")
    for flank in ("нет", "случайные", "коллинеарные"):
        a, sa = r[(False, flank)]
        b, sb = r[(True, flank)]
        print(f"  {flank:<16}{a:>14.4f} ±{sa:.3f}{b:>14.4f} ±{sb:.3f}")
    def lift(fac):
        return r[(fac, "коллинеарные")][0] / max(r[(fac, "случайные")][0], 1e-12)
    print("-" * 78)
    print(f"  ПОДЪЁМ от коллинеарности (коллинеарные / случайные):"
          f"  без облегчения {lift(False):.3f} · с облегчением {lift(True):.3f}")
    ok = lift(True) > lift(False) + 0.02
    print("ВЕРДИКТ:", "PASS — облегчение поднимает цель, окружённую своей линией"
          if ok else "FAIL — коллинеарность не поднимает цель сверх того, что даёт сама клетка")
    print("=" * 78)


if __name__ == "__main__":
    main()
