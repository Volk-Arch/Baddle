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


def stimulus(seed: int, n: int = 26, dash: int = 26):
    """ОДНА ДУГА, ДВА КАДРА: штрихи стоя́т В ТЕХ ЖЕ МЕСТАХ, но во втором их углы СЛУЧАЙНЫ.

    ⚠⚠ ПЕРВАЯ РЕДАКЦИЯ СРАВНИВАЛА ДУГУ СЛЕВА С РОССЫПЬЮ СПРАВА — и это сравнивало не согласованность,
    а ЭКСЦЕНТРИСИТЕТ: у этого глаза масштаб клетки, её σ и её вес независимости заданы удалением от
    взгляда, поэтому две популяции в разных местах поля несравнимы по построению. Обе колонки вышли
    ниже 0.5, что и выдало сломанный прибор. Теперь меняется РОВНО ОДНА вещь — угол штриха, — а
    место, контраст, длина и число штрихов те же, и клетки для сравнения буквально одни и те же."""
    rng = np.random.default_rng(seed)
    base = (rng.random((H, W)) * 30.0 + 110.0).astype(np.uint8)
    cx0, cy0, R = W * 0.5, H * 0.5, 150.0
    pts = []
    for i in range(n):
        t = -1.1 + 2.2 * i / (n - 1)
        pts.append((cx0 + R * np.sin(t), cy0 - R * np.cos(t), t))

    def draw(coherent: bool):
        img = Image.fromarray(base.copy(), "L")
        d = ImageDraw.Draw(img)
        for k, (x, y, t) in enumerate(pts):
            a = t if coherent else float(rng2.uniform(0, np.pi))
            ux, uy = np.cos(a), np.sin(a)
            d.line([(x - ux * dash / 2, y - uy * dash / 2), (x + ux * dash / 2, y + uy * dash / 2)],
                   fill=25, width=3)
        return np.repeat(np.asarray(img, dtype=np.uint8)[:, :, None], 3, axis=2)
    rng2 = np.random.default_rng(seed + 7)
    return draw(True), draw(False), [(x, y) for x, y, _t in pts]


def _energy(eye: Eye, a, fac: bool):
    """Энергия клетки, с облегчением и без — всё прочее одно и то же."""
    fr = eye.frames(a)
    cx, cy, sigma, oct_i, ecc, indep, foc, edge = eye._grid(fr.shape, FOV, (0.0, 0.0))
    zl, _seen = eye._gather(fr.grey, cx, cy, sigma, oct_i)
    if fac:
        ker = _assoc(eye, fr.shape, FOV, (0.0, 0.0))
        flat = zl.reshape(-1, zl.shape[2])
        out = np.empty_like(flat)
        for o in range(zl.shape[2]):
            out[:, o] = ker[o] @ flat[:, o]
        zl = (zl + out.reshape(zl.shape)).astype(np.complex64)
    z = eye._decorrelate(zl) * indep[:, None, None]
    return np.abs(z).sum(axis=2), (cx, cy)


def run(seeds: int = 5) -> dict:
    """Вопрос: поднимается ли энергия ТЕХ ЖЕ клеток, когда штрихи ложатся НА ОДНУ ЛИНИЮ?"""
    eye = Eye()
    rows = {"клетка КАК ЕСТЬ": [], "клетка С ОБЛЕГЧЕНИЕМ": []}
    for s in range(seeds):
        coh, inc, pts = stimulus(1000 + s)
        for nm, fac in (("клетка КАК ЕСТЬ", False), ("клетка С ОБЛЕГЧЕНИЕМ", True)):
            e1, (cx, cy) = _energy(eye, coh, fac)
            e2, _ = _energy(eye, inc, fac)

            def at(e):
                out = []
                for x, y in pts:
                    d2 = (cx - x) ** 2 + (cy - y) ** 2
                    r, sp = np.unravel_index(int(np.argmin(d2)), d2.shape)
                    out.append(float(e[r, sp]))
                return np.asarray(out)
            g, b = at(e1), at(e2)
            rows[nm].append(float((g > b).mean()))       # доля клеток, поднявшихся от согласованности
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in rows.items()}


def main():
    r = run()
    print("=" * 78)
    print("КОНТУР ИЗ КУСКОВ — ТЕ ЖЕ штрихи в ТЕХ ЖЕ местах, меняется только УГОЛ (5 сидов)")
    print("  доля клеток, чья энергия ВЫШЕ, когда штрихи легли на одну линию (0.5 = слепа)")
    for k, (m, sd) in r.items():
        print(f"    {k:<26}{m:.4f} ±{sd:.3f}")
    a = r["клетка С ОБЛЕГЧЕНИЕМ"][0] - r["клетка КАК ЕСТЬ"][0]
    print(f"    (соперник — та же клетка без облегчения; 0.5 значит «согласованности не видит»)")
    print("-" * 78)
    print("ВЕРДИКТ:", f"PASS — облегчение несёт свой бит, прибавка {a:+.4f}" if a > 0.02 else
          f"FAIL — на СВОЁМ вопросе облегчение не несёт бита, прибавка {a:+.4f}")
    print("=" * 78)


if __name__ == "__main__":
    main()
