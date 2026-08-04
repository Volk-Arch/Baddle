"""delay_compare — ОДИН ВХОД, ЧЕТЫРЕ СЧИТЫВАНИЯ. Задержать и сравнить.

⊙ НАУКА И ГРАНИЦЫ — `docs/vision-primitive.ru.md`: восемь семейств и что каждое рождает,
пять независимых приходов к той же операции, порядок подключения по одному считыванию,
и честные пределы (отсечка канала против отверстия · согласие ≠ узнавание · волна ≠ оптика).

⊙⊙⊙⊙ ПОВОД (рамка Игоря 08-04): «волны — это набегающий поток на глаза, его можно подзадержать или
сравнить между собой». Из этих двух операций выводится всё остальное — и оказалось, что четыре
органа субстрата суть ОДНА операция, построенная четыре раза:

    сравни с ДРУГИМ ГЛАЗОМ, сдвигая вбок      → диспаратность → ГЛУБИНА
    сравни с ПРОШЛЫМ КАДРОМ, сдвигая          → ПОТОК (своё движение)
    сравни с ПРОШЛЫМ КАДРОМ, масштабируя      → НАДВИГАНИЕ (приближение)
    сравни с ДЕРЖИМЫМ, БЕЗ преобразования     → ЧУЖОЕ ДВИЖЕНИЕ (невязка)

Четвёртое — вырожденный случай: своё движение уже вычтено варпом, поэтому преобразований больше не
осталось, и что не совпало — чужое. Это не аналогия: у всех четырёх один и тот же вопрос — «при каком
преобразовании задержанное лучше всего ложится на текущее», — и разница только в СЕМЕЙСТВЕ.

⚠⚠ ПРОТОТИП, В ТИК НЕ ПОДКЛЮЧЁН. Существующие четыре органа живы и остаются судьями: подключать
можно только после того, как каждое считывание воспроизведёт число своего органа. Иначе это будет
пятое представление вместо вычитания четырёх — ровно то, что литмус пункта запрещает.

⊙ Согласие меряется НОРМИРОВАННОЙ корреляцией: величина безразмерна, шкала входа не входит, и
сравнивать «насколько совпало» можно между разными семействами.
"""
from __future__ import annotations

import numpy as np


def _grey(a):
    a = np.asarray(a, dtype=np.float32)
    return a.mean(-1) if a.ndim == 3 else a


def agree(a, b, mask=None) -> float:
    """Насколько два поля совпадают ∈ [−1..1]. Нормированная корреляция: безразмерна по построению,
    поэтому «совпало на 0.8» значит одно и то же для сдвига, масштаба и стерео."""
    a, b = _grey(a), _grey(b)
    if a.shape != b.shape:
        return -1.0
    if mask is not None:
        a, b = a[mask], b[mask]
    a = a.ravel() - a.mean(); b = b.ravel() - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 1e-9 else -1.0


# ── СЕМЕЙСТВА ПРЕОБРАЗОВАНИЙ: чем именно можно двигать задержанное ──────────
def shift_x(ref, p):
    return np.roll(ref, int(p), axis=1)


def shift_xy(ref, p):
    dx, dy = p
    return np.roll(np.roll(ref, int(dy), axis=0), int(dx), axis=1)


def scale_about_centre(ref, s):
    """Зум вокруг центра — то, чем растёт мир при движении вперёд."""
    from scipy.ndimage import affine_transform
    a = _grey(ref)
    h, w = a.shape
    m = np.array([[1.0 / s, 0.0], [0.0, 1.0 / s]])
    off = np.array([h / 2.0 * (1 - 1 / s), w / 2.0 * (1 - 1 / s)])
    return affine_transform(a, m, offset=off, order=1, mode="nearest")


IDENTITY = (lambda ref, p: ref, [None])


def best_fit(cur, ref, transform, params, mask=None):
    """ЯДРО. Перебрать семейство, вернуть параметр наилучшего совпадения и само согласие.

    ⊙ Это и есть «задержать и сравнить»: `ref` — задержанная копия входа, `transform` — чем ей
    позволено отличаться, `params` — насколько. Всё остальное в этом файле — тонкие обёртки."""
    best_p, best_a = None, -2.0
    for p in params:
        a = agree(cur, transform(ref, p), mask)
        if a > best_a:
            best_p, best_a = p, a
    return best_p, float(best_a)


# ── ЧЕТЫРЕ СЧИТЫВАНИЯ ────────────────────────────────────────────────────────
def depth_disparity(left, right, max_px=24, patch=None):
    """① ДРУГОЙ ГЛАЗ, сдвиг вбок. Сдвиг наилучшего совпадения И ЕСТЬ диспаратность."""
    return best_fit(left, right, shift_x, range(0, int(max_px) + 1), patch)


def flow_ego(cur, prev, max_px=8):
    """② ПРОШЛЫЙ КАДР, сдвиг. Своё движение в пикселях."""
    ps = [(dx, dy) for dx in range(-max_px, max_px + 1) for dy in range(-max_px, max_px + 1)]
    return best_fit(cur, prev, shift_xy, ps)


def looming_scale(cur, prev, lo=0.96, hi=1.08, n=13):
    """③ ПРОШЛЫЙ КАДР, масштаб. Во сколько мир вырос — надвигание."""
    return best_fit(cur, prev, scale_about_centre, np.linspace(lo, hi, n))


def foreign_motion(cur, held_warped, bar=0.6):
    """④ ДЕРЖИМОЕ, БЕЗ преобразования. Своё движение уже снято варпом, поэтому семейство пусто:
    что не совпало — чужое. Возвращает (согласие, маска несовпавшего)."""
    a = agree(cur, held_warped)
    c, h = _grey(cur), _grey(held_warped)
    if c.shape != h.shape:
        return a, np.zeros_like(c, bool)
    d = np.abs(c - h)
    g = float(np.median(d)) + 2.0 * (float(np.median(np.abs(d - np.median(d)))) + 1e-6)
    return a, (d > g) if a < bar or True else np.zeros_like(c, bool)
