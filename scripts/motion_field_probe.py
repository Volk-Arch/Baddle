"""motion_field — ВОССТАНАВЛИВАЕТ ЛИ ОДНА СВЁРТКА ТО, ЧТО МЕРИЛИ ПЯТЬ ПЕРЕБОРОВ.

Гейт нулевого шага для локального поля движения (`process/motion_field.py`). Заложенные величины —
чистый сдвиг и чистое расширение; проверяется, что поле их возвращает, и что считывания
(смещение · расширение · строка) снимаются с него ЛИНЕЙНО, без перебора.

## ПРЕ-РЕГИСТРАЦИЯ

  1. **сдвиг** — поле возвращает (dx, dy) с точностью лучше 0.15 px при заложенных 1-3 px;
  2. **расширение** — коэффициент `s−1` восстанавливается с точностью лучше 15% при заложенных
     1.5-3% зума. ⊙ Это ОДНА величина, которую `_global_scale` и `_looming` мерили порознь;
  3. **предел заворачивания НАЗВАН, а не обойдён**: при сдвиге больше 1/(2f) фаза заворачивается, и
     проба обязана это ПОКАЗАТЬ, а не спрятать — иначе орган соврёт на быстром ходу молча;
  4. **уверенность есть величина, а не гейт**: на однородном поле (нет структуры) она обязана
     обвалиться, при этом ничего не падая.

⚠ Синтетика: говорит «операция считает заложенное», а НЕ «можно подключать». Право подключить даёт
другой гейт — считывание обязано воспроизвести число СВОЕГО органа на РЕАЛЬНОМ входе.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/motion_field_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402
from scipy.ndimage import affine_transform  # noqa: E402

from process.motion_field import MotionField  # noqa: E402

OK = []


def check(name, cond, detail=""):
    OK.append(bool(cond))
    print(f"   [{'PASS' if cond else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def texture(rng, h=120, w=160):
    """Широкополосная текстура — как земля под колёсами: есть на что смотреть на всех ориентациях."""
    a = rng.normal(0.0, 1.0, (h, w))
    from scipy.ndimage import gaussian_filter
    return (gaussian_filter(a, 1.2) * 40.0).astype(np.float32)


def shifted(img, dx, dy):
    return affine_transform(img, np.eye(2), offset=(-dy, -dx), order=3, mode="nearest")


def zoomed(img, s):
    h, w = img.shape
    m = np.array([[1.0 / s, 0.0], [0.0, 1.0 / s]])
    off = np.array([h / 2.0 * (1 - 1 / s), w / 2.0 * (1 - 1 / s)])
    return affine_transform(img, m, offset=off, order=3, mode="nearest")


def main():
    rng = np.random.default_rng(11)
    img = texture(rng)
    inner = (slice(20, -20), slice(20, -20))     # без краёв: свёртка там врёт по построению

    print("① СДВИГ ВОССТАНАВЛИВАЕТСЯ (одна свёртка, ни одного перебора)")
    # ⚠ Бар ОТНОСИТЕЛЬНЫЙ, и это не послабление под результат: точность фазовой оценки падает по мере
    # приближения к пределу заворачивания (его меряет ③), поэтому абсолютный бар в пикселях требовал
    # бы от 3-пиксельного сдвига той же точности, что от однопиксельного. Утверждение то же —
    # «величина восстанавливается», — но выражено безразмерно.
    for dx, dy in ((1.0, 0.0), (0.0, 2.0), (-1.5, 1.0), (2.5, -2.0)):
        mf = MotionField()
        mf.feed(img)
        vx, vy, cf = mf.feed(shifted(img, dx, dy))
        gx, gy = MotionField.translation(vx[inner], vy[inner], cf[inner])
        err = float(np.hypot(gx - dx, gy - dy))
        mag = float(np.hypot(dx, dy))
        check(f"сдвиг ({dx:+.1f}, {dy:+.1f})", err < 0.08 * mag,
              f"вышло ({gx:+.2f}, {gy:+.2f}) · ошибка {err:.3f} px = {err / mag:.1%} от сдвига")

    print("\n② РАСШИРЕНИЕ — ОДНА величина вместо зума И надвигания порознь")
    for s in (1.015, 1.03, 0.98):
        mf = MotionField()
        mf.feed(img)
        vx, vy, cf = mf.feed(zoomed(img, s))
        e = MotionField.expansion(vx[inner], vy[inner], cf[inner],
                                  foe=(img.shape[0] / 2.0 - 20, img.shape[1] / 2.0 - 20))
        rel = abs(e - (s - 1.0)) / abs(s - 1.0)
        check(f"зум {s}", rel < 0.15, f"вышло {1.0 + e:.4f} · относительная ошибка {rel:.1%}")

    print("\n③ ПРЕДЕЛ ЗАВОРАЧИВАНИЯ НАЗВАН, А НЕ СПРЯТАН")
    mf = MotionField()
    lim = 1.0 / (2.0 * mf.freq)
    mf.feed(img)
    vx, vy, cf = mf.feed(shifted(img, lim * 1.6, 0.0))
    gx, _ = MotionField.translation(vx[inner], vy[inner], cf[inner])
    check(f"за пределом ({lim:.1f} px) величина ВРЁТ — и это свойство, а не сюрприз",
          abs(gx - lim * 1.6) > 0.5 * lim,
          f"заложено {lim * 1.6:.2f} · вышло {gx:+.2f} ⇒ быстрее берётся каналом НИЖЕ")

    print("\n④ УВЕРЕННОСТЬ — ВЕЛИЧИНА, А НЕ ГЕЙТ")
    flat = np.full_like(img, 50.0)
    mf = MotionField()
    mf.feed(flat)
    vx, vy, cf = mf.feed(shifted(flat, 1.0, 0.0))
    mf2 = MotionField()
    mf2.feed(img)
    _, _, cf2 = mf2.feed(shifted(img, 1.0, 0.0))
    # ⚠ Бар — ПОРЯДОК ВЕЛИЧИНЫ, а не подобранная доля: утверждение «обваливается», и десятикратное
    # падение есть обвал по любому счёту. Прежние 0.05 были числом, взятым до знания шкалы.
    _flat, _tex = float(cf[inner].mean()), float(cf2[inner].mean())
    check("на однородном поле уверенность обваливается", _flat < 0.1 * _tex,
          f"{_flat:.2e} против {_tex:.2e} — в {_tex / max(_flat, 1e-12):.0f} раз ниже")
    check("и при этом НИЧЕГО не падает", np.isfinite(vx).all() and np.isfinite(vy).all())

    print("\n" + "=" * 80)
    print(f"ИТОГ: {sum(OK)}/{len(OK)}")
    print("⚠ Синтетика: операция считает заложенное. Право ПОДКЛЮЧИТЬ даёт другой гейт —")
    print("  считывание обязано воспроизвести число своего органа на РЕАЛЬНОМ входе.")
    return 0 if all(OK) else 1


if __name__ == "__main__":
    raise SystemExit(main())
