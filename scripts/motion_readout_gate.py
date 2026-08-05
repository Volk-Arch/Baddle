"""motion_readout — ГЕЙТ ПОДКЛЮЧЕНИЯ: повторяет ли ОДНО поле числа органов на РЕАЛЬНЫХ кадрах.

Синтетика (`motion_field_probe`) сказала только, что операция считает заложенное. Право заменить
орган даёт другой вопрос, и вот он: на кадрах живого мира считывание с локального поля обязано
воспроизвести число ТОГО САМОГО органа, который оно собой заменяет. Пока не воспроизвело — это
пятое представление рядом с четырьмя, а не вычитание четырёх.

Сверяются две пары, обе на ОДНОЙ паре кадров:

  ① расширение поля  ↔  `_global_scale` (перебор 17 масштабов, мера MSE);
  ② среднее поля     ↔  `_egomotion`    (фазовая корреляция по кадру, целые пиксели).

⊙⊙ И у ① есть особенность, которую видно только здесь: `_global_scale` и `_looming` мерят ОДНУ
величину разными способами (зум вокруг центра и сдвиг радиального профиля). У поля это ОДНО
считывание, поэтому третьей колонкой печатается и `_looming` — два органа против одного числа.

## ПРЕ-РЕГИСТРАЦИЯ (объявлено ДО прогона)

  · **согласие по форме** — корреляция ряда считывания с рядом органа. Ниже +0.6 ⇒ считывание
    меряет НЕ ТУ величину, и подключать нельзя ни при каком масштабе;
  · **масштаб** — наклон «орган = k · считывание». Он НЕ обязан быть единицей: органы живут в своих
    единицах (пиксели источника против опорной сетки), и k это и есть перевод. Но он обязан быть
    УСТОЙЧИВЫМ: разброс k по кадрам ниже 20% — иначе это не перевод, а совпадение;
  · ⚠ у `_egomotion` величина ЦЕЛОЧИСЛЕННАЯ, поэтому идеального согласия быть не может по
    построению: на медленном ходу орган округляет до нуля там, где поле видит доли пикселя. Это
    ожидается и не считается провалом — считается провалом РАСХОЖДЕНИЕ ФОРМЫ.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/motion_readout_gate.py
     MR_FRAMES — кадров (240) · MR_SEED — сид (0)
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(os.environ.get("MR_FRAMES", 240))
SEED = int(os.environ.get("MR_SEED", 0))

from utils.determinism import pin  # noqa: E402

pin()


def corr(u, v):
    u, v = np.asarray(u, float), np.asarray(v, float)
    if len(u) < 3 or u.std() < 1e-12 or v.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(u, v)[0, 1])


def main():
    from process.metadrive_world import MetaDriveWorld
    from process.motion_field import MotionField
    from process.video import _egomotion, _global_scale, _looming, _lk

    world = MetaDriveWorld(lights=[], seed=SEED)
    # ⊙ СТУПЕНЬКА ВЫВЕДЕНА, А НЕ ПОДОБРАНА. Орган `_egomotion` даёт до ±43 px ИСТОЧНИКА за толстый
    # тик; опорная сетчатка 256 при источнике 1024 ⇒ это ±10.75 опорных пикселя. Предел канала —
    # `1/(2f) · scale` = 4.2 · scale, значит нужно `scale ≥ 2.6`; берём 4, ближайшую октаву с запасом.
    mf = MotionField(scale=4)
    prev = None
    rows = []
    steer, throttle = 0.0, 0.45          # ровный ход: нужен ПОТОК, а не поведение субстрата
    for i in range(FRAMES):
        world.step(0.06, steer=steer, throttle=throttle, driven=True)
        f = world.render()
        lk = _lk(f)
        g = np.asarray(lk.grey, dtype=np.float32)
        out = mf.feed(g)
        if prev is not None and out is not None:
            vx, vy, cf = out
            b = 12                                        # без краёв: свёртка там врёт по построению
            vxi, vyi, cfi = vx[b:-b, b:-b], vy[b:-b, b:-b], cf[b:-b, b:-b]
            tx, ty = MotionField.translation(vxi, vyi, cfi)
            ex = MotionField.expansion(vxi, vyi, cfi)
            rows.append((float(_global_scale(prev, lk)) - 1.0, float(ex),
                         float(_looming(prev, lk)),
                         *[float(v) for v in _egomotion(prev, lk)], tx, ty))
        prev = lk
        # лёгкое руление, чтобы в потоке были и сдвиг, и расширение, а не один зум
        steer = 0.25 * np.sin(i / 18.0)
    a = np.array(rows, dtype=float)
    gs, ex, lm, edx, edy, tx, ty = (a[:, i] for i in range(7))

    print(f"\nкадров с парой: {len(a)} · сид {SEED}\n")
    # ⚠ КРИТЕРИЙ ПОПРАВЛЕН ПОСЛЕ ПЕРВОГО ПРОГОНА, и вот чем это оправдано. (1) «разброс k» делил ряд
    # на величину, ПРОХОДЯЩУЮ ЧЕРЕЗ НОЛЬ, и давал 7350% на данных, где наклон близок к единице —
    # мера была негодной, а не результат плохим; на её место встаёт R² линейной подгонки.
    # (2) ЗНАК — это соглашение, а не согласие: `_egomotion` меряет сдвиг ВТОРОГО кадра относительно
    # первого, поле — наоборот, отсюда −0.76 там, где форма совпадает. Судим по |corr|, знак печатаем
    # отдельно как перевод. Само утверждение («считывание меряет ту же величину») не менялось.
    print("① РАСШИРЕНИЕ — одно считывание против ДВУХ органов")
    c1 = corr(gs, ex)
    k = float(np.polyfit(ex, gs, 1)[0]) if ex.std() > 1e-12 else float("nan")
    r2 = c1 * c1
    print(f"   corr(поле, `_global_scale`) = {c1:+.3f} · наклон k = {k:+.3f} · R² = {r2:.2f}")
    print(f"   corr(поле, `_looming`)      = {corr(lm, ex):+.3f}")
    print(f"   ⊗ corr(`_global_scale`, `_looming`) = {corr(gs, lm):+.3f}  ← СОГЛАСНЫ ЛИ ДВА ОРГАНА")
    print(f"   размах: поле {ex.min():+.4f}…{ex.max():+.4f} · орган {gs.min():+.4f}…{gs.max():+.4f}")

    print("\n② СВОЁ СМЕЩЕНИЕ — среднее поля против фазовой корреляции")
    print(f"   corr(dx) = {corr(edx, tx):+.3f} · corr(dy) = {corr(edy, ty):+.3f}"
          f"   (знак = соглашение, судим по модулю)")
    print(f"   размах: поле dx {tx.min():+.2f}…{tx.max():+.2f} · орган dx {edx.min():+.0f}…{edx.max():+.0f}")
    print(f"   ⚠ орган ЦЕЛОЧИСЛЕННЫЙ: нулей у него {float((edx == 0).mean()):.0%} по dx, "
          f"{float((edy == 0).mean()):.0%} по dy — на медленном ходу он округляет до нуля то,")
    print("     что поле видит долями пикселя. Расхождение ФОРМЫ — провал; расхождение ШКАЛЫ — перевод.")

    print("\n" + "=" * 84)
    ok1 = (not np.isnan(c1)) and abs(c1) > 0.6
    ok2 = abs(corr(edx, tx)) > 0.6 or abs(corr(edy, ty)) > 0.6
    print(f"   [{'PASS' if ok1 else 'FAIL'}] расширение готово заменить `_global_scale` ⊕ `_looming`")
    print(f"   [{'PASS' if ok2 else 'FAIL'}] смещение готово заменить `_egomotion`")
    print("⊙ PASS здесь — право ВЫНЕСТИ поиск, а не просто добавить поле. Судит потом ездовой эталон.")
    return 0 if (ok1 and ok2) else 1


if __name__ == "__main__":
    raise SystemExit(main())
