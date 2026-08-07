"""primitive — ВОСПРОИЗВОДИТ ЛИ ЯДРО «задержать ⊕ сравнить» заложенные величины.

Гейт нулевого шага: прежде чем подключать хоть одно считывание к тику, само ЯДРО обязано отвечать
верно на величинах, которые в него заложены руками. Здесь проверяется ровно `best_fit` и то, что
08-05 в него переехало из самодельных реализаций:

  1. **параметр** — сдвиг · пара сдвигов · масштаб восстанавливаются точно;
  2. **ЗАПАС НАД ТОЖДЕСТВОМ** — велик, когда преобразование настоящее, и мал, когда его нет.
     Без этого числа семейство побеждается собственным тождеством («ничего не двигалось»), и это
     мерено дважды в двух органах: параллакс 08-04 (ошибка 620%) и поток земли 08-05 (анти-согласие
     темпа с истиной −0.15…−0.40);
  3. **подпиксель** — дробный сдвиг восстанавливается лучше, чем целым argmax;
  4. **окно против `np.roll`** — семейство не должно заворачивать край на край.

⚠ Величины СИНТЕТИЧЕСКИЕ, и это заявлено: они говорят «ядро считает то, что заложено», и НЕ говорят
«орган можно подключать». Второе решает свой гейт — считывание обязано воспроизвести число СВОЕГО
органа на РЕАЛЬНОМ входе.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/primitive_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from process.delay_compare import (agree, best_fit, depth_disparity,  # noqa: E402
                                   flow_ego, looming_scale, shift_x, window)

OK = []


def check(name, cond, detail=""):
    OK.append(bool(cond))
    print(f"   [{'PASS' if cond else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def main():
    rng = np.random.default_rng(7)
    tex = rng.normal(0.0, 1.0, (96, 160)).astype(np.float32)
    tex = tex + np.linspace(0, 3, 160)[None, :]          # немного структуры, как у настоящей сцены

    print("① ПАРАМЕТР ВОССТАНАВЛИВАЕТСЯ")
    for d in (3, 9, 17):
        p, a, m = depth_disparity(np.roll(tex, d, axis=1), tex, max_px=24)
        check(f"диспаратность {d}", abs(p - d) < 0.51, f"вышло {p:.2f} · согласие {a:.3f} · запас {m:.3f}")
    p, a, m = flow_ego(np.roll(np.roll(tex, -3, axis=0), 2, axis=1), tex, max_px=6)
    check("поток (2, −3)", p == (2, -3), f"вышло {p} · запас {m:.3f}")
    from scipy.ndimage import affine_transform
    for s in (1.02, 1.05):
        h, w = tex.shape
        mtx = np.array([[1.0 / s, 0.0], [0.0, 1.0 / s]])
        off = np.array([h / 2.0 * (1 - 1 / s), w / 2.0 * (1 - 1 / s)])
        p, a, m = looming_scale(affine_transform(tex, mtx, offset=off, order=1, mode="nearest"),
                                tex, lo=0.96, hi=1.08, n=13)
        check(f"масштаб {s}", abs(p - s) < 0.006, f"вышло {p:.4f} · запас {m:.3f}")

    # ⚠⚠ И ЭТОТ ПУНКТ — ПРИМЕР ТОГО, КАК СИНТЕТИКА ГОВОРИТ ОБРАТНОЕ РЕАЛЬНОСТИ. Здесь «сигнала
    # нет» подано ЧУЖИМ ПОЛЕМ, где не совпадает ничего, — и запас честно мал. На реальном входе
    # «нет сигнала» выглядит иначе: содержимое не отсутствует, а МЕНЯЕТСЯ (загородилось, вошло в
    # кадр, распалось), и семейство находит для него сильное преобразование с БОЛЬШИМ запасом.
    # Мерено 08-08 (`looming_readout_probe`, 1162 пары): у ошибочных вердиктов запас 0.052 против
    # 0.014 у верных — знак ОБРАТНЫЙ этому пункту. ⇒ читать ② как «оценка не села на тождество»,
    # а НЕ как «запас есть уверенность»; уверенность несёт `agree` (0.794 против 0.453).
    print("\n② ЗАПАС НАД ТОЖДЕСТВОМ ОТЛИЧАЕТ СИГНАЛ ОТ ЕГО ОТСУТСТВИЯ")
    _, _, m_real = depth_disparity(np.roll(tex, 9, axis=1), tex, max_px=24)
    other = rng.normal(0.0, 1.0, tex.shape).astype(np.float32)     # ничего общего — сдвига НЕТ
    _, _, m_none = depth_disparity(other, tex, max_px=24)
    check("настоящий сдвиг даёт большой запас", m_real > 0.5, f"{m_real:.3f}")
    check("чужое поле даёт малый запас", m_none < 0.2, f"{m_none:.3f}")
    check("настоящий отличим от чужого", m_real > 4.0 * max(m_none, 1e-3),
          f"{m_real:.3f} против {m_none:.3f}")

    print("\n③ ПОДПИКСЕЛЬ ТОЧНЕЕ ЦЕЛОГО")
    frac = affine_transform(tex, np.eye(2), offset=(0.0, -6.4), order=1, mode="nearest")
    p_ref, _, _ = best_fit(frac, tex, shift_x, range(0, 12), identity=0, refine=True)
    p_int, _, _ = best_fit(frac, tex, shift_x, range(0, 12), identity=0, refine=False)
    check("дробный сдвиг 6.4 восстановлен точнее целого",
          abs(p_ref - 6.4) < abs(p_int - 6.4) + 1e-9,
          f"подпиксельно {p_ref:.2f} · целым {p_int:.2f}")

    print("\n④ ОКНО НЕ ЗАВОРАЧИВАЕТ КРАЙ")
    # полоса с сильным перепадом по вертикали — как у земли, где низ близко, а верх далеко
    band = (np.linspace(0, 10, 60)[:, None] + rng.normal(0, 0.2, (60, 80))).astype(np.float32)
    cur = band[8:40]                                    # текущее окно
    ref_tall = band[0:48]                               # задержанная копия — ВЫШЕ на глубину поиска
    p, a, m = best_fit(cur, ref_tall, window(cur.shape), range(0, 17), identity=8, refine=False)
    check("окно находит истинный сдвиг 8", p == 8, f"вышло {p} · согласие {a:.4f}")
    a_roll = agree(cur, np.roll(band[8:40], 0, axis=0))
    check("самопроверка: тождество на своём окне даёт согласие 1.0", abs(a_roll - 1.0) < 1e-6,
          f"{a_roll:.6f}")

    print("\n" + "=" * 80)
    print(f"ИТОГ: {sum(OK)}/{len(OK)}")
    print("⚠ Числа СИНТЕТИЧЕСКИЕ: ядро считает заложенное. Право подключать даёт ДРУГОЙ гейт —")
    print("  считывание обязано воспроизвести число своего органа на РЕАЛЬНОМ входе.")
    return 0 if all(OK) else 1


if __name__ == "__main__":
    raise SystemExit(main())
