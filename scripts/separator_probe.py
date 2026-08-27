"""СУДЬЯ РАЗДЕЛИТЕЛЯ — совпадает ли ГОЛОС гейта с ИСХОДОМ, на четырёх семьях признаков.

`vision_concepts._separation_helps` решает за все семь узнавателей, класть ли дентат между
признаком и полем. Вопрос пробы не «нужен ли разделитель» (ответ у каждой семьи свой), а
**СОВПАДАЕТ ЛИ ОТВЕТ ГЕЙТА С ТЕМ, ЧТО НА САМОМ ДЕЛЕ ЛУЧШЕ УЗНАЁТ**.

Семьи выбраны так, чтобы правильный ответ был РАЗНЫМ:
  глаз          — лог-полярные моды, уже прошедшие делительную нормировку (свой декоррелятор)
  encode_local  — ретинотопные модули банка минус бегущее среднее (семья, на которой гейт рос)
  виды сцены    — сырой лайаут кадра: случай, ради которого разделитель заводили
  виды сцены ×2 — та же семья при вчетверо большей загрузке поля (48 мест на 64 единицы)

⊙ Учим КАЖДУЮ вещь ДВАЖДЫ, спрашиваем ТРЕТЬИМ видом. Иначе у гейта нет того, чем живёт
потребитель: при единственном виде «прототип» и «последний вид» — одно и то же, и вопрос
«доходит ли ДРУГОЙ вид до своей ямы» задать нечем.

⚠⚠ И ИСХОД БЕРЁТСЯ ПО ПЯТИ ПРОГОНАМ, А НЕ ПО ОДНОМУ. Впервые эта проба назвала гейт неправым на
семье букв — по единственному сиду, где разница была В ОДНУ БУКВУ из 33. По пяти сидам та же
семья даёт «без» 32.7% ±6.2 против «с» 23.6% ±4.0, то есть ярлык исхода был шумом, а не ответом.

Запуск: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/separator_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")

import numpy as np                                                        # noqa: E402

from adapters.eye import Eye                                              # noqa: E402
from adapters.phase_visual import RetinalPhaseAdapter                     # noqa: E402
from core.vision_concepts import VisionConcepts                           # noqa: E402
from scripts.eye_probe import card, key_height, ALPHA, FONT_A, FONT_B     # noqa: E402

SEEDS = (11, 17, 23, 29, 37)


def _rgb(a):
    return np.repeat(np.asarray(a)[:, :, None], 3, axis=2).astype(np.uint8)


def _u(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def _jitter(rng, h):
    return dict(dx=rng.uniform(-h * .06, h * .06), dy=rng.uniform(-h * .06, h * .06),
                scale=rng.uniform(.85, 1.18))


def family_eye(seed):
    """Моды нового глаза — код, у которого декоррелятор уже внутри тракта."""
    eye = Eye()
    h = key_height(eye)
    rng = np.random.default_rng(seed)

    def f(c, font, **kw):
        return eye.look(_rgb(card(c, font, h, **kw))).env
    return (list(ALPHA), 64,
            [f(c, FONT_A) for c in ALPHA],
            [f(c, FONT_A, **_jitter(rng, h)) for c in ALPHA],
            [f(c, FONT_B, **_jitter(rng, h)) for c in ALPHA])


def family_local(seed):
    """Признак органа букв: |encode_local(6)| минус бегущее среднее — как `letters._letter_feature`."""
    ad = RetinalPhaseAdapter()
    h = key_height(Eye())
    rng = np.random.default_rng(seed)

    def f(c, font, **kw):
        return _u(np.abs(np.asarray(ad.encode_local(
            np.asarray(card(c, font, h, **kw), dtype=float), grid=6))))
    A = [f(c, FONT_A) for c in ALPHA]
    m = np.mean(A, axis=0)                    # «чернила стоят тут» — общая ось, которую орган снимает
    return (list(ALPHA), 256,
            [_u(a - m) for a in A],
            [_u(f(c, FONT_A, **_jitter(rng, h)) - m) for c in ALPHA],
            [_u(f(c, FONT_B, **_jitter(rng, h)) - m) for c in ALPHA])


def family_scene(n: int, units: int):
    """Сырой лайаут кадра — семья, ради которой разделитель и заводили. Прогоны разводятся не
    дрожанием, а СДВИГОМ по маршруту: другие места, тот же вопрос."""
    def build(seed):
        ad = RetinalPhaseAdapter()
        F = np.load("media/carla_truth/frames.npy", mmap_mode="r")
        off = seed % 7
        idx = np.linspace(off, len(F) - 9, n).astype(int)

        def f(i):
            _, loc = ad.encode_both(np.asarray(F[i]), grid=6)
            return _u(np.abs(np.asarray(loc)))
        return ([f"p{i}" for i in idx], units,
                [f(i) for i in idx], [f(i + 2) for i in idx], [f(i + 6) for i in idx])
    return build


def _teach(vc, keys, T1, T2):
    for i, k in enumerate(keys):
        vc.learn(T1[i], k)
    for i, k in enumerate(keys):
        vc.learn(T2[i], k)


def run(keys, units, T1, T2, Q, force):
    vc = VisionConcepts(n_units=units)
    if force is not None:
        vc._separation_helps = lambda v=force: v          # ЗАЖИМ ЗАМЕРА, не ручка органа
    _teach(vc, keys, T1, T2)
    hit = sum(vc.recognize(Q[i])[0] == k for i, k in enumerate(keys)) / max(1, len(keys))
    return hit, bool(vc._separate)


def main():
    fams = [("глаз (лог-полярные моды)", family_eye),
            ("буквы (encode_local ⊖ ср.)", family_local),
            ("виды сцены (24 / 256 ед.)", family_scene(24, 256)),
            ("виды сцены (48 / 64 ед.)", family_scene(48, 64))]
    print("=" * 92)
    print(f"{'семья':<28}{'без разд.':>14}{'с разд.':>14}{'разница':>16}{'лучше':>9}{'гейт':>8}{'':>4}")
    ok = 0
    for name, make in fams:
        offs, ons, votes = [], [], []
        for seed in SEEDS:
            keys, units, T1, T2, Q = make(seed)
            offs.append(run(keys, units, T1, T2, Q, False)[0])
            ons.append(run(keys, units, T1, T2, Q, True)[0])
            votes.append(run(keys, units, T1, T2, Q, None)[1])
        o, n = np.array(offs), np.array(ons)
        d, ds = float((n - o).mean()), float((n - o).std())
        best = "с" if d > ds else ("без" if -d > ds else "поровну")   # разброс сам и есть бар
        said = "с" if sum(votes) * 2 > len(votes) else "без"
        hit = (best == said) or best == "поровну"
        ok += int(hit)
        print(f"{name:<28}{o.mean():>9.1%} ±{o.std():<4.1%}{n.mean():>9.1%} ±{n.std():<4.1%}"
              f"{d:>+11.1%} ±{ds:<4.1%}{best:>9}{said:>8}{'   ✓' if hit else '   ✗'}")
    print("-" * 92)
    print(f"ГЕЙТ СОВПАЛ С ИСХОДОМ: {ok} из {len(fams)}   (пять прогонов на семью; «лучше» назван,"
          f" только если разница больше своего разброса)")
    print("=" * 92)


if __name__ == "__main__":
    main()
