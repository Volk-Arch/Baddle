"""ОДИН ГЛАЗ НА ВСЁ — заменяет ли общий признак приватные, и по какому числу.

В тракте живут ПЯТЬ мест, где рождается перцептивный признак, и каждое строит его по-своему:
`_visual_features` (глаз) · `_scene_layout` (места) · `letters._letter_feature` (буквы) ·
`video._object_texture` (поверхность) · `learned_semantic`. Концепция говорит, что глаз один:
объекты и чтение не должны быть разведены в коде. Но снос лицензируется ЗАМЕРОМ, а не рамкой —
эта проба его и снимает, каждой семье на её собственном вопросе.

  МЕСТО    где я — по-настоящему, в МЕТРАХ: учим виды маршрута, спрашиваем ДРУГИМИ кадрами,
           меряем, насколько далеко от истины село узнавание. Соперник — нынешний `_scene_layout`.
  БУКВА    та же карточка другим шрифтом. Соперник — признак органа букв (`encode_local(6)` минус
           бегущее среднее), то есть третий глаз тракта.

Запуск: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/one_eye_probe.py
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
from adapters.phase_chromatic import ChromaticPhaseAdapter                # noqa: E402
from core.vision_concepts import VisionConcepts                           # noqa: E402
from scripts.eye_probe import card, key_height, ALPHA, FONT_A, FONT_B     # noqa: E402

REC = "media/carla_wide"


def _u(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


# ── МЕСТО: в метрах, а не в долях ─────────────────────────────────────────
def places(n_teach: int = 30, gap: int = 5) -> dict:
    """Учим `n_teach` видов маршрута, спрашиваем кадрами через `gap`, меряем ПРОМАХ В МЕТРАХ."""
    F = np.load(f"{REC}/frames.npy", mmap_mode="r")
    P = np.load(f"{REC}/poses.npy")
    eye, ad, ch = Eye(), RetinalPhaseAdapter(), ChromaticPhaseAdapter()

    def by_eye(i):
        s = eye.look(np.asarray(F[i]))
        return np.concatenate([_u(s.env), _u(s.colour)])

    def by_layout(i):                       # ровно то, что делает `_scene_layout` сегодня
        arr = np.asarray(F[i])
        _, loc = ad.encode_both(arr, grid=6)
        c = np.asarray(ch.encode_complex(arr))
        return np.concatenate([_u(np.abs(loc)), _u(np.concatenate([c.real, c.imag]))])

    idx = np.linspace(0, len(F) - gap - 1, n_teach).astype(int)
    out = {}
    for name, feat in (("глаз (один признак)", by_eye), ("`_scene_layout` (сегодня)", by_layout)):
        vc = VisionConcepts(n_units=256, seed=5)
        pos = {}
        for i in idx:
            k = f"p{i}"
            vc.learn(feat(i), k)
            pos[k] = P[i, :2]
        err, miss = [], 0
        for i in idx:
            got, _ = vc.recognize(feat(i + gap))
            if got is None:
                miss += 1
                continue
            err.append(float(np.hypot(*(pos[got] - P[i + gap, :2]))))
        # ⊙ СЛУЧАЙНЫЙ НОЛЬ: промах, если бы место называлось наугад — иначе «медиана 3 м» нечитаема
        chance = float(np.median([np.hypot(*(pos[f"p{a}"] - P[b + gap, :2]))
                                  for a in idx for b in idx if a != b]))
        e = np.asarray(err) if err else np.array([np.nan])
        out[name] = {"медиана м": round(float(np.median(e)), 2),
                     "в 10 м": round(float((e < 10).mean()), 3),
                     "не узнал": round(miss / len(idx), 3),
                     "случайно м": round(chance, 1)}
    return out


# ── БУКВА: тот же вопрос третьему глазу тракта ────────────────────────────
def letters(seeds=(11, 17, 23)) -> dict:
    eye, ad = Eye(), RetinalPhaseAdapter()
    h = key_height(eye)

    def by_eye(im):
        return eye.look(np.repeat(np.asarray(im)[:, :, None], 3, axis=2).astype(np.uint8)).env

    def by_letters(im, base):
        v = _u(np.abs(np.asarray(ad.encode_local(np.asarray(im, dtype=float), grid=6))))
        return _u(v - base)                # орган букв снимает «чернила стоят тут» бегущим средним

    out = {}
    for name in ("глаз (один признак)", "`_letter_feature` (сегодня)"):
        hits = []
        for sd in seeds:
            rng = np.random.default_rng(sd)
            A = [card(c, FONT_A, h) for c in ALPHA]
            base = np.mean([_u(np.abs(np.asarray(ad.encode_local(np.asarray(a, dtype=float), grid=6))))
                            for a in A], axis=0)
            B = [card(c, FONT_B, h, dx=rng.uniform(-h * .06, h * .06),
                      dy=rng.uniform(-h * .06, h * .06), scale=rng.uniform(.85, 1.18)) for c in ALPHA]
            f = by_eye if name.startswith("глаз") else (lambda im: by_letters(im, base))
            vc = VisionConcepts(n_units=256, seed=29)
            for i, c in enumerate(ALPHA):
                vc.learn(f(A[i]), c)
            hits.append(sum(vc.recognize(f(B[i]))[0] == c for i, c in enumerate(ALPHA)) / len(ALPHA))
        out[name] = {"прочитал": round(float(np.mean(hits)), 3), "±": round(float(np.std(hits)), 3)}
    return out


def main():
    print("=" * 84)
    pl = places()
    print("МЕСТО — 30 видов маршрута, спрошено кадрами через 5; промах В МЕТРАХ")
    for k, v in pl.items():
        print(f"  {k:<28}" + "  ".join(f"{a} {b}" for a, b in v.items()))
    print("-" * 84)
    lt = letters()
    print("БУКВА — 33 карточки, шрифт A → шрифт B ⊕ сдвиг ⊕ масштаб")
    for k, v in lt.items():
        print(f"  {k:<28}прочитал {v['прочитал']:.1%} ±{v['±']:.3f}")
    print("=" * 84)


if __name__ == "__main__":
    main()
