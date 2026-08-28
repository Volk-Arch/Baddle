"""object_chunk_probe — УЗНАЁТСЯ ЛИ ВЕЩЬ С ДРУГОГО РАКУРСА, И ЧТО ЭТОМУ МЕШАЕТ.

⭐ ВОПРОС. Прежний объектный этаж резал маски из карты дальности и отдавал ноль; он снесён 08-27, и
объектной личности у восприятия не стало. Замена названа так: **объект есть то, что не меняется,
когда меняюсь я**, то есть чанк над несколькими фиксациями. Проба спрашивает у этой рамки ровно
то, чем она живёт: предъявили вещь тремя ракурсами → предъявили ЧЕТВЁРТЫМ → чья это вещь?

⚠⚠ МИР ПРЕДЪЯВЛЯЕТСЯ ТАК, КАК ОН СЕБЯ ПРЕДЪЯВЛЯЕТ. Вещь занимает **4…12° поля** (36…109 px на
источнике 1024@90°), а не весь кадр, и лежит на своей фактуре: пустое поле дало бы саккадному полю
единственный максимум и превратило бы скан в один и тот же взгляд.

⭐⭐⭐⭐⭐ ЧТО ЭТА ПРОБА НАШЛА (08-27 вечер) — ЛОГ-ПОЛЯРНЫЙ КОД ИНВАРИАНТЕН К МАСШТАБУ И НЕ
ИНВАРИАНТЕН К ТОМУ, КУДА СЕЛ ГЛАЗ. Взгляд точно на вещь даёт **100%** на НОВОМ ракурсе; промах в
десять пикселей (1.1°) роняет до 20-40%; посадка саккадного поля — 20% при случайных 10%.
Это не дефект признака, а геометрия: лог-полярность снимает МАСШТАБ и ПОВОРОТ вокруг точки
фиксации, а перенос самой точки перекладывает узор на другие клетки по построению.
⇒ **② упирается не в чанкование, а в ПОСАДКУ ВЗГЛЯДА.** Пока у саккады нет воспроизводимой точки
посадки на вещи, вид при фиксации не повторяется, и чанковать нечего.
⊗ И суперпозиция фиксаций этого не спасает: чанк как композит различает свои вещи от чужих с AUC
**0.5248** — монеткой. Это ровно граница честности дома: интерференция даёт БИССЕКТРИСУ, а не сумму.
"""
from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from adapters.eye import default_eye, gaze_px                            # noqa: E402
from core.belief_core import BeliefCore                                  # noqa: E402
from process.saccade import saccade_field, gaze_of_cell                                 # noqa: E402

W, H, FOV = 1024, 576, 90.0
FOCAL = (W * 0.5) / np.tan(np.radians(FOV) * 0.5)
THINGS = "АБВГДЕЖЗИК"
FONT = "C:/Windows/Fonts/arial.ttf"
POSES = [(4.0, -0.45, -0.30), (8.0, 0.35, 0.25), (12.0, -0.20, 0.40), (6.0, 0.45, -0.35)]


def scene(ch: str, deg: float, cx: float, cy: float, seed: int) -> np.ndarray:
    """Кадр: вещь углового размера `deg` в точке (cx, cy) долей полукадра, на своей фактуре."""
    rng = np.random.default_rng(seed)
    img = Image.fromarray((rng.random((H, W)) * 40.0 + 100.0).astype(np.uint8), "L")
    f = ImageFont.truetype(FONT, int(round(FOCAL * np.tan(np.radians(deg)))))
    ImageDraw.Draw(img).text((W * 0.5 + cx * W * 0.5, H * 0.5 + cy * H * 0.5), ch,
                             fill=20, font=f, anchor="mm")
    return np.repeat(np.asarray(img, dtype=np.uint8)[:, :, None], 3, axis=2)


def _code(a, gx_px: float, gy_px: float) -> np.ndarray:
    """Личность вещи при взгляде в названную точку кадра — то же чтение, что у тракта."""
    s = default_eye().look(default_eye().frames(a), gaze=gaze_px(gx_px, gy_px, (H, W)))
    e = s.env
    return e / (np.linalg.norm(e) + 1e-9)


def _landing(a, kind: str):
    """Куда сядет глаз САМ: максимум заметности или ПЕРВЫЙ МОМЕНТ пятна вокруг него."""
    prio = saccade_field(a)
    py, px = np.unravel_index(int(np.argmax(prio)), prio.shape)
    if kind == "max":
        return float(px), float(py)
    r = 60
    y0, y1 = max(0, py - r), min(prio.shape[0], py + r)
    x0, x1 = max(0, px - r), min(prio.shape[1], px + r)
    w = prio[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    tot = float(w.sum()) or 1e-9
    return float((w * xx).sum() / tot), float((w * yy).sum() / tot)


def run(n_fix: int = 6, seed: int = 0) -> dict:
    """Учим вещь ТРЕМЯ ракурсами, спрашиваем ЧЕТВЁРТЫМ. Глаз ходит по кадру САМ (`saccade`), взгляд
    ниоткуда не подсказан — ни в обучении, ни в вопросе."""
    from core.belief_core import BeliefCore
    from process.saccade import saccade
    bc = BeliefCore()
    frames = {(ch, p): scene(ch, *POSES[p], seed=seed * 17 + 7 * p + (1000 if p == 3 else 0))
              for ch in THINGS for p in range(4)}

    def scan(a):
        return [(f["pos"][0] - W * 0.5, -(f["pos"][1] - H * 0.5))
                for f in saccade(np.asarray(a), lambda *_x: (None, 0.0, None), n_fixations=n_fix)]

    train = {(ch, p, j): _code(frames[(ch, p)], *g)
             for ch in THINGS for p in range(3) for j, g in enumerate(scan(frames[(ch, p)]))}
    # ⊙ ВЕЩЬ ЕСТЬ ТО, ЧТО ТОРЧИТ: остаток против собственной погоды, В ЕДИНИЦАХ ПРИЗНАКА, до
    # проекции. Мерено: зазор своё−чужое +0.084 сырым видом против +0.635 остатком.
    wx = np.stack(list(train.values())).mean(0)
    apart, blend = [], {}
    for (ch, _p, _j), v in train.items():
        apart.append((ch, bc._project(v - wx)))
        blend[ch] = (v - wx) if ch not in blend else blend[ch] + (v - wx)
    blended = [(ch, bc._project(v)) for ch, v in blend.items()]

    def nearest(lib, q):
        return max(lib, key=lambda t: float(np.cos(q - t[1]).mean()))[0]

    hit_vote = hit_one = hit_blend = 0
    for ch in THINGS:
        qs = [bc._project(_code(frames[(ch, 3)], *g) - wx) for g in scan(frames[(ch, 3)])]
        v = [nearest(apart, q) for q in qs]
        hit_vote += int(max(set(v), key=v.count) == ch)
        hit_one += int(v[0] == ch)
        hit_blend += int(nearest(blended, qs[0]) == ch)
    n = len(THINGS)
    return {"ОДНА фиксация — как ярлык грунтует сейчас": hit_one / n,
            "виды СМЕШАНЫ в прототип — как хранит vision_concepts": hit_blend / n,
            "ГОЛОСОВАНИЕ по фиксациям скана, виды ВРОЗЬ": hit_vote / n,
            "соперник: случайный": 1.0 / n}


def main():
    # ⚠⚠ МОЩНОСТЬ ГЕЙТА ОБЪЯВЛЕНА, ПОТОМУ ЧТО ОНА ЖЕ И БЫЛА ЛОВУШКОЙ (08-28). На трёх сидах разброс
    # выходит ±5…9 п.п. — того же порядка, что различия, по которым я весь день расставлял причины
    # (20 · 23 · 33 · 40 · 47 · 50). Различить 87 от 33 три сида могут, 20 от 33 — нет. Число сидов
    # задаётся снаружи (`OCP_SEEDS`), чтобы сравнение можно было ДОВЕСТИ до мощности, а не читать
    # мнение как замер.
    n_seeds = int(os.environ.get("OCP_SEEDS", "3"))
    rs = [run(seed=k) for k in range(n_seeds)]
    print("=" * 78)
    print(f"ВЕЩЬ С ДРУГОГО РАКУРСА — глаз ходит САМ, взгляд ниоткуда не подсказан "
          f"({n_seeds} сид{'а' if 2 <= n_seeds <= 4 else 'ов'}, {len(THINGS)} вещей)")
    for k in rs[0]:
        v = [r[k] for r in rs]
        se = float(np.std(v)) / max(1.0, np.sqrt(len(v)))       # ошибка СРЕДНЕГО, а не разброс
        print(f"  {k:<48}{np.mean(v):6.0%} ±{np.std(v):.0%}  (ср.ош. ±{se:.1%})")
    own = float(np.mean([r["ГОЛОСОВАНИЕ по фиксациям скана, виды ВРОЗЬ"] for r in rs]))
    rnd = float(np.mean([r["соперник: случайный"] for r in rs]))
    print("-" * 78)
    print("ВЕРДИКТ:", f"PASS — {own:.0%} против случайных {rnd:.0%}: посадка НЕ НУЖНА, вещь есть "
          f"то, за что голосует скан" if own > 2.0 * rnd else f"FAIL — {own:.0%} против {rnd:.0%}")
    print("=" * 78)


if __name__ == "__main__":
    main()
