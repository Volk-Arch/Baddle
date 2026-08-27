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
from process.saccade import priority_map                                 # noqa: E402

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
    prio = priority_map(a)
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


def run() -> dict:
    bc = BeliefCore()
    frames = {(ch, p): scene(ch, POSES[p][0], POSES[p][1], POSES[p][2],
                             seed=(7 * p if p < 3 else 999))
              for ch in THINGS for p in range(4)}

    def truth(p):
        return POSES[p][1] * W * 0.5, -POSES[p][2] * H * 0.5

    lib_raw = {(ch, p): _code(frames[(ch, p)], *truth(p)) for ch in THINGS for p in range(3)}
    # ⊙ ПОГОДА — то, на фоне чего вещь торчит, и она в ЕДИНИЦАХ ПРИЗНАКА, до проекции. Мерено:
    # сырой вид даёт зазор своё−чужое +0.084, остаток против погоды +0.635 — всемеро шире.
    wx = np.stack(list(lib_raw.values())).mean(0)
    lib = [(ch, bc._project(v - wx)) for (ch, _p), v in lib_raw.items()]

    def ask(get_gaze) -> float:
        hit = 0
        for ch in THINGS:
            a = frames[(ch, 3)]
            q = bc._project(_code(a, *get_gaze(a)) - wx)
            hit += int(max(lib, key=lambda t: float(np.cos(q - t[1]).mean()))[0] == ch)
        return hit / len(THINGS)

    out = {"взгляд ТОЧНО на вещь": ask(lambda a: truth(3))}
    for off in (10, 20, 40):
        out[f"промах {off} px ({np.degrees(np.arctan(off / FOCAL)):.1f}°)"] = ask(
            lambda a, o=off: (truth(3)[0] + o, truth(3)[1]))
    for kind, nm in (("max", "посадка саккады: МАКСИМУМ"), ("moment", "посадка саккады: ПЕРВЫЙ МОМЕНТ")):
        out[nm] = ask(lambda a, k=kind: (_landing(a, k)[0] - W * 0.5, -(_landing(a, k)[1] - H * 0.5)))
    out["соперник: случайный"] = 1.0 / len(THINGS)
    return out


def main():
    r = run()
    print("=" * 78)
    print("ВЕЩЬ С ДРУГОГО РАКУРСА — учим 3 ракурса (4…12°, разные места), спрашиваем ЧЕТВЁРТЫМ")
    for k, v in r.items():
        print(f"  {k:<34}{v:6.0%}")
    print("-" * 78)
    own = r["посадка саккады: МАКСИМУМ"]
    ok = own > 2.0 * r["соперник: случайный"]
    print("ВЕРДИКТ:", "PASS — глаз сам садится так, что вещь узнаётся" if ok else
          "FAIL — вещь узнаётся ТОЛЬКО при взгляде точно на неё; блокер = ПОСАДКА, не чанк")
    print("=" * 78)


if __name__ == "__main__":
    main()
