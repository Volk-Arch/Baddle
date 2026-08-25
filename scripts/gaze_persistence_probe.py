"""gaze_persistence_probe — чем взгляд ДЕРЖИТСЯ сейчас, прежде чем делать его оседанием.

Рамка Игоря (07-27): поле у нас сохраняется и обновляется ТОЧЕЧНО, а не перестраивается каждый раз;
картинка тоже меняется постепенно, значит взгляд не может скакать каждый кадр. И два режима — активный
(держишь фокус, можешь немного отвлечься) и пассивный (в аттракторы не падает, смотришь то туда, то сюда).

Сейчас `_select_gaze` = argmax по `priority_map` × три множителя: полоса горизонта вокруг `_look_target`
· туннель по скорости · гауссиан пурсуита вокруг прошлого взгляда. Состояния у этого нет: выбор делается
заново каждый кадр, а непрыгучесть обеспечена ПУРСУИТ-МНОЖИТЕЛЕМ, а не тем, что взгляд где-то стоит.

Проба меряет вклад каждого множителя, чтобы разделить ДРАЙВ и ИСКЛЮЧИТЕЛЬНОСТЬ:
  · скачок взгляда между кадрами (медиана и доля прыжков > четверти кадра) — кто даёт непрерывность;
  · куда смотрит (ряд кадра) — кто держит взгляд на дороге;
  · сколько личностей рождается за прогон — цена, которую туннель когда-то окупал (195 → 119 за 6 мин).

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/gaze_persistence_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

import process.video as pv  # noqa: E402
from process.carla_host import nearness  # noqa: E402

DATA = os.path.join(_ROOT, "media", "carla_drive_route")
N = int(os.environ.get("GAZE_N", 150))


def main():
    fp, dp = (os.path.join(DATA, n) for n in ("frames.npy", "depths.npy"))
    if not all(os.path.exists(f) for f in (fp, dp)):
        print(f"  [SKIP] нужен заезд с глубиной в {os.path.basename(DATA)}")
        return 1
    from api.runtime import Runtime
    from process.video import VideoStream
    frames = np.load(fp, mmap_mode="r")
    depths = np.load(dp, mmap_mode="r")
    n = min(N, len(frames))

    def run(kill=None):
        """kill: None (как есть) · 'пурсуит' · 'туннель' · 'полоса' — множитель выключается."""
        rt = Runtime(auto_load=False)
        vs = VideoStream(rt)
        gaze, rows = None, []
        for i in range(n):
            im = np.asarray(frames[i], dtype=float)
            d = nearness(depths[i])
            vs._depth_map = d
            g = im.mean(2) if im.ndim == 3 else im
            vs._frames.append(g)
            vs._frames = vs._frames[-vs.activity_window:]
            if kill == "пурсуит":
                vs._gaze = None                       # нечего преследовать — множитель не строится
            if kill == "туннель":
                vs.body.pace = 0.0                      # туннель ∝ 1/скорость: на нуле он раскрыт
            gx, gy, _g, _H, _W = vs._select_gaze(im)   # ⊙ круг фовеи строит тот, кому он нужен
            if gaze is not None:
                rows.append((float(np.hypot(gx - gaze[0], gy - gaze[1])), gy))
            gaze = (gx, gy)
        return rows

    print(f"{os.path.basename(DATA)} — {n} кадров\n")
    print(f"{'множители':>16} {'скачок взгляда':>22} {'прыжков >0.25':>15} {'ряд взгляда':>18}")
    for kill, label in ((None, "как есть"), ("пурсуит", "без пурсуита"),
                        ("туннель", "без туннеля")):
        rows = run(kill)
        if not rows:
            continue
        jump = np.array([r[0] for r in rows])
        row = np.array([r[1] for r in rows])
        print(f"{label:>16} {np.median(jump):>10.3f} [{np.percentile(jump,25):.3f}…"
              f"{np.percentile(jump,75):.3f}] {float((jump > 0.25).mean()):>14.0%} "
              f"{np.median(row):>12.2f} [{np.percentile(row,25):.2f}…{np.percentile(row,75):.2f}]")

    print("\n⊙ Читать так: если БЕЗ пурсуита скачок резко растёт — непрерывность взгляда держится")
    print("  множителем, а не состоянием, и это ровно то, что должно перейти к оседанию.")
    print("  Ряд взгляда показывает, кто держит глаз на дороге: это ДРАЙВ (топ-даун), он остаётся.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
