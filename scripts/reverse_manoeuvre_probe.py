"""reverse_manoeuvre_probe — выбирается ли субстрат из ТУПИКА после того, как руль отдан полю.

Обратный ход — единственное место, где акт строится не из переднего поля: упёрся в стену, посмотрел
НАЗАД один раз, построил цель отката и катится к ней задним полем (`_plan_reverse`, `drive_runner`).
Вход в режим: `block == "geometry"` И машина встала (|speed| < 0.12) — то есть геометрический тупик,
а не семантический стоп (у красного надо ЖДАТЬ, а не пятиться).

Правка 07-27 забрала руль у взгляда и отдала полю. Передний путь после неё измерен (съезды 24.8 →
8.0), а этот — нет: он читает ЗАДНЕЕ поле тем же `escape_dir`, и его никто не трогал, но и не
проверял. Проба ставит стену поперёк трассы и смотрит три вещи по порядку:

  1. УПЁРСЯ ли — доехал до стены и встал (иначе мерить нечего);
  2. ВОШЁЛ ли в реверс — `block` стал «geometry» и скорость упала под порог;
  3. ОГРАНИЧЕН ли манёвр — откатился на конечное расстояние и ПЕРЕПРОВЕРИЛ вперёд, а не пятится
     без конца. Это и есть то, что когда-то чинили: «машина вечно пятится» был дедлок манёвра
     (цель отката гасилась пройденным путём и не отрабатывалась никогда).

⚠ ЧЕГО ЭТА ПРОБА НЕ МЕРИТ, и первая версия спрашивала это зря: «выбрался ли». Стена в песочнице —
перманентный тупик ПОПЕРЁК кольцевой трассы, объезда нет и не задумано (`wall_at` ставит фикстуру,
которая не респавнится). Откатился → поехал вперёд → снова упёрся, и так всегда: правильного исхода
в этом мире не существует. Чтобы мерить исход, нужен мир с объездом.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/reverse_manoeuvre_probe.py [сим-секунд]
"""
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()

SIM_S = float(sys.argv[1]) if len(sys.argv) > 1 else 90.0
# ⊙ СТЕНА СТАВИТСЯ В МЕТРАХ ВПЕРЁД, а не в долях круга. Доля была вещью замкнутой аркадной трассы;
# у маршрута круг не замкнут, и доли у него нет вовсе — а «тупик в тридцати метрах» осмысленно в
# любом мире. ⚠ Прежние 0.30 после переезда означали бы стену в 30 см перед бампером.
WALL_AT_M = float(os.environ.get("RM_WALL_M", 30.0))


def main():
    from api.runtime import Runtime
    from process.drive_runner import DriveRun
    from process.metadrive_world import MetaDriveWorld

    rt = Runtime(auto_load=False)
    world = MetaDriveWorld(w=256, h=144, lights=[], seed=0, wall_at=WALL_AT_M)
    run = DriveRun(rt, world, frame_dt=0.18, thin_dt=0.06, duration_s=SIM_S)
    rt._drive_run = run
    rows = []
    run.start()
    t0 = time.time()
    while run.running and (time.time() - t0) < SIM_S * 6 + 120:
        time.sleep(0.05)
        fld = getattr(getattr(rt, "_video_stream", None), "_last_field", None)
        rows.append((float(world.s), float(world.speed), float(world.wall_dist),
                     1.0 if float(getattr(run, "_reverse_left", 0.0)) > 0.0 else 0.0,
                     1.0 if str(getattr(fld, "block", "none")) == "geometry" else 0.0,
                     float(world.lap)))
    run.stop()
    if run.error:
        print(f"⚠ ошибка цикла: {run.error}")
    a = np.array(rows, dtype=float)
    if not len(a):
        print("нет данных")
        return 1
    s, spd, wd, rev, blk, lap = (a[:, i] for i in range(6))

    at_wall = wd < 1.0
    stalled = at_wall & (np.abs(spd) < 0.12)
    print(f"стена в {WALL_AT_M:.0f} м · выборок {len(a)} · сим {run.sim_time:.0f}s · "
          f"кругов {int(lap.max())}\n")
    print(f"  1 · УПЁРСЯ:   кадров у стены (<1.0u) {at_wall.mean():>6.1%} · "
          f"из них встал {stalled.sum() / max(1, at_wall.sum()):>6.1%} · "
          f"минимальный зазор {wd.min():.2f}u")
    print(f"  2 · РЕВЕРС:   block==geometry у стены {blk[at_wall].mean() if at_wall.any() else 0:>6.1%} · "
          f"кадров в откате {rev.mean():>6.1%}")
    if rev.any():
        starts = int((np.diff(np.concatenate([[0.0], rev])) > 0).sum())
        # длина каждого отката в выборках — манёвр должен КОНЧАТЬСЯ, а не тянуться
        runs, cur = [], 0
        for r in rev:
            if r > 0.5:
                cur += 1
            elif cur:
                runs.append(cur); cur = 0
        if cur:
            runs.append(cur)
        rr = np.array(runs, dtype=float) if runs else np.zeros(1)
        endless = bool(len(runs) <= 1 and rev[-1] > 0.5)
        print(f"  3 · ОГРАНИЧЕН: откатов {starts} · длина медиана {np.median(rr):.0f} выборок, "
              f"макс {rr.max():.0f} · "
              f"{'⊗ ПЯТИТСЯ БЕЗ КОНЦА (дедлок манёвра вернулся)' if endless else 'манёвр кончается и вперёд перепроверяется ✓'}")
    else:
        print(f"  3 · ОГРАНИЧЕН: реверс НЕ ВКЛЮЧИЛСЯ ни разу"
              f"{' — и упереться было во что ⊗' if stalled.any() else ' — но и упереться не во что: до стены не доехал'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
