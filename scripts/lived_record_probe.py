"""lived_record_probe — the lived judge Ⓓ on a RECORDING: the same judge (`lived_judge_probe.judge_d` · `report_d`) over
the same organ's path, fed a record frame by frame instead of the living world (09-12).

Why: a record of the living world (`scripts/carla_live_capture.py`: the live host's pair on every tick of a 20 Hz world,
its gyro, a closed loop) is the living world held still — the same frames twice for two forms of an organ, which the
living world never gives (its autopilot never drives the same way twice). A judge only the living world could run was a
judge of 28-minute runs; here it runs on the record the way it runs live, and the two may differ only where the living
world and its record differ — the conveyor's timing, not the frames.

The live path, as far as a record has it: the record's canals and otoliths are its sensor (`Recording.drive` · `body_at`
on a per-tick record), the frame goes through the parvo's own world step (`feed_video_frame(..., parvo=True)`), and the
place is read on every frame in line (the living world reads it on the freshest moment in its own thread). The truth is
the record's pose: the judge's pose log is written from it (tick, time, x, y, yaw, g_lat, gyro). A record without its
own times (`carla_full`) is judged at its declared step.

⚠ ПРЕ-РЕГИСТРАЦИЯ (09-12, первый прогон — `carla_live20`: 3174 кадра, три круга квартала по 384…391 м, 20 кадров/с,
гироскоп, светофоры не держат): бары — те же, что у живого судьи (⓪ … ⑦). Сверх них — вопрос о ВЕРНОСТИ записи: плата
окна, видная живьём и невидная на `carla_full` (① 0.118° против 0.058° у старта от точки, 09-11), обязана показаться и
здесь — ① ≥ 0.09°. Не покажется — её причина в том, чего у записи нет (такт конвейера, узнавание своим потоком), а не в
частоте кадров и не в гироскопе. Тот же прогон со стартом лестницы от точки (scratch, подмена `InnerEye._window`) на
ТЕХ ЖЕ кадрах отвечает, окно ли платит: окно ① ≥ 1.5× точки — да.

usage: RT_SET=carla_live20 [N_FRAMES=…] PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/lived_record_probe.py
"""
import os
import pickle
import sys
import tempfile
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
os.environ.setdefault("RT_SET", "carla_live20")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np  # noqa: E402

from utils.determinism import pin  # noqa: E402

pin()
from utils.recording import POSE_COLS, open_set  # noqa: E402
from scripts.lived_judge_probe import (judge_d, record_places, record_steps, record_things,  # noqa: E402
                                       report_d, report_places, report_things)


def main() -> int:
    rec = open_set()
    if rec is None or rec.poses is None:
        print(f"  [SKIP] no recording with poses in media/{os.environ['RT_SET']}")
        return 1
    from api.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt._parvo_owns_scan = True
    times = rec.t[:rec.n] if rec.t is not None else np.arange(rec.n) * rec.dt
    now = {"t": float("nan"), "i": 0}
    steps = record_steps(rt, lambda: now["t"])
    _px, _py, _pyaw, _plap = (POSE_COLS.index(c) for c in ("x", "y", "yaw", "lap"))
    _P = rec.poses
    # ⊙ диагноз стартов мест (роадмап 3): истина — поза и круг записи на читаемом кадре
    _truth = lambda: (float(_P[now["i"], _px]), float(_P[now["i"], _py]),          # noqa: E731
                      float(_P[now["i"], _pyaw]), int(_P[now["i"], _plap]))
    places = record_places(rt, _truth)
    # ⊙ диагноз чтения вещи (роадмап 10, прибор без бара): узнаёт ли чтение вещь прежнего круга — та же истина позы
    things = record_things(rt, _truth)
    print(f"{rec.name}: {rec.n} frames · step {rec.dt:.4f} s · "
          f"{'the sensor' if rec.t is not None else 'the pose'} feels the canals", flush=True)
    t0 = time.time()
    for i in range(rec.n):
        fk = rec.feed_kwargs(i)
        vs = getattr(rt, "_video_stream", None)
        if vs is not None:
            rec.drive(vs.body, i)
        now["t"], now["i"] = float(times[i]), i
        rt.feed_video_frame(rec.frame(i), frame_right=fk["frame_right"], frame_wide=fk["frame_wide"],
                            depth_law=fk["law"], dt=rec.dt, parvo=True)      # периферия — если запись её несёт
        # ⊙ 09-15: часы субстрата — время записи: поле веры проходит свои миги по времени мира кадров (`Runtime.live`); бой
        #   мысли, толкнутый входом в место, ходит по карте — руль и прибор «план» читают его. ⊗ Было «каждый 4-й кадр».
        rt.live(float(times[i] - times[i - 1]) if i else 0.0)
        if i % 400 == 0:
            print(f"  frame {i}/{rec.n} · {time.time() - t0:.0f} s", flush=True)
    wall = time.time() - t0
    p = rec.poses[:rec.n]
    log = os.path.join(tempfile.gettempdir(), f"baddle_record_pose_{rec.name}_{os.getpid()}.csv")
    cols = [POSE_COLS.index(c) for c in ("x", "y", "yaw", "g_lat", "yaw_rate")]
    np.savetxt(log, np.column_stack([np.arange(rec.n), times, p[:, cols]]), delimiter=",",
               fmt=["%d", "%.4f", "%.3f", "%.3f", "%.3f", "%.4f", "%.4f"])
    with open(log[:-4] + "_steps.pkl", "wb") as f:
        pickle.dump(steps, f)
    with open(log[:-4] + "_places.pkl", "wb") as f:
        pickle.dump(places, f)
    with open(log[:-4] + "_things.pkl", "wb") as f:
        pickle.dump(things, f)
    d = judge_d(steps, log)
    d["raw"] = log
    d["run"] = {"recognised": rec.n, "skipped": 0, "error": None, "world_s": float(times[-1] - times[0]),
                "wall_s": wall}
    print("=" * 96)
    ok = report_d(d)
    report_places(places)
    report_things(things)
    print("=" * 96)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
