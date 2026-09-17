"""vision_memory_probe — ЗРЕНИЕ ПОМНИТ: круг 1 записи → связка → ночь → загрузка → круг 2 той же записи.

⊙ ЧТО СУДИТСЯ (Игорь 09-15: «зрение можно как-то доказать, что оно запоминает?»). Первый круг роет ямы мест, потом
тело засыпает (`run_rem_cycle`: ночь спускает непрожитое), связка сохраняется и загружается ЗАНОВО (другой процесс
памяти — то, что не переехало, забыто честно), и второй круг той же записи судится тем же диагнозом стартов, что ⑥:
истина — яма прежнего круга в 3 м и 30° по позе мира, которую орган не видит.
Бар (пре-регистрировано): на втором круге после сна и загрузки попадание ≥ 50% стартов, у которых прежняя яма рядом (как
без сна на `carla_live20`: 85% третий круг, 52% второй — берём второй), чужих ≤ 1; классы — те же, что у ⑥
(`report_places`), не второй классификатор (окна кандидатов по одометрии у органа нет с 09-16 — класса «окно» нет). Истина загруженных видов — поза кадра, где их рыли на первом круге.
Run: PYTHONIOENCODING=utf-8 RT_SET=carla_live20 .venv/Scripts/python.exe scripts/vision_memory_probe.py  (~12 мин)
"""
from __future__ import annotations
import os
import sys
import tempfile
os.environ.setdefault("BADDLE_AUTO_LOAD", "0")
os.environ.setdefault("RT_SET", "carla_live20")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
import numpy as np


def _feed(rt, rec, i, now, times):
    fk = rec.feed_kwargs(i)
    vs = rt._video_stream
    if vs is not None:
        rec.drive(vs.body, i)
    now["t"], now["i"] = float(times[i]), i
    rt.feed_video_frame(rec.frame(i), frame_right=fk["frame_right"], frame_wide=fk["frame_wide"], depth_law=fk["law"],
                        dt=rec.dt, parvo=True)                   # периферия — если запись её несёт


def main() -> int:
    from scripts.lived_record_probe import open_set
    from scripts.lived_judge_probe import record_places, report_places
    from utils.recording import POSE_COLS
    from api.runtime import Runtime
    from process.rem_cycle import run_rem_cycle
    rec = open_set()
    if rec is None or rec.poses is None:
        print("  [SKIP] no recording with poses")
        return 1
    P = rec.poses
    ix, iy, iyaw, ilap = (POSE_COLS.index(c) for c in ("x", "y", "yaw", "lap"))
    laps = P[:, ilap].astype(int)
    end1 = int(np.flatnonzero(laps >= 1)[0]) if (laps >= 1).any() else rec.n // 3
    end2 = int(np.flatnonzero(laps >= 2)[0]) if (laps >= 2).any() else min(rec.n, 2 * end1)
    times = rec.t[:rec.n] if rec.t is not None else np.arange(rec.n) * rec.dt
    now = {"t": float("nan"), "i": 0}
    truth = lambda: (float(P[now["i"], ix]), float(P[now["i"], iy]), float(P[now["i"], iyaw]), int(P[now["i"], ilap]))

    rt = Runtime(auto_load=False)
    rt._parvo_owns_scan = True
    diag1 = record_places(rt, truth)
    print(f"{rec.name}: круг 1 — кадры 0…{end1} · ямы роются", flush=True)
    for i in range(0, end1):
        _feed(rt, rec, i, now, times)
    pf = rt.place._places
    print(f"  после круга 1: мест {pf.n_wells} · видов {pf.n} · узлов ядра {rt.substrate.belief_core.n_nodes}")
    summ = run_rem_cycle(rt.substrate, runtime=rt)
    print(f"  ночь: {summ.get('belief')} · мест после ночи {rt.place._places.n_wells} · видов {rt.place._places.n}")
    path = os.path.join(tempfile.gettempdir(), f"baddle_vision_memory_{os.getpid()}.json")
    r = rt.save(path)
    print(f"  связка → {path}: {r['ok']} {r.get('error') or ''} · {os.path.getsize(path) // 1024} КБ")

    rt2 = Runtime(data_path=path, auto_load=True)                 # другой процесс памяти: строгая связка
    rt2._parvo_owns_scan = True
    pf2 = rt2.place._places
    print(f"  загружено: мест {pf2.n_wells if pf2 else 0} · видов {pf2.n if pf2 else 0} · узлов ядра {rt2.substrate.belief_core.n_nodes}")
    if pf2 is None or pf2.n != len(diag1.true_pose):
        print(f"  ⚠ виды после загрузки {pf2.n if pf2 else 0} против {len(diag1.true_pose)} вырытых: истина видов не по порядку — диагноз кругa 2 слеп")
    diag2 = record_places(rt2, truth, seed=diag1.true_pose)     # виды загружены по порядку — их истина из первого круга
    print(f"  круг 2 — кадры {end1}…{end2} · узнаёт после сна и загрузки", flush=True)
    for i in range(end1, end2):
        _feed(rt2, rec, i, now, times)
    cls = report_places(diag2).get(1, {"hit": 0, "same": 0, "refused": 0, "wrong": 0, "new": 0})
    n = sum(cls.values())
    old = n - cls["new"]
    hits, foreign = cls["hit"], cls["wrong"]
    share = hits / max(old, 1)
    ok = old > 0 and share >= 0.5 and foreign <= 1
    print(f"\n  ⊙ ЗРЕНИЕ ПОМНИТ: стартов на втором круге {n} · прежних рядом {old} · попадание {hits} ({100 * share:.0f}%) · "
          f"прежнее {cls['same']} · чужих {foreign} · отказ {cls['refused']}"
          f"   бар: попадание ≥ 50% · чужих ≤ 1 → {'PASS' if ok else '**FAIL**'}")
    print("\n=== verdict ===")
    print("  PASS — после ночи и загрузки второй круг узнаёт места первого" if ok else "  **FAIL**")
    sys.stdout.flush()
    return 0 if ok else 1


if __name__ == "__main__":
    code = main()
    os._exit(code)
