"""trace_thrift_probe — сколько следа НУЖНО, и умирает ли неподкреплённое.

Рамка Игоря 07-29: «память каждые пару метров кажется излишней — если за это время ничего не
происходит, зачем это помнить; оно должно умирать, не подкреплённое выбросами ощущений или событий».

Механизм для этого в гиппокампе УЖЕ есть: слияние копит вес повторяющемуся, вытеснение идёт по
наименьшему весу («repeated patterns accumulate weight → resist eviction naturally»). Но бюджет стоит
3 200 000 значений, и в самом коде записано, что этот приоритет «has never once run»: у следа места
525 снимков × 256 = 134 тыс. значений, вытеснять нечего. **Тракт есть, не срабатывал ни разу.**

Проба НЕ вводит бюджет (это была бы магическая константа) — она спрашивает, чем бы он был оправдан:
  · как распределён ВЕС снимков (сколько подкреплено повторной встречей, сколько разовых);
  · что станет с «где я», если оставить только снимки с весом ≥ k — то есть если неподкреплённое
    умрёт САМО, как и предлагается.
Разбор ОФЛАЙН по тем же профилям, что видел продакшен (`_place_profile`), поэтому меряется орган,
а не его копия.

Run: PYTHONIOENCODING=utf-8 RT_SET=carla_drive_route .venv/Scripts/python.exe scripts/trace_thrift_probe.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

DATA = os.path.join(_ROOT, "media", os.environ.get("RT_SET", "carla_drive_route"))

from process.carla_host import nearness  # noqa: E402
from utils.determinism import pin  # noqa: E402

pin()


def main():
    from api.runtime import Runtime

    fp, dpath, pp = (os.path.join(DATA, f) for f in ("frames.npy", "depths.npy", "poses.npy"))
    if not all(os.path.exists(p) for p in (fp, dpath, pp)):
        print(f"  [SKIP] нужны frames/depths/poses в {DATA}")
        return 1
    frames, depths, poses = np.load(fp, mmap_mode="r"), np.load(dpath, mmap_mode="r"), np.load(pp)
    n = min(int(os.environ.get("N_FRAMES", len(frames))), len(frames), len(poses))
    lap, xy = poses[:n, 3].astype(int), poses[:n, :2]
    last = sorted(set(lap.tolist()))[-1]
    print(f"кадров {n} · спрашиваем на круге {last}\n")

    rt = Runtime(auto_load=False)
    step_frame, queries = {}, []
    for i in range(n):
        # ⚠ СЦЕНУ КОРМИТЬ ОБЯЗАТЕЛЬНО: носитель следа — ГЕОМЕТРИЯ (`_scene_focus` из `see_place`),
        # и без неё запись снимка падает внутрь молча ⇒ проба печатала «след пуст» и выглядела
        # отрицательным результатом, а на деле не запускала тракт вовсе.
        _fr = np.asarray(frames[i], dtype=float)
        rt.see_place(_fr)
        rt.see_object(_fr, depth=nearness(np.asarray(depths[i], dtype=float)))
        st = int(getattr(rt, "_place_step", 0))
        if st and st not in step_frame:
            step_frame[st] = i
        prof = getattr(rt, "_place_profile", None)
        if lap[i] == last and prof is not None:
            queries.append((i, st, np.asarray(prof, dtype=float).copy()))

    snaps = list(getattr(getattr(rt, "_place_trace", None), "_snapshots", []) or [])
    if not snaps or len(queries) < 20:
        print("  [SKIP] след пуст или мало вопросов")
        return 1
    w = np.asarray([float(getattr(s, "weight", 1.0)) for s in snaps])
    print(f"снимков в следе: {len(snaps)} · значений {len(snaps) * snaps[0].phases.size:,}"
          f" при бюджете {rt._place_trace.max_values:,} ⇒ вытеснение НЕ ВКЛЮЧАЛОСЬ")
    print(f"вес снимка: медиана {np.median(w):.1f} · квартили {np.percentile(w, 25):.1f}/"
          f"{np.percentile(w, 75):.1f} · максимум {w.max():.0f}")
    for k in (1, 2, 3, 5):
        print(f"   вес ≥ {k}: {(w >= k).sum():>4} снимков ({(w >= k).mean():.0%})")
    print("   ⊙ вес 1 = встречено ОДИН раз и больше никогда — то, что по рамке должно умирать\n")

    # ── что станет с «где я», если оставить только подкреплённое ──────────────────────────────
    # ⚠ Ответ ищется среди снимков СТАРШЕ порога окна — так же, как в продакшене; иначе «ближайший»
    # окажется текущим кадром и любой урезанный след будет выглядеть идеальным.
    age = float(np.log(0.2) / np.log(0.85))
    ts = np.asarray([float(s.ts) for s in snaps])
    P = np.stack([np.asarray(s.phases, dtype=float) for s in snaps])
    print(f"{'оставлено':<14}{'снимков':>9}{'медиана, м':>12}{'90-й':>8}{'<10 м':>8}")
    rows = []
    for k in (1, 2, 3, 5):
        keep = np.where(w >= k)[0]
        if len(keep) < 10:
            continue
        errs = []
        for i, st, q in queries:
            ok = keep[ts[keep] <= st - age]
            if not len(ok):
                continue
            sim = np.cos(P[ok] - q[None, :]).mean(axis=1)
            f = step_frame.get(int(round(ts[ok[int(sim.argmax())]])))
            if f is not None:
                errs.append(float(np.hypot(*(xy[f] - xy[i]))))
        if len(errs) < 20:
            continue
        e = np.asarray(errs)
        rows.append((k, len(keep), float(np.median(e)), float((e < 10).mean())))
        print(f"{'вес ≥ ' + str(k):<14}{len(keep):>9}{np.median(e):>12.1f}"
              f"{np.percentile(e, 90):>8.1f}{(e < 10).mean():>8.0%}")
    if len(rows) >= 2:
        base, thin = rows[0], rows[-1]
        print(f"\n→ {'СЛЕД ИЗБЫТОЧЕН' if thin[3] > 0.9 * base[3] else 'урезание СТОИТ точности'}:"
              f" {base[1]} → {thin[1]} снимков ({thin[1] / base[1]:.0%}),"
              f" попаданий {base[3]:.0%} → {thin[3]:.0%}")
    print("⊙ Если подкреплённого хватает — бюджет не нужен как число: достаточно дать неподкреплённому")
    print("  УМИРАТЬ, и след сам сядет на ту плотность, которую держит повторная встреча.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
