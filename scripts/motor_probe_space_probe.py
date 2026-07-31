"""motor_probe_space_probe — РАЗЛИЧАЕТ ли 6-мерный ключ ситуации, или он вырожден.

Вспоминание прожитого («как я справлялся, входя в такой же поворот на такой же скорости») идёт по
ключу из шести признаков, каждый уложен в [0, π] и сравнивается кольцевым сходством:

    gaze · gaze-trend · speed · looming · nearness · field-pressure

Мерено: сходство вспомненного 0.995 медиана — то есть похоже ВСЁ на ВСЁ, окрестность никогда не
пуста и никогда не далека. Отсюда `conf` не может быть ничем, кроме константы, а предсказание исхода
не коррелирует с исходом (−0.011). Прежде чем чинить формулу веса, надо знать, ЧТО именно вырождено:

  · разброс КАЖДОЙ оси (ось, стоящая на месте, не различает ничего и только разбавляет остальные);
  · распределение попарных сходств — где оно сидит и есть ли у него вообще хвост «непохоже»;
  · и сколько осей надо выбросить, чтобы сходство перестало быть 0.995.

⚠ Ось в [0, π] с разбросом ~0 — это не «признак постоянен», это признак, ВЫЧЕРПАННЫЙ шкалой:
`_ph(v, lo, hi)` зажимает в [lo, hi], и если живой диапазон уже границ, ось схлопывается.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/motor_probe_space_probe.py [кадров]
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
NAMES = ["взгляд", "тренд взгляда", "скорость", "looming", "близость", "давление поля"]
probes: list = []


def instrument():
    from core.action_log import ActionLog
    orig = ActionLog.query_similar

    def query_similar(self, probe, *a, **k):
        try:
            v = np.asarray(probe, dtype=float)
            if v.size == 6:
                probes.append(v.copy())
        except Exception:
            pass
        return orig(self, probe, *a, **k)
    ActionLog.query_similar = query_similar


def main():
    instrument()
    import inspect

    from api.runtime import Runtime
    from core.phase_memory import circular_similarity
    from process.metadrive_world import MetaDriveWorld

    rt = Runtime(auto_load=False)
    accepts = set(inspect.signature(rt.feed_video_frame).parameters)
    world = MetaDriveWorld(w=256, h=144, lights=[], seed=0)
    steer = throttle = 0.0
    for i in range(FRAMES):
        world.step(0.06, steer=steer, throttle=throttle, driven=True)
        frame = world.render()
        crashed, cspeed, kinds = world.take_hits()
        kw = dict(depth=world.depth, semantic=world.semantic, nav=float(world.nav_hint()),
                  depth_law=world.depth_law(), crashed=crashed, crash_speed=cspeed,
                  crash_kinds=kinds, g_lat=float(getattr(world, "g_lat", 0.0)),
                  g_lon=float(getattr(world, "g_lon", 0.0)),
                  skip_recall=True, dt=0.06, thin=(i % 3 != 0))
        tr = rt.feed_video_frame(frame, **{k: v for k, v in kw.items() if k in accepts})
        m = tr.get("motor") or {}
        steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))

    if len(probes) < 50:
        print(f"проб мало ({len(probes)})")
        return 1
    P = np.array(probes)
    print(f"ключей собрано: {len(P)} · шкала оси [0, π] = [0, {np.pi:.3f}]\n")
    print(f"{'ось':<16}{'медиана':>10}{'σ':>9}{'размах':>18}{'доля шкалы':>13}")
    for j, nm in enumerate(NAMES):
        c = P[:, j]
        print(f"{nm:<16}{np.median(c):>10.3f}{c.std():>9.3f}"
              f"{f'{c.min():.3f}…{c.max():.3f}':>18}{(c.max() - c.min()) / np.pi:>12.0%}")

    rng = np.random.default_rng(0)
    idx = rng.choice(len(P), size=min(400, len(P)), replace=False)
    S = P[idx]
    sims = np.array([circular_similarity(S[a], S[b])
                     for a in range(0, len(S), 2) for b in range(1, len(S), 2)])
    print(f"\nпопарное сходство СЛУЧАЙНЫХ ключей ({len(sims)} пар): "
          f"медиана {np.median(sims):.4f} · 10-й {np.percentile(sims, 10):.4f} · "
          f"мин {sims.min():.4f}")
    print(f"  доля пар «похоже» (≥0.99): {(sims >= 0.99).mean():.0%}  ·  "
          f"«непохоже» (<0.9): {(sims < 0.9).mean():.0%}")

    print("\nчто даёт КАЖДАЯ ось отдельно (сходство только по ней):")
    for j, nm in enumerate(NAMES):
        s1 = np.array([circular_similarity(S[a, j:j + 1], S[b, j:j + 1])
                       for a in range(0, len(S), 2) for b in range(1, len(S), 2)])
        print(f"  {nm:<16} медиана {np.median(s1):.4f} · доля <0.9: {(s1 < 0.9).mean():>4.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
