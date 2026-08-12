"""drive_determinism_probe — можно ли сделать заезд ДЕТЕРМИНИРОВАННЫМ.

Проблема методики (Игорь 07-28): «мы каждый раз получаем разные результаты, потому что тесты не
детерминированы» — и потому каждый вопрос стоил 15-минутного прогона, чтобы усреднить дрожь. Мир
seeded (`MetaDriveWorld(seed=)`, светофор от его же rng), субстрат тоже (`phase_dynamics`, `couplings`,
`belief_core` берут сид). А вот МОТОР берёт ГЛОБАЛЬНЫЙ генератор:

    _np.random.normal(0.0, 0.06·(1−conf)·√rel)     # шум руля
    _np.random.normal(0.0, amp·√rel)               # разброс газа

Глобальный `np.random` фиксируется одной строкой `np.random.seed(N)`. Проба проверяет, ХВАТАЕТ ли
этого: два одинаковых прогона в одном процессе сравниваются по траектории бит в бит. Если совпало —
у нас появился точный харнесс, и A/B перестаёт стоить четверть часа. Если нет — печатается, на каком
кадре разошлось, и это адрес следующего незасеянного источника.

Run: PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/drive_determinism_probe.py [кадров]
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402

FRAMES = int(sys.argv[1]) if len(sys.argv) > 1 else 300
SEED = int(os.environ.get("DD_SEED", 0))


def run(seed_global: bool):
    import inspect

    from api.runtime import Runtime
    from process.metadrive_world import MetaDriveWorld

    if seed_global:
        from utils.determinism import pin
        pin()                                 # numpy + torch/cuDNN — см. utils/determinism.py
    rt = Runtime(auto_load=False)
    accepts = set(inspect.signature(rt.feed_video_frame).parameters)
    world = MetaDriveWorld(lights=None, seed=SEED)
    out, steer, throttle = [], 0.0, 0.0
    for i in range(FRAMES):
        world.step(0.06, steer=steer, throttle=throttle)
        frame = world.render()
        crashed, cspeed, kinds = world.take_hits()
        kw = dict(depth=None, semantic=world.semantic, nav=float(world.nav_hint()),
                  depth_law=world.depth_law(), crashed=crashed, crash_speed=cspeed,
                  crash_kinds=kinds, g_lat=float(getattr(world, "g_lat", 0.0)),
                  g_lon=float(getattr(world, "g_lon", 0.0)),
                  skip_recall=True, dt=0.06, thin=(i % 3 != 0),
                  frame_right=(None if i % 3 else world.render_right()))
        tr = rt.feed_video_frame(frame, **{k: v for k, v in kw.items() if k in accepts})
        m = tr.get("motor") or {}
        steer = float(m.get("steer", 0.0)); throttle = float(m.get("throttle", 0.0))
        out.append((steer, throttle, float(world.car_x), float(world.speed)))
    return np.array(out, dtype=float)


def compare(label, a, b):
    if a.shape != b.shape:
        print(f"  {label}: разная длина")
        return
    same = np.all(a == b, axis=1)
    if same.all():
        print(f"  {label}: СОВПАЛО бит в бит на всех {len(a)} кадрах ✓")
        return
    first = int(np.argmin(same))
    d = np.abs(a - b)
    print(f"  {label}: разошлось с кадра {first} · макс |Δ| руль {d[:, 0].max():.3g} · "
          f"газ {d[:, 1].max():.3g} · car_x {d[:, 2].max():.3g}")


def main():
    import hashlib

    if os.environ.get("DD_ONE"):
        # ОДИН прогон + отпечаток — чтобы сравнить МЕЖДУ ПРОЦЕССАМИ (cuDNN выбирает алгоритм по
        # таймингам, и внутрипроцессный детерминизм этого не ловит)
        a = run(True)
        h = hashlib.sha1(np.round(a, 9).tobytes()).hexdigest()[:16]
        print(f"кадров {len(a)} · отпечаток траектории {h} · "
              f"итог car_x {a[-1, 2]:+.6f} · speed {a[-1, 3]:.6f}")
        return 0
    print(f"кадров {FRAMES} · сид мира {SEED}\n")
    print("БЕЗ фиксации глобального генератора (как сейчас гоняются все пробы):")
    compare("два прогона", run(False), run(False))
    print("\nС `np.random.seed(12345)` + пином torch/cuDNN:")
    compare("два прогона", run(True), run(True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
