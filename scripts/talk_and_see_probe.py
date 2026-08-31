"""Можно ли РАЗГОВАРИВАТЬ и всё-таки ВИДЕТЬ — или удержание мысли давит восприятие насмерть.

Царь-прогон показал: в диалоге субстрат держит 8-9 концептов на полном весе, то есть MIND_HOLD ≈ 1.0
весь разговор. Соперничество мысли (belief_core §8) при этом гейтит восприятие. Вопрос: остаётся ли
хоть что-то — и отпускает ли удержание само, когда ход закончился.

Три режима на одних и тех же кадрах:
  тихо          — никто ничего не держит (контроль);
  разговор ИДЁТ — удержание освежается до 1.0 на КАЖДОМ кадре (как в непрерывной реплике);
  ход закончен  — освежили один раз и отпустили: смотрим, за сколько кадров `_hold` стечёт.
"""
import os, sys
sys.path.insert(0, r"C:\git\Baddle")
import numpy as np
from api.runtime import Runtime
from core.belief_core import BeliefCore
from process.carla_host import nearness

D = r"C:\git\Baddle\media\carla_full"
frames = np.load(os.path.join(D, "frames.npy"), mmap_mode="r")
depths = np.load(os.path.join(D, "depths.npy"), mmap_mode="r")
K = 40


def run(mode):
    rt = Runtime(auto_load=False)
    rt.tick()
    bc = rt.substrate.belief_core
    if mode != "тихо":                       # 8 концептов в уме — столько держит субстрат в диалоге
        for j in range(8):
            bc.plant_node(f"мысль{j}", np.linspace(j, j + 6.0, bc.n) % (2 * np.pi))
    ids0 = len(getattr(rt, "_thing_views", None)._durable_chunks) if getattr(rt, "_thing_views", None) else 0
    holds, seen = [], 0
    for i in range(K):
        if mode == "разговор ИДЁТ":
            for j in range(8):
                bc._hold[f"мысль{j}"] = 1.0
        elif mode == "ход закончен" and i == 0:
            for j in range(8):
                bc._hold[f"мысль{j}"] = 1.0
        rt.feed_video_frame(np.asarray(frames[i], dtype=float))
        rt.tick()
        holds.append(float(getattr(BeliefCore, "MIND_HOLD", 0.0) or 0.0))
        seen += len(getattr(rt, "_object_last_seen", None) or [])
    ids1 = len(getattr(rt, "_thing_views", None)._durable_chunks) if getattr(rt, "_thing_views", None) else 0
    return holds, ids1 - ids0, seen


print(f"{'режим':>16} {'удержание (медиана)':>21} {'личностей':>11} {'узнано всего':>14}")
res = {}
for mode in ("тихо", "разговор ИДЁТ", "ход закончен"):
    h, born, seen = run(mode)
    res[mode] = h
    print(f"{mode:>16} {np.median(h):>21.3f} {born:>11} {seen:>14}")

h = res["ход закончен"]
print("\nкак стекает удержание после хода (кадр → MIND_HOLD):")
print("   " + " · ".join(f"{i}:{h[i]:.2f}" for i in (0, 1, 2, 4, 8, 16, 24, 39) if i < len(h)))
