"""Перенос между ракурсами. Один непрерывный показ, затем только чтение."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memory.field import BeliefCore, GRAIN_S, THING, WORD
from memory.hippocampus import Hippocampus
from memory.night import SLEEP_S
from memory.perirhinal import Familiarity
from memory.timewaves import observe


def image(points, angle):
    """Ортографическая проекция 3D облака с мягкими пятнами разной яркости."""
    x, y = np.mgrid[-1:1:24j, -1:1:24j]
    u, v, d, w = points.T
    a = np.radians(angle)
    j = u * np.cos(a) + d * np.sin(a)
    gray = (np.exp(-((x[..., None]-j)**2 + (y[..., None]-v)**2) / .035) * w).sum(-1)
    return gray.ravel()


def experiment(seed, grains, prior=None, sleep=False):
    rng = np.random.default_rng(seed)
    a, b = rng.uniform(-.70, .70, (2, 24, 4))
    near, twin = b.copy(), b.copy()
    near[:12], twin[:22] = a[:12], a[:22]
    train = np.arange(-40, 41, 10)
    unseen = range(-35, 36, 10)
    trials = [(a, unseen), (a, (-55, 55)), (near, unseen), (twin, unseen), (b, unseen)]
    frames = [image(a, angle) for angle in train]
    frames += [image(obj, angle) for obj, angles in trials for angle in angles]
    bc = BeliefCore(n_units=2048, k_bonds=32)
    if prior is None:
        codes = np.stack(frames)
    else:
        import torch
        cortex = Familiarity()
        context = np.random.default_rng(seed + 10000)
        for _ in range(prior):
            cortex.code(image(context.uniform(-.70, .70, (24, 4)), 0))
        recorded = torch.stack([cortex.code(frame, continuing=i > 0, dt=grains * GRAIN_S)
                                for i, frame in enumerate(frames[:len(train)])])
        codes = torch.cat((recorded, cortex.codes(frames[len(train):])))
    waves = bc.project_rows(codes).cpu().numpy()
    dt = grains * GRAIN_S
    for i, wave in enumerate(waves[:len(train)]):
        key = bc.input(THING, wave, i*dt, (i+1)*dt, onset=i == 0)
        bc.live_to((i+1)*dt)
    if sleep:
        # Посторонние события дают следу уйти из активной памяти обычным путём.
        noise = np.random.default_rng(seed + 20000)
        for _ in range(40):
            t = bc.lived_to
            bc.input(WORD, noise.uniform(0, 2*np.pi, bc.n), t, t+.30)
            bc.live_to(t+.30)
            if key not in bc:
                break
        if key in bc or len(bc.episodes) != 1:
            raise RuntimeError(f"seed {seed}: ожидалась передача одного вида в гиппокамп")
        t = bc.lived_to
        Hippocampus().replay(bc, SLEEP_S)
        bc.wake_at(t, slept=SLEEP_S)
        r, = bc._views
    else:
        r = bc._r(key)
    ordered = bc._views[r]
    scores = []

    def trace_for(indices):
        trace = None
        for i in indices:
            trace = observe(trace, bc._z(waves[i]), bc._lat.omega, dt)
        return trace

    for trace in (None, trace_for(rng.permutation(len(train))), trace_for(reversed(range(len(train)))), ordered):
        if trace is None:
            bc._views.clear()
        else:
            bc._views[r] = trace
        queries = iter(waves[len(train):])
        scores.append([sum(bc.explain(THING, next(queries))[2] for _ in angles) for _, angles in trials])
    return np.array(scores), np.array([len(angles) for _, angles in trials])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--grains", type=int, choices=range(1, 10), default=3)
    parser.add_argument("--prior", type=int, help="Включить зрительную кору с указанным числом прежних видов")
    parser.add_argument("--sleep", action="store_true", help="Проверять после ухода вида в гиппокамп и ночного повтора")
    args = parser.parse_args()
    runs, counts = zip(*(experiment(seed, args.grains, args.prior, args.sleep)
                         for seed in range(args.start, args.start+args.count)))
    print("Промежуточные, за пределами, общих 12/24, общих 22/24, посторонние")
    for label, result in zip(("Знакомость LCA", "Перемешано", "Назад", "По времени"), np.sum(runs, axis=0)):
        print(label, result, "из", np.sum(counts, axis=0))
