"""Путь от A к C через общий опыт с B. Проверка без изображений и внешних данных."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from house.device import host_threads
from memory.field import BeliefCore, THING, WORD, GRAIN_S

PULSE = 8


def train(seed, route):
    bc = BeliefCore(2048, k_bonds=32)
    bc._use_labels = False
    a, b, c, other = np.random.default_rng(seed).uniform(0, 2*np.pi, (4, 2, bc.n))
    end = PULSE * GRAIN_S
    bridge = set()
    # Одинаковые число, длительность и порядок показов. Быстрое поле между ними погашено.
    for _ in range(4):
        for i in range(2):
            bc.wake_at(0)
            bc.input(WORD, a[i], 0, end, stream="a")
            bridge.add(bc.input(WORD, b[i], 0, end, stream="b"))
            bc.live_to(end)
            bc.wake_at(0)
            bc.input(WORD, (other[i] if route is None else b[i ^ route]), 0, end, stream="b")
            bc.input(THING, c[i], 0, end)
            bc.live_to(end)
    bc.wake_at(0)
    return bc.to_dict(), a, b, c, bridge


def read(bc, cue, b, c):
    bc.wake_at(0)
    bc.input(WORD, cue, 0, PULSE * GRAIN_S, stream="a")
    rows = []
    for t in range(1, 2*PULSE+1):
        bc.live_to(t * GRAIN_S)
        rows.append([*bc.tuned(WORD, b), *bc.tuned(THING, c)])
    return np.array(rows)


def compare(state, cue, b, c, bridge):
    # Ответ полного поля и два вмешательства при чтении той же памяти.
    full = read(BeliefCore.from_dict(state), cue, b, c)
    bc = BeliefCore.from_dict(state)
    with patch.object(bc, "counterwave", lambda x, prediction: (x, None, x)):
        silent = read(bc, cue, b, c)
    bc = BeliefCore.from_dict(state)
    rows = [bc._r(key) for key in bridge]
    feed = bc._wave_feed

    def cut(out, m):
        v = out.clone()
        v[rows] = 0
        return feed(v, m)

    with patch.object(bc, "_wave_feed", cut):
        blocked = read(bc, cue, b, c)
    return np.stack([full, silent, blocked])


def main():
    host_threads()
    for route in (0, 1, None):
        results = []
        for seed in range(100, 108):
            state, a, b, c, bridge = train(seed, route)
            for i in range(2):
                j = i ^ (route or 0)
                w = compare(state, a[i], b, c, bridge)
                results.append(w[:, :, [i, 2+j]] - w[:, :, [1-i, 3-j]])
        r = np.array(results)
        print("route", route, "bridge positive", (r[:, 0, :PULSE, 0].max(1) > 0).sum())
        print("max change in silence without return", np.abs(r[:, 0, PULSE:] - r[:, 1, PULSE:]).max())
        for mode, field in zip(("full", "no return", "no B feed"), r.transpose(1, 0, 2, 3)):
            for k in (PULSE-1, PULSE, 2*PULSE-1):
                d = field[:, k, 1]
                print(mode, k+1, "correct, wrong, tie", (d > 0).sum(), (d < 0).sum(), (d == 0).sum(), flush=True)


if __name__ == "__main__":
    main()
