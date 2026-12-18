"""Вклад повторного чтения остатка и порядка частот. Изолированные записи без Piper."""
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from house.device import host_threads, torch_device
from memory import echo
from memory.field import BeliefCore

VOCAB = 64
TRIALS = 64


def first_pass(bc, row, width):
    """Независимая проверка пиков до первой контрволны."""
    torch, _ = torch_device()
    field = bc._bond_read(bc.MC, bc._row_phase(row))
    axis = bc.Z[row]
    field = axis * (field * axis.conj()).real.clamp_min(0)
    scores = torch.stack([(bc.Z[:VOCAB].conj() @ (field * bc._advance ** t)).real / bc.n
                          for t in range(width)], dim=1)
    limit = max(0.5, float(field.norm()) * math.sqrt(math.log(scores.numel())) / bc.n)
    height, winner = scores.max(0)
    return winner[height > limit].tolist()


def run(linear):
    rng = np.random.default_rng(42)
    bc = BeliefCore(n_units=512, k_bonds=16)
    torch, dev = torch_device()
    if linear:
        bc._advance = torch.exp(2j * math.pi * torch.arange(bc.n, device=dev) / bc.n)
    for j in range(VOCAB):
        bc._alloc(f"слово:{j}", rng.random(bc.n) * 2 * np.pi)
    first = full = 0
    for _ in range(TRIALS):
        # Стираем только MC тестового ядра, чтобы изолировать помеху внутри фразы.
        bc.MC.zero_()
        expected = rng.integers(VOCAB, size=32).tolist()
        times = np.cumsum(rng.integers(2, 9, size=len(expected)))
        times -= times[0]
        for cell, tick in zip(expected, times):
            bc._k = int(tick)
            echo.onset(bc, "radio", cell)
        bc._k += 1
        row = bc._r(bc.wrap(1, stream="radio"))
        bc._src.clear()
        first += first_pass(bc, row, len(expected)) == expected
        full += bc.replay_echo(row) == expected
    lags = torch.arange(1, bc.n + 1, device=dev)
    response = (bc._advance[:, None] ** lags).mean(0).abs()
    print("periodic" if linear else "golden", f"first={first}/{TRIALS} full={full}/{TRIALS}",
          f"return(N)={float(response[-1]):.5f} max={float(response.max()):.5f} lag={int(response.argmax())+1}")
    return first, full


if __name__ == "__main__":
    host_threads()
    for order in (False, True):
        before, after = run(order)
        assert after > before
