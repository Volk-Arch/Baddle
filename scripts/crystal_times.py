"""Independent probe of free propagation and emission. No settings feed back into the runtime."""
import json

import numpy as np

from memory.field import BeliefCore, GRAIN_S
from memory.thought import Thought


def measure():
    bc = BeliefCore(n_units=512, k_bonds=16)
    lat = bc._lat
    # Only the observer diagonalises this small test sample.
    matrix = np.zeros((bc.n, bc.n))
    np.add.at(matrix, (np.arange(bc.n)[:, None], lat.neighbors.cpu().numpy()), lat.weights.cpu().numpy())
    values, modes = np.linalg.eigh(matrix)
    rank = np.argsort(np.abs(values))
    rows = []
    for index in (rank[len(rank) // 2], rank[-1]):
        initial = bc.H.new_tensor(modes[:, index] * np.sqrt(bc.n))
        # Equal energy and identical lattice. No forcing or readout clock.
        bc = BeliefCore(n_units=512, k_bonds=16)
        bc.H.copy_(initial)
        elapsed = 30 * GRAIN_S
        bc.live_to(elapsed)
        angle = float((initial.conj() @ bc.H).angle())
        # A free assembly at the corresponding phase can extinguish through
        # phase dispersion, membrane competition or fatigue.
        bc = BeliefCore(n_units=512, k_bonds=16)
        bc._alloc("probe", np.angle(modes[:, index] + 0j))
        bc.H.copy_(initial)
        trace = bc.live_to(300 * GRAIN_S, with_activity=True)
        paths = Thought().moment(trace)
        rows.append(dict(eigenvalue=float(values[index]),
                         predicted_rad_s=float(-lat.omega * values[index]),
                         measured_rad_s=angle / elapsed,
                         first_emission_s=paths[0]["seconds"] if paths else None,
                         first_onset_s=paths[0]["at"][0] if paths else None))
    return rows


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
