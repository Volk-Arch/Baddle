"""Can a new wave read the direction of a past cycle from physical edges alone?

python -m scripts.strain_memory scratchpad/strain --seeds 4
The observer compares paired histories. No diagnostic is fed back to Baddle.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg
import torch

from memory.crystal import EYE
from memory.field import BeliefCore
from scripts.expectation_modes import stimuli


def loops(lat, weights):
    """Imaginary interference between a direct hop and all two-hop detours.

    End-point phase conventions cancel. Use only the existing edges.
    """
    val = weights.cpu().numpy().astype(np.complex128)
    n, d = val.shape
    y = sparse.csr_matrix((val.ravel(), lat.neighbors.cpu().numpy().ravel(),
                           np.arange(0, n*d+1, d)), shape=(n, n))
    y.eliminate_zeros()
    paths = (y @ y).multiply(y.conjugate()).tocsr()
    # Keep output coordinates fixed when a sum of paths is exactly zero.
    rows, cols = np.nonzero(val)
    return np.asarray(paths[rows, lat.neighbors.cpu().numpy()[rows, cols]]).ravel().imag


def exposure(b, images, skin, first, step, cycles, port="contact"):
    """X Y Z X ... and X Z Y X ... have identical counts and boundaries."""
    for i in range(3 * cycles + 1):
        t = b.lived_to
        b.retina(images[(first + i*step) % 3], t, t+.3)
        b.feel(port, skin, t, t+.3, np.sqrt(b.n))
        b.live_to(t+.3)


def potential(lat, count):
    """Static Poisson analogue on the connected physical graph, zero mean gauge.

    Sources are supplied by the observer. The potential never drives the field.
    """
    w = lat.weights.cpu().numpy().astype(np.float64)
    n, d = w.shape
    adjacency = sparse.csr_matrix((w.ravel(), lat.neighbors.cpu().numpy().ravel(),
                                   np.arange(0, n*d+1, d)), shape=(n, n))
    laplacian = sparse.diags(w.sum(1)) - adjacency
    rhs = count - count.mean()
    phi, status = cg(laplacian, rhs, rtol=1e-10, atol=0.)
    if status != 0:
        raise RuntimeError(f"Poisson solve failed, status {status}")
    return phi - phi.mean()


def read_edges(lat, area, probe):
    """Probe the physical operator with no active field, MA, ME or assemblies."""
    weights = lat.edge_weights(area)
    direct = lat.step(probe, area=area)
    # For Y=Y0/(1-i*u), |Y-Y0|² = |Y0|²-|Y|². The left side avoids
    # subtracting nearly identical powers for a weak deformation.
    loss = (weights.to(torch.complex128)-lat.weights).abs().square().cpu().numpy()
    return dict(loop=loops(lat, weights),
                pulse=direct.cpu().numpy().astype(np.complex128),
                loss=loss, landscape=potential(lat, loss.sum(1)))


def cosine(a, b):
    denom = np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.vdot(a, b).real / denom) if denom else None


def compare(differences):
    return dict(norms=[float(np.linalg.norm(x)) for x in differences],
                cosines=[cosine(a, b) for a, b in itertools.combinations(differences, 2)])


def classify(pair, observation):
    """Signed distance to the bisector of the two templates from the first start."""
    delta = pair[0] - pair[1]
    power = np.vdot(delta, delta).real
    if not power:
        return None
    return float(np.vdot(delta, 2*observation-pair[0]-pair[1]).real / power)


def experiment(seed, units, bonds, cycles, distract=False):
    images, skin = stimuli(seed, units)
    base = BeliefCore(units, seed=seed, k_bonds=bonds)
    lat = base._lat
    # Same untrained pulse for all six histories of one input set.
    novel = np.linalg.qr(images.T, mode="complete")[0][:, -1]
    probe = torch.zeros_like(base.H)
    probe[base.medium.sites[EYE]] = base.medium.terminal(base._eye_contact(novel, False), EYE)
    probe /= probe.norm()
    clean = read_edges(lat, base.medium.area, probe)
    diffs = {key: [] for key in (*clean, "count", "potential")}
    scores = {key: [] for key in diffs}
    templates = {}
    other, other_skin = stimuli(seed+1000, units)
    checks, paths = {}, []
    for first in range(3):
        pair = []
        for step in (1, -1):
            b = BeliefCore(units, seed=seed, k_bonds=bonds)
            record = b.medium.record
            count = torch.zeros_like(b.H.real, dtype=torch.float64)

            def observe(old, new):
                prev = b.medium.area.clone()
                record(old, new)
                count.add_((b.medium.area-prev).abs().sum(dim=1))

            with patch.object(b.medium, "record", observe):
                exposure(b, images, skin[0], first, step, cycles)
                if distract and first != 0:
                    exposure(b, other, other_skin[0], 0, 1, cycles, port="other")
            before = b.medium.area.clone()
            b.wake_at(b.lived_to+7200., slept=7200.)
            area = b.medium.area
            if b.H.any() or b.expectation() is not None or not torch.equal(area, before):
                raise RuntimeError("Sleep did not preserve an isolated physical trace")
            # The pulse, loops, loss and landscape see only the frozen geometry.
            # Keep the unsigned history and its potential as separate controls.
            data = read_edges(lat, area, probe)
            data["count"] = count.cpu().numpy()
            data["potential"] = potential(lat, data["count"])
            paths.append(dict(first=first, step=step, strain=float(area.norm()),
                              pulse_change=float(np.linalg.norm(data["pulse"]-clean["pulse"])),
                              loop_norm=float(np.linalg.norm(data["loop"])),
                              count=float(data["count"].sum()),
                              potential_norm=float(np.linalg.norm(data["potential"]))))
            pair.append(data)
            if first == 0 and step == 1:
                reverse = read_edges(lat, -area, probe)
                checks = dict(reverse_loop_error=float(np.linalg.norm(reverse["loop"]+data["loop"])),
                              reverse_loss_error=float(np.linalg.norm(reverse["loss"]-data["loss"])),
                              reverse_landscape_error=float(np.linalg.norm(reverse["landscape"]-data["landscape"])),
                              reverse_pulse_delta=float(np.linalg.norm(reverse["pulse"]-data["pulse"])))
            del b
        for key in diffs:
            diffs[key].append(pair[0][key]-pair[1][key])
            if first == 0:
                templates[key] = (pair[0][key], pair[1][key])
            else:
                scores[key].extend(classify(templates[key], reading[key]) for reading in pair)
    return dict(units=units, bonds=bonds, seed=seed, cycles=cycles, paths=paths, checks=checks,
                distract=distract, scores=scores, contrasts={key: compare(v) for key, v in diffs.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--units", type=int, default=16384)
    parser.add_argument("--bonds", type=int, default=96)
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--distract", action="store_true",
                        help="Insert an unrelated history of equal duration before the held-out reads")
    args = parser.parse_args()
    if min(args.cycles, args.seeds) < 1:
        parser.error("Need positive counts")
    args.out.mkdir(parents=True, exist_ok=False)
    for seed in range(args.seeds):
        row = experiment(seed, args.units, args.bonds, args.cycles, args.distract)
        file = args.out / f"strain-{seed}.json"
        file.write_text(json.dumps(row, indent=2, allow_nan=False), encoding="utf-8")
        print(file.name, row["scores"], flush=True)


if __name__ == "__main__":
    main()
