"""Separate the learned return spectrum, its excitation and the physical field.

Run with python -m scripts.expectation_spectrum scratchpad/spectrum --seeds 4
All interventions are on copies. No eigensolver is part of the organism.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigsh
import torch

from memory.field import BeliefCore
from scripts.expectation_modes import balance, stimuli, train


def operator(bc):
    """Build only B. Apply B B* minus its diagonal without forming the product."""
    lat = bc._lat
    n, k = lat.n, lat.k
    w = (bc._MA_tot + bc._ME_tot).cpu().numpy().astype(np.complex128) / k
    w /= np.sqrt(1. + (np.abs(w)**2).sum(axis=1, keepdims=True))
    b = sparse.csr_matrix((w.ravel(), lat.nbr.cpu().numpy().ravel(),
                           np.arange(0, (n+1)*k, k)), shape=(n, n))
    bt = b.getH().tocsr()
    diagonal = (np.abs(w)**2).sum(axis=1)

    def mv(x):
        x = x.reshape(n)
        return b @ (bt @ x) - diagonal * x

    return LinearOperator((n, n), matvec=mv, rmatvec=mv, dtype=w.dtype)


def spectrum(bc, wave, target):
    """Leading algebraic eigenvalues with independent starting vector and residuals."""
    op = operator(bc)
    rng = np.random.default_rng(0)
    start = rng.normal(size=bc.n) + 1j*rng.normal(size=bc.n)
    values, modes = eigsh(op, k=4, which="LA", v0=start, tol=1e-9)
    order = np.argsort(-values)
    values, modes = values[order], modes[:, order]
    errors = np.linalg.norm(op @ modes - modes*values, axis=0)

    def overlaps(r):
        x = r.cpu().numpy().astype(op.dtype)
        x /= np.linalg.norm(x)
        p = np.abs(modes.conj().T @ x)**2
        gain = float(np.vdot(x, op @ x).real)
        return dict(weights=p.tolist(), gain=gain, leading=values[0]*p[0],
                    remainder=gain-float(values @ p))

    result = dict(values=values.tolist(), errors=errors.tolist(),
                  initial=overlaps(wave), contact=overlaps(target))
    return result, wave.new_tensor(modes[:, 0])


def parallel(wave, mode):
    return mode * (torch.vdot(mode, wave) / torch.vdot(mode, mode))


def split(wave, mode):
    """Parallel and orthogonal initial conditions at the original total power."""
    top = parallel(wave, mode)
    other = wave - top
    if min(float(top.norm()), float(other.norm())) == 0.:
        raise ValueError("Both directions must be excited for an equal-power split")
    return {key: v * (wave.norm()/v.norm()) for key, v in (("top", top), ("rest", other))}


def cue(b, image):
    t = b.lived_to
    b.retina(image, t, t+.3)
    b.live_to(t+.6)


def trial(b, target, end, wave=None):
    if wave is not None:
        b._pending = wave.clone() if b._absorbed is None else wave + b._absorbed
    x = b.expectation().clone()
    initial = balance(b, x)
    b.live_to(end)
    r = b.expectation()
    return dict(gain=initial["gain"], fraction=initial["fraction"],
                start=float(torch.vdot(target, x).real/b.n),
                contact=float(torch.vdot(target, r).real/b.n),
                projection=float(torch.vdot(x, r).real/x.norm().square()),
                power=float((r.norm()/x.norm()).square()))


def distance(a, b):
    return float((a-b).norm()/a.norm())


def experiment(seed, units, bonds, case, trace=None):
    b = BeliefCore(units, seed=seed, k_bonds=bonds)
    images, skin = stimuli(seed, b.n)
    target, _ = train(b, images, skin, case, 36)
    t = b.lived_to
    if trace is not None:
        np.save(trace, b.medium.area.cpu().numpy())
    altered = deepcopy(b)
    altered.medium.area.zero_()
    cue(altered, images[0])
    cue(b, images[0])
    wave = b.expectation().clone()
    result, mode = spectrum(b, wave, target)
    delta = dict(field=distance(b.H, altered.H), expectation=distance(wave, altered.expectation()))
    variants = {name: trial(deepcopy(b), target, t+12., initial)
                for name, initial in split(wave, mode).items()}
    # Keep the original coefficient too. It tests whether this very component
    # survives on its own when it is lost in a mixture, without rescaling it.
    top = parallel(wave, mode)
    variants["unscaled_top"] = trial(deepcopy(b), target, t+12., top)
    variants["original"] = trial(b, target, t+12.)
    variants["original"]["top_retained"] = float(
        torch.vdot(top, b.expectation()).real/top.norm().square())
    variants["erased"] = trial(altered, target, t+12.)
    late = dict(field=distance(b.H, altered.H),
                expectation=distance(b.expectation(), altered.expectation()))
    return dict(seed=seed, units=units, bonds=bonds, case=case, spectrum=result,
                initial_delta=delta, late_delta=late, variants=variants)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--units", type=int, default=16384)
    parser.add_argument("--bonds", type=int, default=96)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--cases", nargs="+", choices=("shared", "repeat", "distinct", "opposite"),
                        default=["shared"])
    parser.add_argument("--traces", action="store_true", help="Export the physical edge traces")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("Need a positive number of seeds")
    args.out.mkdir(parents=True, exist_ok=False)
    for seed in range(args.seeds):
        for case in args.cases:
            file = args.out / f"{case}-{seed}.json"
            row = experiment(seed, args.units, args.bonds, case,
                             trace=file.with_suffix(".npy") if args.traces else None)
            file.write_text(json.dumps(row, indent=2, allow_nan=False), encoding="utf-8")
            print(file.name, row["spectrum"]["values"][0],
                  {k: round(v["projection"], 5) for k, v in row["variants"].items()}, flush=True)


if __name__ == "__main__":
    main()
