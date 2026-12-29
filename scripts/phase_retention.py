"""Does the geometry left by a wave selectively preserve its shape?

Run in an isolated process. All interventions are on copies after training.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from memory.core import GRAIN_S
from memory.crystal import Resonator, lattice
from memory.field import BeliefCore
from scripts.expectation_modes import stimuli, train


def imprint(n, k, seed, count):
    b = BeliefCore(n, k_bonds=k, seed=seed)
    train(b, *stimuli(seed, n), "shared", count)
    wave, area = b.H.clone(), b.medium.area.clone()
    b.wake_at(b.lived_to + 7200., slept=7200.)
    if not torch.equal(b.medium.area, area):
        raise ValueError("Sleep modified the area; pre/post comparison must be separated")
    return wave, area, b.medium.sites.clone()


def scramble(wave, seed):
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0., 2*np.pi, wave.shape)
    return wave * wave.new_tensor(np.exp(1j*phase))


def width(lat, wave, area):
    """RMS frequency spread orthogonal to a common phase rotation."""
    v = lat.velocity(wave, area=area)
    power = wave.abs().square().sum(-1, keepdim=True)
    common = (wave.conj()*v).sum(-1, keepdim=True) / power
    return ((v - wave*common).abs().square().sum(-1) / power.squeeze(-1)).sqrt()


def observables(start, h):
    p, q = start.abs().square(), h.abs().square()
    p0, q0 = p.sum(-1), q.sum(-1)
    overlap = (start.conj()*h).sum(-1).abs().square() / (p0*q0)
    distance = .5*(p/p0[..., None] - q/q0[..., None]).abs().sum(-1)
    return torch.stack((overlap, distance, q0/p0), dim=-1)


def measure(lat, wave, area, steps, *, sites=None):
    """Freeze all edges unless sites are supplied for an isolated writing medium."""
    h = wave
    if sites is not None:
        medium = Resonator(lat, sites)
        medium.area = area.clone()
        medium.field = wave
    rows = []
    for _ in range(steps):
        if sites is None:
            h = lat.step(h, area=area)
        else:
            medium.step()
            h = medium.field
        rows.append(observables(wave, h))
    return torch.stack(rows).cpu().numpy()


def evolution(lat, wave, area, steps, *, reverse=False, interval=100):
    """Time-varying control. Flip the read sign throughout; write the same ordered turns.

    Measure both the survival of the launch pattern and local changes over an
    interval. A stationary new pattern need not resemble the launch pattern.
    """
    if steps < interval or interval <= 0 or steps % interval:
        raise ValueError("Expected a positive whole number of observation intervals")
    medium = Resonator(lat)
    medium.area = area.double().clone()
    start = h = last = wave.to(torch.complex128)
    rows = []
    for i in range(1, steps+1):
        d = -medium.area if reverse else medium.area
        new = lat.step(h, area=d)
        medium.record(h, new)
        h = new
        if i % interval == 0:
            d = -medium.area if reverse else medium.area
            f, tv, ratio = observables(start, h)
            recent = observables(last, h)[0]
            speed = lat.velocity(h, area=d).norm()/h.norm()
            rows.append(torch.stack((f, tv, ratio, recent, width(lat, h, d), d.norm(), speed)))
            last = h
    return [dict(t=(i+1)*interval*GRAIN_S, f=f, tv=tv, power=ratio,
                 recent=recent, sigma=sigma, strain=strain, speed=speed)
            for i, (f, tv, ratio, recent, sigma, strain, speed)
            in enumerate(torch.stack(rows).cpu().tolist())]


def summary(curve, sigma):
    f, tv, power = curve.T
    samples = sorted({i for i in (10, 50, 100, 267, 500, len(f)) if i <= len(f)})
    return dict(sigma=float(sigma), mean_f=float(f.mean()), mean_tv=float(tv.mean()),
                drift=float(np.max(np.abs(power - 1.))),
                samples=[dict(t=i*GRAIN_S, f=float(f[i-1]), tv=float(tv[i-1]),
                              power=float(power[i-1])) for i in samples])


def compare(lat, wave, own, other, sites, seed, steps, *, writing):
    # Same incoming field in each counterfactual. No normalization in the dynamics.
    h = wave.to(torch.complex128)
    pair = torch.stack((h, scramble(h, seed)))
    result = {}
    for name, area in (("plain", torch.zeros_like(own)), ("own", own),
                       ("other", other), ("reverse", -own)):
        d = area.double()
        sigma = width(lat, pair, d)
        curves = measure(lat, pair, d, steps)
        for j, prefix in enumerate(("", "scrambled_")):
            result[prefix+name] = summary(curves[:, j], sigma[j])
        if writing and name != "reverse":
            live = measure(lat, h, d, steps, sites=sites)
            result["writing_"+name] = summary(live, sigma[0])
    return result


def experiment(out, n, k, seeds, count, steps, *, writing, long_runs=0, controls=0):
    """Exchange geometries within disjoint pairs. Every geometry is used twice."""
    if len(seeds) % 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Expected disjoint pairs of seeds")
    out.mkdir(parents=True, exist_ok=False)
    lat = lattice(n, k, dt=GRAIN_S)
    for a, b in zip(seeds[::2], seeds[1::2]):
        pair = {seed: imprint(n, k, seed, count) for seed in (a, b)}
        for seed, donor in ((a, b), (b, a)):
            wave, own, sites = pair[seed]
            stats = compare(lat, wave, own, pair[donor][1], sites, seed, steps, writing=writing)
            row = dict(seed=seed, donor=donor, n=n, k=k, steps=steps, presentations=count,
                       power=float(wave.norm().square()), deformation=float(own.norm()), cases=stats)
            if seed in seeds[:long_runs]:
                row["evolution"] = {sign: evolution(lat, wave, own, 10000, reverse=sign == "reverse")
                                    for sign in ("forward", "reverse")}
            if seed in seeds[:controls]:
                random_wave = scramble(wave.to(torch.complex128), seed)
                row["scrambled"] = evolution(lat, random_wave, torch.zeros_like(own), 10000, reverse=True)
            (out / f"{seed}.json").write_text(json.dumps(row, indent=2, allow_nan=False), encoding="utf-8")
            print(seed, *(f"{name}={stats[name]['mean_f']:.6f}"
                          for name in ("plain", "own", "other", "reverse")), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--units", type=int, default=512)
    parser.add_argument("--bonds", type=int, default=16)
    parser.add_argument("--first", type=int, default=40)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--presentations", type=int, default=36)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--writing", action="store_true")
    parser.add_argument("--long-runs", type=int, default=0, help="First N seeds, 300 s with both read signs")
    parser.add_argument("--controls", type=int, default=0, help="First N seeds, 300 s with random phases and zero initial strain")
    args = parser.parse_args()
    if min(args.pairs, args.presentations, args.steps) < 1:
        parser.error("Expected positive counts")
    if any(x < 0 or x > 2*args.pairs for x in (args.long_runs, args.controls)):
        parser.error("Sample count outside the requested seed range")
    experiment(args.out, args.units, args.bonds, range(args.first, args.first+2*args.pairs),
               args.presentations, args.steps, writing=args.writing, long_runs=args.long_runs,
               controls=args.controls)


if __name__ == "__main__":
    main()
