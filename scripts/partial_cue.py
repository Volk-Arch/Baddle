"""Paired omissions at the physical eye or before its optical projector."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from memory.crystal import EYE
from memory.field import BeliefCore
from scripts.reciprocal import Material


def optical_frames(seed, shape):
    """Independent left and right currents. Only the pairing changes."""
    rng = np.random.default_rng(seed)
    half = shape[1] // 2
    a, y = rng.normal(size=(2, 2, int(np.prod(shape))//2))
    a /= np.linalg.norm(a, axis=-1, keepdims=True)*np.sqrt(2.)
    y /= np.linalg.norm(y, axis=-1, keepdims=True)*np.sqrt(2.)
    def pair(right):
        return np.concatenate([part.reshape(2, shape[0], half) for part in (a, right)], -1)
    return np.stack([pair(y), pair(y[::-1])]), pair(np.zeros_like(y)), y


def patterns(b, seed, source, *, distributed=False):
    """Two worlds have the same A and B marginals and opposite pairings."""
    rng = np.random.default_rng(seed)
    eye = b.medium.sites[EYE]
    w = len(eye)//2
    if source in ("contact", "volume"):
        if source == "volume":
            eye = torch.as_tensor(rng.permutation(b.n), device=eye.device)
            w = b.n//2
        a, y = b.H.new_tensor(np.exp(1j*rng.uniform(0., 2*np.pi, (2, 2, w)))).to(torch.complex128)
        frames = torch.stack([torch.cat((a, v), -1) for v in (y, y.flip(0))])
        cue = torch.cat((a, torch.zeros_like(a)), -1)
        return eye, frames, cue, lambda h: h[..., w:], y

    # The two halves are independent currents. Blank the missing rays BEFORE
    # projection. All inference happens at the physical eye. A linear readout
    # of the known optical basis is used only by the observer.
    shape = (2, 4) if len(eye) == 16 else (4, 8)
    size = int(np.prod(shape))
    left = np.arange(size).reshape(shape)[:, :shape[1]//2].ravel()
    right = np.setdiff1d(np.arange(size), left)
    raw_frames, raw_cues, y = optical_frames(seed, shape)

    def encode(raw):
        wave = b._eye_contact(raw, False)
        contact = wave if distributed else b.medium.terminal(wave, EYE)
        return contact.to(torch.complex128)*np.linalg.norm(raw)

    cue = torch.stack([encode(x) for x in raw_cues])
    frames = torch.stack([torch.stack([encode(x) for x in history]) for history in raw_frames])
    basis = torch.as_tensor(b.optical_basis(shape), device=eye.device)
    matrix = b.medium.terminal(b.medium.wire(basis.T, EYE), EYE).T.to(torch.complex128)
    if int(torch.linalg.matrix_rank(matrix)) != size:
        raise ValueError("Eye aperture cannot separate these input coordinates")
    if source == "pixels":
        # Observer calibrated once on individual columns, never on frames.
        # It has access to neither the missing input nor the trained bonds.
        columns = basis.norm(dim=0).double()/np.sqrt(b.n)
        decode = torch.linalg.pinv(matrix/columns).T[:, right]
        return eye, frames, cue, lambda h: h @ decode, cue.new_tensor(y)
    # Remove the entire visible subspace. A copy of the cue scores zero.
    q = torch.linalg.qr(matrix[:, left]).Q
    def residual(h):
        return h - (h @ q.conj()) @ q.T
    return eye, frames, cue, residual, residual(frames)


def scores(out, target):
    """Axes are time, world, cue, hidden coordinate. Never fit phase or gain."""
    def metrics(t):
        p = t.abs().square().sum(-1)
        q = out.abs().square().sum(-1)
        inner = (t.conj()*out).sum(-1)
        similarity = inner.abs().square()/(p*q).clamp_min(1.e-28)
        return torch.stack((similarity, q/p, (2.*inner.real-q)/p), -1)
    correct = torch.stack((target, target.flip(0))) if target.ndim == 2 else target
    match = metrics(correct)
    alt = metrics(correct.flip(0))
    return torch.cat((match, alt), -1)


def trial(b, seed, kind, source, presentations=8, steps=100, *, live=True, delay=7200.,
          traces=None, subdivisions=1, response=False):
    eye, frames, cue, observe, target = patterns(b, seed, source)
    m = Material(b._lat, kind, copies=2)
    ds = m.ds/subdivisions
    # At 1.2 s per frame, every history sees each half equally often.
    for i in range(presentations):
        for _ in range(40*subdivisions):
            m.step(drive=(eye, frames[:, i % 2]), ds=ds)
    m.dark(delay)
    out, directions = [], []
    for x in cue:
        # Fresh copies. No input outside the cue, no answer clamped to zero.
        test = Material(b._lat, kind, copies=2)
        for key in ("q", "p", "z", "pz", "x", "xz"):
            v = getattr(m, key, None)
            if v is not None:
                setattr(test, key, v.clone())
        test.h[:, eye] = x
        rows, signs = [], []
        for _ in range(steps):
            if response:
                old = test.h
                velocity = test.velocity(old)
            for _ in range(subdivisions):
                test.step(write=live, ds=ds)
            rows.append(test.h[:, eye])
            if response:
                reaction = test.velocity(old)-velocity
                change = test.h-old
                norm = old.abs().square().sum(-1)
                along = (change.conj()*reaction).sum(-1).real
                common = (change.conj()*old).sum(-1)*(old.conj()*reaction).sum(-1)/norm
                signs.append(torch.stack((along/norm, (along-common.real)/norm,
                                          test.h.abs().square().sum(-1)), -1))
        out.append(torch.stack(rows))
        if response:
            directions.append(torch.stack(signs))
    hidden = observe(torch.stack(out, dim=2))
    result = scores(hidden, target)
    if not bool(torch.isfinite(result).all()):
        raise FloatingPointError("Non-finite field")
    if traces is not None:
        traces.update(target=target.cpu().numpy(), output=hidden.cpu().numpy(),
                      cue=cue.cpu().numpy(), source_only=observe(cue).cpu().numpy())
        if response:
            traces["response"] = torch.stack(directions, dim=2).cpu().numpy()
    return result.cpu().numpy()


def summarize(paths):
    """Compare paired histories, giving every seed and time sample equal weight."""
    curves = np.stack([np.load(path) for path in paths])
    if not np.isfinite(curves).all():
        raise ValueError("Invalid observation")
    means = curves.mean(axis=1)
    win = means[..., 0] > means[..., 3]
    better = means[..., 2] > 0.
    summary = dict(seeds=len(paths), trials=win.size, closer=int(win.sum()),
                   matched_both_histories=int(win.all(axis=1).sum()),
                   energy_ratio=float(means[..., 1].mean()),
                   similarity=float(means[..., 0].mean()),
                   alternative=float(means[..., 3].mean()),
                   gain=float(means[..., 2].mean()),
                   gain_by_presentation=means[..., 2].mean(axis=(0, 1)).tolist(),
                   gain_last_sample=float(curves[:, -1, ..., 2].mean()),
                   better_than_zero=int(better.sum()))
    traces = [path.with_suffix(".npz") for path in paths]
    if all(p.is_file() for p in traces):
        reactions, leak = [], []
        for path in traces:
            with np.load(path) as trace:
                leak.append(float(np.abs(trace["source_only"]).max()))
                if "response" in trace:
                    reactions.append(trace["response"])
        summary["cue_leak_max"] = max(leak)
        if len(reactions) == len(paths):
            directions = np.stack(reactions)
            for i, key in enumerate(("reaction", "shape_reaction")):
                r = directions[..., i]
                both = (r.min(axis=1) < 0.) & (r.max(axis=1) > 0.)
                weight = float(np.abs(r).sum())
                summary[key] = dict(both_signs=int(both.sum()),
                                    positive_share=float(np.maximum(r, 0.).sum()/weight) if weight else None,
                                    both_and_closer_and_better=int((both & win & better).sum()))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--units", type=int, default=512)
    parser.add_argument("--bonds", type=int, default=16)
    parser.add_argument("--first", type=int, default=40)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--presentations", type=int, default=8)
    parser.add_argument("--kinds", nargs="+", default=["stock", "polar", "maxwell"])
    parser.add_argument("--subdivisions", type=int, default=1)
    parser.add_argument("--traces", action="store_true")
    parser.add_argument("--response", action="store_true")
    parser.add_argument("--sources", nargs="+", choices=["contact", "optical", "pixels", "volume"],
                        default=["contact", "pixels"])
    args = parser.parse_args()
    if args.presentations <= 0 or args.presentations % 2:
        parser.error("Use an even, positive number of presentations")
    if min(args.subdivisions, args.seeds) < 1:
        parser.error("Expected positive counts")
    args.out.mkdir(parents=True, exist_ok=False)
    for seed in range(args.first, args.first+args.seeds):
        b = BeliefCore(args.units, k_bonds=args.bonds, seed=seed)
        for source in args.sources:
            for kind in args.kinds:
                trace = {} if args.traces or args.response else None
                result = trial(b, seed, kind, source, args.presentations,
                               traces=trace, subdivisions=args.subdivisions, response=args.response)
                if trace is not None:
                    np.savez(args.out / f"{kind}-{source}-{seed}.npz", **trace)
                np.save(args.out / f"{kind}-{source}-{seed}.npy", result)
                print(seed, kind, source, result.mean((0, 1, 2)).round(5), flush=True)
    report = {f"{kind}-{source}": summarize(sorted(args.out.glob(f"{kind}-{source}-*.npy")))
              for kind in args.kinds for source in args.sources}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
