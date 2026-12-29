"""Transfer only WaveMemory's local associative write/read to Baddle.

Optical projection, lattice and decoder are Baddle's. No catalogue, text,
candidate comparison, or separate code for the missing half in the material.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from memory.crystal import EYE
from memory.field import BeliefCore
from scripts.partial_cue import patterns, scores


def record(b, frames):
    """Unit writes of entire patterns. The only returned state is a bond array."""
    bonds = torch.zeros_like(b._MA_tot)
    for frame in frames:
        b._bond_write(bonds, frame, frame)
    return bonds


def read(b, bonds, cues):
    return torch.stack([b._bond_read(bonds, cue) for cue in cues])


def exposure(b, history, *, residual, repeats=4, pause=7200.):
    """Use Baddle's native load and layer transport on an isolated trace.

    One write per presented wave. The second arm writes the interference
    residual at each receiving node. Neither arm sees the test mask.
    """
    layers, total = b._new_trace()
    for _ in range(repeats):
        for wave in history:
            incident = wave-b._bond_read(total, wave) if residual else wave
            b._bond_write_both(layers[0], total, wave, incident)
    return total, b._water(b._mix(b._ladder(pause), layers))


def compare(b, seed):
    eye, frames, cue, decode, target = patterns(b, seed, "pixels", distributed=True)
    frames, cue = frames.to(b.H.dtype), cue.to(b.H.dtype)
    rows = {}

    def observe(name, response):
        hidden = decode(response[..., eye].to(torch.complex128))
        rows[name] = scores(hidden[None], target)[0].cpu().numpy()

    def sparse(x):
        out = torch.zeros_like(x)
        out[..., eye] = x[..., eye]
        return out

    # No light outside the physical terminals vs the same dense retinal wave
    # available at the input to Baddle's simultaneous-receptor pathway.
    for name, whole, partial in (("terminals", sparse(frames), sparse(cue)),
                                 ("distributed", frames, cue)):
        replies = []
        repeated = []
        for history in whole:
            bonds = record(b, history)
            replies.append(read(b, bonds, partial))
            # Test the same four presentations as in the dynamic experiment.
            # There is no decay, feedback or intensity correction here.
            for _ in range(3):
                for frame in history:
                    b._bond_write(bonds, frame, frame)
            repeated.append(read(b, bonds, partial))
        observe(name, torch.stack(replies))
        observe(name+"_four", torch.stack(repeated))
    for residual, name in ((False, "native_sum"), (True, "native_residual")):
        now, later = [], []
        for history in frames:
            first, second = exposure(b, history, residual=residual)
            now.append(read(b, first, cue))
            later.append(read(b, second, cue))
        observe(name, torch.stack(now))
        observe(name+"_paused", torch.stack(later))
    # Rigid relationships between the visible and hidden stimuli are absent
    # in this control: both histories get the same unrelated learned bonds.
    _, unrelated, _, _, _ = patterns(b, seed+1000, "pixels", distributed=True)
    other = record(b, unrelated[0].to(b.H.dtype))
    observe("foreign", read(b, other, cue).expand(2, -1, -1))
    return rows


def summarize(samples):
    report = {}
    for name in samples[0]:
        x = np.stack([row[name] for row in samples])
        if not np.isfinite(x).all():
            raise FloatingPointError(name)
        correct = x[..., 0] > x[..., 3]
        report[name] = dict(trials=correct.size, closer=int(correct.sum()),
                            both=int(correct.all(axis=1).sum()),
                            mean_f=float(x[..., 0].mean()), alternative_f=float(x[..., 3].mean()),
                            energy_ratio=float(x[..., 1].mean()), gain=float(x[..., 2].mean()),
                            better_than_zero=int((x[..., 2]>0.).sum()))
    return report


def capacity(b, seed, counts=(2, 4, 8, 16, 40), widths=(1, 2, 4)):
    """Vary the visible prefix without changing a single training wave.

    Columns are independent random currents with identical power. The
    observer ranks alternatives only AFTER reading all the missing rays.
    """
    if len(b.medium.sites[EYE]) < 32:
        raise ValueError("The 4x8 grid needs at least 32 optical terminals")
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(max(counts), 4, 8))
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)*np.sqrt(8.)
    def encode(frame):
        return b._eye_contact(frame, False)*np.linalg.norm(frame)
    training = torch.stack([encode(frame) for frame in raw])
    basis = torch.as_tensor(b.optical_basis((4, 8)), device=b.H.device)
    mat = b.medium.terminal(b.medium.wire(basis.T, EYE), EYE).T.to(torch.complex128)
    if int(torch.linalg.matrix_rank(mat)) != 32:
        raise ValueError("Insufficient rank")
    decoder = torch.linalg.pinv(mat/(basis.norm(dim=0).double()/np.sqrt(b.n))).T
    cases = {}
    for width in widths:
        visible = raw.copy()
        visible[:, :, width:] = 0.
        cue = torch.stack([encode(frame) for frame in visible])
        target = decoder.new_tensor(raw[:, :, width:].reshape(len(raw), -1))
        index = np.arange(32).reshape(4, 8)[:, width:].ravel()
        cases[width] = cue, target, decoder[:, index]
    rows = []
    for count in counts:
        _, stored = exposure(b, training[:count], residual=True)
        for width, (cue, target, hidden) in cases.items():
            reply = read(b, stored, cue[:count])
            prediction = b.medium.terminal(reply, EYE).to(hidden.dtype) @ hidden
            truth = target[:count]
            energy = truth.abs().square().sum(-1)
            power = prediction.abs().square().sum(-1)
            similarity = (prediction @ truth.conj().T).abs().square()
            similarity /= (power[:, None]*energy).clamp_min(1.e-28)
            # A tie with a distractor does not count as a unique hit.
            rank = (similarity >= similarity.diagonal()[:, None]).sum(-1)
            gain = 1.-(truth-prediction).abs().square().sum(-1)/energy
            rows.append(dict(seed=seed, count=count, visible=width,
                             top1=int((rank == 1).sum()), top3=int((rank <= 3).sum()),
                             mean_f=float(similarity.diagonal().mean()),
                             gain=float(gain.mean()), positive=int((gain > 0.).sum())))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--units", type=int, default=16384)
    parser.add_argument("--bonds", type=int, default=96)
    parser.add_argument("--first", type=int, default=40)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--capacity", action="store_true")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("Expected a positive number of seeds")
    args.out.mkdir(parents=True, exist_ok=False)
    samples, sweep = [], []
    for seed in range(args.first, args.first+args.seeds):
        b = BeliefCore(args.units, k_bonds=args.bonds, seed=seed)
        if args.capacity:
            sweep.extend(capacity(b, seed))
        sample = compare(b, seed)
        np.savez(args.out/f"{seed}.npz", **sample)
        samples.append(sample)
    summary = json.dumps(summarize(samples), indent=2, allow_nan=False)
    (args.out/"summary.json").write_text(summary, encoding="utf-8")
    if sweep:
        (args.out/"capacity.json").write_text(json.dumps(sweep, indent=2, allow_nan=False), encoding="utf-8")
    print(summary)
