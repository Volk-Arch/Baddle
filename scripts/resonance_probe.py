"""Signed continuation after a physical cue. No named assemblies or motor ports.

Training presents two equally frequent triplets. Cross their endings, keeping
all receptor identities and powers fixed. The only difference in the passive
control is an open internal return wire. Measure every branch before giving
the last input. The observer never writes a desired field into the medium.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["OMP_NUM_THREADS"] = "1"
    if "--full" not in sys.argv:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from house.device import torch_device
from memory.core import GRAIN_S, TAU_S
from memory.crystal import EAR
from memory.field import BeliefCore
from scripts.checks import pin


T = round(TAU_S / GRAIN_S)
LETTERS = "ABCXYZD"


class OpenCircuit(BeliefCore):
    def _recurrent_current(self, rest, pressure):
        return rest * 0.


def inputs(bc):
    torch, _ = torch_device()
    phases = np.random.default_rng(bc.seed).uniform(0, 2*np.pi, (len(LETTERS), bc.n))
    return torch.stack([bc._z(p) for p in phases])


def tick(bc, stimulus=None):
    if stimulus is not None:
        bc.incident(stimulus, 1., fresh=stimulus)
    bc.live_to(bc.lived_to + GRAIN_S)


def learn(bc, z, repeats, crossed):
    endings = (5, 2) if crossed else (2, 5)
    for i in range(repeats):
        for pair in (i % 2, 1 - i % 2):
            for j in (3 * pair, 3 * pair + 1, endings[pair]):
                tick(bc, z[j])
            tick(bc)  # no transition across triplets
    if bc._m or bc.MM is not None or bc.H_goal is not None:
        raise RuntimeError("Unexpected assembly, actuator or goal")
    bc.wake_at(0.)


def read(bc, z, start):
    r = bc.expectation()
    projected = (z.conj() @ bc.medium.wire(r, EAR, adjoint=True)).real / bc.n
    return dict(t=round(bc.lived_to - start, 8), energy=float(r.norm().square()) / bc.n,
                heat=float(bc._heat) if bc._heat is not None else 0.,
                loss=float(bc.holding_loss), supply=float(bc.return_energy),
                released=float(bc.confirmed_energy), **dict(zip(LETTERS, projected.tolist(), strict=True)))


def branch(bc, z, distraction=None, *, end=4*T, sample=10):
    tick(bc, z[0])
    trace = [read(bc, z, GRAIN_S)]
    for k in range(1, end+1):
        tick(bc, z[distraction] if distraction is not None and T < k <= T+10 else None)
        if k % sample == 0 or k == end:
            trace.append(read(bc, z, GRAIN_S))
    if bc._front is not None or bc._m or bc.MM is not None:
        raise RuntimeError("The silent interval acquired a sensory or motor source")
    return trace


def finish(bc, z, target, other):
    """One final grain from a common state, no intervening write or ageing.

    The previous front is empty and each trial has only one receptor. Thus
    neither MA nor ME can be written on this grain. Use fresh active buffers
    for each trial, sharing only the identical learned readout tensors.
    """
    from copy import copy
    if bc._front is not None:
        raise ValueError("Final tick must start in silence")
    result = {}
    for name, signal in (("silence", None), ("expected", z[target]), ("other", z[other]),
                         ("opposite", -z[target]), ("novel", z[6])):
        test = copy(bc)
        test.medium = copy(bc.medium)
        test.medium.area = bc.medium.area.clone()
        test.medium.field = bc.medium.field.clone()
        test._incident = []
        for attr in ("_pending", "_absorbed", "_polarization"):
            wave = getattr(bc, attr)
            if wave is not None:
                setattr(test, attr, wave.clone())
        tick(test, signal)
        row = read(test, z, GRAIN_S)
        row["confirmed"] = row["released"] - float(bc.confirmed_energy)
        row["target"] = row[LETTERS[target]]
        result[name] = row
    return result


def fresh_copy(memory, cls=BeliefCore):
    bc = cls(n_units=memory.n, k_bonds=memory._lat.k, seed=memory.seed,
             coupled=memory.medium.basis is not None, sites=memory.medium.sites)
    bc.ME.copy_(memory.ME)
    bc.MA.copy_(memory.MA)
    bc._refresh()
    return bc


def recovery(memory, z, target, other):
    """Present real success or a different ending. Recheck after silence."""
    records = {}
    for name, sequence in (("both", (1, target)), ("wrong_end", (1, other)),
                           ("ending_only", (target,))):
        bc = fresh_copy(memory)
        start = branch(bc, z)[-1]
        if records and start != records["both"]["before"]:
            raise RuntimeError("The histories before confirmation diverged")
        for index in sequence:
            tick(bc, z[index])
        after = read(bc, z, GRAIN_S)
        bc.live_to(8*TAU_S + GRAIN_S)
        records[name] = dict(before=start, measured=after, later=read(bc, z, GRAIN_S))
        del bc
    return records


def evaluate(seed, repeats, crossed, full):
    pin(seed)
    shape = {} if full else dict(n_units=512, k_bonds=16)
    memory = BeliefCore(seed=seed, **shape)
    z = inputs(memory)
    learn(memory, z, repeats, crossed)
    target, other = (5, 2) if crossed else (2, 5)
    records = {}
    for name, cls, distract in (("passive", OpenCircuit, None), ("quiet", BeliefCore, None),
                                ("novel", BeliefCore, 6), ("rival", BeliefCore, 3)):
        bc = fresh_copy(memory, cls)
        trace = branch(bc, z, distract)
        endings = finish(bc, z, target, other)
        records[name] = dict(trace=trace, endings=endings)
        del bc
    if any(v["trace"][0] != records["quiet"]["trace"][0] for v in records.values()):
        raise RuntimeError("Different initial predictions")
    return dict(seed=seed, crossed=crossed, target=LETTERS[target], other=LETTERS[other], records=records,
                recovery=recovery(memory, z, target, other))


def summarize(rows):
    result = {}
    for case in rows[0]["records"]:
        samples = []
        for row in rows:
            record = row["records"][case]
            trace, end = record["trace"], record["endings"]
            start, last = trace[0], trace[-1]
            c, foil = row["target"], row["other"]
            samples.append(dict(initial_b=start["B"], final_b=last["B"], initial_c=start[c],
                                final_c=last[c], foil=last[foil], signed_hit=last[c] > max(0., last[foil]),
                                new_c=last[c]-start[c], cost=last["loss"], returned=last["supply"],
                                retention=last["energy"]/start["energy"] if start["energy"] else 0.,
                                selective=end["expected"]["confirmed"] > max(
                                    end[k]["confirmed"] for k in ("other", "opposite", "novel")),
                                before=end["silence"]["target"], after=end["expected"]["target"],
                                mismatch=end["other"]["target"]))
        result[case] = {}
        for key in samples[0]:
            values = [sample[key] for sample in samples]
            result[case][key] = (int(sum(values)) if key in ("signed_hit", "selective")
                                 else float(np.mean(values)))
    return result


def follow(seed, repeats, full):
    """Check for phase reversals long after the first real confirmation."""
    pin(seed)
    shape = {} if full else dict(n_units=512, k_bonds=16)
    memory = BeliefCore(seed=seed, **shape)
    z = inputs(memory)
    learn(memory, z, repeats, False)
    histories = {}
    for name, sequence in (("quiet", ()), ("expected", (2,)), ("other", (5,)),
                           ("both", (1, 2)), ("wrong_end", (1, 5))):
        bc = fresh_copy(memory)
        trace = branch(bc, z)
        for k in range(2):
            tick(bc, z[sequence[k]] if k < len(sequence) else None)
            trace.append(read(bc, z, GRAIN_S))
        for k in range(4*T+10, 40*T+1, 10):
            bc.live_to((k+1)*GRAIN_S)
            trace.append(read(bc, z, GRAIN_S))
        histories[name] = trace
        print(name, trace[-1], flush=True)
        del bc
    return histories


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=64)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--minute", action="store_true", help="Follow seed 0 for 60 seconds after A")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.seeds < 1 or args.repeats < 0:
        parser.error("Positive seed count and nonnegative training repetitions required")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.minute:
        history = follow(0, args.repeats, args.full)
        args.output.write_text(json.dumps(history, allow_nan=False), encoding="utf8")
        sys.exit(0)
    runs = []
    for seed in range(args.seeds):
        for crossed in (False, True):
            runs.append(evaluate(seed, args.repeats, crossed, args.full))
            print(seed, crossed, summarize(runs[-1:])["quiet"], flush=True)
    report = dict(full=args.full, repeats=args.repeats, seeds=args.seeds, grain_s=GRAIN_S, tau_s=TAU_S,
                  summary=summarize(runs), trials=runs)
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf8")
