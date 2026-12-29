"""Read the held-out half of a real retinal current after two paired histories."""
import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from memory import timewaves
from memory.core import GRAIN_S, _KEEP
from memory.crystal import EYE
from memory.field import BeliefCore
from scripts.associative_cue import summarize
from scripts.partial_cue import optical_frames, patterns, scores


def confirmation(snapshot, t, cue, following):
    """Let a second real contact meet the first expectation on a fresh branch."""
    branch = BeliefCore.from_dict(snapshot)
    branch.wake_at(t)
    branch.retina(cue, t, t + GRAIN_S)
    branch.live_to(t + GRAIN_S)
    energy = float(branch.expectation().norm().square() / branch.n)
    confirmed = float(branch.confirmed_energy)
    branch.retina(following, t + GRAIN_S, t + 2 * GRAIN_S)
    branch.live_to(t + 2 * GRAIN_S)
    return energy, float(branch.confirmed_energy) - confirmed


@torch.no_grad()
def trial(seed, units=16384, bonds=96, repeats=4, pause=7200., *, meetings=None):
    def fresh():
        return BeliefCore(units, k_bonds=bonds, seed=seed)

    b = fresh()
    shape = (2, 4) if len(b.medium.sites[EYE]) == 16 else (4, 8)
    histories, raw_cues, _ = optical_frames(seed, shape)
    eye, _, _, decode, target = patterns(b, seed, "pixels", distributed=True)
    outputs = {}

    def measure(name, y):
        outputs.setdefault(name, []).append(decode(y[eye].to(torch.complex128)))

    for world, history in enumerate(histories):
        if world:
            b = fresh()
        for _ in range(repeats):
            for frame in history:
                t = b.lived_to
                b.retina(frame, t, t + 40 * GRAIN_S)
                b.live_to(t + 40 * GRAIN_S)
        for cue in raw_cues:
            level = float(torch.as_tensor(cue).norm())
            z = b._eye_contact(cue, False)
            measure("immediate", b.spatial_return(level*z, level*b._eye_mode(z)))
        t = b.lived_to + pause
        b.wake_at(t, slept=pause)
        if meetings is not None:
            snapshot = b.to_dict()
            control = {k: v for k, v in snapshot.items() if k != "crystal_imprint"}
            right = history - raw_cues
            for i, cue in enumerate(raw_cues):
                power, match = confirmation(snapshot, t, cue, right[i])
                other_power, swap = confirmation(snapshot, t, cue, right[1-i])
                np.testing.assert_allclose(power, other_power, rtol=1.e-5, atol=1.e-12)
                _, old_match = confirmation(control, t, cue, right[i])
                _, old_swap = confirmation(control, t, cue, right[1-i])
                meetings.append(dict(seed=seed, world=world, cue=i, power=power, match=match, swap=swap,
                                     old_match=old_match, old_swap=old_swap))
            del snapshot, control
        # Two independent first contacts. From rest a single eye cannot
        # write MA or ME. Only the new displacement needs restoring.
        stored = b._imprint.clone()
        for cue in raw_cues:
            b.wake_at(t)
            b._imprint.copy_(stored)
            b.retina(cue, t, t + GRAIN_S)
            b.live_to(t + GRAIN_S)
            f = b._front
            measure("eye_only", f.observed)
            measure("paused", f.diffracted)
            measure("order_only", b._reflection(f.source, 1., 1.))
            measure("order_first_grain", b._reflection(f.source, 1., 1. - _KEEP))
            # Read the actual impulse. No rescaling by a continuous current's duty cycle.
            measure("first_grain", b.expectation())
    return {key: scores(torch.stack(y).reshape(1, 2, 2, -1), target)[0].cpu().numpy()
            for key, y in outputs.items()}


def report_rows(rows):
    result = summarize(rows)
    for key, stats in result.items():
        x = np.stack([row[key] for row in rows])
        # Target energies are equal. Compare raw squared error as well as shape.
        stats["lower_error_than_alternative"] = int((x[..., 2] > x[..., 5]).sum())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--first", type=int, default=48)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--units", type=int, default=16384)
    parser.add_argument("--bonds", type=int, default=96)
    parser.add_argument("--uncoupled", action="store_true",
                        help="Control removing only the elastic torque, keeping ME intact.")
    parser.add_argument("--confirm", action="store_true",
                        help="Present the true or swapped right half next, from identical snapshots.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    meetings = [] if args.confirm else None
    (args.out / "parameters.json").write_text(json.dumps(vars(args), default=str))
    step = timewaves.step_imprint
    def without_torque(state, z, u, nbr, ds, turn=None):
        return step(state, z, u, nbr, ds)
    with patch.object(timewaves, "step_imprint", without_torque) if args.uncoupled else nullcontext():
        for seed in range(args.first, args.first + args.seeds):
            row = trial(seed, args.units, args.bonds, meetings=meetings)
            rows.append(row)
            (args.out / f"{seed}.json").write_text(json.dumps({k: x.tolist() for k, x in row.items()},
                                                              allow_nan=False))
            print(seed, report_rows(rows)["first_grain"], flush=True)
    stats = report_rows(rows)
    if meetings:
        (args.out / "meetings.json").write_text(json.dumps(meetings, indent=2, allow_nan=False))
        stats["confirmation"] = dict(
            trials=len(meetings),
            stronger=sum(m["match"] > m["swap"] for m in meetings),
            stronger_without_imprint=sum(m["old_match"] > m["old_swap"] for m in meetings),
            **{k: float(np.mean([m[k] for m in meetings]))
               for k in ("power", "match", "swap", "old_match", "old_swap")},
        )
    report = json.dumps(stats, indent=2, allow_nan=False)
    (args.out / "summary.json").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
