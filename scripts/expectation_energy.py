"""Energy audit on copies of the pan experiment, outside the learner.

python -m scripts.expectation_energy scratchpad/energy.json --seeds 1
By default all branches use the ordinary crystal until the acoustic cue ends.
Only the test instrument changes the return law, light or shaft transmission.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from memory.core import GRAIN_S, TAU_S
from memory.crystal import SKIN
from scripts.expectation_action import SIDES, acoustic, calibrate, expose, pair, pose_sensor, train
from scripts.pan_fixture import Head
from world.room_link import DT

KEEP = np.exp(-GRAIN_S / TAU_S)
LOSS = 1. - KEEP**2
LAWS = ("stock", "reserve", "local", "global", "shared")
SCENES = ("free", "blocked", "dark", "dark-blocked")


def shared_work(b, r):
    """Positive work between distinct paths above the independent-path load.

    Allocate it only among constructive contributions to each common source.
    In particular a lone path or even a pair cannot pay for its own return.
    """
    bonds = b._MA_tot + b._ME_tot
    B = bonds * (1. + b._bond_power(bonds)).rsqrt()[:, None] / b._lat.k
    a = B.conj() * r[:, None]
    total = b._scatter_bonds(a)
    background = b._scatter_bonds(a.abs().square())
    surplus = (total.abs().square() - 2.*background).clamp_min(0.)
    nbr = b._lat.nbr
    constructive = (a.conj() * (total[nbr] - a)).real.clamp_min(0.)
    share = surplus / b._scatter_bonds(constructive).clamp_min(1e-30)
    return (constructive * share[nbr]).sum(1)


def replenish(r, incident, heat, pressure, work=None, *, pooled=False):
    """Unit capacity per site or pooled over the crystal. No gain in silence."""
    power = r.abs().square()
    load = incident.abs().square()
    if pooled:
        power, load = power.mean(), load.mean()
    vacancy = 1. / (1. + load)
    cost = LOSS * power
    # Unit-amplitude continuous field is the reference load.
    available = cost.clamp_max(LOSS)
    if work is not None:
        available = torch.minimum(available, work)
    paid = available * vacancy / ((1. + heat) * (1. + pressure))
    extra = paid / power.clamp_min(1e-30)
    # Solve |k*r + u|² - |k*r|² = paid with u in phase with r.
    return r * (extra / (KEEP + (KEEP**2 + extra).sqrt()))


def trial(trained, head, cue_side, law, scene, steps, replay=None, *, from_onset=False):
    b = deepcopy(trained)
    head.reset()
    sensors = pose_sensor(b)
    neg, pos = [b.medium.wire(b._z(phase), SKIN) for _, phase, _ in sensors.values()]
    axis = pos - neg
    cue = acoustic(b, cue_side)
    original = b._recurrent_current
    zero = torch.zeros_like(b.H)
    offer = None
    loss_d = back_d = spent_d = induced_d = incoming_energy = 0.
    max_gain = -np.inf

    def project(w):
        return 0. if w is None else float((axis.conj() @ w).real/b.n)

    def energy(w):
        return 0. if w is None else float(w.norm().square()/b.n)

    def current(r, pressure):
        nonlocal loss_d, back_d, max_gain, offer
        if law == "stock" or (during_cue and not from_onset):
            u = original(r, pressure)
        else:
            incident = zero if b._front is None else b._front.observed
            work = shared_work(b, r) if law == "local" else None
            u = replenish(r, incident, b._heat, pressure, work, pooled=law in ("global", "shared"))
            if law == "shared":
                offer = u
        loss_d += (1.-KEEP)*project(r)
        back_d += project(u)
        if law == "stock":
            bonds = b._MA_tot + b._ME_tot
            tr = (1. + b._bond_power(bonds)).rsqrt()
            _, echo = b._round_trip(bonds, tr*r)
            gain = (r.conj() @ (tr*echo)).real / r.norm().square().clamp_min(1e-30)
            max_gain = max(max_gain, float(gain))
        return u

    expect, anticipate = b._expect, b._anticipate

    def induction(w):
        nonlocal induced_d, incoming_energy, offer, back_d
        if offer is not None:
            # At the same grain's meeting, release the part of the proposed
            # return that this induction already supplies. Remove its exact
            # work including the interference term before counting new input.
            supplied = w * (1. + b._heat).rsqrt()
            covered = b._cancelled(offer, supplied)
            debit = (covered.conj() @ (2.*b.expectation() - covered)).real / b.n
            b._pending = b._pending - covered
            b.return_energy = b.return_energy - debit
            back_d -= project(covered)
            offer = None
        before = b.expectation()
        expect(w)
        after = b.expectation()
        induced_d += project(after) - project(before)
        incoming_energy += energy(after) - energy(before)

    def meeting(*args):
        nonlocal spent_d
        before = project(b._absorbed)
        anticipate(*args)
        spent_d += project(b._absorbed) - before

    b._recurrent_current, b._expect, b._anticipate = current, induction, meeting
    rows, tape = [], []
    previous = command = 0.
    for i in range(steps):
        during_cue = bool(cue)
        if replay is None:
            blocked = scene.endswith("blocked")
            q = head.step(command, transmission=0. if blocked else 1.)
        else:
            q, command = replay[i]
        tape.append((q, command))
        nxt = expose(b, i*DT, q, sensors, cue, (previous, command) if i else None,
                     light=during_cue or not scene.startswith("dark"))
        previous, command = command, nxt
        r = b.expectation()
        lost, paid, confirmed = map(float, (b.holding_loss, b.return_energy, b.confirmed_energy))
        rows.append(dict(t=round((i+1)*DT, 6), degrees=float(np.degrees(1.4*q[-1])), next=nxt,
                         D=project(r), common=float(((pos+neg).conj() @ r).real/b.n),
                         decay=loss_d, renewal=back_d, induction=induced_d, absorption=spent_d,
                         E=energy(r), lost=lost, paid=paid, confirmed=confirmed, input=incoming_energy,
                         peak_gain=max_gain if law == "stock" else None))
    return rows, tape


def summarize(data):
    """Independent observer. Only this calculation uses the taught direction."""
    summaries = {}
    signs = np.array([v["cue"] * v["mapping"] for v in data])[:, None]
    for key in data[0]["trials"]:
        series = [v["trials"][key] for v in data]

        def field(name):
            return np.array([[r[name] for r in path] for path in series])

        energy_error = field("E") - field("input") + field("lost") - field("paid") + field("confirmed")
        direction_error = field("D") + field("decay") - field("renewal") - field("induction") + field("absorption")
        signed = signs * field("degrees")
        lost, paid = field("lost").mean(0), field("paid").mean(0)
        samples = {}
        for i in sorted({2, 14, 24, 39, len(series[0])-1}):
            if i >= len(series[0]):
                continue
            loss = lost[i] - lost[2]
            samples[str(series[0][i]["t"])] = dict(
                n=len(data), toward=int((signed[:, i] > 0).sum()), degrees=float(signed[:, i].mean()),
                D=float((signs * field("D"))[:, i].mean()), common=float(field("common")[:, i].mean()),
                E=float(field("E")[:, i].mean()), fraction=float((paid[i]-paid[2])/loss) if loss > 0 else None)
        summaries[key] = dict(energy_error=float(abs(energy_error).max()),
                              direction_error=float(abs(direction_error).max()), samples=samples)
    return summaries


def experiment(args, head):
    practice, poses = calibrate(head, 4, .4)
    data = []
    for seed in range(args.first, args.first+args.seeds):
        base = train(seed, practice, 1)
        for mapping in (1, -1):
            trained = pair(base, poses, mapping)
            for side in SIDES:
                trials = {}
                for scene in args.scenes:
                    tape = None
                    for law in args.laws:
                        rows, record = trial(trained, head, side, law, scene, args.steps,
                                             tape if args.replay else None, from_onset=args.from_onset)
                        if tape is None:
                            tape = record
                        trials[scene+"-"+law] = rows
                data.append(dict(seed=seed, mapping=mapping, cue=side, trials=trials))
        report = dict(steps=args.steps, replay=args.replay, from_onset=args.from_onset,
                      trials=data, summary=summarize(data))
        args.out.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")
        print(seed, {key: round(float(np.mean([v["cue"]*v["mapping"]*v["trials"][key][-1]["D"]
                                              for v in data])), 7) for key in trials}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--first", type=int, default=20)
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--laws", choices=LAWS, nargs="+", default=["stock", "reserve", "local"])
    parser.add_argument("--scenes", choices=SCENES, nargs="+", default=["free"])
    parser.add_argument("--replay", action="store_true", help="Replay sensors and command of first law exactly")
    parser.add_argument("--from-onset", action="store_true", help="Use the selected law throughout free recall")
    options = parser.parse_args()
    if options.first < 0 or options.seeds < 1 or options.steps < 4:
        parser.error("Need a nonnegative first seed, at least one seed and at least four frames")
    options.out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with Head() as joint:
        experiment(options, joint)
