"""Measure learned return independently of the motor circuit.

python -m scripts.expectation_modes scratchpad/modes --seeds 4
python -m scripts.expectation_modes scratchpad/full --units 16384 --bonds 96

All interventions are confined to copies or isolated organisms. No values
computed by this instrument are inputs to Baddle.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from memory.core import GRAIN_S, TAU_S, TAU_REC_S
from memory.crystal import SKIN
from memory.field import BeliefCore


CASES = ("repeat", "shared", "distinct", "opposite", "rigid")


def balance(bc, wave, *, bonds=None, pressure=0., rate=None):
    """Measure the mode at fixed bonds. The optional clock is a counterfactual.

    Like the common-future operator in Commit_Labs instruments/resolvent.py,
    but complex, sparse and with the self path removed. The incoherent
    background comes from the individual edge powers before summation.
    """
    if bonds is None:
        bonds = bc._MA_tot + bc._ME_tot
    # Derive the diagonal independently of the runtime's row norm.
    diagonal = bonds.abs().square().sum(dim=1) / bc._lat.k**2
    root = (1. + diagonal).rsqrt()
    if rate is not None:
        root = root * rate.sqrt()
    incident = root * wave
    cause, echo = bc._round_trip(bonds, incident)
    echo = root * echo
    energy = float(wave.norm().square())
    if not energy:
        return None
    background = float((bonds * incident[:, None]).norm().square()) / bc._lat.k**2
    # Equivalent to Re <wave,echo>. Independent computation via edge powers.
    gain = (float(cause.norm().square()) - background) / energy
    echo_power = float(echo.norm().square())
    coherence = min(1., max(gain, 0.)**2 * energy / echo_power) if echo_power else 0.
    support = max(gain, 0.)
    aligned = (wave.conj()*echo).real / wave.abs().square().clamp_min(1.e-30)
    local = float((wave * aligned.clamp(0., 1.)).norm().square()) / energy
    loss = 1. - np.exp(-2*GRAIN_S/TAU_S)
    heat = 0. if bc._heat is None else float(bc._heat)
    next_heat = heat * np.exp(-GRAIN_S/TAU_REC_S) + loss * energy / bc.n
    budget = min(max(support-1., 0.), bc.n/energy) / ((1.+next_heat)*(1.+pressure))
    fraction = min(local, budget)
    return dict(gain=gain, background=background/energy, coherence=coherence,
                support=support, local=local, budget=budget, fraction=fraction,
                next_power_ratio=1. - loss * (1. - fraction))


def tempo(bc):
    """Test if a scalar rate at each end explains the actual complex edges."""
    lat = bc._lat
    base = lat.weights
    actual = lat.edge_weights(bc.medium.area)
    free = lat.local_rate()
    rate = torch.where(free > 0, lat.local_rate(area=bc.medium.area) / free, 1.)
    root = rate.sqrt()
    model = root[:, None] * base * root[lat.neighbors]
    change = float((actual - base).norm())
    error = float((actual - model).norm())
    return rate, dict(minimum=float(rate.min()), mean=float(rate.mean()),
                      change=change/float(base.norm()),
                      relative_residual=error/change if change else None)


def stimuli(seed, n):
    # Match the first image and the skin phases of motor_resonance.prepare.
    rng = np.random.default_rng(seed)
    first = rng.normal(size=17)
    skin = rng.uniform(0., 2*np.pi, (3, n))
    images = np.vstack((first, rng.normal(size=(2, 17))))
    return images/np.linalg.norm(images, axis=1, keepdims=True), skin


def train(bc, images, skin, case, presentations, *, course=False):
    """No reset between pairings. Read a fixed receptor direction every cycle."""
    contacts = (0, 1, 2) if case == "distinct" else (0, -1, 0) if case == "opposite" else (0, 0, 0)
    target = bc.medium.wire(bc._z(skin[0]), SKIN)
    curve = []
    for i in range(presentations):
        j = contacts[i % 3]
        phase = skin[j] if j >= 0 else skin[0] + np.pi
        start, end = bc.lived_to, bc.lived_to + 1.2
        bc.retina(images[0 if case == "repeat" else i % 3], start, end)
        bc.feel(str(j), phase, start, end, np.sqrt(bc.n))
        bc.live_to(end)
        if (i+1) % 3 == 0 or i+1 == presentations:
            row = dict(count=i+1, **balance(bc, target))
            if course:
                row["trial"] = checkpoint(bc, images[0], target, cuts=i+1 == presentations)
            curve.append(row)
    return target, curve


def checkpoint(trained, image, target, *, cuts):
    """Continue a copy without interrupting the original training sequence."""
    b = deepcopy(trained)
    t = b.lived_to
    b.retina(image, t, t+.3)
    b.live_to(t+.6)
    start = b.expectation().clone()
    initial = float((target.conj() @ start).real/b.n)
    result = dict(initial=initial, mix=balance(b, start),
                  simultaneous=balance(b, start, bonds=b._MA_tot),
                  ordered=balance(b, start, bonds=b._ME_tot))

    def late(probe):
        probe.live_to(t+12.)
        return float((target.conj() @ probe.expectation()).real/probe.n)

    if cuts:
        for layer in ("MA", "ME"):
            control = deepcopy(b)
            getattr(control, layer).zero_()
            control._refresh()
            result["without_" + layer] = late(control)
    result["late"] = late(b)
    return result


def recall(bc, image, target, skin, *, reset, scramble=None):
    """One brief cue, then silence. Compare the prediction to the next real grain."""
    t = bc.lived_to
    if reset:
        bc.wake_at(t)
    bc.retina(image, t, t+.3)
    bc.live_to(t+.6)
    start = bc.expectation().clone()
    energy = float(start.norm().square())
    if not energy:
        raise RuntimeError("Silent cue, cannot measure retention")

    def snapshot():
        r = bc.expectation()
        return dict(contact=float((target.conj() @ r).real / bc.n),
                    power_ratio=float(r.norm().square()) / energy,
                    projection=float((start.conj() @ r).real) / energy,
                    drift=float((r-start).norm()) / np.sqrt(energy))

    before = snapshot()
    predicted = balance(bc, start)
    result = dict(start=before, predicted=predicted, field_rms=float(bc.H.norm()) * bc.x_min)
    if scramble is not None:
        # Same initial wave and edge energies. Apply the phase change to
        # every storage depth so that ageing cannot undo the intervention.
        control = deepcopy(bc)
        control.MA.mul_(scramble)
        control.ME.mul_(scramble)
        control._refresh()
        control.live_to(t+12.)
        result["scrambled_contact"] = float((target.conj() @ control.expectation()).real / bc.n)
    bc.live_to(t+.6+GRAIN_S)
    result["measured"] = snapshot()
    bc.live_to(t+12.)
    result["held"] = snapshot()
    if not reset:
        # The late contact is an intervention on the same ongoing state.
        # Use a new key, since a wired skin terminal keeps its initial phase.
        if scramble is not None:
            other = deepcopy(bc)
            other.feel("other", skin[1], t+12., t+12.+GRAIN_S, np.sqrt(bc.n))
            other.live_to(t+12.+GRAIN_S)
            result["other"] = float((target.conj() @ other.expectation()).real / bc.n)
            other.live_to(t+24.)
            result["other_later"] = float((target.conj() @ other.expectation()).real / bc.n)
        bc.feel("0", skin[0], t+12., t+12.+GRAIN_S, np.sqrt(bc.n))
        bc.live_to(t+12.+GRAIN_S)
        result["confirmed"] = snapshot()
        bc.live_to(t+24.)
        result["later"] = snapshot()
    return result


def directions(bc, images, target):
    """Does the cue select the sign? A new image has zero pixel overlap."""
    basis = np.linalg.qr(images.T, mode="complete")[0]
    result = []
    for image in (*images, basis[:, -1]):
        b = deepcopy(bc)
        t = b.lived_to
        b.wake_at(t)
        b.retina(image, t, t+.3)
        readings = []
        for delay in (.6, 12.):
            b.live_to(t+delay)
            readings.append(float((target.conj() @ b.expectation()).real / b.n))
        result.append(dict(start=readings[0], held=readings[1]))
    return result


def experiment(seed, case, units, bonds, presentations, *, check_sign=False, course=False):
    bc = BeliefCore(units, seed=seed, k_bonds=bonds)
    images, skin = stimuli(seed, bc.n)
    # The rigid control learns the same MA and ME with moving H, but no
    # accumulated edge deformation. All other cases run the normal physics.
    with patch.object(bc.medium, "record", lambda old, new: None) if case == "rigid" else nullcontext():
        target, curve = train(bc, images, skin, case, presentations, course=course)
        rate, clock = tempo(bc)
        matrix = bc._MA_tot + bc._ME_tot
        rng = np.random.default_rng(seed+1)
        phases = matrix.new_tensor(np.exp(2j*np.pi*rng.random(matrix.shape)))
        controls = dict(incoherent=balance(bc, target, bonds=matrix * phases),
                        shared_phase=balance(bc, target, bonds=matrix * phases[:, 0][bc._lat.nbr]),
                        symmetric_clock=balance(bc, target, rate=rate))
        if check_sign:
            controls["directions"] = directions(bc, images, target)
        uninterrupted = recall(deepcopy(bc), images[0], target, skin, reset=False,
                               scramble=phases if case == "shared" else None)
        fresh = recall(bc, images[0], target, skin, reset=True)
    return dict(seed=seed, case=case, units=bc.n, bonds=bonds, presentations=presentations,
                curve=curve, clock=clock, controls=controls, fresh=fresh,
                uninterrupted=uninterrupted, device=str(bc.H.device))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--units", type=int, default=512)
    parser.add_argument("--bonds", type=int, default=16)
    parser.add_argument("--presentations", type=int, default=36)
    parser.add_argument("--directions", action="store_true",
                        help="Probe all three images and an orthogonal image separately")
    parser.add_argument("--course", action="store_true",
                        help="Test retention on a copy after every three presentations")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    args = parser.parse_args()
    if min(args.seeds, args.presentations) < 1:
        parser.error("Expected positive counts")
    args.out.mkdir(parents=True, exist_ok=False)
    for seed in range(args.seeds):
        for case in args.cases:
            row = experiment(seed, case, args.units, args.bonds, args.presentations,
                             check_sign=args.directions, course=args.course)
            path = args.out / f"{case}-{seed}.json"
            path.write_text(json.dumps(row, indent=2, allow_nan=False), encoding="utf-8")
            live = row["uninterrupted"]
            print(path.name, f"g={live['predicted']['gain']:.6g}",
                  f"uninterrupted={live['held']['projection']:.6g}",
                  f"fresh={row['fresh']['held']['projection']:.6g}", flush=True)


if __name__ == "__main__":
    main()
