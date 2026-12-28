"""Run python -m scripts.motor_resonance to compare two copies of a live winding.

The apparatus pairs a flash with one contact. An externally driven stroke
has two consequences, that contact and a stretch. During recall only the
flash is presented. Commands are measured on an open bench, never imposed
on the sensors. No motor learning or teacher corrections during recall.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from unittest.mock import patch

import numpy as np

from memory.core import GRAIN_S
from memory.crystal import SKIN
from memory.field import BeliefCore
from world.room import couple_drive, emission
from world.room_link import DT


PORTS = ["axis"]


def advance(bc, end):
    with bc.motor_interval(bc.lived_to, end):
        bc.live_to(end)


def prepare(seed, sign, *, contexts=1, presentations=1):
    bc = BeliefCore(512, k_bonds=16, seed=seed)
    rng = np.random.default_rng(seed)
    image = rng.normal(size=17)
    image /= np.linalg.norm(image)
    touch, other, stretch = rng.uniform(0., 2*np.pi, (3, bc.n))

    def receptor(phase):
        return bc.medium.wire(bc._z(phase), SKIN)

    images = [image]
    for _ in range(contexts-1):
        pattern = rng.normal(size=image.shape)
        images.append(pattern / np.linalg.norm(pattern))
    for i in range(presentations):
        if i:
            bc.wake_at(0.)
        bc.retina(images[i % contexts], 0., 1.2)
        bc.feel("a", touch, 0., 1.2, np.sqrt(bc.n))
        bc.live_to(1.2)
    stroke, change = emission(bc, np.zeros(1), np.array([.25 * sign]))
    measured = bc._lat.hop(receptor(touch)) + bc._lat.hop(receptor(stretch))
    for _ in range(32):
        motor, forecast = bc.motor_echo(PORTS, stroke, change=change)
        bc.motor_return(motor, measured - forecast, DT)

    bc.wake_at(0.)
    couple_drive(bc, PORTS)
    bc.retina(image, 0., .3)
    advance(bc, .3)
    advance(bc, .6)
    return bc, receptor(touch), (touch, other, stretch)


def branches(seed, sign):
    anchor, target, (touch, other, stretch) = prepare(seed, sign)

    def measure(bc):
        advance(bc, .6 + GRAIN_S)
        rest = bc.expectation()
        overlap = float((target.conj() @ rest).real / bc.n)
        incoming = sign * float(bc.motor_output(PORTS, bc.motor_current(rest))[0])
        advance(bc, .9)
        during = sign * bc.motor_flow(PORTS)[0]
        advance(bc, 1.5)
        return dict(pending=overlap, incoming=incoming, during=during,
                    later=sign * bc.motor_flow(PORTS)[0])

    def pair(key=None, phase=None, amplitude=1., *, elastic=False):
        bc = deepcopy(anchor)
        if phase is not None:
            end = .9 if elastic else .6 + GRAIN_S
            bc.feel(key, phase, .6, end, amplitude * np.sqrt(bc.n), elastic=elastic)
        # Break only the return of the preceding motor front. Both copies
        # have the same MM, delayed waves, ongoing expectation and inertia.
        control = deepcopy(bc)
        with patch.object(control, "_motor_resonance", lambda i, q, p: (i, p)):
            opened = measure(control)
        return dict(closed=measure(bc), opened=opened)

    return dict(quiet=pair(), confirmed=pair("a", touch), unrelated=pair("b", other),
                weak=pair("c", stretch, 1/32, elastic=True),
                medium=pair("c", stretch, 1/16, elastic=True),
                strong=pair("c", stretch, 1/8, elastic=True))


def retention(seed, sign, contexts):
    """Same number of pairings, same first image, same sensors and MM."""
    bc, target, (touch, other, _) = prepare(seed, sign, contexts=contexts, presentations=36)

    def read(b):
        return dict(command=sign*b.motor_flow(PORTS)[0],
                    pending=float((target.conj() @ b.expectation()).real / b.n))

    result = dict(start=read(bc))
    for part, method, cut in (
        ("without_motor_return", "_motor_resonance", lambda i, q, p: (i, p)),
        ("without_memory_return", "_recurrent_current", lambda rest, pressure: rest * 0.),
    ):
        control = deepcopy(bc)
        with patch.object(control, method, cut):
            advance(control, 12.)
        result[part] = read(control)
    advance(bc, 12.)
    result["held"] = read(bc)
    for name, key, phase in (("confirmed", "a", touch), ("unrelated", "b", other)):
        probe = deepcopy(bc)
        probe.feel(key, phase, 12., 12. + GRAIN_S, np.sqrt(probe.n))
        advance(probe, 12.9)
        result[name] = read(probe)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=12)
    parser.add_argument("--retention", action="store_true",
                        help="Compare one and three visual contexts over 12 seconds")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("Expected at least one seed")
    if args.retention:
        trials = [dict(seed=i, sign=s, contexts=n, results=retention(i, s, n))
                  for i in range(args.seeds) for s in (1, -1) for n in (1, 3)]
    else:
        trials = [dict(seed=i, sign=s, results=branches(i, s))
                  for i in range(args.seeds) for s in (1, -1)]
    print(json.dumps(trials, allow_nan=False, indent=2))
