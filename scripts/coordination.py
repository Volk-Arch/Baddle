"""One optical trace, three independent velocity actuators. No Godot required.

python -m scripts.coordination --first 4 --seeds 16

The scene and hand are two gratings on one strip. The eye and head share
an optical axis, so their individual contributions are underdetermined.
Angles are in radians. Only the apparatus has access to positions.
"""
import argparse
from collections import defaultdict
from copy import deepcopy
import json

import numpy as np

from memory.zero import ZeroCore


PORTS = ("eye.pan", "room.pan", "room.slide")
X = np.arange(32) * (2 * np.pi / 32)
DT, TRAVEL = 0.1, 0.25  # seconds and angular travel per full drive interval


def strip(eye, head, hand):
    gaze = eye + head
    return (np.cos(X + gaze) + np.cos(2 * (X + gaze - hand))) / np.sqrt(len(X))


def practice(seed, hand_copy):
    """Move each joint alone. Only the copy changes between controls."""
    c = ZeroCore(n=512, k=16, seed=seed)
    neutral = c.project(strip(0., 0., 0.))
    pulses = []
    for axis in np.eye(3):
        for sign in (-1, 1):
            command = sign * axis
            light = c.project(strip(*(TRAVEL * command)))
            copy = c.motor_copy_wave(PORTS, command * (1, 1, hand_copy))
            pulses.append((light, copy))
    for light, copy in pulses * 20:
        c.sleep(0.)  # release fields across unrelated calibration resets
        c.step(neutral, DT)
        c.step(light, DT, motor_copy=copy)
    c.sleep(0.)
    return c


def familiar(base, angle, hand_angle):
    c = deepcopy(base)
    # Both angles stay outside the crystal. Only the superimposed gratings enter it.
    light = c.project(strip(0., angle, hand_angle))
    for _ in range(40):
        c.step(light, DT)
    c.sleep(7200.)
    return c


def probe(trained, explore, *, learn=True, hand_polarity=1):
    """The free organism receives only current light and its own last effort."""
    c = deepcopy(trained)
    p = np.zeros(3)
    copy = None
    path = []
    for _ in range(40):
        c.step(c.project(strip(*p)), DT, motor_copy=copy, learn=learn, explore=explore, windings=PORTS)
        cmd = np.asarray(c.act(PORTS))
        copy = c.motor_copy_wave(PORTS, cmd)
        p = np.clip(p + TRAVEL * cmd * (1, 1, hand_polarity), -1., 1.)
        path.append(p)
    return np.array(path)


def score(rows):
    """Sign counts include overshoot. Closer means a smaller absolute error."""
    target, reach, positions = zip(*rows)
    goal, reach = np.asarray(target), np.asarray(reach)
    eye, head, hand = np.asarray(positions).T
    gaze = eye + head
    ge, he = abs(goal - gaze), abs(reach - hand)
    near = (ge < abs(goal)) & (he < abs(reach))
    return dict(n=len(rows), eye_toward=int((eye * goal > 0).sum()),
                head_toward=int((head * goal > 0).sum()), gaze_toward=int((gaze * goal > 0).sum()),
                hand_toward=int((hand * reach > 0).sum()), gaze_hand_closer=int(near.sum()),
                all_three=int((near & (eye * goal > 0) & (head * goal > 0)).sum()),
                gaze_error_rad=float(ge.mean()), hand_error_rad=float(he.mean()),
                separation_rad=float(np.mean(abs(gaze - hand))))


def run(seeds, *, learn=True):
    results = defaultdict(list)
    for seed in seeds:
        for label, wire in (("intact", 1), ("absent", 0), ("reversed", -1)):
            base = practice(seed, wire)
            for angle in (-.4, .4):
                trained = familiar(base, angle, angle)
                if wire == 1:
                    opposite = familiar(base, angle, -angle)
                for explore in (False, True):
                    suffix = "_explore" if explore else ""
                    path = probe(trained, explore, learn=learn)
                    results[label + suffix].append((angle, angle, path[-1]))
                    if wire == 1:
                        counter = probe(opposite, explore, learn=learn)
                        results["opposite" + suffix].append((angle, -angle, counter[-1]))
                    if wire == -1:
                        restored = probe(trained, explore, learn=learn, hand_polarity=-1)
                        results["rewired" + suffix].append((angle, angle, restored[-1]))
    return {key: score(rows) for key, rows in results.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=int, default=4)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--freeze", action="store_true", help="Disable writing only during free movement")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("At least one seed is required")
    print(json.dumps(run(range(args.first, args.first + args.seeds), learn=not args.freeze), indent=2))
