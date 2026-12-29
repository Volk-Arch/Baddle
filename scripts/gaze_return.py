"""First free eye movement from the same picture after opposite optical histories.

python -m scripts.gaze_return
"""
from collections import defaultdict
from copy import deepcopy
import json

import numpy as np

from house.runtime import EYE_PORTS, Runtime
from vision.look import Vision


def capture(image, effort):
    eye = Vision()
    samples = []
    for u in (0., effort, effort, effort):
        speed = eye.move((u, 0.), .1)
        light = eye.see(image, image)["features"]
        samples.append((light, np.r_[eye.proprioception, speed]))
    return samples


def run(seeds=range(4, 12)):
    image = np.random.default_rng(100).integers(0, 255, (96, 128, 3), dtype=np.uint8)
    # A single static texture. Only the imposed eye effort differs at practice.
    effort = .2
    captures = {s: capture(image, s * effort) for s in (-1, 1)}
    gains = defaultdict(list)
    for seed in seeds:
        rt = Runtime(n=512, k=16, seed=seed)
        blank = rt.core
        poles = blank.motor_poles(EYE_PORTS)
        inputs = {s: [blank.project(light) + blank.project(orbit, tag="orbit")
                      for light, orbit in seq[:2]] for s, seq in captures.items()}
        for label, wire in (("intact", 1), ("absent", 0), ("reversed", -1)):
            base = deepcopy(blank)
            for side in (-1, 1) * 20:
                base.sleep(0.)
                base.step(inputs[side][0], .1)
                copy = poles[0] * (effort * side * wire) if wire else None
                base.step(inputs[side][1], .1, motor_copy=copy)
            base.sleep(0.)
            for side, seq in captures.items():
                trained = deepcopy(base)
                # Familiarity is optical only. No position, motion copy or side label.
                light = trained.project(seq[-1][0])
                for _ in range(40):
                    trained.step(light, .1)
                trained.sleep(7200.)
                for explore in (False, True):
                    rt.vision.interrupt()
                    rt.substrate.core = deepcopy(trained)
                    rt.see(image, image, explore=explore)
                    view = rt.see(image, image, explore=explore)
                    angle = float(np.degrees(view["gaze"][0]))
                    gains[label + ("_explore" if explore else "")].append(side * angle)
    return {k: dict(n=len(a), toward=sum(x > 0 for x in a), signed_deg=round(float(np.mean(a)), 3))
            for k, a in gains.items()}


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
