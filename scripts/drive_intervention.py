"""Matched Godot intervention on a single joint, outside autonomous life.

ABA disconnects slide in the middle block. AAA repeats the same setpoints
without disconnection. The rig drives the actuators, never the learner.
Each end reading uses the same first output and slope.
The means measure the actual forecast made by the animal before sensing.
Echo amplitude is neither contact pressure nor autonomous skill.

The encoder projection includes interference from the rest of the sensory
field. Compare the ABA and AAA trajectories and inspect both RMS errors.
Matching sensor inputs do not guarantee identical internal dynamics.
"""
from __future__ import annotations

import gc
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from house.runtime import Runtime
from scripts.life_evaluate import fingerprint
from world.room import RoomBody, emission
from world.room_link import DT, PORTS, SENSES, SUBSTEPS, Room

# Saturated acceleration, then its reverse, then back to rest. This allows the
# same regulator output despite the different position feedback. Verify below.
CYCLE = (1., 1., -1., -1., -1., -1., 1., 1.)
REPEATS = 4
SLOT = 1


def _add_prefix(prefix, frame):
    prefix.update(fingerprint(frame.senses).encode())
    prefix.update(frame.history.body.tobytes())
    if frame.history.loads is not None:
        prefix.update(frame.history.loads.tobytes())


def _cycle(room, rest, gain):
    frames = [room.drive(dict(rest, slide=x), transmission={"slide": gain}) for x in CYCLE]
    if any(f.history is None or f.history.ticks != SUBSTEPS or f.history.previous_ticks for f in frames):
        raise ValueError("Each exposure must contain one full window under the current setpoint")
    rows = np.vstack([f.history.body for f in frames])
    if np.any(rows[:, [SENSES.index("touch"), SENSES.index("bump")]]):
        raise ValueError("Contact or collision would confound this free-motion probe")
    x = rows[:, SENSES.index("slide")]
    if x.min() <= 0 or (gain and np.ptp(x) < .1) or (not gain and np.ptp(x) > 1e-5):
        raise ValueError("Unmatched encoder polarity, missing movement or incomplete block")
    return frames, float(np.ptp(x))


def _trial(disconnect, template=None):
    rt = Runtime(auto_load=False)
    bc = rt.substrate.belief_core
    body = RoomBody(rt)
    # An external meter for one known receptor. The learner never receives it.
    from memory.crystal import SKIN
    axis = bc._lat.hop(bc.medium.wire(bc._z(body.phases["slide", 1]), SKIN))

    def project(wave):
        return float((axis.conj() @ wave).real) / bc.n

    def echo(template):
        stroke, edge = emission(bc, template[SLOT-1, -1], template[SLOT, 0])
        y = bc.motor_echo(body.channels, stroke, change=edge)[1]
        return dict(encoder=project(y), rms=float(y.norm()) * bc.x_min)

    prefix = sha256()
    result = {}
    max_delta = max_drift = 0.
    with Room("park") as room:
        first = room.drive()
        origin = first.senses.body["slide"]
        _add_prefix(prefix, first)
        rest = dict(zip(PORTS, first.state["servo"]["intent"], strict=True))
        prefix.update(np.array(list(rest.values()), dtype="<f8").tobytes())
        body.respond(first.senses, first.history)
        for name, gain in (("active", 1.), ("middle", float(not disconnect)), ("restored", 1.)):
            readings = []
            for _ in range(REPEATS):
                frames, span = _cycle(room, rest, gain)
                max_drift = max(max_drift, abs(frames[-1].senses.body["slide"] - origin))
                if max_drift > 1e-4:
                    raise ValueError("The joint did not return to its starting position")
                copy = np.stack([f.history.drive for f in frames])
                if template is None:
                    template = copy
                max_delta = max(max_delta, float(np.max(np.abs(copy - template))))
                if max_delta > 1e-6:
                    raise ValueError("Transmission changed the motor copy")
                if not result:
                    result["before"] = echo(template)

                for j, frame in enumerate(frames):
                    if name == "active":
                        _add_prefix(prefix, frame)
                    # Only the actual transduced exposure and regulator history.
                    # Ignore the proposed command. This is an open-loop rig.
                    if j != SLOT:
                        body.respond(frame.senses, frame.history)
                        continue
                    prior = bc.sensory_front().clone()
                    with patch.object(bc, "expect_motion", wraps=bc.expect_motion) as meter:
                        body.respond(frame.senses, frame.history)
                    meter.assert_called_once()
                    predicted = meter.call_args.args[0]
                    observed = bc.sensory_front() - prior
                    readings.append([span, project(predicted), project(observed),
                                     body.comparison["error"], body.comparison["observed"],
                                     body.comparison["residual"], body.comparison["unmet"]])
            names = ("encoder_span", "predicted", "observed", "mm_error_rms", "zero_error_rms",
                     "residual_rms", "unmet_rms")
            means = dict(zip(names, np.mean(readings, axis=0).tolist(), strict=True))
            result[name] = dict(gain=gain, end=echo(template), mean=means)
    if body.updates != len(CYCLE) * REPEATS * 3:
        raise ValueError("Not all commanded exposures reached motor learning")
    result.update(prefix=prefix.hexdigest(), max_copy_delta=max_delta, max_encoder_drift=max_drift,
                  updates=body.updates, seed=bc.seed, n=bc.n, device=str(bc.H.device))
    return result, template


def probe():
    test, template = _trial(True)
    gc.collect()
    control, _ = _trial(False, template)
    if control["prefix"] != test["prefix"]:
        raise ValueError("Different sensory prefixes before intervention")
    return dict(test="externally driven, slide, sensory-wave units", setpoints=CYCLE,
                repeats_per_block=REPEATS, readout_slot=SLOT, dt=DT, ABA=test, AAA=control)


if __name__ == "__main__":
    print(json.dumps(probe(), allow_nan=False))
