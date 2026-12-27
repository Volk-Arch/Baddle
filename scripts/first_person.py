"""External instrument. Read the organism's signals after the motor tick.

This recorder has no scene description, prop identifiers, camera poses or labels.
An actuator's pending-current contribution and its predicted sensory effect are
different measurements, made at opposite ends of the same recording interval.
"""
from __future__ import annotations

import argparse
from base64 import b64encode
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image


def encoded(rgb):
    stream = BytesIO()
    Image.fromarray(rgb).save(stream, format="JPEG", quality=88)
    return b64encode(stream.getvalue()).decode("ascii")


class Electrodes:
    """Least-squares amplitudes along the actual paired receptor modes.

    Each real coefficient multiplies a complex mode. Fit both polarities
    together before taking their difference. Keep the unexplained power.
    """
    def __init__(self, modes, names):
        self.names = names
        self.modes = modes
        self.gram = (modes.conj() @ modes.T).real
        import torch
        self.inverse = torch.linalg.pinv(self.gram, hermitian=True)

    def read(self, wave):
        if wave is None:
            return None
        dot = (self.modes.conj() @ wave).real
        weights = self.inverse @ dot
        total = float(wave.norm().square())
        signed = weights[1::2] - weights[::2]
        return dict(components=dict(zip(self.names, signed.tolist(), strict=True)),
                    fraction=float(weights @ dot) / total if total else None)


def comparison(sample):
    if sample is None:
        return None
    a, b = sample.expected, sample.observed
    n = a.numel()
    return dict(predicted=float(a.norm().square()) / n, observed=float(b.norm().square()) / n,
                error=float(sample.error.norm().square()) / n,
                overlap=float((a.conj() @ b).real) / n)


class FirstPerson:
    def __init__(self, body):
        import torch
        from memory.crystal import SKIN
        from world.room_link import LOAD_SENSES
        bc = body.rt.substrate.belief_core
        phases = {**body.phases, **body.orbit}
        self.loads = tuple(key for key in LOAD_SENSES if (key, 1) in phases)
        names = [*body.senses, "eye_x", "eye_y", *self.loads]
        modes = torch.stack([bc._z(phases[key, sign]) for key in names for sign in (-1, 1)])
        modes = bc.medium.wire(modes, SKIN)
        self.contacts = Electrodes(modes, names)
        self.bonds = Electrodes(torch.stack([bc._lat.hop(m) for m in modes]), names)
        self.rows = []

    def record(self, body, obs, history, command, goal, phase):
        rt = body.rt
        bc = rt.substrate.belief_core
        sight = rt.vision._sight
        sample = body.motion_sample
        pending = bc.expectation()
        ports = list(body.ports)
        # Receptor inputs and feedback are in different bases. The response
        # to the previous command is compared in hop space, before MM learned it.
        self.rows.append(dict(
            frame=body.steps, t=body.elapsed, phase=phase,
            left=encoded(obs.left), right=encoded(obs.right), gaze=list(sight.gaze), verge=sight.verge,
            h=encoded(rt.imagery.imagine(bc.H)), pending=encoded(rt.imagery.imagine(pending)),
            eye_motion=rt.vision._current is not None, jump=rt.gaze.jump, overlap=rt.gaze.retinal_overlap,
            spatial_overlap=rt.gaze.spatial_overlap,
            rms_audio=float(np.sqrt(np.mean(np.square(obs.pcm, dtype=np.float64)))) if len(obs.pcm) else None,
            sensors=obs.body, command=command,
            loads=None if history.loads is None else dict(zip(self.loads, history.loads[-1].tolist(), strict=True)),
            load_history=None if history.loads is None else history.loads.tolist(),
            emitted=dict(zip(ports, history.drive.mean(axis=0).tolist(), strict=True)),
            effect=None if goal is None else dict(zip(ports, goal["delta"], strict=True)),
            expectation=self.contacts.read(pending), comparison=comparison(sample),
            predicted=None if sample is None else self.bonds.read(sample.expected),
            observed=None if sample is None else self.bonds.read(sample.observed)))

    def save(self, path):
        path.write_text(json.dumps(self.rows, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def export(path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    html = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    data = json.dumps(rows, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    path.with_suffix(".html").write_text(html.replace("/*RECORDING*/", data), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, nargs="+")
    for recording in parser.parse_args().recording:
        export(recording)
