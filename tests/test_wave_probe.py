"""Paired replay on a small CPU field without Godot."""
from io import BytesIO
import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from body.self_motion import Body
from body.vestibular import Vestibular
from memory.field import BeliefCore
from scripts.wave_probe import Packet, energies, load, measure, pulses, save, summary
from world.room import RoomBody
from world.room_link import DUAL_SENSES, LOAD_SENSES, SUBSTEPS, DriveHistory, Observation


def packet(row):
    drive = np.tile(row, (SUBSTEPS, 1))
    body = np.zeros((SUBSTEPS, len(DUAL_SENSES)))
    body[:, 2] = row[2]
    body[:, 4] = .25
    loads = np.zeros((SUBSTEPS, len(LOAD_SENSES)))
    loads[:, -1] = row[2]
    rgb = np.zeros((2, 2, 3), np.uint8)
    obs = Observation(rgb, rgb, dict(zip(DUAL_SENSES, body[-1])), np.zeros(2205, np.float32))
    return Packet(obs, DriveHistory(drive, body, 0, loads, drive.copy(), (drive**2).mean(axis=1)))


def test_metrics():
    for sign, skill in ((-1, -3), (0, 0), (1, 1)):
        m = summary([energies([1j], [1j * sign])])
        assert m["skill"] == skill
        assert m["projection"] == sign
        assert m["cosine"] == (sign or None)
        assert m["positive"] == (sign > 0)
    assert summary([energies([0], [1])])["skill"] is None


def test_replay_frozen_field():
    bc = BeliefCore(n_units=512, k_bonds=16)
    rt = SimpleNamespace(substrate=SimpleNamespace(belief_core=bc), _clock=0.,
                         body=Body(), vestibular=Vestibular(bc.seed, bc.n),
                         acts=SimpleNamespace(tone=0.), gaze=SimpleNamespace(eye=None),
                         see=Mock(return_value={"paired": False}), hear_stream=Mock())

    def live(dt):
        rt._clock += dt
        bc.live_to(rt._clock)
    rt.live = live
    body = RoomBody(rt, dual=True, effort=True)
    for row in pulses(1, 2, 3, 1):
        body.respond(*packet(row))
    saved = bc.MM.clone()
    stream = BytesIO()
    save(stream, [packet(row) for row in pulses(1, 2, 3, 2)], {"seed": 2})
    stream.seek(0)
    meta, frames = load(stream)
    assert meta["seed"] == 2
    result = measure(body, frames)
    json.dumps(result, allow_nan=False)
    assert saved.equal(bc.MM)
    assert rt.see.call_count == 20
    metrics = result["metrics"]
    assert metrics["all"]["full"]["n"] == 10
    assert metrics["release"]["bare"]["n"] == 2
    assert metrics["release"]["bare"]["prediction_energy"] > 0
    assert metrics["idle"]["full"]["n"] == 4
    assert metrics["idle"]["full"]["prediction_energy"] > 0
    for path in ("bare", "no_history", "zero"):
        assert metrics["idle"][path]["prediction_energy"] == 0
