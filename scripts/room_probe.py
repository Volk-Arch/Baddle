"""Measure closed-loop motor learning on a fresh isolated Baddle. No action script."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from house.runtime import Runtime
from world.rewind import Rewind
from world.room import RoomBody, telemetry
from world.room_link import PORTS, Room


def replay(prefix, motor, output, name):
    """Ablation at the first MM write. Clamp the same physical prefix and vary the readout."""
    with Room() as branch:
        prior = None
        for step in prefix:
            prior = branch.drive(step or None).senses
        response = branch.drive(dict(zip(PORTS, motor)))
        if output is not None:
            (output / f"{name}.jpg").write_bytes(response.views[1])
        return prior, response.senses.body["touch"]


def probe(steps: int, output: Path | None):
    rt = Runtime(auto_load=False)
    learner = RoomBody(rt)
    bc = rt.substrate.belief_core
    archive = Rewind()
    commands = {}
    cue = reference = None
    changes = []
    prefix = []
    first_update = None
    paired = 0
    if output is not None:
        output.mkdir(exist_ok=True, parents=True)

    def read(core, state):
        # No exploration or feedback in the measurement itself.
        return np.array(list(core.motor_read(learner.channels, state).values()))

    with Room() as room:
        for n in range(steps):
            applied = commands
            sample = room.drive(commands or None)
            count = learner.updates
            previous = bc.H.clone()
            before = read(bc, previous)
            commands, stereo = learner.respond(sample.senses, sample.history)
            archive.push(sample.seq, sample.views, telemetry(sample, applied, learner))
            paired += int(stereo)
            if learner.updates > count:
                if cue is None:
                    cue, reference = previous, before
                    first_update = read(bc, previous)
                changes.append(float(np.linalg.norm(read(bc, previous) - before)))
            if cue is None:
                prefix.append(applied)
            if output is not None and n in (0, steps - 1):
                for cam, jpg in enumerate(sample.views):
                    (output / f"cam{cam}-{n+1}.jpg").write_bytes(jpg)
    if paired != steps or not changes or min(changes) <= 0:
        raise RuntimeError(f"Insufficient evidence: stereo {paired}/{steps}, MM changes {changes}")
    final = read(bc, cue)
    # The two branch worlds share a physical history up to one decision.
    # Motor readout has no exploration noise. Check matching senses before comparing.
    baseline, control = replay(prefix, reference, output, "before")
    experienced, trained = replay(prefix, first_update, output, "after")
    np.testing.assert_allclose(list(baseline.body.values()), list(experienced.body.values()), atol=1e-5)
    np.testing.assert_array_equal(baseline.left, experienced.left)
    np.testing.assert_array_equal(baseline.right, experienced.right)
    np.testing.assert_array_equal(baseline.pcm, experienced.pcm)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "isolated.baddle"
        saved = rt.save(path)
        if not saved["ok"]:
            raise RuntimeError(saved["error"])
        # Restore the actual binary bundle and re-read the very same sensory cue.
        loaded = rt.load(path)
        if not loaded["ok"]:
            raise RuntimeError(loaded["error"])
        restored = read(rt.substrate.belief_core, cue)
    np.testing.assert_allclose(final, restored, atol=0.002)
    result = dict(stereo=paired, touches=learner.touches, updates=learner.updates, prediction=learner.comparison,
                  distance=sample.state["route"], zone=sample.state["zone"],
                  rewind=archive.limits(), initial_norm=float(np.linalg.norm(reference)),
                  after_norm=float(np.linalg.norm(final)), max_reload_error=float(np.max(np.abs(restored - final))),
                  changes=changes, branch_step=len(prefix)+1,
                  touch_before=control, touch_after=trained)
    print(json.dumps(result, ensure_ascii=False))
    if output is not None:
        from api.rewind_export import export_html
        with (output / "REWIND.html").open("wb") as out:
            out.writelines(export_html(archive.snapshot()))
        (output / "probe.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", default=120, type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    probe(args.steps, args.output)
