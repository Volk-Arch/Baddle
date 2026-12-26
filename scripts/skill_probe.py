"""Measure responses of MM to fixed input, independently of autonomous behavior.

python scripts/skill_probe.py
The synthetic experiment advances only the crystal's transfer law, in RAM.
The clock labels do not imply elapsed wall time or a lived episode.

python scripts/skill_probe.py --checkpoint RUN/final.baddle
Read the full reciprocal response of each port of a saved life during
undisturbed transfer. No new writes, commands or selection of a good cue.
Projection and cosine refer to the first paired response. The unpaired
control receives the same feedback for another input, then identical
distractions. paired_difference measures the retained projection of the
between-arm difference on that difference immediately after the pulse.

python scripts/skill_probe.py --servo RUN --cue N --after M
Use a local world_life archive with a saved servo state and the same H from
frame N measured at N and M. M must be later. The last checkpoint is included.
Each raw MM vector is held as an explicit setpoint for one physical second.
This deliberately bypasses the live decision process. No replay teaches Baddle.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from house.bundle import _pack_binary, _unpack_binary
from memory.field import BeliefCore
from memory.night import SLEEP_S
from world.room_link import DT, PORTS, SUBSTEPS, Room, anatomy, installation

CHANNELS = ["room." + p for p in PORTS]
MINUTES = (5, 30, 120)


def _reload(bc):
    """Exercise actual binary quantization without touching any user memory."""
    data = BytesIO()
    _pack_binary({"soul": {"belief_core": bc.to_dict()}, "hearing": {"codes": {}}}, data)
    return BeliefCore.from_dict(_unpack_binary(data)["soul"]["belief_core"])


def _read(bc, wave):
    ports = bc.motor_read(CHANNELS, cue=wave)
    return np.array([ports[k] for k in CHANNELS])


def _measure(bc, cue, controls, reference):
    vector = _read(bc, cue)
    amplitude = np.linalg.norm(vector)
    original = np.linalg.norm(reference)
    projection = vector @ reference / original**2
    # A large projection alone cannot distinguish recall from a global bias.
    leakage = np.sqrt(np.mean([np.linalg.norm(_read(bc, z))**2 for z in controls]))
    return dict(vector=vector.tolist(), amplitude=float(amplitude), projection=float(projection),
                cosine=float(projection * original / amplitude) if amplitude else None,
                unseen_rms=float(leakage), no_input=float(np.linalg.norm(_read(bc, None))))


def _branch(seed, distract, interval_s, geometry, unpaired_reference=None):
    bc = BeliefCore(seed=seed, **geometry)
    rng = np.random.default_rng(seed)

    def phase():
        return bc._z(rng.uniform(-np.pi, np.pi, bc.n))

    cue = phase()
    controls = [phase() for _ in range(8)]
    before = _read(bc, cue)
    # This single imposed feedback is an instrumentation pulse. No motor target.
    first = cue
    if unpaired_reference is not None:
        # A separate seed keeps every subsequent wave and feedback sign matched.
        first = bc._z(np.random.default_rng([seed, 1]).uniform(-np.pi, np.pi, bc.n))
    bc.motor_step(CHANNELS, cue=first)
    bc.motor_step(CHANNELS, reward=.5)
    reference = _read(bc, cue) if unpaired_reference is None else unpaired_reference
    if not np.linalg.norm(reference):
        raise RuntimeError("The initial pulse produced no readable motor response")

    def measure():
        return _measure(bc, cue, controls, reference)

    result = dict(before=before.tolist(), immediate=measure(), shape=list(bc.MM.shape), device=str(bc.H.device))
    t = updates = 0
    for minute in MINUTES:
        while t < 60 * minute:
            bc._age(interval_s)
            t += interval_s
            if distract:
                # Independent cues and feedback signs. Neither depends on the readout.
                bc.motor_step(CHANNELS, cue=phase())
                bc.motor_step(CHANNELS, reward=float(rng.choice([-.5, .5])))
                updates += 1
        result[f"{minute}m"] = dict(measure(), unrelated_updates=updates)
    bc.wake_at(t, slept=SLEEP_S)
    result["wake"] = measure()
    bc = _reload(bc)
    result["reload"] = measure()
    delta = np.subtract(result["reload"]["vector"], result["wake"]["vector"])
    result["reload_max_error"] = float(np.abs(delta).max())
    return result


def probe(seed=42, interval_s=15, **geometry):
    if interval_s <= 0 or any((60 * m) % interval_s for m in MINUTES):
        raise ValueError("Update interval must divide all checkpoints")
    rest = _branch(seed, False, interval_s, geometry)
    active = _branch(seed, True, interval_s, geometry)
    control = _branch(seed, True, interval_s, geometry, np.array(active["immediate"]["vector"]))
    differences = {k: np.subtract(v["vector"], control[k]["vector"])
                   for k, v in active.items() if isinstance(v, dict)}
    initial = differences["immediate"]
    if not np.linalg.norm(initial):
        raise RuntimeError("The initial pulse has no cue specificity")
    paired = {k: float((v @ initial) / (initial @ initial)) for k, v in differences.items()}
    return dict(test="cued MM only", clock="simulated _age seconds", seed=seed, channels=CHANNELS,
                interference_interval_s=interval_s, wake_transfer_s=SLEEP_S, rest=rest,
                interference=active, unpaired=control, paired_difference=paired)


def _drive(state, command, steps):
    # Start the intervention on the FIRST tick of the restored state.
    # Room restores the recorded servo mode. drive(None) holds the saved command in either mode.
    result = []
    dual = state.get("arms", 1) == 2
    with Room(resume=state, dual=dual) as room:
        for i in range(steps):
            frame = room.drive(command if i == 0 else None)
            if frame.state["ticks"] != state["ticks"] + (i + 1) * SUBSTEPS:
                raise ValueError("Unexpected physics clock in servo probe")
            row = [frame.senses.body["touch"], *frame.state["hand"]]
            if dual:
                row.extend([frame.senses.body["left_touch"], *frame.state["left_hand"]])
            result.append(row)
    return np.asarray(result)


def servo_probe(folder, cue, after):
    """Matched interventions on saved MM outputs. Never execute code from the archive."""
    if not 0 < cue < after:
        raise ValueError("Choose a positive cue frame and a later checkpoint")
    initial = (folder / f"state-{cue:03d}.json").read_bytes()
    state = json.loads(initial)
    if not {"intent", "speed"} <= state.get("servo", {}).keys():
        raise ValueError("A saved servo state is required")
    with np.load(folder / "cues.npz", allow_pickle=False) as saved:
        wave = saved[str(cue)]
        if not (np.iscomplexobj(wave) and wave.ndim == 1 and np.isfinite(wave).all() and wave.any()):
            raise ValueError("Invalid or silent stored H")
    rows = json.loads((folder / "measurements.json").read_bytes())
    values = {r["frame"]: r["motor"][str(cue)] for r in rows if str(cue) in r["motor"]}
    if not rows or not {cue, after, rows[-1]["frame"]} <= values.keys():
        raise ValueError("Missing measurements for this H at cue, after or final frame")
    commands = {"hold": None}
    dual = state.get("arms", 1) == 2
    ports, _ = anatomy(dual)
    for n in dict.fromkeys([cue, after, rows[-1]["frame"]]):
        commands[str(n)] = dict(zip(ports, values[n], strict=True))

    # Use only the installed scene and verify it against the recorded one.
    scene, _ = installation()
    manifest = (folder / "source.json").read_bytes()
    source = sha256(manifest).hexdigest()
    if source != json.loads((folder / "run.json").read_bytes())["source"]:
        raise ValueError("Unmatched source manifest")
    hashes = json.loads(manifest)
    code = {"Baddle_World/" + p.name: sha256(p.read_bytes()).hexdigest() for p in scene.iterdir()
            if p.is_file() and p.suffix in (".gd", ".tscn", ".godot")}
    recorded = {k: v for k, v in hashes.items() if k.startswith("Baddle_World/")
                and k.count("/") == 1 and Path(k).suffix in (".gd", ".tscn", ".godot")}
    if not code or recorded != code:
        raise ValueError("Installed world code differs from recording")

    steps = round(1 / DT)
    paths = {name: _drive(state, cmd, steps) for name, cmd in commands.items()}
    check = _drive(state, None, steps)
    if not np.allclose(check, paths["hold"], rtol=0, atol=1e-5):
        raise ValueError("Repeated hold control diverged after restoration")
    traces = {name: dict(touch=x[:, 0].tolist(), hand_delta=(x[:, 1:4] - paths["hold"][:, 1:4]).tolist())
              for name, x in paths.items()}
    if dual:
        for name, x in paths.items():
            traces[name].update(left_touch=x[:, 4].tolist(),
                                left_hand_delta=(x[:, 5:] - paths["hold"][:, 5:]).tolist())
    return dict(test="forced MM setpoints, no autonomous decisions", cue=cue, after=after,
                state_sha256=sha256(initial).hexdigest(), source=source, step_s=DT,
                commands=commands, traces=traces)


def transfer(checkpoint):
    from house.runtime import Runtime
    rt = Runtime(auto_load=False)
    rt._load_from_file(checkpoint, activate=False)
    bc = rt.substrate.belief_core
    ports, _ = anatomy((rt.world_state or {}).get("physics", {}).get("arms", 1) == 2)
    channels = ["room." + p for p in ports]

    def response():
        return np.stack([bc.motor_echo(channels, x)[1].cpu().numpy() for x in np.eye(len(channels))])

    baseline = response()
    power = np.vdot(baseline, baseline).real
    if not power:
        raise ValueError("No MM signal in the supplied checkpoint")
    result = dict(test="quiet reciprocal MM, all ports", initial_rms=float(np.sqrt(power/baseline.size)))
    seconds = 0
    for minute in MINUTES:
        bc._age(60 * minute - seconds)
        seconds = 60 * minute
        result[f"{minute}m"] = float(np.vdot(baseline, response()).real / power)
    rt.sleep(SLEEP_S)
    result["wake"] = float(np.vdot(baseline, response()).real / power)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--seed", type=int, default=42)
    mode.add_argument("--servo", type=Path, help="Directory of a local world_life recording")
    mode.add_argument("--checkpoint", type=Path, help="Quiet transfer of a saved reciprocal MM")
    parser.add_argument("--cue", type=int)
    parser.add_argument("--after", type=int)
    args = parser.parse_args()
    if sum(x is not None for x in (args.servo, args.cue, args.after)) not in (0, 3):
        parser.error("Supply --servo, --cue and --after together")
    if args.checkpoint:
        result = transfer(args.checkpoint)
    elif args.servo:
        result = servo_probe(args.servo, args.cue, args.after)
    else:
        result = probe(args.seed)
    print(json.dumps(result, indent=2, allow_nan=False))
