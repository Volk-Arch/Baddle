"""Guide the physical drives, release them, then measure a held-out demonstration.

Run with python -m scripts.guided_motion OUT. Only this external apparatus
knows the schedule. The organism always sees the ordinary camera and encoders.

For each held probe, lagged compares the last measured receptor front to
the one just before the intervention (from_start) and to the preceding
exposure (per_frame). The earlier probe/optical scores still use the strongest
motor edge. At every lag, all = optical + ear + body, with loads part of body.
paired_optical reads the actual change on the common aperture at that same
motor edge. optical keeps the raw difference of entire optical fronts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from house.runtime import Runtime
from memory.core import grain_of, grain_weights
from world.rewind import Rewind
from world.room import RoomRun, emission, sampled_emission
from world.room_link import DT, DUAL_PORTS, LOAD_SENSES, SITES, SUBSTEPS


FREE = ("baseline", "released", "wake")
SNAPSHOTS = dict(before="guided-1", trained="released", before_sleep="before_sleep", wake="wake")
GROUPS = dict(base=DUAL_PORTS[:2], head=DUAL_PORTS[2:4], right=DUAL_PORTS[4:8], left=DUAL_PORTS[8:])
LAGS = range(6)  # First acknowledged exposure and the next five, if still held.


def schedule(repeats, hold, free, seed, ports=DUAL_PORTS):
    """One positive and one negative excursion per joint. Open after closing."""
    rng = np.random.default_rng(seed)
    steps = []

    def add(phase, length, port=None, sign=0):
        steps.extend([(phase, port, sign)] * length)

    def sweep(phase):
        for name in rng.permutation(ports).tolist():
            add(phase, hold, name, 1)
            add(phase, hold, name, -1)
            add(phase, hold)

    add("rest", 2 * hold)
    add("baseline", free)
    add("rest", 2 * hold)
    for i in range(repeats):
        sweep(f"guided-{i+1}")
    add("rest", 2 * hold)
    add("released", free)
    add("rest", 2 * hold - 1)
    add("sleep", 1)
    add("wake", free)
    add("rest", 2 * hold)
    sweep("probe")
    add("rest", 2 * hold)
    return steps


def freeze(bc, channels):
    """Unit changes of opening through the same winding, with no deposit."""
    basis = []
    for axis in np.eye(len(channels)):
        stroke, slope = emission(bc, axis * 0., axis)
        _, predicted = bc.motor_echo(channels, stroke, change=slope)
        basis.append(predicted.cpu().numpy())
    return np.stack(basis)


def _trial(port, sign, currents):
    i = int(np.argmax(np.abs(currents)))
    winner = DUAL_PORTS[i] if currents[i] else None
    signed = float(sign * currents[DUAL_PORTS.index(port)])
    return dict(port=port, sign=sign, winner=winner, signed=signed, correct=winner == port and signed > 0.)


def _summary(trials):
    def count(items):
        return dict(tested=len(items), exact=sum(t["correct"] for t in items),
                    direction=sum(t["signed"] > 0 for t in items))

    # Group by the actual intervention, always competing against all twelve ports.
    return dict(**count(trials), groups={key: count([t for t in trials if t["port"] in ports])
                                         for key, ports in GROUPS.items()})


def readout(basis, samples):
    """Adjoint of a frozen prediction. Never sent to the body."""
    trials = []
    for (port, sign), (strength, observed) in samples.items():
        currents = (basis.conj() @ observed).real / observed.size
        trials.append(dict(**_trial(port, sign, currents), step=strength, currents=currents.tolist()))
    return dict(**_summary(trials), trials=trials)


def _onsets(rows):
    for j, (previous, now) in enumerate(zip(rows, rows[1:]), 1):
        port, sign = now["port"], now["sign"]
        if now["phase"] != "probe" or not port:
            continue
        if previous["port"] == port and previous["sign"] == sign:
            continue
        i = DUAL_PORTS.index(port)
        if sign * (now["applied"][i] - previous["applied"][i]) <= 0:
            continue
        yield j


def before_motion(rows):
    """Last output before each actual intervention, not its sensory consequence."""
    trials = []
    for j in _onsets(rows):
        previous, now = rows[j-1], rows[j]
        port, sign = now["port"], now["sign"]
        i = DUAL_PORTS.index(port)
        own = previous["own"]
        winner = int(np.argmax(np.abs(own)))
        trials.append(dict(port=port, sign=sign, frame=previous["frame"],
                           correct=winner == i and sign * own[i] > 0., signed=sign * own[i]))
    return dict(tested=len(trials), exact=sum(t["correct"] for t in trials), trials=trials)


def probe_currents(bc, basis, light, history, end, strength):
    """Project the last completed receptor grain on the same frozen MM snapshots.

    The measured modes are ear (if present), optical, then skin including
    vestibular and orbital receptors. Reconstruct only the load subset, using
    both polarities before integration just as RoomBody._sense does.
    """
    import torch
    modes, optical = bc._front[4], bc._optical_range
    zero = torch.zeros_like(light)
    waves = dict(all=bc.sensory_front(), optical=light, ear=sum(modes[:optical.start], zero),
                 body=sum(modes[optical.stop:], zero))
    if history.loads is not None:
        start = end - history.ticks * DT / SUBSTEPS
        weights = dict(grain_weights(start, end, history.ticks))[grain_of(end)-1]
        load = torch.zeros_like(light)
        for sign in (-1, 1):
            levels = weights @ np.maximum(0., sign * history.loads)
            for i in np.flatnonzero(levels):
                r = bc._r(f"тело:room.{LOAD_SENSES[i]}.{sign}")
                mode = bc._skin_hops.get(r)
                if mode is None:
                    mode = bc._lat.hop(bc.Z[r])
                load.add_(mode, alpha=float(levels[i]) * strength * bc.x_min)
        waves.update(loads=load, body_without_loads=waves["body"] - load)
    # One transfer per exposure. Store only currents, no images or field copies.
    currents = ((torch.stack(list(waves.values())) @ basis.T).real / bc.n).cpu().numpy()
    return dict(zip(waves, currents.reshape(len(waves), len(SNAPSHOTS), len(DUAL_PORTS)), strict=True))


def lagged(rows, readings):
    """Fixed-lag differences relative to onset and to the preceding exposure.

    Lag zero may include a partial first stroke. Never cross a change of port,
    missing exposure or reversal. No selection by strength of the response.
    """
    samples = {lag: [] for lag in LAGS}
    for j in _onsets(rows):
        first = rows[j]
        start = first["frame"]
        if rows[j-1]["frame"] != start-1 or start-1 not in readings:
            continue
        for lag in LAGS:
            if j+lag >= len(rows):
                break
            row = rows[j+lag]
            if (row["frame"] != start+lag or start+lag not in readings or
                    any(row[k] != first[k] for k in ("phase", "port", "sign"))):
                break
            samples[lag].append((first["port"], first["sign"], start))

    def report(lag, items, name, cumulative):
        changes = [(p, s, readings[t+lag][name] - readings[t-1 if cumulative else t+lag-1][name])
                   for p, s, t in items]
        return {key: _summary([_trial(p, s, values[i]) for p, s, values in changes])
                for i, key in enumerate(SNAPSHOTS)}

    names = tuple(next(iter(readings.values()), {}))
    mismatch = max((float(np.max(np.abs(r["all"] - r["optical"] - r["ear"] - r["body"])))
                    for r in readings.values()), default=None)
    return dict(frame_s=DT, max_sum_error=mismatch,
                lags={str(lag): {kind: {name: report(lag, items, name, cumulative) for name in names}
                                 for kind, cumulative in (("from_start", True), ("per_frame", False))}
                      for lag, items in samples.items() if items})


def free_motion(rows, hold, ports=DUAL_PORTS):
    """Largest sustained opening of each sign while fully on the animal's cable."""
    out = {}
    for phase in FREE:
        indices = [i for i, r in enumerate(rows) if r["phase"] == phase and r["full"]]
        samples = [rows[i] for i in indices]
        if len(samples) < hold:
            raise RuntimeError(f"Missing continuous samples in {phase}")
        u = np.array([s["applied"] for s in samples])
        starts = np.array([s["frame"] for s in samples])
        contiguous = starts[hold-1:] - starts[:len(samples)-hold+1] == hold-1
        mean = np.lib.stride_tricks.sliding_window_view(u, hold, axis=0)[contiguous].mean(-1)
        if not len(mean):
            raise RuntimeError(f"No complete interval in {phase}")
        body = np.array([s["body"] for s in samples])
        axes = [DUAL_PORTS.index(name) for name in ports]
        tested = u[:, axes]

        def travel(key):
            return sum(rows[i][key] - rows[i-1][key] for i in indices if i)

        out[phase] = dict(frames=len(samples), rms=float(np.mean(tested*tested)**.5),
                          travelled=travel("route"), driven=travel("distance"),
                          positive=mean.max(0).tolist(), negative=mean.min(0).tolist(),
                          encoder_range=np.ptp(body, axis=0).tolist())
        if "force" in samples[0]:
            # Both RMS values describe 100 ms means, unlike a shaft's single-tick RMS.
            force = np.array([s["force"] for s in samples])[:, axes]
            out[phase].update(force_rms=float(np.mean(force**2)**.5),
                              power=float(np.mean([s["power"] for s in samples])))
    return out


class GuidedRun(RoomRun):
    def __init__(self, rt, spawn, steps, level, sleep, *, wheel=False, muscles=True):
        super().__init__(rt, spawn=spawn, continuous=True, dual=True, effort=True, muscles=muscles)
        self.steps, self.level, self.sleep_s = steps, level, sleep
        self.wheel = wheel
        self.rewind = Rewind(len(steps) + 1)
        self.sent = {0: ("rest", None, 0)}
        self.previous = None
        self.rows, self.frozen, self.samples = [], {}, {}
        self.light, self.optical, self.paired_optical = None, {}, {}
        self.probe_basis, self.readings = None, {}

    def _actuate(self, frame, action, *, elapsed):
        # Consult only the ACK to label the measurement, never the operator's
        # latest request. Several requests can share a pending serial.
        phase, port, sign = self.sent[frame.state["servo"]["command_id"]]
        history = frame.history
        bc = self.rt.substrate.belief_core
        _, opening, tail = sampled_emission(history, self.rt._clock - DT)
        sample = self.learner.motion_sample
        next_phase, name, polarity = self.steps[self.frames]
        measuring = phase == "probe" or next_phase == "probe"
        light = sum(bc.optical_modes(), bc.H.new_zeros(bc.n)) if measuring else None
        if phase == "probe" and port and sample is not None and self.previous is not None:
            strength = float(sign * (opening - self.previous)[DUAL_PORTS.index(port)])
            if self.light is not None and strength > self.samples.get((port, sign), (0.,))[0]:
                self.samples[port, sign] = strength, sample.observed.cpu().numpy().copy()
                self.optical[port, sign] = strength, (light - self.light).cpu().numpy()
                self.paired_optical[port, sign] = strength, sample.optical.cpu().numpy().copy()
        self.light = light
        self.previous = tail
        encoders = ("speed", "spin", *DUAL_PORTS[2:])
        self.rows.append(dict(frame=frame.seq, phase=phase, port=port, sign=sign,
                              full=history.previous_ticks == 0 or
                              (len(self.rows) > 0 and self.rows[-1]["phase"] == phase),
                              applied=history.drive.mean(0).tolist(), route=frame.state["route"],
                              distance=frame.state["distance"], in_car=frame.state["in_car"],
                              body=[frame.senses.body[name] for name in encoders],
                              own=[action[name] for name in DUAL_PORTS]))
        if history.force is not None:
            self.rows[-1].update(force=history.force.mean(0).tolist(), power=float(history.power.mean()),
                                 reserve=frame.state["servo"]["muscles"]["reserve"])

        if next_phase in ("guided-1", "released") and next_phase not in self.frozen:
            self.frozen[next_phase] = freeze(bc, self.learner.channels)
        if next_phase == "sleep":
            # Do not send the pre-sleep response after waking. The cable
            # stays at rest until a new response has actually been computed.
            self.frozen["before_sleep"] = freeze(bc, self.learner.channels)
            self.rt.sleep(self.sleep_s)
            self.frozen["wake"] = freeze(bc, self.learner.channels)
        if next_phase not in FREE:
            action = dict.fromkeys(DUAL_PORTS, 0.)
            if name:
                action[name] = polarity * self.level
                if self.wheel and name == "turn":
                    # A stationary bicycle model cannot demonstrate steering.
                    action["drive"] = self.level
        if self.wheel:
            # Constant test excitation at the two grip ports. Opening
            # both grips at rest is the vehicle's physical exit mechanism.
            action = dict(action, grip=.5, left_grip=.5)
        serial = super()._actuate(frame, action, elapsed=elapsed)
        self.sent[serial] = next_phase, name, polarity
        if measuring and bc._front is not None:
            if self.probe_basis is None:
                self.probe_basis = bc.H.new_tensor(np.vstack([self.frozen[k] for k in SNAPSHOTS.values()]).conj())
            self.readings[frame.seq] = probe_currents(bc, self.probe_basis, light, history, self.rt._clock,
                                                       self.learner.strength)
        return serial

    def _tick_done(self, frame, sim_dt):
        super()._tick_done(frame, sim_dt)
        row = self.rows[-1]
        self.stats["exercise"] = {k: row[k] for k in ("phase", "port", "sign")}
        self.stats["exercise"]["wheel"] = self.wheel
        if self.frames == 1 or self.rows[-1]["phase"] != self.rows[-2]["phase"] or self.frames % 100 == 0:
            print(self.frames, self.rows[-1]["phase"], "distance", round(self.stats["route"], 3),
                  "touches", self.stats["touches"], flush=True)
        if self.frames == len(self.steps):
            self.stop_event.set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--spawn", choices=SITES, default="park")
    parser.add_argument("--ports", choices=DUAL_PORTS, nargs="+", default=DUAL_PORTS)
    parser.add_argument("--wheel", action="store_true",
                        help="Track fixture. Hold both grips and demonstrate turns under power")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--direct", action="store_true", help="Use the previous direct effort drive for comparison")
    parser.add_argument("--hold", type=int, default=6, help="Frames per excursion and return to rest")
    parser.add_argument("--free", type=int, default=120, help="Frames in each unassisted interval")
    parser.add_argument("--level", type=float, default=.65)
    parser.add_argument("--sleep", type=float, default=7200., help="Seconds of simulated sleep")
    args = parser.parse_args()
    if args.wheel:
        if args.spawn not in ("track", "car") or set(args.ports) != {"drive", "turn"}:
            parser.error("--wheel requires --spawn track or car and --ports drive turn")
    if len(set(args.ports)) != len(args.ports):
        parser.error("Specify each port once")
    if not (args.repeats >= 1 and args.free > args.hold >= 2 and 0 < args.level <= 1
            and 0 < args.sleep < float("inf")):
        parser.error("Expected positive intervals and a valid motor opening")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    rt = Runtime(auto_load=False)
    rt.llm_gateway.config.api_url = ""
    rt.use_text_labels = rt.substrate.belief_core._use_labels = False
    rt.speech_mode = "wave"
    steps = schedule(args.repeats, args.hold, args.free, args.seed, args.ports)
    run = GuidedRun(rt, args.spawn, steps, args.level, args.sleep, wheel=args.wheel, muscles=not args.direct)
    start = time.monotonic()
    run.start()
    try:
        run.thread.join()
    finally:
        run.stop()
    if run.error:
        raise RuntimeError(run.error_tb)
    if run.frames != len(steps):
        raise RuntimeError("Incomplete session")
    profile = dict(frames=run.frames, world_s=run.sim_time, wall_s=time.monotonic() - start,
                   driven=run.rows[-1]["distance"], in_car_frames=sum(r["in_car"] for r in run.rows),
                   ports=DUAL_PORTS, options=vars(args) | {"out": str(out)},
                   free=free_motion(run.rows, args.hold, args.ports),
                   before_motion=before_motion(run.rows),
                   optical={k: readout(run.frozen[v], run.optical) for k, v in SNAPSHOTS.items()},
                   paired_optical={k: readout(run.frozen[v], run.paired_optical) for k, v in SNAPSHOTS.items()},
                   probe={k: readout(run.frozen[v], run.samples) for k, v in SNAPSHOTS.items()},
                   lagged=lagged(run.rows, run.readings))
    (out / "result.json").write_text(json.dumps(profile, indent=2, allow_nan=False), encoding="utf-8")
    (out / "frames.json").write_text(json.dumps(run.rows, allow_nan=False), encoding="utf-8")
    from api.rewind_export import export_html
    with (out / "REWIND.html").open("wb") as f:
        f.writelines(export_html(run.rewind.snapshot(), caption="Baddle · Движения с помощью и без неё"))
    saved = rt.save(out / "guided.baddle", activate=False)
    if not saved["ok"]:
        raise RuntimeError(saved["error"])
    print({k: (v["exact"], v["tested"]) for k, v in profile["probe"].items()})
    print({k: v["rms"] for k, v in profile["free"].items()})


if __name__ == "__main__":
    main()
