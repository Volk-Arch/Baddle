"""Guide the physical drives, release them, then measure a held-out demonstration.

Run with python -m scripts.guided_motion OUT. Only this external apparatus
knows the schedule. The organism always sees the ordinary camera and encoders.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from house.runtime import Runtime
from world.rewind import Rewind
from world.room import RoomRun, emission, sampled_emission
from world.room_link import DT, DUAL_PORTS, SITES


FREE = ("baseline", "released", "wake")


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


def readout(basis, samples):
    """Adjoint of a frozen prediction. Never sent to the body."""
    trials = []
    for (port, sign), (strength, observed) in samples.items():
        currents = (basis.conj() @ observed).real / observed.size
        i = int(np.argmax(np.abs(currents)))
        winner = DUAL_PORTS[i] if currents[i] else None
        signed = float(sign * currents[DUAL_PORTS.index(port)])
        trials.append(dict(port=port, sign=sign, step=strength, winner=winner, signed=signed,
                           correct=winner == port and signed > 0., currents=currents.tolist()))
    return dict(tested=len(trials), exact=sum(t["correct"] for t in trials),
                direction=sum(t["signed"] > 0 for t in trials), trials=trials)


def before_motion(rows):
    """Last output before each actual intervention, not its sensory consequence."""
    trials = []
    for previous, now in zip(rows, rows[1:]):
        port, sign = now["port"], now["sign"]
        if now["phase"] != "probe" or not port:
            continue
        if previous["port"] == port and previous["sign"] == sign:
            continue
        i = DUAL_PORTS.index(port)
        if sign * (now["applied"][i] - previous["applied"][i]) <= 0:
            continue
        own = previous["own"]
        winner = int(np.argmax(np.abs(own)))
        trials.append(dict(port=port, sign=sign, frame=previous["frame"],
                           correct=winner == i and sign * own[i] > 0., signed=sign * own[i]))
    return dict(tested=len(trials), exact=sum(t["correct"] for t in trials), trials=trials)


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
        tested = u[:, [DUAL_PORTS.index(name) for name in ports]]

        def travel(key):
            return sum(rows[i][key] - rows[i-1][key] for i in indices if i)

        out[phase] = dict(frames=len(samples), rms=float(np.mean(tested*tested)**.5),
                          travelled=travel("route"), driven=travel("distance"),
                          positive=mean.max(0).tolist(), negative=mean.min(0).tolist(),
                          encoder_range=np.ptp(body, axis=0).tolist())
    return out


class GuidedRun(RoomRun):
    def __init__(self, rt, spawn, steps, level, sleep, *, wheel=False):
        super().__init__(rt, spawn=spawn, continuous=True, dual=True, effort=True)
        self.steps, self.level, self.sleep_s = steps, level, sleep
        self.wheel = wheel
        self.rewind = Rewind(len(steps) + 1)
        self.sent = {0: ("rest", None, 0)}
        self.previous = None
        self.rows, self.frozen, self.samples = [], {}, {}
        self.light, self.optical = None, {}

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
            # Constant test fixture at the initial wheel aperture. Opening
            # both grips at rest is the vehicle's physical exit mechanism.
            action = dict(action, grip=.5, left_grip=.5)
        serial = super()._actuate(frame, action, elapsed=elapsed)
        self.sent[serial] = next_phase, name, polarity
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
    run = GuidedRun(rt, args.spawn, steps, args.level, args.sleep, wheel=args.wheel)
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
    snapshots = dict(before="guided-1", trained="released", before_sleep="before_sleep", wake="wake")
    profile = dict(frames=run.frames, world_s=run.sim_time, wall_s=time.monotonic() - start,
                   driven=run.rows[-1]["distance"], in_car_frames=sum(r["in_car"] for r in run.rows),
                   ports=DUAL_PORTS, options=vars(args) | {"out": str(out)},
                   free=free_motion(run.rows, args.hold, args.ports),
                   before_motion=before_motion(run.rows),
                   optical={k: readout(run.frozen[v], run.optical) for k, v in snapshots.items()},
                   probe={k: readout(run.frozen[v], run.samples) for k, v in snapshots.items()})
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
