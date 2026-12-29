"""Baddle World source. The operator's image history never enters the organism."""
from __future__ import annotations

import math
import os
import time
from collections import deque
from itertools import chain

import numpy as np

from memory.core import GRAIN_S, grain_of, grain_weights
from world.rewind import Rewind
from world.kiosk import Kiosk
from world.terminal import Terminal, key_contacts
from world.room_link import DT, PHYSICS_HZ, SHAPE, SUBSTEPS, SENSES, LOAD_SENSES, DriveHistory, Observation, Room, anatomy
from world.sources import _RunBase
from world.vocal_feedback import VocalFeedback
from vision.eye import EYE_ORBIT_DEG, EYE_REST_DEG


class ExposureClock:
    """Wall-clock backpressure only. Knows neither images nor crystal time."""
    def __init__(self):
        # Measure throughput over one simulated second.
        self.costs = deque(maxlen=round(1 / DT))
        self.overloaded = False

    def budget(self, cost, pending, hz):
        self.costs.append(cost)
        mean = sum(self.costs) / len(self.costs)
        if hz is not None:
            limit = SUBSTEPS / hz
            if pending > 1:
                self.overloaded = True
            elif mean <= limit:
                self.overloaded = False
            if not self.overloaded:
                return limit
        # Make room for already captured exposures in the same window.
        return mean * (1 + pending / self.costs.maxlen)


def emission(bc, previous, opening):
    """First controller output, before transmission. The opening is held
    but its edge occupies one physics tick. Preserve that tick's power
    integral when using a single signed amplitude over the exposure.
    """
    hold = bc.motor_stroke(np.asarray(opening)[None], DT)
    return hold, np.subtract(opening, previous) * math.sqrt(SUBSTEPS)


def couple_drive(bc, channels):
    """Unit variation of one present opening at a fixed previous opening."""
    hold, slope = emission(bc, np.zeros(1), np.ones(1))
    bc.couple_motor(channels, hold.item(), slope.item())


def sampled_emission(history, start):
    """Command in the last complete receptor grain, using only the two
    openings. Later regulator samples may already contain a load response.
    The unobserved fraction of a late step remains for the next comparison.
    """
    drive, p = history.drive, history.previous_ticks
    if not 0 < p < history.ticks or np.array_equal(drive[p], drive[p-1]):
        return 0., drive[0], drive[-1].copy()
    tick = DT / SUBSTEPS
    boundary = p * tick
    end = grain_of(start + history.ticks * tick) * GRAIN_S
    share = min(1., max(0., (end - (start + boundary)) / GRAIN_S))
    if not share:
        return 0., drive[0], drive[p-1].copy()
    step = drive[p] - drive[p-1]
    return boundary, drive[p-1] + share * step, drive[-1] - (1. - share) * step


class RoomBody:
    """Transduce signals. No world metadata, reward schedule or action selection."""
    @staticmethod
    def receptor_phases(bc, *, dual=False):
        _, senses = anatomy(dual)
        if dual:
            # Append after every existing polarity to keep established phases.
            senses += LOAD_SENSES
        rng = np.random.default_rng(int(bc.seed) + 79)
        return {(k, sign): rng.uniform(0, 2 * np.pi, bc.n) for k in senses for sign in (-1, 1)}

    def __init__(self, rt, *, dual=False, effort=False):
        from hearing.stream import SoundStream
        self.rt = rt
        bc = rt.substrate.belief_core
        self.ear = SoundStream(bc)
        self.ports, self.senses = anatomy(dual)
        self.contacts = ("touch", "left_touch") if dual else ("touch",)
        self.phases = self.receptor_phases(bc, dual=dual)
        # Orbital angles are sensed inside the organism. Their phases are
        # independent of how many external encoders the body exposes.
        rng = np.random.default_rng(int(bc.seed) + 80)
        self.orbit = {(k, sign): rng.uniform(0, 2 * np.pi, bc.n)
                      for k in ("eye_x", "eye_y") for sign in (-1, 1)}
        # Preserve the calibration of each existing receptor when adding a limb.
        self.strength = math.sqrt(bc.n / len(SENSES))
        self.prev = None
        self.steps = self.touches = self.updates = 0
        self.motion_sample = None
        self.channels = ["room." + p for p in self.ports]
        couple_drive(bc, self.channels)
        self.last_drive = None
        self.elapsed = 0.
        self.effort = effort
        self.load_s = 0.
        self.started = rt._clock

    @property
    def comparison(self):
        """One device read for the observer, after the command has left."""
        if self.motion_sample is None:
            return None
        import torch
        names = ("observed", "expected", "error", "cancelled", "residual", "unmet")
        values = torch.stack([getattr(self.motion_sample, k).norm() for k in names]).tolist()
        scale = self.rt.substrate.belief_core.x_min
        return {k: v * scale for k, v in zip(names, values, strict=True)}

    def watch(self, rgb, dt=DT):
        """Внешняя камера даёт только свет. Нет ни проприоцепции, ни копии команды."""
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Expected a positive exposure")
        bc = self.rt.substrate.belief_core
        bc.release_motion()
        if self.elapsed and self.prev is None and self.rt.vision._sight is not None and bc._front is not None:
            bc.expect_motion(None)
        self.elapsed += dt
        self.prev = None
        self.last_drive = None
        self.motion_sample = None
        if self.effort:
            self.rt.acts.tone = 0.
        self.rt.see(rgb, None, dict(t=self.elapsed, fov_deg=90., toe=0.), dt)
        self.rt.live(dt)
        bc.settle_motion(None, dt)

    def feel(self, body, loads=None):
        readings = ((k, body[k]) for k in self.senses)
        if loads is not None:
            readings = chain(readings, zip(LOAD_SENSES, loads, strict=True))
        for k, raw in readings:
            level = float(raw)
            if level:
                sign = 1 if level > 0 else -1
                yield f"тело:room.{k}.{sign}", self.phases[k, sign], self.strength * min(1, abs(level))

    def _sense(self, rows, tick, loads=None):
        rt = self.rt
        signals = {}
        for i, row in enumerate(rows):
            s = dict(zip(self.senses, map(float, row), strict=True))
            self.elapsed += tick
            old = self.prev or s
            self.touches += sum(s[k] > 0 and old[k] == 0 for k in self.contacts)
            law = dict(t=self.elapsed, fov_deg=90., toe=0., baseline=.068,
                       eye_h=1.36 + .22 * math.sin(s["tilt"] * 1.32), gravity=9.81,
                       neck=s["pan"] * 1.4, neck_pitch=s["tilt"] * 1.32,
                       yaw_rate=s["spin"] * 1.6, g_lon=(s["speed"] - old["speed"]) / tick)
            rt.body.sense(law, tick)
            # Planar lateral acceleration at the axle (m/s²). Only the measured
            # speed and turn rate contribute. No inferred vertical impacts.
            law["g_lat"] = s["speed"] * law["yaw_rate"]
            otoliths, _ = rt.vestibular.moment(law)
            reactions = loads[i] if loads is not None else None
            for key, ph, a in (*self.feel(s, reactions), *otoliths):
                if key not in signals:
                    signals[key] = ph, np.zeros(len(rows))
                signals[key][1][i] = a
            self.prev = s
        # Preserve the duration of every physics tick, even between images.
        # Integrate each polarity *after* transduction, in units of one grain.
        # bc.feel sums the two sides of a grain split across successive frames.
        bc = rt.substrate.belief_core
        for k, weights in grain_weights(rt._clock, rt._clock + tick * len(rows), len(rows)):
            for key, (ph, signal) in signals.items():
                a = float(weights @ signal)
                if a > 0.:
                    bc.feel(key, ph, k * GRAIN_S, (k + 1) * GRAIN_S, a)
        return law

    def _sense_eye(self):
        """Actual position at the exposure, before the next fixation is chosen."""
        rt = self.rt
        eye = rt.gaze.eye
        if eye is None:
            return
        bc = rt.substrate.belief_core
        # Paired stretch receptors are unloaded at the orbit's resting
        # angle. Only actual displacement reaches the crystal, never held.
        extension = eye[0], eye[1] + math.radians(EYE_REST_DEG)
        for axis, angle in zip(("eye_x", "eye_y"), extension, strict=True):
            if not angle:
                continue
            sign = 1 if angle > 0 else -1
            level = self.strength * min(1., abs(angle) / math.radians(EYE_ORBIT_DEG))
            for k, weights in grain_weights(rt._clock, rt._clock + DT, 1):
                bc.feel(f"тело:room.{axis}.{sign}", self.orbit[axis, sign],
                        k * GRAIN_S, (k + 1) * GRAIN_S, level * float(weights[0]), elastic=True)

    def respond(self, obs: Observation, history: DriveHistory | None = None):
        rt = self.rt
        bc = rt.substrate.belief_core
        if history is not None and history.drive.shape[1] != len(self.ports):
            raise ValueError("Drive history does not match the receiving body")
        if history is None and obs.body.keys() != set(self.senses):
            raise ValueError("Observation does not match the receiving body")
        rows, tick = (history.body, DT / SUBSTEPS) if history is not None else (
            np.array([[obs.body[k] for k in self.senses]]), DT)
        dt = len(rows) * tick
        if history is not None and len(rows) % SUBSTEPS:
            raise ValueError("Expected complete physical exposure windows")
        self.motion_sample = None
        motor = held = None
        previous, self.last_drive = self.last_drive, None
        if history is not None:
            delay, opening, self.last_drive = sampled_emission(history, rt._clock)
        if history is None or previous is None or bc._front is None:
            bc.release_motion()
        else:
            previous_light = bc.optical_modes() if delay else None
            onset, end = rt._clock + delay, rt._clock + dt

            def emit():
                nonlocal motor
                stroke, change = emission(bc, previous, opening)
                if stroke.any() or change.any():
                    motor = bc.motor_source(self.channels, stroke, change=change)
                bc.open_motion(motor, onset, end, previous_light=previous_light)

            # A tick inside a grain acts on that grain. Take the last
            # completed front before the step, never a later sensation.
            if delay:
                if previous.any():
                    hold, _ = emission(bc, previous, previous)
                    held = bc.motor_source(self.channels, hold)
                rt.at(grain_of(rt._clock + delay) * GRAIN_S, emit)
            else:
                emit()
        if self.effort and history is not None:
            # Supply power includes heat at stall. Direct drives historically
            # reported current only, so keep their I² load for old recordings.
            power = (history.power.astype(np.float64) if history.power is not None
                     else np.square(history.drive, dtype=np.float64).mean(axis=1))
            self.load_s += tick * float(power.sum())
            rt.acts.tone = float(power[0])
            for i in np.flatnonzero(np.diff(power)) + 1:
                rt.at(rt._clock + i*tick, lambda p=float(power[i]): setattr(rt.acts, "tone", p))
        # The ear and skin cover the complete packet. Only its final 100 ms
        # have a camera exposure. No fictitious frames during the gap.
        loads = history.loads if history is not None else None
        with bc.motor_interval(rt._clock, rt._clock + dt, held=held):
            for i in range(0, len(rows), SUBSTEPS):
                window = slice(i, i + SUBSTEPS)
                law = self._sense(rows[window], tick, loads[window] if loads is not None else None)
                if i == 0:
                    rt.hear_stream(self.ear, obs.pcm, source="room", live_out=False, exposure=dt)
                if i + SUBSTEPS >= len(rows):
                    law["exposure_s"] = DT
                    exposure = rt.see(obs.left, obs.right, law, dt, defer_gaze=True, road=False)
                else:
                    rt._fed_at = rt._clock
                self._sense_eye()
                rt.live(DT)
        result = bc.settle_motion(motor, DT, optical_change=exposure.get("optical_change"))
        self.motion_sample = result
        if result is not None:
            self.updates += int(motor is not None)
        if "next_gaze" in exposure:
            exposure["next_gaze"]()
        self.steps += 1
        # The incoming image was not available during the previous setpoint.
        return dict(zip(self.ports, bc.motor_flow(self.channels), strict=True)), bool(exposure["paired"])


def telemetry(frame, applied, learner=None):
    fields = ("zone", "region", "hour", "pose", "yaw", "in_car", "route", "hits", "distance")
    stats = {key: frame.state[key] for key in fields}
    stats.update(body=frame.senses.body, motors=applied)
    history = frame.history if hasattr(frame, "history") else None
    if history is not None and history.loads is not None:
        stats["loads"] = dict(zip(LOAD_SENSES, history.loads.mean(axis=0, dtype=np.float64).tolist(), strict=True))
        if history.force is not None:
            ports, _ = anatomy(True)
            stats["force"] = dict(zip(ports, history.force.mean(axis=0, dtype=np.float64).tolist(), strict=True))
            stats["power"] = float(history.power.mean(dtype=np.float64))
            stats["reserve"] = dict(zip(ports, frame.state["servo"]["muscles"]["reserve"], strict=True))
    # External measuring instruments only. Never pass these fields to respond().
    stats.update({k: frame.state[k] for k in ("held", "left_held") if k in frame.state})
    person = frame.state.get("mentor")
    if person:
        speech = frame.state["lesson"]
        stats["mentor"] = dict(action=person["action"], position=person["pose"],
                               distance=math.dist(person["pose"], stats["pose"]),
                               utterances=speech["count"], speaking=bool(speech["key"]))
    if learner is not None:
        if frame.history is not None:
            stats["end_contact"] = {k: float(frame.history.body[-1, learner.senses.index(k)])
                                    for k in learner.contacts}
        stats.update(touches=learner.touches, updates=learner.updates, prediction=learner.comparison,
                     settled=learner.motion_sample is not None,
                     body_s=learner.elapsed, exposure_s=learner.steps * DT, gaze=learner.rt.gaze.eye,
                     substrate_s=learner.rt._clock - learner.started,
                     retinal_overlap=learner.rt.gaze.retinal_overlap,
                     spatial_overlap=learner.rt.gaze.spatial_overlap)
        if learner.effort:
            stats.update(load_s=learner.load_s, effort=learner.rt.acts.tone)
        sight = learner.rt.vision._sight
        if sight is not None:
            from vision.optics import eye_cams, gaze_frac
            # Left-camera ray at exposure, before a new fixation. Observer only.
            ray = sight.gaze[0] + .5 * sight.verge, sight.gaze[1]
            stats["fovea_xy"] = gaze_frac(ray, SHAPE, 90., eye_cams()[0])
    return stats


class RoomRun(_RunBase):
    """New runs have two arms. Resume keeps the saved anatomy and servo mode."""
    def __init__(self, rt, spawn="continue", *, fork=False, continuous=True, dual=None, velocity=None, effort=None,
                 muscles=None, wall_hz=PHYSICS_HZ):
        self._init_readout(rt)
        saved = rt.world_state if spawn == "continue" else None
        if dual is None:
            arms = saved["physics"]["arms"] if (saved and "arms" in saved["physics"]) else 1
            dual = not saved or arms == 2
        self.saved = saved
        self.fork = fork
        self.kiosk = Kiosk() if os.environ.get("BADDLE_WORLD_WEB") == "1" else None
        self.continuous = continuous
        self.pace = ("lockstep" if not continuous else "adaptive" if wall_hz is None
                     else "realtime" if wall_hz == PHYSICS_HZ else "fixed")
        if effort is None and velocity is None and not saved:
            effort = True
        if muscles is None and not saved:
            muscles = bool(dual and effort)
        self.room = Room("home" if spawn == "continue" else spawn, continuous=continuous, dual=dual,
                         velocity=velocity, effort=effort, muscles=muscles, wall_hz=wall_hz, audio_channels=2,
                         resume=saved["physics"] if saved else None, network=self.kiosk is not None)
        self.terminal = Terminal(self.room.root, self.kiosk is not None, saved.get("desktop") if saved else None,
                                 feed=os.environ.get("BADDLE_WORLD_FEED")=="1")
        self.rewind = Rewind()
        self.speaker = VocalFeedback(saved.get("vocal_tail", "") if saved else "")
        self.learner = RoomBody(rt, dual=dual, effort=self.room.effort)
        self.stats = {}

    def _actuate(self, frame, action, *, elapsed):
        """External rigs may intervene at the cable, after the organism has responded."""
        del frame
        return self.room.actuate(action, elapsed=elapsed)

    def _loop(self):
        try:
            if self.continuous:
                # Build fixed optical geometry and device code before the
                # first servo tick. No synthetic exposure or time passes.
                from memory import parallel_bonds
                from vision.eye import RINGS, SPOKES
                bc = self.rt.substrate.belief_core
                bc.prepare(self.rt.place.layout_width())
                bc.optical_basis((RINGS, SPOKES))
                bc.optical_basis((RINGS, SPOKES, 2), spatial=True)
                parallel_bonds.prepare(bc.H.device)
                if bc.H.is_cuda:
                    self.rt.vision.prepare_stereo(SHAPE, 90.)
                if self.stop_event.is_set():
                    return
            self.rt.subscribe(self.speaker)
            with self.room as room:
                bc = self.rt.substrate.belief_core
                hour = None
                nights = 0
                thought = self.rt.thought
                ignitions, episodes = thought.ignitions, thought.episodes
                with self.rt._core:
                    bc._EM = None
                    if self.saved:
                        hour = self.saved["physics"]["hour"]
                        nights = self.saved["nights"]
                        bc._motor_rng.bit_generator.state = self.saved["rng"]
                    if self.fork:
                        bc._motor_rng = np.random.default_rng()
                        bc._motor_wave = bc._z(bc._motor_rng.uniform(0, 2*np.pi, bc.n)) * bc.x_min
                action = {}
                room.display = self.terminal.tick()
                voices = {}
                clock = ExposureClock()
                overhead = 0.
                if self.continuous:
                    room.start_stream()
                while not self.stop_event.is_set():
                    if self.continuous:
                        frame = room.exposure()
                    else:
                        clips = self.speaker.begin()
                        frame = room.drive(action or None)
                    started = time.monotonic()
                    if self.stop_event.is_set():
                        break
                    if frame.history is None:
                        raise RuntimeError("Обновите Baddle_World для записи сигналов приводов")
                    ticks = frame.history.ticks
                    # The mouth and the motor command travel together. Pending
                    # samples cannot hear speech generated after their capture.
                    if self.continuous:
                        clips = voices.pop(frame.state["servo"]["command_id"], ())
                    heard = self.speaker.mix(frame, clips)
                    applied = dict(zip(room.ports, frame.history.drive.mean(0, dtype=np.float64).tolist(), strict=True))
                    room.display = self.terminal.tick(key_contacts(frame.query))
                    with self.rt._core:
                        if bc is not self.rt.substrate.belief_core:
                            raise RuntimeError("Память сменилась во время сеанса. Перезапустите мир.")
                        action, self.paired = self.learner.respond(heard, frame.history)
                        if self.continuous:
                            processed = time.monotonic()
                            budget = clock.budget(processed - started + overhead, room.pending, room.wall_hz)
                            if not self.stop_event.is_set():
                                clips = self.speaker.begin()
                                serial = self._actuate(frame, action, elapsed=budget)
                                if clips:
                                    voices.setdefault(serial, []).extend(clips)
                        # Schedule the house's existing consolidation once per simulated night.
                        current = frame.state["hour"]
                        if hour is not None and hour < 23 <= current:
                            self.rt.sleep()
                            nights += 1
                        hour = current
                        self.rt.world_state = dict(physics=frame.state, nights=nights, desktop=self.terminal.save(),
                                                   rng=bc._motor_rng.bit_generator.state)
                        if self.speaker.tail.size:
                            self.rt.world_state["vocal_tail"] = self.speaker.snapshot()
                    if self.kiosk and frame.query and not frame.query.startswith("@"):
                        room.answer = self.kiosk.lookup(frame.query)
                    self.stats = dict(telemetry(frame, applied, self.learner), nights=nights,
                                      ignitions=thought.ignitions - ignitions, active=thought.active,
                                      episodes=thought.episodes - episodes)
                    interval = ticks / PHYSICS_HZ
                    self.stats.update(ticks=ticks, interval_s=interval, intent=frame.state["servo"]["intent"],
                                      previous_ticks=frame.history.previous_ticks)
                    if self.continuous:
                        self.stats["wall_hz"] = frame.state["wall_hz"]
                        self.stats.update(pending=room.pending, commands=room.sent, recognitions=self.learner.steps,
                                          target_hz=room.wall_hz, overloaded=clock.overloaded,
                                          recognized=True, command_id=frame.state["servo"]["command_id"])
                    self.rewind.push(frame.seq, frame.views, self.stats, pcm=heard.pcm)
                    self._tick_done(frame.senses.left, interval)
                    if self.continuous:
                        overhead = time.monotonic() - processed
        except Exception as exc:
            self._fail(exc, "Baddle World: ")
        finally:
            self.rt.unsubscribe(self.speaker)
            self.terminal.close()
            # A later source's reward must not reinforce this body's last move.
            with self.rt._core:
                bc = self.rt.substrate.belief_core
                bc._EM = None
                bc.release_motion()
                if self.learner.effort:
                    self.rt.acts.tone = 0.

    def state(self):
        return {**super().state(), "mode": "room", "stats": self.stats, "range": self.rewind.limits(),
                "dt": DT, "pace": self.pace, "web": self.kiosk is not None}
