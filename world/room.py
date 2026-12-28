"""Baddle World source. The operator's image history never enters the organism."""
from __future__ import annotations

import math
import os
import time
from collections import deque
from itertools import chain

import numpy as np

from house.laws import MOMENT_S
from memory.core import GRAIN_S, grain_of, grain_weights
from world.rewind import Rewind
from world.kiosk import Kiosk
from world.terminal import Terminal, key_contacts
from world.room_link import DT, PHYSICS_HZ, SHAPE, SUBSTEPS, SENSES, LOAD_SENSES, DriveHistory, Observation, Room, anatomy
from world.sources import _RunBase
from world import mentor_voice
from world.vocal_feedback import VocalFeedback
from vision.eye import EYE_ORBIT_DEG, EYE_REST_DEG


class ExposureClock:
    """The eye samples each exposure. Recognition follows the house clock.

    With a full moment of unread light, allow the renderer to yield wall
    time. Never change the duration of a physics step or skip a sample.
    """
    def __init__(self):
        self.period = round(MOMENT_S / DT)
        # Measure throughput over one simulated second, including both
        # kinds of work. A single expensive image must not set the pace.
        self.costs = deque(maxlen=round(1 / DT))
        self.overloaded = False

    def recognize(self, seq):
        return (seq - 1) % self.period == 0

    def budget(self, cost, pending, hz):
        self.costs.append(cost)
        mean = sum(self.costs) / len(self.costs)
        if hz is not None:
            limit = SUBSTEPS / hz
            if pending >= self.period:
                self.overloaded = True
            elif mean <= limit:
                self.overloaded = False
            if not self.overloaded:
                return limit
        # Make room for already captured exposures in the same window.
        return mean * (1 + pending / self.costs.maxlen)


def emission(bc, previous, opening):
    """First controller output, before transmission. The hold and the initial
    slope use the same exposure interval. No later tick can reach either.
    """
    hold = bc.motor_stroke(np.asarray(opening)[None], DT)
    return hold, np.subtract(opening, previous) * SUBSTEPS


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
        self.comparison = None
        self.channels = ["room." + p for p in self.ports]
        couple_drive(bc, self.channels)
        self.last_drive = None
        self.elapsed = 0.
        self.effort = effort
        self.load_s = 0.
        self.started = rt._clock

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
        self.comparison = None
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

    def respond(self, obs: Observation, history: DriveHistory | None = None, *, retinal_only=False):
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
        self.comparison = None
        self.motion_sample = None
        motor = None
        if dt > DT:
            # Inertia continues under the last available excitation. Never
            # extend a command computed from the new image into its past.
            current, direct = bc.motor_sources(bc.expectation())
            bc.motor_advance(current, dt - DT, direct=direct)
        previous, self.last_drive = self.last_drive, None
        if history is not None:
            delay, opening, self.last_drive = sampled_emission(history, rt._clock)
        if history is None or previous is None or bc._front is None:
            bc.release_motion()
        else:
            previous_light = bc.optical_modes() if delay else None

            def emit():
                nonlocal motor
                stroke, change = emission(bc, previous, opening)
                source, expected = bc.motor_echo(self.channels, stroke, change=change)
                if stroke.any() or change.any():
                    motor = source
                bc.expect_motion(expected, previous_light=previous_light)

            # A tick inside a grain acts on that grain. Take the last
            # completed front before the step, never a later sensation.
            if delay:
                rt.at(grain_of(rt._clock + delay) * GRAIN_S, emit)
            else:
                emit()
        if self.effort and history is not None:
            # I² loss in equal normalized windings. Rate changes reach the
            # heart at emission, including a held joint at zero shaft speed.
            power = np.square(history.drive, dtype=np.float64).mean(axis=1)
            self.load_s += tick * float(power.sum())
            rt.acts.tone = float(power[0])
            for i in np.flatnonzero(np.diff(power)) + 1:
                rt.at(rt._clock + i*tick, lambda p=float(power[i]): setattr(rt.acts, "tone", p))
        # The ear and skin cover the complete packet. Only its final 100 ms
        # have a camera exposure. No fictitious frames during the gap.
        loads = history.loads if history is not None else None
        for i in range(0, len(rows), SUBSTEPS):
            window = slice(i, i + SUBSTEPS)
            law = self._sense(rows[window], tick, loads[window] if loads is not None else None)
            if i == 0:
                rt.hear_stream(self.ear, obs.pcm, source="room", live_out=False, exposure=dt)
            if i + SUBSTEPS < len(rows):
                # The eye position remains measurable between camera frames.
                self._sense_eye()
                rt._fed_at = rt._clock
                rt.live(DT)
        law["exposure_s"] = DT
        opts = {"retinal_only": True} if retinal_only else {}
        exposure = rt.see(obs.left, obs.right, law, dt, defer_gaze=True, **opts)
        self._sense_eye()
        rt.live(DT)
        result = bc.settle_motion(motor, DT)
        self.motion_sample = result
        if result is not None:
            self.updates += int(motor is not None)
            self.comparison = {name: float(getattr(result, name).norm()) * bc.x_min
                               for name in ("observed", "expected", "error", "cancelled", "residual", "unmet")}
        if "next_gaze" in exposure:
            exposure["next_gaze"]()
        self.steps += 1
        # The incoming image was not available during the previous setpoint.
        return dict(zip(self.ports, bc.motor_flow(self.channels, DT), strict=True)), bool(exposure["paired"])


def telemetry(frame, applied, learner=None):
    fields = ("zone", "region", "hour", "pose", "yaw", "in_car", "route", "hits", "distance")
    stats = {key: frame.state[key] for key in fields}
    stats.update(body=frame.senses.body, motors=applied)
    history = frame.history if hasattr(frame, "history") else None
    if history is not None and history.loads is not None:
        stats["loads"] = dict(zip(LOAD_SENSES, history.loads.mean(axis=0, dtype=np.float64).tolist(), strict=True))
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
                 wall_hz=PHYSICS_HZ):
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
        self.room = Room("home" if spawn == "continue" else spawn, continuous=continuous, dual=dual,
                         velocity=velocity, effort=effort, wall_hz=wall_hz,
                         resume=saved["physics"] if saved else None, network=self.kiosk is not None)
        self.terminal = Terminal(self.room.root, self.kiosk is not None, saved.get("desktop") if saved else None,
                                 feed=os.environ.get("BADDLE_WORLD_FEED")=="1")
        self.rewind = Rewind()
        site = saved["physics"].get("spawn") if saved else spawn
        tail = saved.get("vocal_tail", "") if saved else ""
        self.speaker = VocalFeedback(tail) if site in mentor_voice.SITES else None
        self.learner = RoomBody(rt, dual=dual, effort=self.room.effort)
        self.stats = {}

    def _loop(self):
        try:
            if self.continuous:
                # Build fixed optical geometry and device code before the
                # first servo tick. No synthetic exposure or time passes.
                from memory import parallel_bonds
                from vision.eye import RINGS, SPOKES
                bc = self.rt.substrate.belief_core
                bc.prepare(self.rt.place.layout_width())
                bc.prepare(RINGS * SPOKES)
                bc.prepare(2 * RINGS * SPOKES, spatial=True)
                parallel_bonds.prepare(bc.H.device)
                if bc.H.is_cuda:
                    self.rt.vision.prepare_stereo(SHAPE, 90., self.rt.path)
                if self.stop_event.is_set():
                    return
            if self.speaker:
                self.rt.subscribe(self.speaker)
            with self.room as room:
                bc = self.rt.substrate.belief_core
                hour = None
                nights = 0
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
                recognitions = 0
                if self.continuous:
                    room.start_stream()
                while not self.stop_event.is_set():
                    if self.continuous:
                        frame = room.exposure()
                    else:
                        clips = self.speaker.begin() if self.speaker else ()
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
                    heard = self.speaker.mix(frame, clips) if self.speaker else frame.senses
                    applied = dict(zip(room.ports, frame.history.drive.mean(0, dtype=np.float64).tolist(), strict=True))
                    room.display = self.terminal.tick(key_contacts(frame.query))
                    with self.rt._core:
                        if bc is not self.rt.substrate.belief_core:
                            raise RuntimeError("Память сменилась во время сеанса. Перезапустите мир.")
                        retinal_only = self.continuous and not clock.recognize(frame.seq)
                        action, self.paired = self.learner.respond(heard, frame.history, retinal_only=retinal_only)
                        recognitions += int(not retinal_only)
                        if self.continuous:
                            processed = time.monotonic()
                            budget = clock.budget(processed - started + overhead, room.pending, room.wall_hz)
                            if not self.stop_event.is_set():
                                clips = self.speaker.begin() if self.speaker else ()
                                serial = room.actuate(action, elapsed=budget)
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
                        if self.speaker and self.speaker.tail.size:
                            self.rt.world_state["vocal_tail"] = self.speaker.snapshot()
                    if self.kiosk and frame.query and not frame.query.startswith("@"):
                        room.answer = self.kiosk.lookup(frame.query)
                    self.stats = dict(telemetry(frame, applied, self.learner), nights=nights)
                    interval = ticks / PHYSICS_HZ
                    self.stats.update(ticks=ticks, interval_s=interval, intent=frame.state["servo"]["intent"],
                                      previous_ticks=frame.history.previous_ticks)
                    if self.continuous:
                        self.stats["wall_hz"] = frame.state["wall_hz"]
                        self.stats.update(pending=room.pending, commands=room.sent, recognitions=recognitions,
                                          target_hz=room.wall_hz, overloaded=clock.overloaded,
                                          recognized=not retinal_only, command_id=frame.state["servo"]["command_id"])
                    self.rewind.push(frame.seq, frame.views, self.stats, pcm=heard.pcm)
                    self._tick_done(frame.senses.left, interval)
                    if self.continuous:
                        overhead = time.monotonic() - processed
        except Exception as exc:
            self._fail(exc, "Baddle World: ")
        finally:
            if self.speaker:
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
