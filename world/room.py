"""Baddle World source. The operator's image history never enters the organism."""
from __future__ import annotations

import math
import os

import numpy as np

from memory.core import GRAIN_S, grain_of
from world.rewind import Rewind
from world.kiosk import Kiosk
from world.terminal import Terminal, key_contacts
from world.room_link import DT, SUBSTEPS, PORTS, SENSES, DriveHistory, Observation, Room
from world.sources import _RunBase


class RoomBody:
    """Transduce signals. No world metadata, reward schedule or action selection."""
    def __init__(self, rt):
        from hearing.stream import SoundStream
        self.rt = rt
        bc = rt.substrate.belief_core
        self.ear = SoundStream(bc)
        rng = np.random.default_rng(int(bc.seed) + 79)
        self.phases = {(k, sign): rng.uniform(0, 2 * np.pi, bc.n) for k in SENSES for sign in (-1, 1)}
        self.strength = math.sqrt(bc.n / len(SENSES))
        self.prev = None
        self.steps = self.touches = self.updates = 0
        self.comparison = None
        self.channels = ["room." + p for p in PORTS]
        self.elapsed = 0.

    def watch(self, rgb, dt=DT):
        """Внешняя камера даёт только свет. Нет ни проприоцепции, ни копии команды."""
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Expected a positive exposure")
        self.elapsed += dt
        self.prev = None
        self.rt.see(rgb, None, dict(t=self.elapsed, fov_deg=90., toe=0.), dt)
        self.rt.live(dt)

    def feel(self, body):
        for k in SENSES:
            level = float(body[k])
            if level:
                sign = 1 if level > 0 else -1
                yield f"тело:room.{k}.{sign}", self.phases[k, sign], self.strength * min(1, abs(level))

    def _sense(self, rows, tick):
        rt = self.rt
        for row in rows:
            s = dict(zip(SENSES, map(float, row)))
            self.elapsed += tick
            old = self.prev or s
            self.touches += int(s["touch"] > 0 and old["touch"] == 0)
            law = dict(t=self.elapsed, fov_deg=90., toe=0., baseline=.068,
                       eye_h=1.36 - .22 * math.sin(s["tilt"] * 1.32), gravity=9.81,
                       neck=s["pan"] * 1.4, neck_pitch=s["tilt"] * 1.32,
                       yaw_rate=s["spin"] * 1.6, g_lon=(s["speed"] - old["speed"]) / tick)
            rt.body.sense(law, tick)
            self.prev = s
        # Integrate the actual skin and joint samples over each grain of the exposure.
        bc = rt.substrate.belief_core
        start = bc._k
        grains = grain_of(rt._clock + DT) - start
        count = min(len(rows), grains)
        for i, group in enumerate(np.array_split(rows, count)):
            lo = start + i * grains // count
            hi = start + (i+1) * grains // count
            for key, ph, a in self.feel(dict(zip(SENSES, group.mean(0)))):
                bc.feel(key, ph, lo * GRAIN_S, hi * GRAIN_S, a)
        return law

    def respond(self, obs: Observation, history: DriveHistory | None = None):
        rt = self.rt
        bc = rt.substrate.belief_core
        rows, tick = (history.body, DT / SUBSTEPS) if history is not None else (
            np.array([[obs.body[k] for k in SENSES]]), DT)
        dt = len(rows) * tick
        # The world keeps moving while the cortex reads a frame. Age the bonds
        # for the uncovered interval without presenting invented camera frames.
        if dt > DT:
            bc._age(dt - DT)
        self.comparison = None
        copy = history is not None and self.prev is not None and bc._front is not None
        if copy:
            before = bc.sensory_front()
            # Same exposure as the skin and cochlea. Keep physical phase, but
            # a delayed frame is still one observation of a bounded signal.
            stroke = bc.motor_stroke(history.drive, tick) * (DT / dt)
            motor, expected = bc.motor_echo(self.channels, stroke)
            bc.expect_motion(expected)

        law = self._sense(rows, tick)
        rt.hear_stream(self.ear, obs.pcm, source="room", live_out=False, exposure=DT)
        law["exposure_s"] = DT
        paired = rt.see(obs.left, obs.right, law, dt)["paired"]
        rt.live(DT)
        if copy:
            observed = bc.sensory_front() - before
            error = observed - expected
            if stroke.any():
                bc.motor_return(motor, error, DT)
                self.updates += 1
            self.comparison = {k: float(v.norm()) * bc.x_min for k, v in
                               (("observed", observed), ("expected", expected), ("error", error))}
        self.steps += 1
        # The incoming image was not available during the previous setpoint.
        return dict(zip(PORTS, bc.motor_flow(self.channels, DT))), bool(paired)


def telemetry(frame, applied, learner=None):
    fields = ("zone", "region", "hour", "pose", "yaw", "in_car", "route", "hits", "distance")
    stats = {key: frame.state[key] for key in fields}
    stats.update(body=frame.senses.body, motors=applied)
    if learner is not None:
        stats.update(touches=learner.touches, updates=learner.updates, prediction=learner.comparison,
                     body_s=learner.elapsed, exposure_s=learner.steps * DT, gaze=learner.rt.gaze.eye)
    return stats


class RoomRun(_RunBase):
    def __init__(self, rt, spawn="continue", *, fork=False, continuous=True):
        self._init_readout(rt)
        saved = rt.world_state if spawn == "continue" else None
        self.saved = saved
        self.fork = fork
        self.kiosk = Kiosk() if os.environ.get("BADDLE_WORLD_WEB") == "1" else None
        self.continuous = continuous
        self.room = Room("home" if spawn == "continue" else spawn, continuous=continuous,
                         resume=saved["physics"] if saved else None, network=self.kiosk is not None)
        self.terminal = Terminal(self.room.root, self.kiosk is not None, saved.get("desktop") if saved else None,
                                 feed=os.environ.get("BADDLE_WORLD_FEED")=="1")
        self.rewind = Rewind()
        self.learner = RoomBody(rt)
        self.stats = {}

    def _loop(self):
        try:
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
                while not self.stop_event.is_set():
                    # In live sessions Godot keeps driving while respond() runs.
                    frame = room.drive(action or None)
                    if self.stop_event.is_set():
                        break
                    if frame.history is None:
                        raise RuntimeError("Обновите Baddle_World для записи сигналов приводов")
                    ticks = frame.history.ticks
                    applied = dict(zip(PORTS, frame.history.drive.mean(0, dtype=np.float64).tolist()))
                    room.display = self.terminal.tick(key_contacts(frame.query))
                    with self.rt._core:
                        if bc is not self.rt.substrate.belief_core:
                            raise RuntimeError("Память сменилась во время сеанса. Перезапустите мир.")
                        action, self.paired = self.learner.respond(frame.senses, frame.history)
                        # Schedule the house's existing consolidation once per simulated night.
                        current = frame.state["hour"]
                        if hour is not None and hour < 23 <= current:
                            self.rt.sleep()
                            nights += 1
                        hour = current
                        self.rt.world_state = dict(physics=frame.state, nights=nights, desktop=self.terminal.save(),
                                                   rng=bc._motor_rng.bit_generator.state)
                    if self.kiosk and frame.query and not frame.query.startswith("@"):
                        room.answer = self.kiosk.lookup(frame.query)
                    self.stats = dict(telemetry(frame, applied, self.learner), nights=nights)
                    self.stats.update(ticks=ticks, intent=frame.state["servo"]["intent"],
                                      previous_ticks=frame.history.previous_ticks)
                    self.rewind.push(frame.seq, frame.views, self.stats)
                    self._tick_done(frame.senses.left, ticks * DT / SUBSTEPS)
        except Exception as exc:
            self._fail(exc, "Baddle World: ")
        finally:
            self.terminal.close()
            # A later source's reward must not reinforce this body's last move.
            with self.rt._core:
                self.rt.substrate.belief_core._EM = None

    def state(self):
        return {**super().state(), "mode": "room", "stats": self.stats, "range": self.rewind.limits(),
                "dt": DT, "web": self.kiosk is not None}
