"""Baddle World source. The operator's image history never enters the organism."""
from __future__ import annotations

import math
import os
from collections import deque

import numpy as np

from world.rewind import Rewind
from world.kiosk import Kiosk
from world.terminal import Terminal, key_contacts
from world.room_link import DT, SUBSTEPS, PORTS, SENSES, Observation, Room
from world.sources import _RunBase


class Exploration:
    """Lengthen motor trials when recent sensations repeat. No scene state or named actions."""
    def __init__(self, quiet=0):
        self.quiet = quiet
        self.remaining = 0
        self.last = None
        self.decisions = 0

    def sample(self, rt, channels, *, fresh, onset, impact):
        self.quiet = 0 if fresh or onset else min(100, self.quiet + 1)
        # Interrupt on a change so the eligibility trace receives feedback for
        # the actual preceding command. Motor memory measures decisions, not frames.
        if not (fresh or onset or impact) and self.remaining:
            self.remaining -= 1
            return self.last
        level = max(0., (self.quiet - 24) / 76.)
        self.remaining = 0 if impact else round(18 * level)
        self.decisions += 1
        self.last = rt.motor_step(channels, explore=0.48 + 1.25 * level)
        return self.last


class RoomBody:
    """Generic drives: explore changes in contact, avoid impacts. No targets or scene queries."""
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
        self.surprises = 0
        self.recent = deque(maxlen=128)
        self.channels = ["room." + p for p in PORTS]
        self.exploration = None

    def feel(self, body):
        for k in SENSES:
            level = float(body[k])
            if abs(level) > 1e-4:
                sign = 1 if level > 0 else -1
                yield f"тело:room.{k}.{sign}", self.phases[k, sign], self.strength * min(1, abs(level))

    def novel(self, obs):
        # Episodic habituation to broad visual changes, independent of object identity.
        if self.steps != 1 and self.steps % 10:
            return False
        view = obs.left.reshape(6, 36, 12, 32, 3).mean(axis=(1, 3), dtype=np.float32)
        if any(np.abs(view - old).mean() < 18 for old in reversed(self.recent)):
            return False
        self.recent.append(view)
        return self.steps > 1

    def respond(self, obs: Observation):
        rt, s = self.rt, obs.body
        old = self.prev if self.prev is not None else s
        self.steps += 1
        law = dict(t=round(self.steps * DT, 3), fov_deg=90.0, toe=0.0, baseline=0.068,
                   eye_h=1.36 - 0.22 * math.sin(s["tilt"] * 1.32), gravity=9.81,
                   neck=s["pan"] * 1.4, yaw_rate=s["spin"] * 1.6,
                   pitch_rate=(s["tilt"] - old["tilt"]) * 1.32 / DT,
                   g_lon=(s["speed"] - old["speed"]) / DT)
        # Body odometry without the car's road/steering controller.
        rt.body.sense(law, DT)
        rt.feel(self.feel(s), DT)
        rt.hear_stream(self.ear, obs.pcm, source="room", live_out=False)
        paired = rt.see(obs.left, obs.right, law, DT)["paired"]
        rt.live(DT)
        # A sustained contact is not another onset. Visual novelty is evaluated
        # independently and carries a weaker signal.
        onset = s["touch"] > 0 and old["touch"] == 0
        impact = s["bump"] > 0.05 and old["bump"] <= 0.05
        fresh = self.novel(obs)
        self.surprises += int(fresh)
        signal = -s["bump"] if impact else (0.55 if onset else 0.08 if fresh else 0.0)
        self.touches += int(onset)
        if signal:
            # motor_step consumes the trace and returns zeros on a reinforcement call.
            rt.motor_step(self.channels, reward=signal, explore=0)
            self.updates += 1
        if self.exploration is None:
            trial = rt.motor_step(self.channels, explore=0.48)
        else:
            trial = self.exploration.sample(rt, self.channels, fresh=fresh, onset=onset, impact=impact)
        self.prev = s
        return {p: trial[ch] for p, ch in zip(PORTS, self.channels)}, bool(paired)


def telemetry(frame, applied, learner=None):
    fields = ("zone", "region", "hour", "pose", "yaw", "in_car", "route", "hits", "distance")
    stats = {key: frame.state[key] for key in fields}
    stats.update(body=frame.senses.body, motors=applied)
    if learner is not None:
        stats.update(touches=learner.touches, updates=learner.updates, surprises=learner.surprises)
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
        if os.environ.get("BADDLE_WANDER") == "1":
            self.learner.exploration = Exploration(saved["quiet"] if saved and "quiet" in saved else 0)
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
                        bc._motor_r_base = self.saved["baseline"]
                        bc._motor_last_err = self.saved["error"]
                    if self.fork:
                        bc._motor_rng = np.random.default_rng()
                action = {}
                room.display = self.terminal.tick()
                while not self.stop_event.is_set():
                    # In live sessions Godot keeps driving while respond() runs.
                    frame = room.drive(action or None) if self.continuous else room.step(**action)
                    if self.stop_event.is_set():
                        break
                    applied, ticks, senses = action, SUBSTEPS, frame.senses
                    if self.continuous:
                        integral = frame.state["servo"]["integral"]
                        ticks = integral["ticks"]
                        applied = {p: v / ticks for p, v in zip(PORTS, integral["pull"])}
                        # The original learner takes a single synchronized 100 ms exposure.
                        senses = Observation(senses.left, senses.right, senses.body, senses.pcm[-2205:])
                    room.display = self.terminal.tick(key_contacts(frame.query))
                    with self.rt._core:
                        if bc is not self.rt.substrate.belief_core:
                            raise RuntimeError("Память сменилась во время сеанса. Перезапустите мир.")
                        action, self.paired = self.learner.respond(senses)
                        # Schedule the house's existing consolidation once per simulated night.
                        current = frame.state["hour"]
                        if hour is not None and hour < 23 <= current:
                            self.rt.sleep()
                            nights += 1
                        hour = current
                        self.rt.world_state = dict(physics=frame.state, nights=nights, desktop=self.terminal.save(),
                                                   rng=bc._motor_rng.bit_generator.state,
                                                   baseline=bc._motor_r_base, error=bc._motor_last_err)
                        if self.learner.exploration:
                            self.rt.world_state["quiet"] = self.learner.exploration.quiet
                    if self.kiosk and frame.query and not frame.query.startswith("@"):
                        room.answer = self.kiosk.lookup(frame.query)
                    self.stats = dict(telemetry(frame, applied, self.learner), nights=nights)
                    if self.continuous:
                        self.stats.update(ticks=ticks, intent=frame.state["servo"]["intent"])
                    if self.learner.exploration:
                        self.stats["decisions"] = self.learner.exploration.decisions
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
