"""Baddle World source for Baddle-Zero: direct physical loop (sight + sound + body -> ZeroCore -> motors)."""
from __future__ import annotations

from collections import deque
import os
import time

import numpy as np

from house.runtime import EYE_PORTS
from vision.eye import FIELD_HALF_DEG
from world.kiosk import Kiosk
from world.rewind import Rewind
from world.room_link import (
    DT,
    LEGACY_FOV_DEG,
    LOAD_SENSES,
    PHYSICS_HZ,
    SHAPE,
    SUBSTEPS,
    DriveHistory,
    Observation,
    Room,
    anatomy,
)
from world.sources import _RunBase
from world.terminal import Terminal, key_contacts
from world.vocal_feedback import VocalFeedback


class ExposureClock:
    def __init__(self):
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
        return mean * (1 + pending / self.costs.maxlen)


class RoomBody:
    """Thin physical transducer between Baddle_World and ZeroCore (zero rewards, zero metadata)."""

    def __init__(self, rt, *, dual: bool = True, effort: bool = True, explore: bool = True):
        self.rt = rt
        self.ports, self.senses = anatomy(dual)
        self.contacts = ("touch", "left_touch") if dual else ("touch",)
        self.channels = ["room." + p for p in self.ports]
        self.windings = (*self.channels, *EYE_PORTS)
        self.last_motor_effort = {}
        self.last_expectation_effect = {}
        self.effort = bool(effort)
        self.explore = bool(explore)
        self.prev = None
        self.steps = self.touches = 0
        self.elapsed = 0.0
        self.load_s = 0.0
        self.last_mismatch_rms = 0.0
        self.last_pcm = None

    def _body_vector(self, obs: Observation, history: DriveHistory | None) -> tuple[np.ndarray, float, dict, float]:
        bump_idx = self.senses.index("bump")
        if history is not None:
            rows = history.body
            dt = float(history.ticks) / PHYSICS_HZ
            last = dict(zip(self.senses, map(float, rows[-1]), strict=True))
            impact = float(np.max(rows[:, bump_idx]))
            for row in rows:
                s = dict(zip(self.senses, map(float, row), strict=True))
                old = self.prev or s
                self.touches += sum(s[k] > 0 and old[k] == 0 for k in self.contacts)
                self.prev = s
            vec = rows.mean(axis=0).astype(np.float32)
            if history.loads is not None:
                vec = np.concatenate([vec, history.loads.mean(axis=0).astype(np.float32)])
            if self.effort:
                pwr = history.power if history.power is not None else np.square(history.drive)
                self.load_s += float(np.mean(pwr)) * dt
        else:
            dt = DT
            last = {k: float(obs.body[k]) for k in self.senses}
            impact = float(last["bump"])
            old = self.prev or last
            self.touches += sum(last[k] > 0 and old[k] == 0 for k in self.contacts)
            self.prev = last
            vec = np.asarray([last[k] for k in self.senses], dtype=np.float32)
        self.elapsed += dt
        law = {
            "t": self.elapsed,
            "toe": 0.0,
            "baseline": 0.068,
            "neck": last["pan"] * 1.4,
            "neck_pitch": last["tilt"] * 1.32,
        }
        return vec, dt, law, impact

    def respond(self, obs: Observation, history: DriveHistory | None = None, *,
                fov_deg: float = LEGACY_FOV_DEG) -> tuple[dict[str, float], bool]:
        body_vec, dt, law, impact = self._body_vector(obs, history)
        law["fov_deg"] = fov_deg
        zc = self.rt.core
        m_copy = None
        if history is not None:
            mean_drive = history.drive.mean(axis=0).astype(np.float32)
            m_copy = zc.motor_copy_wave(self.channels, mean_drive)
        res = self.rt.see(obs.left, obs.right, law, dt, body_vec=body_vec, motor_copy=m_copy,
                          explore=self.explore, pcm=obs.pcm, body_ports=self.channels, impact=impact)
        self.last_pcm = res["pcm"]
        self.last_mismatch_rms = float(res["mismatch"].norm().item()) * zc.x_min
        self.steps += 1
        pulls = zc.act(self.windings)
        self.last_motor_effort = dict(zip(self.windings, pulls, strict=True))
        # Same physical state, same spontaneous current. Only the present
        # response to the unconfirmed sensory wave is absent in this readout.
        other = zc.act(self.windings, wave=zc.motor_wave - res["response"])
        self.last_expectation_effect = {p: a - b for p, a, b in zip(self.windings, pulls, other, strict=True)}
        return dict(zip(self.ports, pulls[:len(self.ports)], strict=True)), bool(res["paired"])



def telemetry(frame, applied, learner: RoomBody | None = None) -> dict:
    fields = ("zone", "region", "hour", "pose", "yaw", "in_car", "route", "hits", "distance", "fov_deg")
    stats = {key: frame.state[key] for key in fields if key in frame.state}
    stats.update(body=frame.senses.body, motors=applied)
    if frame.history is not None and frame.history.loads is not None:
        stats["loads"] = dict(zip(LOAD_SENSES, frame.history.loads.mean(axis=0, dtype=np.float64).tolist(), strict=True))
    for k in ("held", "left_held"):
        if k in frame.state:
            stats[k] = frame.state[k]
    if learner is not None:
        stats.update(touches=learner.touches, steps=learner.steps, body_s=learner.elapsed,
                     next_action=learner.last_motor_effort, expectation_effect=learner.last_expectation_effect,
                     gaze=learner.rt.vision.eye, mismatch_rms=learner.last_mismatch_rms, load_s=learner.load_s)
        if learner.rt.vision._sight is not None:
            from vision.optics import eye_cams, gaze_frac
            s = learner.rt.vision._sight
            stats["fovea_xy"] = gaze_frac((s.gaze[0] + 0.5 * s.verge, s.gaze[1]), SHAPE,
                                         learner.rt.law["fov_deg"], eye_cams()[0])
    return stats



class RoomRun(_RunBase):
    def __init__(self, rt, spawn="continue", *, fork=False, continuous=True, dual=None,
                 velocity=None, effort=None, muscles=None, wall_hz=PHYSICS_HZ):
        self._init_readout(rt)
        saved = rt.world_state if spawn == "continue" else None
        if dual is None:
            arms = saved["physics"]["arms"] if (saved and "arms" in saved["physics"]) else 2
            dual = not saved or arms == 2
        self.saved = saved
        del fork
        self.kiosk = Kiosk() if os.environ.get("BADDLE_WORLD_WEB") == "1" else None
        self.continuous = continuous
        self.pace = "lockstep" if not continuous else ("adaptive" if wall_hz is None else "realtime")
        if effort is None and velocity is None and not saved:
            effort = True
        if muscles is None and not saved:
            muscles = bool(dual and effort)
        self.room = Room(
            "home" if spawn == "continue" else spawn, continuous=continuous, dual=dual,
            velocity=velocity, effort=effort, muscles=muscles, wall_hz=wall_hz, audio_channels=2,
            fov_deg=None if saved else 2 * FIELD_HALF_DEG,
            resume=saved["physics"] if saved else None, network=self.kiosk is not None,
        )
        self.terminal = Terminal(self.room.root, self.kiosk is not None, saved.get("desktop") if saved else None,
                                 feed=os.environ.get("BADDLE_WORLD_FEED") == "1")
        self.rewind = Rewind()
        self.speaker = VocalFeedback(saved.get("vocal_tail", "") if saved else "")
        self.learner = RoomBody(rt, dual=dual, effort=self.room.effort)
        self.stats = {}

    def _loop(self):
        try:
            self.rt.subscribe(self.speaker)
            with self.room as room:
                hour = self.saved["physics"]["hour"] if self.saved else None
                nights = self.saved["nights"] if self.saved else 0
                action, voices, clock, overhead = {}, {}, ExposureClock(), 0.0
                room.display = self.terminal.tick()
                if self.continuous:
                    room.start_stream()
                while not self.stop_event.is_set():
                    frame = room.exposure() if self.continuous else room.drive(action or None)
                    started = time.monotonic()
                    if self.stop_event.is_set():
                        break
                    ticks = frame.history.ticks
                    clips = voices.pop(frame.state["servo"]["command_id"], ()) if self.continuous else self.speaker.begin()
                    heard = self.speaker.mix(frame, clips)
                    applied = dict(zip(room.ports, frame.history.drive.mean(0, dtype=np.float64).tolist(), strict=True))
                    room.display = self.terminal.tick(key_contacts(frame.query))
                    with self.rt._core:
                        action, self.paired = self.learner.respond(heard, frame.history, fov_deg=room.fov_deg)
                        if self.continuous and not self.stop_event.is_set():
                            processed = time.monotonic()
                            budget = clock.budget(processed - started + overhead, room.pending, room.wall_hz)
                            clips = self.speaker.begin()
                            serial = room.actuate(action, elapsed=budget)
                            if clips:
                                voices.setdefault(serial, []).extend(clips)
                        current = frame.state["hour"]
                        if hour is not None and hour < 23 <= current:
                            self.rt.sleep()
                            nights += 1
                        hour = current
                        self.rt.world_state = dict(physics=frame.state, nights=nights, desktop=self.terminal.save())
                        if self.speaker.tail.size:
                            self.rt.world_state["vocal_tail"] = self.speaker.snapshot()
                    if self.kiosk and frame.query and not frame.query.startswith("@"):
                        room.answer = self.kiosk.lookup(frame.query)
                    interval = ticks / PHYSICS_HZ
                    self.stats = dict(telemetry(frame, applied, self.learner), nights=nights, ticks=ticks,
                                      interval_s=interval, intent=frame.state["servo"]["intent"])
                    self.rewind.push(frame.seq, frame.views, self.stats, pcm=self.learner.last_pcm)
                    self._tick_done(frame.senses.left, interval)
                    if self.continuous:
                        overhead = time.monotonic() - processed
        except Exception as exc:
            self._fail(exc, "Baddle World: ")
        finally:
            self.rt.unsubscribe(self.speaker)
            self.terminal.close()

    def state(self):
        return {**super().state(), "mode": "room", "stats": self.stats, "range": self.rewind.limits(),
                "dt": DT, "pace": self.pace, "web": self.kiosk is not None}
