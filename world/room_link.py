"""Body API for live drives and lockstep probes. Physics and diagnostics stay outside the learner's Observation."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import time
from dataclasses import dataclass

import numpy as np
from world import mentor_voice

DT = 0.1
SUBSTEPS = 6
PHYSICS_HZ = round(SUBSTEPS / DT)
PORTS = ("drive", "turn", "pan", "tilt", "slide", "lift", "reach", "grip")
SENSES = ("speed", "spin", "pan", "tilt", "slide", "lift", "reach", "grip", "touch", "bump")
# The original right arm and chassis retain their positions in both streams.
_LEFT_JOINTS = ("left_slide", "left_lift", "left_reach", "left_grip")
DUAL_PORTS = PORTS + _LEFT_JOINTS
DUAL_SENSES = SENSES + _LEFT_JOINTS + ("left_touch",)
_ARM_LOADS = ("wrist_x", "wrist_y", "wrist_z", "elbow_x", "elbow_y", "elbow_z",
              "shoulder_x", "shoulder_y", "shoulder_z")
_TENSIONS = ("tension_slide", "tension_lift", "tension_reach", "tension_grip")
LOAD_SENSES = (_ARM_LOADS + tuple("left_" + key for key in _ARM_LOADS)
               + ("wheel_pull", "left_wheel_pull", "wheel_load", "left_wheel_load")
               + _TENSIONS + tuple("left_" + key for key in _TENSIONS))
SHAPE = (216, 384, 3)
SITES = ("home", "screen", "street", "garage", "car", "track", "park", "school", "library", "terminal",
         "lab", "workshop", "bench", "night", "tables", "cradle", "tilt", "push", *mentor_voice.SITES)


def anatomy(dual: bool):
    return (DUAL_PORTS, DUAL_SENSES) if dual else (PORTS, SENSES)


@dataclass(frozen=True)
class Observation:
    left: np.ndarray
    right: np.ndarray
    body: dict[str, float]
    pcm: np.ndarray


@dataclass(frozen=True, slots=True)
class DriveHistory:
    """One row per physics tick since the last exposure, oldest first.

    Each row holds the emitted current (legacy servos give regulated speed)
    and its encoders after the same tick, including contact and impact. The first
    previous_ticks rows still used the prior setpoint. In a negotiated
    two-arm effort stream, loads are the signed reactions of the same ticks.
    """
    drive: np.ndarray
    body: np.ndarray
    previous_ticks: int
    loads: np.ndarray | None = None

    @property
    def ticks(self) -> int:
        return len(self.drive)

    def __post_init__(self):
        dual = self.drive.ndim == 2 and self.drive.shape[1] == len(DUAL_PORTS)
        ports, senses = anatomy(dual)
        if (self.drive.ndim != 2 or not self.ticks or self.drive.shape[1] != len(ports)
                or self.body.shape != (self.ticks, len(senses))
                or type(self.previous_ticks) is not int or not 0 <= self.previous_ticks <= self.ticks):
            raise ValueError("Invalid drive history interval")
        # Encoders include vehicle speed and collision reactions, not just unit signals.
        if not np.all(np.abs(self.drive) <= 1) or not np.isfinite(self.body).all():
            raise ValueError("Invalid drive history values")
        if self.loads is not None and (not dual or self.loads.shape != (self.ticks, len(LOAD_SENSES))
                                       or not np.all(np.abs(self.loads) <= 1)):
            raise ValueError("Invalid load history")
        for name in ("grip", "touch", "left_grip", "left_touch"):
            if name not in senses:
                continue
            column = self.body[:, senses.index(name)]
            if np.any((column < 0) | (column > 1)):
                raise ValueError(f"Invalid {name} history")
        if np.any(self.body[:, senses.index("bump")] < 0):
            raise ValueError("Invalid bump history")


@dataclass(frozen=True)
class Sample:
    seq: int
    senses: Observation
    # For the observer only. Never pass a Sample to the learner.
    views: tuple[bytes, bytes]
    state: dict
    query: str
    history: DriveHistory | None = None


def _values(motors: dict, ports) -> list[float]:
    if set(motors).difference(ports):
        raise ValueError("Unknown motor port")
    values = [float(motors.get(p, 0.0)) for p in ports]
    if not all(-1 <= v <= 1 for v in values):
        raise ValueError("Each actuator accepts a finite value in [-1, 1]")
    return values


def command(motors: dict, *, dual=False) -> bytes:
    ports, _ = anatomy(dual)
    return json.dumps(_values(motors, ports)).encode("ascii")


def installation():
    room = Path(os.environ.get("BADDLE_WORLD", Path(__file__).resolve().parents[2] / "Baddle_World"))
    if not (room / "project.godot").is_file():
        raise FileNotFoundError(f"Не найден {room / 'project.godot'}. Задайте BADDLE_WORLD.")
    local = room / ".engine" / "Godot_v4.5.1-stable_win64.exe"
    exe = os.environ.get("BADDLE_GODOT") or (str(local) if local.is_file() else shutil.which("godot4") or shutil.which("godot"))
    if not exe or not Path(exe).is_file():
        raise FileNotFoundError("Укажите путь к исполняемому файлу Godot 4.5 в BADDLE_GODOT.")
    return room, exe


class Room:
    """One client owns one Godot process. Legacy probes use one arm unless dual=True."""
    def __init__(self, spawn="home", resume=None, network=False, *, visitor=False, continuous=False, dual=False,
                 velocity=None, effort=None, wall_hz=PHYSICS_HZ):
        if spawn not in SITES:
            raise ValueError("Unknown starting site")
        self.startup = dict(spawn=spawn, network=network, continuous=continuous)
        self.dual = dual
        self.ports, self.senses = anatomy(dual)
        if dual:
            self.startup["arms"] = 2
        self._mode = None
        if resume is not None:
            arms = resume["arms"] if "arms" in resume else 1
            if arms not in (1, 2):
                raise ValueError("Invalid arm count in saved world")
            if arms == 2 and not dual:
                raise ValueError("A two-arm save requires dual=True")
            self.startup["resume"] = resume
        # Old snapshots have position targets for joints. An explicit switch
        # resets joint targets in the world, where the current pose is known.
        servo = self.startup.get("resume", {}).get("servo", {})
        saved_velocity, saved_effort = servo.get("velocity", False), servo.get("effort", False)
        if velocity is None and effort is None:
            velocity, effort = saved_velocity, saved_effort
        if (any(type(v) is not bool for v in (saved_velocity, saved_effort))
                or any(v is not None and type(v) is not bool for v in (velocity, effort))
                or (saved_velocity and saved_effort) or (velocity and effort)):
            raise ValueError("Invalid servo units")
        self.velocity, self.effort = bool(velocity), bool(effort)
        self._load_history = False
        if wall_hz is not None and (type(wall_hz) is not int or not 1 <= wall_hz <= PHYSICS_HZ):
            raise ValueError("Expected 1–60 physics ticks per wall second")
        self.wall_hz = wall_hz
        self._received = None
        self.answer = None
        self.display = None
        self.visitor = visitor
        self.root, self.exe = installation()
        self.proc = self.conn = self.stream = None
        self.seq = 0

    def __enter__(self):
        try:
            if self.startup.get("resume", self.startup).get("spawn") in mentor_voice.SITES:
                mentor_voice.prepare(self.root)
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
                listener.bind(("127.0.0.1", 0))
                listener.listen(1)
                listener.settimeout(0.25)
                token = secrets.token_hex(24)
                args = [self.exe, "--path", str(self.root)]
                if not self.visitor:
                    args.extend(["--audio-driver", "Dummy", "--minimized"])
                args.extend(["--", str(listener.getsockname()[1]), token])
                if self.visitor:
                    args.append("visitor")
                self.proc = subprocess.Popen(args, cwd=self.root, stdin=subprocess.DEVNULL)
                for _ in range(80):
                    if self.proc.poll() is not None:
                        raise RuntimeError(f"Godot завершился при запуске ({self.proc.returncode})")
                    try:
                        self.conn, _ = listener.accept()
                        break
                    except socket.timeout:
                        continue
                if not self.conn:
                    raise TimeoutError("Godot не подключился за 20 секунд")
                # A long-running minimized renderer can pause during a display
                # switch. Stay within the world's 90 s disconnect timeout.
                self.conn.settimeout(60 if self.startup["continuous"] else 8)
                self.stream = self.conn.makefile("rb")
                if self.stream.readline(64) != (token + "\n").encode("ascii"):
                    raise ConnectionError("Invalid room handshake")
                return self
        except BaseException:
            self.close()
            raise

    def _read(self, n):
        data = self.stream.read(n)
        if len(data) != n:
            raise ConnectionError("Godot закрыл канал посреди кадра")
        return data

    def step(self, **motors: float) -> Sample:
        """Missing ports are neutral. Advance 100 ms and return the resulting observations."""
        if self.startup["continuous"]:
            raise ValueError("Use drive() for continuous motion")
        return self._exchange("motors", _values(motors, self.ports))

    def drive(self, intent: dict[str, float] | None = None, *,
              transmission: dict[str, float] | None = None) -> Sample:
        """Hold the last command in Godot. The base always takes normalized speeds.
        Low-level probes take equilibria by default, or normalized speeds in velocity mode.
        In effort mode the ports excite damped joints with a passive equilibrium.

        Test rig only: transmission attenuates selected ports after the motor
        copy. None leaves the rig unchanged. An empty mapping restores all ports.
        """
        if intent is not None and set(intent) != set(self.ports):
            raise ValueError("An intention describes every motor port")
        gains = None
        if transmission is not None:
            gains = _values({**dict.fromkeys(self.ports, 1.), **transmission}, self.ports)
            if min(gains) < 0:
                raise ValueError("Transmission must lie in [0, 1]")
        return self._exchange("intent", None if intent is None else _values(intent, self.ports), gains)

    def _exchange(self, key, values, gains=None):
        if self._mode is not None and self._mode != key:
            raise ValueError("Cannot change drive mode during a session")
        self._mode = key
        packet = dict(self.startup) if self.seq == 0 else {}
        if self.startup["continuous"] and self.wall_hz != PHYSICS_HZ:
            # The host can run the simulator slower than real time. Request
            # one camera period per measured client computation in auto mode.
            # Before the first measurement allow one wall second per period
            # for GPU initialization. The renderer never waits for a command.
            hz = self.wall_hz
            if hz is None:
                delay = 1. if self._received is None else time.monotonic() - self._received
                hz = max(1, round(SUBSTEPS / max(delay, DT)))
            packet["wall_hz"] = hz
        if self.seq == 0 and key == "intent":
            packet["history"] = True
            packet["velocity"] = self.velocity
            if self.dual and self.effort:
                packet["loads"] = 1
            if self.effort or packet.get("resume", {}).get("servo", {}).get("effort"):
                packet["effort"] = self.effort
        if gains is not None:
            packet["transmission"] = gains
        packet[key] = values
        if self.answer is not None:
            packet["answer"], self.answer = self.answer, None
        if self.display:
            packet["display"], self.display = self.display, None
        self.conn.sendall((json.dumps(packet, allow_nan=False) + "\n").encode("ascii"))
        line = self.stream.readline(65536)
        if not line:
            if self.dual and self.seq == 0:
                raise ConnectionError("Мир закрыл канал при запуске двух рук. Проверьте версию Baddle_World.")
            raise ConnectionError("Godot закрыл соединение")
        seq, values, a, b, audio, state, query = json.loads(line)
        if "wall_hz" in packet and state.get("wall_hz") != packet["wall_hz"]:
            raise ValueError("Мир не подтвердил темп физики. Обновите Baddle_World.")
        got_arms = state["arms"] if "arms" in state else 1
        want_arms = self.startup["arms"] if "arms" in self.startup else 1
        if got_arms != want_arms:
            raise ValueError("Число рук в ответе мира не совпадает с запросом. Обновите Baddle_World.")
        if (seq != self.seq + 1 or len(values) != len(self.senses) or not all(map(math.isfinite, values))
                or type(audio) is not int or not 0 < audio <= 4410 * 900 or audio % 4410
                or not all(type(n) is int and 0 < n < 2_000_000 for n in (a, b))):
            raise ValueError("Invalid room packet")
        previous_ticks = None
        load_history = False
        if key == "intent":
            servo = state.get("servo", {})
            if servo.get("velocity", False) is not self.velocity or servo.get("effort", False) is not self.effort:
                raise ValueError("Режим приводов не совпадает с запросом. Проверьте версию Baddle_World.")
            integral = servo.get("integral", {})
            ticks = integral.get("ticks")
            if type(ticks) is not int or ticks != audio // 4410 * SUBSTEPS:
                raise ValueError("Invalid servo interval")
            # Older worlds return only the integral and send no chunk after PCM.
            if "previous_ticks" in integral:
                previous_ticks = integral["previous_ticks"]
                if type(previous_ticks) is not int or not 0 <= previous_ticks <= ticks:
                    raise ValueError("Invalid setpoint boundary")
            elif self.dual or gains is not None:
                raise ValueError("World does not support drive history or transmission tests")
            # Older worlds ignore the request and keep the original row width.
            # A negotiated stream must retain its layout on every exposure.
            if "loads" in integral:
                version = integral["loads"]
                if not (self.dual and self.effort and type(version) is int and version == 1):
                    raise ValueError("Unsupported load history version or servo mode")
                load_history = True
            if self.seq and load_history != self._load_history:
                raise ValueError("Load history changed during a session")
            for field in ("intent", "speed"):
                row = servo.get(field, [])
                if len(row) != len(self.ports) or not all(-1 <= x <= 1 for x in row):
                    raise ValueError("Invalid servo state")
        elif audio != 4410:
            raise ValueError("Invalid lockstep interval")
        eyes = [np.frombuffer(self._read(math.prod(SHAPE)), dtype=np.uint8).reshape(SHAPE).copy() for _ in range(2)]
        views = self._read(a), self._read(b)
        pcm = np.frombuffer(self._read(audio), dtype="<i2").astype(np.float32) / 32768.0
        history = None
        if previous_ticks is not None:
            body_end = len(self.ports) + len(self.senses)
            width = body_end + (len(LOAD_SENSES) if load_history else 0)
            rows = np.frombuffer(self._read(ticks * width * 4), dtype="<f4").reshape(ticks, width)
            history = DriveHistory(rows[:, :len(self.ports)], rows[:, len(self.ports):body_end], previous_ticks,
                                   rows[:, body_end:] if load_history else None)
        self._load_history = load_history
        self.seq = seq
        self._received = time.monotonic()
        return Sample(seq, Observation(*eyes, dict(zip(self.senses, values)), pcm), views, state, query, history)

    def close(self):
        if self.stream:
            self.stream.close()
        if self.conn:
            self.conn.close()
        if self.proc:
            try:
                self.proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                self.proc.wait(timeout=2)

    def __exit__(self, *exc):
        self.close()
