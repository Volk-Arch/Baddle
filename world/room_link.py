"""Body API for live drives and lockstep probes. Physics and diagnostics stay outside the learner's Observation."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from queue import Empty, Full, Queue
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass

import numpy as np
from world import mentor_voice

DT = 0.1
SUBSTEPS = 6
PHYSICS_HZ = round(SUBSTEPS / DT)
PCM_BLOCK_BYTES = 2 * round(mentor_voice.RATE * DT)  # per ear, PCM16
HEADER_LIMIT = 262144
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
LEGACY_FOV_DEG = 90.
SITES = ("home", "screen", "street", "garage", "car", "track", "park", "school", "library", "terminal",
         "lab", "workshop", "bench", "night", "tables", "cradle", "tilt", "push", *mentor_voice.SITES)


def anatomy(dual: bool):
    return (DUAL_PORTS, DUAL_SENSES) if dual else (PORTS, SENSES)


def decode_pcm(data: bytes, channels: int = 1) -> np.ndarray:
    """Keep time on the first axis for both legacy mono and interleaved left/right PCM16."""
    if type(channels) is not int or channels not in (1, 2):
        raise ValueError("Expected one or two audio channels")
    samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.
    return samples if channels == 1 else samples.reshape(-1, 2)


@dataclass(frozen=True)
class Observation:
    left: np.ndarray
    right: np.ndarray
    body: dict[str, float]
    pcm: np.ndarray


@dataclass(frozen=True, slots=True)
class DriveHistory:
    """One row per physics tick since the last exposure, oldest first.

    Each row holds the emitted signal (legacy servos give regulated speed)
    and its encoders after the same tick, including contact and impact. The first
    previous_ticks rows still used the prior setpoint. In a negotiated
    two-arm effort stream, loads are the signed reactions of the same ticks.
    Active muscles also report delivered force and mean supply power per tick.
    """
    drive: np.ndarray
    body: np.ndarray
    previous_ticks: int
    loads: np.ndarray | None = None
    force: np.ndarray | None = None
    power: np.ndarray | None = None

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
        if self.force is not None or self.power is not None:
            if (self.loads is None or self.force is None or self.power is None
                    or self.force.shape != self.drive.shape or self.power.shape != (self.ticks,)
                    or not np.all(np.abs(self.force) <= 1)
                    or not np.all((0 <= self.power) & (self.power <= 1))):
                raise ValueError("Invalid muscle history")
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
    candidates = (
        room / ".engine" / "Godot_v4.5.1-stable_win64.exe",
        room / ".engine" / "Godot_v4.5.1-stable_linux.x86_64",
        room / ".engine" / "Godot_v4.5.1-stable_linux.arm64",
        room / ".engine" / "Godot.app" / "Contents" / "MacOS" / "Godot",
    )
    local = next((p for p in candidates if p.is_file()), None)
    exe = os.environ.get("BADDLE_GODOT") or (str(local) if local else shutil.which("godot4") or shutil.which("godot"))
    if not exe or not Path(exe).is_file():
        raise FileNotFoundError("Укажите путь к исполняемому файлу Godot 4.5 в BADDLE_GODOT или запустите Baddle_World/setup.ps1 (setup.sh).")
    return room, exe


def _validate_muscles(state):
    if (not isinstance(state, dict) or type(state.get("version")) is not int
            or state["version"] != 1):
        raise ValueError("Invalid muscle state version")
    row = state.get("reserve")
    if (not isinstance(row, list) or len(row) != len(DUAL_PORTS)
            or any(type(x) not in (int, float) or not 0 <= x <= 1 for x in row)):
        raise ValueError("Invalid muscle reserve")


class Room:
    """One client owns one Godot process. Legacy probes use one arm unless dual=True."""
    def __init__(self, spawn="home", resume=None, network=False, *, visitor=False, continuous=False, dual=False,
                 velocity=None, effort=None, muscles=None, wall_hz=PHYSICS_HZ, audio_channels=None,
                 fov_deg=None):
        if spawn not in SITES:
            raise ValueError("Unknown starting site")
        self.startup = dict(spawn=spawn, network=network, continuous=continuous)
        if fov_deg is not None:
            if type(fov_deg) not in (int, float) or not 1 <= fov_deg <= 179:
                raise ValueError("Invalid horizontal field of view")
            self.startup["fov_deg"] = float(fov_deg)
        self.fov_deg = None  # Calibrated by the first image. Legacy cameras have a 90° lens.
        if audio_channels is None:
            audio_channels = resume["audio_channels"] if (resume is not None and "audio_channels" in resume) else 1
        if type(audio_channels) is not int or audio_channels not in (1, 2):
            raise ValueError("Expected one or two audio channels")
        if audio_channels == 2:
            self.startup["audio_channels"] = 2
        self.audio_channels = None  # old worlds ignore the request and return mono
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
        if muscles is None:
            muscles = self.effort and "muscles" in servo
        if type(muscles) is not bool or (muscles and not (dual and self.effort)):
            raise ValueError("Muscles require two arms and effort mode")
        if muscles and "muscles" in servo:
            _validate_muscles(servo["muscles"])
        self.muscles = muscles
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
        self._logs = None
        self.seq = 0
        self._reader = None
        self._closing = threading.Event()
        self._port = threading.Lock()
        self._target = None
        self._expected_hz = None
        self._sent = 0
        self._ack = -1

    def __enter__(self):
        try:
            if self.startup.get("resume", self.startup).get("spawn") in mentor_voice.SITES:
                mentor_voice.prepare(self.root)
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
                listener.bind(("127.0.0.1", 0))
                listener.listen(1)
                listener.settimeout(0.25)
                token = secrets.token_hex(24)
                # Godot 4.5 can crash rotating user://logs when that directory
                # is read-only or shared by multiple runners.
                self._logs = tempfile.TemporaryDirectory(prefix="baddle-room-")
                log = Path(self._logs.name) / "godot.log"
                args = [self.exe, "--path", str(self.root), "--log-file", str(log)]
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
        """Hold the last command in Godot.
        Low-level probes take equilibria by default, or normalized speeds in velocity mode.
        Effort excites damped joints and the base. Active muscles draw their own power.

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
        if self._reader is not None:
            raise ValueError("Cannot use a synchronous drive during a camera stream")
        packet = self._send(key, values, gains)
        return self._receive(key, packet)

    def _send(self, key, values, gains=None, *, command_id=None, elapsed=None, extras=None):
        if self._mode is not None and self._mode != key:
            raise ValueError("Cannot change drive mode during a session")
        self._mode = key
        initial = command_id == 0 if command_id is not None else self.seq == 0
        packet = dict(self.startup) if initial else {}
        if command_id is not None:
            if initial:
                packet["stream"] = 1
            packet["command_id"] = command_id
        if self.startup["continuous"] and (self.wall_hz != PHYSICS_HZ or elapsed is not None):
            # The host can run the simulator slower than real time. Request
            # one camera period per measured client computation in auto mode.
            # Before the first measurement allow one wall second per period
            # for GPU initialization. The renderer never waits for a command.
            hz = self.wall_hz
            if elapsed is not None:
                hz = min(hz or PHYSICS_HZ, max(1, round(SUBSTEPS / max(elapsed, DT))))
            elif hz is None:
                delay = 1. if self._received is None else time.monotonic() - self._received
                hz = max(1, round(SUBSTEPS / max(delay, DT)))
            packet["wall_hz"] = hz
        if initial and key == "intent":
            packet["history"] = True
            packet["velocity"] = self.velocity
            if self.dual and self.effort:
                packet["loads"] = 1
                if self.muscles:
                    packet["muscles"] = True
            if self.effort or packet.get("resume", {}).get("servo", {}).get("effort"):
                packet["effort"] = self.effort
        if gains is not None:
            packet["transmission"] = gains
        packet[key] = values
        packet.update(self._extras() if extras is None else extras)
        self.conn.sendall((json.dumps(packet, allow_nan=False) + "\n").encode("ascii"))
        return packet

    def _extras(self):
        # Only the house thread touches the terminal and the kiosk.
        extra = {}
        if self.answer is not None:
            extra["answer"], self.answer = self.answer, None
        if self.display:
            extra["display"], self.display = self.display, None
        return extra

    def _receive(self, key, packet):
        # The checkpoint also carries waves still travelling to the ears.
        line = self.stream.readline(HEADER_LIMIT)
        if not line:
            if self.dual and self.seq == 0:
                raise ConnectionError("Мир закрыл канал при запуске двух рук. Проверьте версию Baddle_World.")
            raise ConnectionError("Godot закрыл соединение")
        if len(line) == HEADER_LIMIT and not line.endswith(b"\n"):
            raise ValueError("Oversized room header")
        seq, values, a, b, audio, state, query = json.loads(line)
        field = state["fov_deg"] if "fov_deg" in state else LEGACY_FOV_DEG
        if (type(field) not in (int, float) or not 1 <= field <= 179
                or self.fov_deg is not None and field != self.fov_deg):
            raise ValueError("Invalid or changed camera calibration")
        self.fov_deg = float(field)
        channels = state["audio_channels"] if "audio_channels" in state else 1
        if (type(channels) is not int or not 1 <= channels <= (self.startup["audio_channels"] if "audio_channels" in self.startup else 1)
                or self.audio_channels is not None and channels != self.audio_channels):
            raise ValueError("Invalid or changed audio channel count")
        block = PCM_BLOCK_BYTES * channels
        if "wall_hz" in packet and state.get("wall_hz") != packet["wall_hz"]:
            raise ValueError("Мир не подтвердил темп физики. Обновите Baddle_World.")
        got_arms = state["arms"] if "arms" in state else 1
        want_arms = self.startup["arms"] if "arms" in self.startup else 1
        if got_arms != want_arms:
            raise ValueError("Число рук в ответе мира не совпадает с запросом. Обновите Baddle_World.")
        if (seq != self.seq + 1 or len(values) != len(self.senses) or not all(map(math.isfinite, values))
                or type(audio) is not int or not 0 < audio <= block * 900 or audio % block
                or not all(type(n) is int and 0 < n < 2_000_000 for n in (a, b))):
            raise ValueError("Invalid room packet")
        previous_ticks = None
        load_history = False
        muscle_history = False
        if key == "intent":
            servo = state.get("servo", {})
            if servo.get("velocity", False) is not self.velocity or servo.get("effort", False) is not self.effort:
                raise ValueError("Режим приводов не совпадает с запросом. Проверьте версию Baddle_World.")
            integral = servo.get("integral", {})
            ticks = integral.get("ticks")
            if type(ticks) is not int or ticks != audio // block * SUBSTEPS:
                raise ValueError("Invalid servo interval")
            # Older worlds return only the integral and send no chunk after PCM.
            if "previous_ticks" in integral:
                previous_ticks = integral["previous_ticks"]
                if type(previous_ticks) is not int or not 0 <= previous_ticks <= ticks:
                    raise ValueError("Invalid setpoint boundary")
            elif self.dual or "transmission" in packet:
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
            if self.muscles or "muscles" in integral or "muscles" in servo:
                version = integral.get("muscles")
                if not (self.muscles and load_history and type(version) is int and version == 1):
                    raise ValueError("Несовместимая версия мышц. Проверьте Baddle_World.")
                _validate_muscles(servo.get("muscles"))
                muscle_history = True
            for field in ("intent", "speed"):
                row = servo.get(field, [])
                if len(row) != len(self.ports) or not all(-1 <= x <= 1 for x in row):
                    raise ValueError("Invalid servo state")
        elif audio != block:
            raise ValueError("Invalid lockstep interval")
        eyes = [np.frombuffer(self._read(math.prod(SHAPE)), dtype=np.uint8).reshape(SHAPE).copy() for _ in range(2)]
        views = self._read(a), self._read(b)
        pcm = decode_pcm(self._read(audio), channels)
        history = None
        if previous_ticks is not None:
            body_end = len(self.ports) + len(self.senses)
            load_end = body_end + (len(LOAD_SENSES) if load_history else 0)
            width = load_end + (len(self.ports) + 1 if muscle_history else 0)
            rows = np.frombuffer(self._read(ticks * width * 4), dtype="<f4").reshape(ticks, width)
            history = DriveHistory(rows[:, :len(self.ports)], rows[:, len(self.ports):body_end], previous_ticks,
                                   rows[:, body_end:load_end] if load_history else None,
                                   force=rows[:, load_end:-1] if muscle_history else None,
                                   power=rows[:, -1] if muscle_history else None)
        self._load_history = load_history
        self.audio_channels = channels
        self.seq = seq
        self._received = time.monotonic()
        return Sample(seq, Observation(*eyes, dict(zip(self.senses, values)), pcm), views, state, query, history)

    def start_stream(self):
        """Subscribe once. Godot clocks exposures independently of later motor writes."""
        if not self.startup["continuous"] or self._mode is not None:
            raise ValueError("A camera stream needs a fresh continuous room")
        self._frames = Queue(maxsize=round(1 / DT))
        packet = self._send("intent", None, command_id=0)
        self._expected_hz = packet.get("wall_hz", PHYSICS_HZ)
        self._reader = threading.Thread(target=self._read_frames, name="baddle-stereo", daemon=True)
        self._reader.start()

    def _read_frames(self):
        while not self._closing.is_set():
            try:
                item = self._receive("intent", {})
                servo = item.state["servo"]
                if servo.get("stream") != 1:
                    raise RuntimeError("Обновите Baddle_World для независимой стереосъёмки")
                if item.history is None or item.history.ticks != SUBSTEPS:
                    raise ValueError("Expected one exposure and its complete drive history")
                with self._port:
                    ack = servo.get("command_id")
                    if type(ack) is not int or ack < 0 or ack not in (self._ack, self._sent):
                        raise ValueError("Invalid motor acknowledgement")
                    if (ack != self._ack) != (item.history.previous_ticks < SUBSTEPS):
                        raise ValueError("Motor acknowledgement does not match the physical boundary")
                    if ack != self._ack and item.state.get("wall_hz") != self._expected_hz:
                        raise ValueError("Мир не подтвердил темп физики")
                    self._ack = ack
                    self._flush_motor()
            except Exception as exc:
                item = exc
            while not self._closing.is_set():
                try:
                    self._frames.put(item, timeout=DT)
                    break
                except Full:
                    continue
            if isinstance(item, Exception):
                break

    @property
    def pending(self):
        return self._frames.qsize() if self._reader is not None else 0

    @property
    def ready(self):
        return self._sent == self._ack

    @property
    def sent(self):
        return self._sent

    def exposure(self):
        """Read one physical interval, including the command actually applied."""
        if self._reader is None:
            raise ValueError("Start the camera stream before reading exposures")
        while not self._closing.is_set():
            try:
                frame = self._frames.get(timeout=DT)
            except Empty:
                if not self._reader.is_alive() and self._frames.empty():
                    break
                continue
            if isinstance(frame, Exception):
                raise frame
            return frame
        raise ConnectionError("Camera stream closed")

    def actuate(self, intent, *, elapsed):
        """Publish the latest setpoint. Never queue a succession of stale movements."""
        if self._reader is None or self._closing.is_set() or set(intent) != set(self.ports):
            raise ValueError("Expected a running stream and a complete intention")
        values = _values(intent, self.ports)
        with self._port:
            serial = self._sent + 1
            extra = {} if self._target is None else self._target[2]
            extra.update(self._extras())
            self._target = values, elapsed, extra
            self._flush_motor()
            return serial

    def _flush_motor(self):
        # One boundary per history. An ACK can release the motor while the
        # crystal is reading an older exposure or recognizing an image.
        if not self.ready or self._target is None or self._closing.is_set():
            return
        values, elapsed, extra = self._target
        self._target = None
        self._sent += 1
        packet = self._send("intent", values, command_id=self._sent, elapsed=elapsed, extras=extra)
        self._expected_hz = packet.get("wall_hz", PHYSICS_HZ)

    def close(self):
        if self._reader is not None:
            self._closing.set()
            try:
                self.conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass  # ⊙молчит: peer already closed during teardown
            self._reader.join()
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
        if self._logs is not None:
            self._logs.cleanup()
            self._logs = None

    def __exit__(self, *exc):
        self.close()
