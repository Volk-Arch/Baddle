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
from dataclasses import dataclass

import numpy as np

DT = 0.1
SUBSTEPS = 6
PORTS = ("drive", "turn", "pan", "tilt", "slide", "lift", "reach", "grip")
SENSES = ("speed", "spin", "pan", "tilt", "slide", "lift", "reach", "grip", "touch", "bump")
SHAPE = (216, 384, 3)
SITES = ("home", "screen", "street", "garage", "car", "track", "park", "school", "library", "terminal", "lab", "workshop", "bench", "night")


@dataclass(frozen=True)
class Observation:
    left: np.ndarray
    right: np.ndarray
    body: dict[str, float]
    pcm: np.ndarray


@dataclass(frozen=True)
class Sample:
    seq: int
    senses: Observation
    # For the observer only. Never pass a Sample to the learner.
    views: tuple[bytes, bytes]
    state: dict
    query: str


def _values(motors: dict) -> list[float]:
    if set(motors).difference(PORTS):
        raise ValueError("Unknown motor port")
    values = [float(motors.get(p, 0.0)) for p in PORTS]
    if not all(-1 <= v <= 1 for v in values):
        raise ValueError("Each actuator accepts a finite value in [-1, 1]")
    return values


def command(motors: dict) -> bytes:
    return json.dumps(_values(motors)).encode("ascii")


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
    """One client owns one Godot process. Use as a context manager."""
    def __init__(self, spawn="home", resume=None, network=False, *, visitor=False, continuous=False):
        if spawn not in SITES:
            raise ValueError("Unknown starting site")
        self.startup = dict(spawn=spawn, network=network, continuous=continuous)
        self._mode = None
        if resume is not None:
            self.startup["resume"] = resume
        self.answer = None
        self.display = None
        self.visitor = visitor
        self.root, self.exe = installation()
        self.proc = self.conn = self.stream = None
        self.seq = 0

    def __enter__(self):
        try:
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
                self.conn.settimeout(8)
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
        return self._exchange("motors", _values(motors))

    def drive(self, intent=None) -> Sample:
        """Hold speed and joint equilibria in Godot until a new signal arrives."""
        if intent is not None and set(intent) != set(PORTS):
            raise ValueError("An intention describes every motor port")
        return self._exchange("intent", None if intent is None else _values(intent))

    def _exchange(self, key, values):
        if self._mode is not None and self._mode != key:
            raise ValueError("Cannot change drive mode during a session")
        self._mode = key
        packet = dict(self.startup) if self.seq == 0 else {}
        packet[key] = values
        if self.answer is not None:
            packet["answer"], self.answer = self.answer, None
        if self.display:
            packet["display"], self.display = self.display, None
        self.conn.sendall((json.dumps(packet, allow_nan=False) + "\n").encode("ascii"))
        line = self.stream.readline(65536)
        if not line:
            raise ConnectionError("Godot закрыл соединение")
        seq, values, a, b, audio, state, query = json.loads(line)
        if (seq != self.seq + 1 or len(values) != len(SENSES) or not all(map(math.isfinite, values))
                or type(audio) is not int or not 0 < audio <= 4410 * 900 or audio % 4410
                or not all(type(n) is int and 0 < n < 2_000_000 for n in (a, b))):
            raise ValueError("Invalid room packet")
        if key == "intent":
            servo = state.get("servo", {})
            ticks = servo.get("integral", {}).get("ticks")
            if ticks != audio // 4410 * SUBSTEPS:
                raise ValueError("Invalid servo interval")
            for field in ("intent", "speed"):
                row = servo.get(field, [])
                if len(row) != len(PORTS) or not all(-1 <= x <= 1 for x in row):
                    raise ValueError("Invalid servo state")
        elif audio != 4410:
            raise ValueError("Invalid lockstep interval")
        self.seq = seq
        eyes = [np.frombuffer(self._read(math.prod(SHAPE)), dtype=np.uint8).reshape(SHAPE).copy() for _ in range(2)]
        views = self._read(a), self._read(b)
        pcm = np.frombuffer(self._read(audio), dtype="<i2").astype(np.float32) / 32768.0
        return Sample(seq, Observation(*eyes, dict(zip(SENSES, values)), pcm), views, state, query)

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
