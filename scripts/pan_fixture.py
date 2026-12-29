"""One-axis Godot fixture. Head.step(u) returns six actual pan encoder samples."""
import base64
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np

from world.room_link import installation


class Head:
    def __init__(self):
        self.world, self.exe = installation()
        self.proc = None

    def __enter__(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="baddle-head-")
        self.path = Path(self.tmp.name)
        self.serial = 0
        try:
            self.proc = subprocess.Popen(
                [str(self.exe), "--headless", "--log-file", str(self.path/"head.log"),
                 "--path", str(self.world), "--script", str(Path(__file__).resolve().with_suffix(".gd")),
                 "--", "park", self.path.as_posix(), "pan-test"],
                cwd=self.world, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self.reset()
            return self
        except Exception as exc:
            text = self.close()
            raise RuntimeError(f"{exc}\n{text}") from exc

    def _send(self, u, transmission):
        self.serial += 1
        req = self.path / f"request-{self.serial}"
        res = self.path / f"response-{self.serial}"
        tmp = req.with_suffix(".tmp")
        tmp.write_text(f"{u} {transmission}", encoding="ascii")
        tmp.rename(req)
        if transmission == -2:
            return
        limit = time.monotonic() + 5
        while True:
            if self.proc.poll() is not None or time.monotonic() > limit:
                raise RuntimeError("Godot pan fixture stopped")
            try:
                row = res.read_bytes()
                if row.endswith(b"!"):
                    return row[:-1]
            except (FileNotFoundError, PermissionError):
                pass
            time.sleep(.001)

    def reset(self):
        if self._send(0, -1) != b"reset":
            raise RuntimeError("Godot failed to reset the pan joint")
        self.force, self.power, self.speed = np.zeros((3, 6))

    def step(self, u, transmission=1.):
        """Hold excitation u for 6 ticks. Optional transmission cuts power after the copy."""
        if not -1 <= u <= 1 or not 0 <= transmission <= 1:
            raise ValueError("Invalid excitation or transmission")
        row = base64.b64decode(self._send(u, transmission))
        q, self.force, self.power, self.speed = np.frombuffer(row, "<f8").reshape(6, 4).T.copy()
        return q

    def close(self):
        if self.proc is None:
            self.tmp.cleanup()
            return ""
        if self.proc.poll() is None:
            try:
                self._send(0, -2)
            except OSError:
                self.proc.terminate()
        try:
            self.proc.wait(timeout=2.)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        self.proc = None
        log = self.path / "head.log"
        text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
        self.tmp.cleanup()
        return text

    def __exit__(self, *_):
        self.close()
