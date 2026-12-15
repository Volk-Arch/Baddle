"""Интерактивные миры-источники без CARLA (вкладка «Действия»): `TTTRun` (крестики-нолики 3×3) и `DotRun` (жетон → цель)."""
from __future__ import annotations

import math, threading, time
import numpy as np
from PIL import Image, ImageDraw
from world.sources import _RunBase

PX, FOV, DT = 512, 90.0, 0.1
_F = (PX / 2.0) / math.tan(math.radians(FOV) / 2.0)
_CELL_DEG, _PRESS = 8.0, 0.25
_LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))


def _pink(px: int, seed: int = 3, amp: float = 25.0) -> np.ndarray:
    r = np.random.default_rng(seed)
    f = np.fft.fftfreq(px)
    k = np.hypot(*np.meshgrid(f, f))
    k[0, 0] = 1.0
    z = np.fft.ifft2((r.normal(size=(px, px)) + 1j * r.normal(size=(px, px))) / k).real
    return np.clip(200.0 + amp * (z - z.mean()) / z.std(), 0, 255).astype(np.uint8)


class TTTRun(_RunBase):
    """Крестики-нолики 3×3 (субстрат = X, соперник = O: бот или человек кликом по клетке)."""

    def __init__(self, rt, human: bool = False, seed: int = 3):
        self._init_readout(rt)
        self.human = bool(human)
        self.rng = np.random.default_rng(int(seed))
        self._table = np.repeat(_pink(PX, int(seed))[..., None], 3, 2)
        self._cpx = _F * math.tan(math.radians(_CELL_DEG))
        self._x0 = PX / 2.0 - 1.5 * self._cpx
        self._lock = threading.RLock()
        self.cells = np.zeros(9, int)
        self._jit = self.rng.uniform(-0.05, 0.05, (9, 3))
        self._hold, self.turn = 0, 1
        self.stats = {"win": 0, "lose": 0, "draw": 0, "illegal": 0, "legal": 0, "last": ""}

    def _cell_at(self, gaze) -> "int | None":
        px = PX / 2.0 + _F * math.tan(float(gaze[0]))
        py = PX / 2.0 - _F * math.tan(float(gaze[1]))
        i, j = int(math.floor((px - self._x0) / self._cpx)), int(math.floor((py - self._x0) / self._cpx))
        return j * 3 + i if 0 <= i < 3 and 0 <= j < 3 else None

    def _won(self, who: int) -> bool:
        return any(all(self.cells[k] == who for k in ln) for ln in _LINES)

    def _finish(self, label: str) -> None:
        self.stats[label] += 1
        self.stats["last"] = {"win": "Baddle победил!", "lose": "O победил!", "draw": "Ничья"}[label]
        self._hold = int(round(1.4 / DT))

    def human_move(self, cell: int) -> bool:
        with self._lock:
            c = int(cell)
            if not (0 <= c < 9) or self._hold > 0 or self.cells[c] != 0:
                return False
            self.cells[c] = 2
            if self._won(2):
                self._finish("lose")
            elif not (self.cells == 0).any():
                self._finish("draw")
            else:
                self.turn = 1
            return True

    def reset_board(self) -> None:
        with self._lock:
            self.cells[:] = 0
            self._jit = self.rng.uniform(-0.05, 0.05, (9, 3))
            self._hold, self.turn, self.stats["last"] = 0, 1, ""

    def _step_world(self, pressed: bool, gaze) -> tuple[float, float]:
        with self._lock:
            if self._hold > 0:
                self._hold -= 1
                if self._hold == 0:
                    self.cells[:], self._jit, self.turn = 0, self.rng.uniform(-0.05, 0.05, (9, 3)), 1
                return 0.0, 0.0
            if (self.human and self.turn == 2) or not pressed:
                return 0.0, 0.0
            c = self._cell_at(gaze)
            if c is None:
                return 0.0, 0.0
            if self.cells[c] != 0:
                self.stats["illegal"] += 1
                return 0.2, 0.0
            self.cells[c] = 1
            self.stats["legal"] += 1
            if self._won(1):
                self._finish("win")
                return 0.0, 1.0
            free = np.flatnonzero(self.cells == 0)
            if free.size == 0:
                self._finish("draw")
                return 0.0, 0.0
            if self.human:
                self.turn = 2
                return 0.0, 0.0
            self.cells[int(self.rng.choice(free))] = 2
            if self._won(2):
                self._finish("lose")
            elif not (self.cells == 0).any():
                self._finish("draw")
            return 0.0, 0.0

    def _render(self) -> np.ndarray:
        with self._lock:
            cells, jit = self.cells.copy(), self._jit.copy()
        im = Image.fromarray(self._table.copy())
        d = ImageDraw.Draw(im)
        cpx, x0, lw = self._cpx, self._x0, max(2, int(self._cpx * 0.05))
        for k in range(1, 3):
            d.line([(x0 + k * cpx, x0), (x0 + k * cpx, x0 + 3 * cpx)], fill=(40, 40, 40), width=lw)
            d.line([(x0, x0 + k * cpx), (x0 + 3 * cpx, x0 + k * cpx)], fill=(40, 40, 40), width=lw)
        for i, c in enumerate(cells):
            cx, cy = x0 + (i % 3 + 0.5 + jit[i, 0]) * cpx, x0 + (i // 3 + 0.5 + jit[i, 1]) * cpx
            h = cpx * (0.32 + jit[i, 2])
            if c == 1:
                d.line([(cx - h, cy - h), (cx + h, cy + h)], fill=(175, 25, 25), width=lw + 2)
                d.line([(cx - h, cy + h), (cx + h, cy - h)], fill=(175, 25, 25), width=lw + 2)
            elif c == 2:
                d.ellipse([cx - h, cy - h, cx + h, cy + h], outline=(25, 55, 185), width=lw + 2)
        return np.asarray(im)

    def _loop(self) -> None:
        try:
            pressed, look = False, (0.0, 0.0)
            while not self.stop_event.is_set():
                t0 = time.perf_counter()
                blow, sweet = self._step_world(pressed, look)
                img = self._render()
                law = {"fov_deg": FOV, "t": round(self.sim_time, 3), "act": {"press": 1.0 if pressed else 0.0},
                       "blow": blow, "sweet": sweet}
                tr = self.rt.see(img, None, law, DT)
                self.rt.live(DT)
                self.paired = False
                g = self.rt.gaze.eye
                look = (float(g[0]), float(g[1])) if g is not None else (0.0, 0.0)
                pressed = bool(tr["pulls"]["press"] >= _PRESS) if "press" in tr["pulls"] else False
                self._tick_done(img, DT)
                rem = DT - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)
        except Exception as e:
            self._fail(e, "ttt: ")

    def state(self) -> dict:
        with self._lock:
            return {**super().state(), "mode": "ttt", "human": self.human, "turn": self.turn,
                    "cells": self.cells.tolist(), "stats": dict(self.stats)}


class DotRun(_RunBase):
    """Мир точки без CARLA: красный жетон (рука субстрата) едет к синей цели СВОИМ взглядом."""

    def __init__(self, rt, seed: int = 3, babble: int = 160):
        self._init_readout(rt)
        self.rng = np.random.default_rng(int(seed))
        self._babble_n = int(babble)
        self._table = np.repeat(_pink(PX, int(seed))[..., None], 3, 2)
        self._yy, self._xx = np.mgrid[0:PX, 0:PX]
        self.tok = np.array([0.0, 0.0])
        self.tgt = self._far()
        self.stats = {"arrivals": 0, "blows": 0, "phase": "лепет"}

    def _far(self) -> np.ndarray:
        while True:
            p = self.rng.uniform(-13.0, 13.0, 2)
            if math.hypot(*(p - self.tok)) >= 8.0:
                return p

    def _pix(self, p):
        return PX / 2.0 + _F * math.tan(math.radians(float(p[0]))), PX / 2.0 - _F * math.tan(math.radians(float(p[1])))

    def _render(self) -> np.ndarray:
        img = self._table.copy()
        tx, ty = self._pix(self.tgt)
        r = _F * math.tan(math.radians(2.0))
        d = np.hypot(self._xx - tx, self._yy - ty)
        img[(d <= r) & (d >= 0.7 * r)] = (30, 60, 190)
        cx, cy = self._pix(self.tok)
        img[(self._xx - cx) ** 2 + (self._yy - cy) ** 2 <= (_F * math.tan(math.radians(1.7))) ** 2] = (180, 30, 30)
        return img

    def _loop(self) -> None:
        try:
            pull, babble = np.zeros(2), np.zeros(2)
            while not self.stop_event.is_set():
                t0 = time.perf_counter()
                want = self.tok + 6.0 * DT * pull
                new = np.clip(want, -15.0, 15.0)
                blow = 0.2 if np.any(np.abs(want - new) > 1e-9) else 0.0
                self.tok = new
                sweet = 0.0
                if math.hypot(*(self.tok - self.tgt)) < 1.5:
                    sweet = 1.0
                    self.tgt = self._far()
                    self.stats["arrivals"] += 1
                self.stats["blows"] += int(blow > 0.0)
                img = self._render()
                law = {"fov_deg": FOV, "t": round(self.sim_time, 3), "act": {},
                       "pull": {"x": float(pull[0]), "y": float(pull[1])}, "blow": blow, "sweet": sweet}
                tr = self.rt.see(img, None, law, DT)
                self.rt.live(DT)
                self.paired = False
                babble = 0.9 * babble + 0.45 * self.rng.standard_normal(2)
                if self.frames < self._babble_n:
                    self.stats["phase"] = f"лепет {self.frames}/{self._babble_n}"
                    pull = np.clip(babble, -1.0, 1.0)
                else:
                    self.stats["phase"] = "сам ведёт"
                    p = tr["pulls"]
                    pull = np.array([float(p["x"]), float(p["y"])])
                self._tick_done(img, DT)
                rem = DT - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)
        except Exception as e:
            self._fail(e, "dot: ")

    def state(self) -> dict:
        return {**super().state(), "mode": "dot", "stats": dict(self.stats)}
