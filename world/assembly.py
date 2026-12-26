"""REWIND service-bench observations. Only marker pixels and frame numbers are inputs."""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np


class TagCamera:
    """IDs are standard 4x4 stickers. A hidden sticker gives no location."""
    def __init__(self):
        import cv2
        self.cv = cv2
        self.reader = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))

    def locate(self, jpg: bytes) -> dict[int, tuple[float, float]]:
        image = self.cv.imdecode(np.frombuffer(jpg, np.uint8), self.cv.IMREAD_GRAYSCALE)
        if image is None:
            return {}
        corners, ids, _ = self.reader.detectMarkers(image)
        found = {}
        if ids is not None:
            for code, quad in zip(ids.flatten(), corners):
                points = quad.reshape(4, 2)
                edges = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1)
                if edges.min() < 12 or edges.max() > 125 or edges.max() > edges.min()*2.8:
                    continue
                x, y = points.mean(axis=0)
                found[int(code)] = (round(float(x), 2), round(float(y), 2))
        return found


@dataclass
class Trace:
    """Only a resolved stop produces a move. Never interpolate a trajectory through an occlusion."""
    settled: tuple | None = None
    last: int = 0
    start: int = 0
    lost: int = 0
    visible: int = 0
    run: list = field(default_factory=list)

    def feed(self, seq, xy):
        if xy is None:
            self.run.clear()
            if self.settled is not None:
                self.lost += 1
            return None
        self.visible += 1
        if self.settled is not None and math.dist(self.settled, xy) <= 10:
            self.last = seq
            self.lost = 0
            self.run.clear()
            return None
        if self.run and (seq != self.run[-1][0]+1 or math.dist(xy, self.run[0][1]) > 3):
            self.run.clear()
        self.run.append((seq, xy))
        if len(self.run) < 3:
            return None
        here = tuple(round(sum(p[k] for _, p in self.run)/len(self.run), 2) for k in (0,1))
        event = None
        if self.settled is not None:
            event = dict(before=self.last, after=self.run[0][0], confirmed=seq, missing=self.lost,
                         origin=self.settled, target=here)
        else:
            self.start = self.run[0][0]
        self.last, self.settled, self.lost = seq, here, 0
        self.run.clear()
        return event


def reconstruct(observations):
    """Input: chronological (frame number, {printed ID: (x, y)}) pairs from one stationary top view."""
    parts, starts, moves = {}, {}, []
    previous = None
    for seq, tags in observations:
        if previous is not None and seq != previous + 1:
            # A different camera took over. Retain the two endpoints and account for the gap.
            for trace in parts.values():
                trace.run.clear()
                if trace.settled is not None:
                    trace.lost += seq-previous-1
        previous = seq
        for code in tags:
            if code not in parts:
                parts[code] = Trace()
        for code, trace in parts.items():
            move = trace.feed(seq, tags.get(code))
            if code not in starts and trace.settled:
                starts[code] = dict(frame=trace.start, xy=trace.settled)
            if move:
                moves.append(dict(code=code, **move))
    return dict(starts=starts, moves=moves, observations={k:v.visible for k,v in parts.items()},
                last=previous)


def evidence(frames):
    samples = [f for f in frames if f.markers is not None]
    if not samples:
        return None
    data = reconstruct((f.seq, f.markers) for f in samples)
    data["tags"] = {f.seq:f.markers for f in samples}
    return data
