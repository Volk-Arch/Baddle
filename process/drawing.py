"""The hand DRAWS a held wave — the motor echo of sight.

Where the voice (`core/phoneme_synthesizer`) unrolls a held PHONETIC wave into audio the ear
hears back, the pen unrolls a held VISUAL wave into ink the eye reads back. Motor cortex = the
INVERSE PROJECTOR of the wave — but a TRAJECTORY in time, not a stored raster (`reconstruct_
silhouette` is the raster projector; this is its temporal sibling, the one the roadmap asked for).

The pen follows the held wave's remaining un-drawn edge energy: active inference, run as a DIRECT
descent — go where the held ink is and you haven't drawn yet, reducing the mismatch between what's
held and what's laid. It slides along the local ridge with a hand's momentum (inertia — a hand
doesn't reverse instantly), and when the ridge runs out it LIFTS and jumps to the next brightest
un-drawn ink (a new stroke). No skeletonizer, no cv2: the trajectory EMERGES from the descent, the
same way the voice's utterance emerges from formant synthesis. The energy it follows is the retina's
OWN Gabor energy (`phase_visual._bank`) — the same wave the eye reads with, so what the hand draws
is legible to the eye that held it.

Probe-validated (`scripts/drawing_probe.py`): after the eye learns the alphabet, it draws each
letter from the wave it holds and reads its own ink back as the same letter — sight→hand→sight
closes, exactly as voice closes text→audio→cochlea. Drawing from a VIVID imprint (the glyph
attended now) is crisp; drawing from a DIM recall (the coarse belief feature) honestly yields a
blob — you draw well only what you see (or vividly imagine) clearly.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

# Pen point = (x, y, pen_down). pen_down False marks a lift between strokes (the eye/UI draws a
# gap there, and render_ink lays no segment across it).
PenPoint = Tuple[float, float, bool]

# 24 candidate headings — fine enough that a diagonal stroke doesn't stair-step, cheap enough to
# score every step. Precomputed once (module-level) — the pen re-scores these each tick.
_DIRS = np.array([(np.cos(a), np.sin(a)) for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)])


def pen_trajectory(
    field: np.ndarray,
    step: float = 1.5,
    look: float = 5.0,
    consume: float = 3.0,
    thr_frac: float = 0.30,
    max_points: int = 4000,
    local_r: float = 9.0,
) -> List[PenPoint]:
    """Held edge-energy field → the pen's path (list of (x, y, pen_down)).

    `field` — a 2-D energy map, bright where the held wave says there is ink (the retina's Gabor
    edge energy of the attended glyph). The pen starts at the brightest point, lays ink, CONSUMES
    the held energy under it (that ink is now explained), and looks ahead along each candidate
    heading for the direction carrying the most remaining energy — biased toward its current
    heading (momentum). When no heading has energy ahead, the ridge has ended: the pen first looks
    for un-drawn ink NEARBY and continues the stroke there (a hand resumes locally, it doesn't
    teleport — this roughly halves the lifts, so strokes read as continuous); only if nothing is
    near does it lift (pen_down False) and jump to the brightest remaining ink for a new stroke. It
    stops when the held wave is drawn (remaining < threshold) or the point budget is spent."""
    f = np.asarray(field, dtype=float)
    if f.ndim != 2 or f.size == 0 or float(f.max()) <= 0:
        return []
    H, W = f.shape
    remaining = f.copy()
    thr = thr_frac * float(f.max())

    def _jump() -> Tuple[float, float]:
        fy, fx = np.unravel_index(int(np.argmax(remaining)), remaining.shape)
        return float(fx), float(fy)

    px, py = _jump()
    hx, hy = 0.0, 0.0                                   # heading (motor momentum); 0 = at rest
    traj: List[PenPoint] = [(px, py, True)]
    for _ in range(max_points):
        if remaining.max() < thr:
            break
        # this ink is now laid — consume the held energy under the pen so it isn't re-traced
        cy0, cy1 = max(0, int(py - consume)), min(H, int(py + consume + 1))
        cx0, cx1 = max(0, int(px - consume)), min(W, int(px + consume + 1))
        remaining[cy0:cy1, cx0:cx1] = 0.0
        # score each heading by remaining energy sampled along a short look-ahead ray
        moving = (hx * hx + hy * hy) > 1e-6
        best, best_s = None, -1.0
        for dx, dy in _DIRS:
            s = 0.0
            for t in (2.0, 3.5, look):
                sx, sy = px + dx * t, py + dy * t
                if 0 <= sx < W and 0 <= sy < H:
                    s += remaining[int(sy), int(sx)]
            if moving:
                s *= 0.55 + 0.45 * (dx * hx + dy * hy)  # bias toward continuing (penalise reversal)
            if s > best_s:
                best_s, best = s, (dx, dy)
        if best_s < thr:                                # ridge ended
            # resume NEARBY if there's un-drawn ink close — a hand continues the stroke, it doesn't teleport
            wy0, wy1 = max(0, int(py - local_r)), min(H, int(py + local_r + 1))
            wx0, wx1 = max(0, int(px - local_r)), min(W, int(px + local_r + 1))
            win = remaining[wy0:wy1, wx0:wx1]
            if float(win.max()) >= thr:
                ly, lx = np.unravel_index(int(np.argmax(win)), win.shape)
                px, py = float(wx0 + lx), float(wy0 + ly)
                hx, hy = 0.0, 0.0
                traj.append((px, py, True))             # a short continuation — the pen stays down
                continue
            if remaining.max() < thr:
                break
            px, py = _jump()                            # nothing near → lift and start a stroke elsewhere
            hx, hy = 0.0, 0.0
            traj.append((px, py, False))                # pen-up marker (a real gap, a new stroke begins)
            continue
        px += best[0] * step
        py += best[1] * step
        traj.append((px, py, True))
        hx, hy = 0.8 * hx + 0.2 * best[0], 0.8 * hy + 0.2 * best[1]
        nrm = (hx * hx + hy * hy) ** 0.5
        if nrm > 1e-6:
            hx, hy = hx / nrm, hy / nrm
    return traj


def render_ink(traj: List[PenPoint], hw: Tuple[int, int], brush: float = 1.3) -> np.ndarray:
    """Walk the trajectory and lay a round brush along every pen-down segment → an ink raster in
    [0, 1] (0 = paper, 1 = ink). The single source of truth for what the pen drew — the eye reads
    THIS back. A pen-up point breaks the line (no segment is drawn across a lift)."""
    H, W = int(hw[0]), int(hw[1])
    ink = np.zeros((H, W), dtype=float)
    if not traj:
        return ink
    r = max(1, int(round(brush)))
    prev = None
    for (x, y, down) in traj:
        if down and prev is not None:
            # stamp along the segment prev→(x,y) so a fast step doesn't leave gaps
            n = max(1, int(np.hypot(x - prev[0], y - prev[1]) / 0.7))
            for k in range(n + 1):
                sx = prev[0] + (x - prev[0]) * k / n
                sy = prev[1] + (y - prev[1]) * k / n
                _stamp(ink, sx, sy, r)
        elif down:
            _stamp(ink, x, y, r)
        prev = (x, y) if down else None
    return ink


def _stamp(ink: np.ndarray, x: float, y: float, r: int) -> None:
    H, W = ink.shape
    y0, y1 = max(0, int(y - r)), min(H, int(y + r + 1))
    x0, x1 = max(0, int(x - r)), min(W, int(x + r + 1))
    if y0 >= y1 or x0 >= x1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1]
    ink[y0:y1, x0:x1][(xx - x) ** 2 + (yy - y) ** 2 <= r * r] = 1.0
