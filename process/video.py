"""VideoStream — vision as a continuous predictive STREAM, not discrete frames.

`feed_image` sees ONE frame. Real vision is a flow: предсказали → кадр → сравнили с ожиданием →
ошибка предсказания → скорректировали прогноз (active inference во времени, Фристон). VideoStream
drives that loop over a frame sequence — the way `process/radio` feeds audio: each frame goes
through `feed_visual_field` (saccade + recognise + close the loop + followed_by), the substrate
predicts the next view, so an UNexpected frame (a scene cut, a cyclist from a corner) spikes
prediction error → the loudest concept steals FOCUS. Reuses feed_visual_field per frame — the
stream only sequences time, no new recogniser.

Probe-first (`spatial_probe`, continuous-vision probe): predictable stream → prediction error 0,
the unexpected transition → spike; navigation/space already reuse belief_core + grid. The
integration WINDOW (how many frames fold into one judgement) is the magno/parvo tempo: short =
fast reaction to small motion, long = accumulate non-urgent change, deeper (Igor: 50ms cat /
200-300ms human — a window, NOT compute latency).
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np


def _egomotion(a, b) -> "tuple[int, int]":
    """Global frame shift of b relative to a (dx, dy) via phase correlation — the viewpoint's own
    motion between frames (optical flow's global component), no cv2. Drives path integration: as I
    move, the world slides opposite, and the grid shifts to keep static objects world-stable."""
    a = a.mean(2) if a.ndim == 3 else a
    b = b.mean(2) if b.ndim == 3 else b
    A, B = np.fft.fft2(a), np.fft.fft2(b)
    R = A * np.conj(B)
    R /= np.abs(R) + 1e-9
    r = np.fft.ifft2(R).real
    pk = np.unravel_index(int(np.argmax(r)), r.shape)
    h, w = a.shape
    dy = pk[0] - (h if pk[0] > h // 2 else 0)
    dx = pk[1] - (w if pk[1] > w // 2 else 0)
    return int(dx), int(dy)


class VideoStream:
    """Drive the predictive vision loop over a frame sequence; report focus + prediction error."""

    def __init__(self, runtime, n_fixations: int = 4, parvo_window: int = 5):
        self.rt = runtime
        self.n_fixations = int(n_fixations)
        # integration windows: magno = THIS frame (~50ms, fast reaction to motion), parvo узнавание
        # accumulates over a window (~200ms @ ~40ms/frame) — awareness LAGS startle, stable to a
        # single-frame slip (Igor: 50ms cat reaction / 200-300ms human depth — a window, not latency).
        self.parvo_window = int(parvo_window)
        self._window: list = []                  # recent foci — the parvo integration window
        self._prev_parvo: Optional[str] = None

    def _focus(self, fixations: list, expected: Optional[str] = None) -> Optional[str]:
        """FOCUS = the loudest WAVE — what occupies the «inner space of thought». Amplitude = the
        recognition strength, RAISED for the UNEXPECTED (a concept the wave didn't predict): the
        prediction error makes it louder, so the new / looming thing steals focus — the cyclist over
        the familiar friend. argmax amplitude across the scene's objects, not a bare majority."""
        amps: dict = {}
        for f in fixations:
            c = f.get("concept")
            if not c:
                continue
            amp = float(f.get("score", 0.0))
            if expected and c != expected:
                amp += 0.5                      # unexpected → louder (prediction-error boost)
            amps[c] = max(amps.get(c, 0.0), amp)
        return max(amps, key=amps.get) if amps else None

    def feed_frame(self, frame) -> dict:
        """One stream tick — perceive a frame (saccade + recognise + loop), then judge it against the
        TEMPORAL prediction. The cross-frame followed_by lives HERE, not in feed_image: предсказали
        следующий фокус → увидели → ошибка. A focus the wave didn't expect (cut, cyclist) spikes
        prediction error and an NE jolt, so the loud new thing steals focus. Returns the per-frame
        trace {scene, focus, prediction_error}."""
        arr = np.asarray(frame)
        # path integration — egomotion between frames shifts the grid, so a static object keeps its
        # WORLD position as I move (the world slides opposite my motion). Phase-correlation flow.
        prev = getattr(self, "_prev_frame", None)
        if prev is not None and getattr(prev, "shape", None) == arr.shape:
            try:
                dx, dy = _egomotion(prev, arr)
                h, w = arr.shape[:2]
                self.rt._spatial.shift(np.array([dx / w, dy / h]))
            except Exception:
                pass
        self._prev_frame = arr
        res = self.rt.feed_visual_field(frame, n_fixations=self.n_fixations)
        scene = res.get("scene", [])
        expected, _ = (self.rt.vision_concepts.next_after(self._prev_parvo)
                       if self._prev_parvo else (None, 0.0))      # what I expect to see next
        focus = self._focus(res.get("fixations", []), expected)   # MAGNO — loudest wave (recognition + PE boost)
        # PARVO integration window — узнавание накапливается за окно (~200ms), осознание устойчиво и
        # ОТСТАЁТ от магно (startle до осознания). Short window = fast/jittery, long = stable/deep.
        self._window.append(focus)
        self._window = self._window[-self.parvo_window:]
        voted = [w for w in self._window if w]
        parvo = max(set(voted), key=voted.count) if voted else None
        # MAGNO startle — the fast focus diverged from the slow parvo awareness («вижу новое, ещё не
        # осознал»): the short window reacts before the long one catches up.
        magno_startle = 1.0 if (focus and parvo and focus != parvo) else 0.0
        # TEMPORAL followed_by + generative prediction error on the STABLE parvo awareness (not the
        # jittery per-frame focus) — a deliberate transition surprises, a one-frame slip doesn't.
        prediction_error = 0.0
        if self._prev_parvo and parvo and self._prev_parvo != parvo:
            expected, _ = self.rt.vision_concepts.next_after(self._prev_parvo)
            self.rt.vision_concepts.learn_transition(self._prev_parvo, parvo)
            if expected and expected != parvo:
                prediction_error = 1.0
                try:
                    self.rt._appraise_and_apply(0.6)        # generative prediction error → NE jolt
                except Exception:
                    pass
        self._prev_parvo = parvo or self._prev_parvo
        return {"scene": scene, "focus": focus, "parvo": parvo,
                "magno_startle": magno_startle, "prediction_error": prediction_error,
                "fixations": res.get("fixations", [])}

    def feed(self, frames: Iterable) -> list:
        """Run the whole stream; returns the per-frame trace (focus, prediction_error). The
        substrate LIVES the video — узнаёт знакомое, прогноз сходится на предсказуемом, рвётся и
        смещает фокус на неожиданном. The trace is what a demo plots (PE + focus over time)."""
        return [{"t": i, **self.feed_frame(fr)} for i, fr in enumerate(frames)]
