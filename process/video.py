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


def _looming(prev, cur, nb: int = 40) -> int:
    """Radial expansion between frames — an object growing from the centre (приближение = угроза).
    The radial intensity profile is cross-correlated: an OUTWARD shift = the object's border moved
    out = it's getting closer. Returns the shift in bins (>0 approach, <0 recede), no cv2 — the
    innate looming detector of the magno path (a thing flying AT you → startle before you name it)."""
    def profile(f):
        g = f if f.ndim == 2 else f.mean(2)
        h, w = g.shape
        y, x = np.mgrid[0:h, 0:w]
        rad = np.sqrt((x - w / 2.0) ** 2 + (y - h / 2.0) ** 2)
        bins = np.linspace(0, rad.max(), nb + 1)
        pr = np.zeros(nb)
        for i in range(nb):
            m = (rad >= bins[i]) & (rad < bins[i + 1])
            pr[i] = np.abs(g[m]).mean() if m.any() else 0.0
        return pr - pr.mean()
    pp, pc = profile(prev), profile(cur)
    xc = np.correlate(pc, pp, mode="full")
    pk = int(np.argmax(xc))
    off = 0.0
    if 0 < pk < len(xc) - 1:                          # parabolic sub-bin peak → fractional shift
        d = xc[pk - 1] - 2 * xc[pk] + xc[pk + 1]
        off = 0.5 * (xc[pk - 1] - xc[pk + 1]) / d if abs(d) > 1e-9 else 0.0
    return float(pk + off - (nb - 1))


def _face_score(img, eye_r: int = 6, eye_gap: int = 18) -> float:
    """Innate FACE schema — TWO dark spots (eyes) at face spacing over a lighter region. A face is
    special from birth (FFA → social interest / DA), detected BEFORE it's learned. Coarse — the
    minimal two-eye template (§5 InnatePatternResonator); a trained FFA would be richer, but the
    schema fires on faces (probe: face +2.9 vs noise/scrambled +0.2). Returns the best match score."""
    g = img if img.ndim == 2 else img.mean(2)
    s = g.std()
    if s < 1e-9:
        return 0.0
    g = (g - g.mean()) / s
    h, w = g.shape
    best = -9.0
    lo, hi = eye_gap + eye_r, w - eye_gap - eye_r
    for cy in range(eye_r, h - 2 * eye_r, 6):
        for cx in range(lo, hi, 6):
            le = g[cy - eye_r:cy + eye_r, cx - eye_gap - eye_r:cx - eye_gap + eye_r].mean()
            re = g[cy - eye_r:cy + eye_r, cx + eye_gap - eye_r:cx + eye_gap + eye_r].mean()
            cheek = g[cy:cy + 2 * eye_r, cx - eye_r:cx + eye_r].mean()   # lighter below/between eyes
            best = max(best, float(cheek - 0.5 * (le + re)))            # eyes dark, face light → high
    return best


class VideoStream:
    """Drive the predictive vision loop over a frame sequence; report focus + prediction error."""

    def __init__(self, runtime, n_fixations: int = 4, parvo_window: int = 5,
                 looming_threshold: float = 0.5, face_threshold: float = 1.0):
        self.rt = runtime
        self.n_fixations = int(n_fixations)
        # integration windows: magno = THIS frame (~50ms, fast reaction to motion), parvo узнавание
        # accumulates over a window (~200ms @ ~40ms/frame) — awareness LAGS startle, stable to a
        # single-frame slip (Igor: 50ms cat reaction / 200-300ms human depth — a window, not latency).
        self.parvo_window = int(parvo_window)
        self._window: list = []                  # recent foci — the parvo integration window
        self._prev_parvo: Optional[str] = None
        # looming startle fires above this radial-expansion rate; calibrate on a real POV video
        # (a fast approach = угроза, a slow one = friend walking — only the fast one should jolt).
        self.looming_threshold = float(looming_threshold)
        self.face_threshold = float(face_threshold)   # innate face schema above this → social DA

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
        looming = 0
        prev = getattr(self, "_prev_frame", None)
        if prev is not None and getattr(prev, "shape", None) == arr.shape:
            try:
                dx, dy = _egomotion(prev, arr)
                h, w = arr.shape[:2]
                self.rt._spatial.shift(np.array([dx / w, dy / h]))
            except Exception:
                pass
            # looming — radial expansion (something flying AT me) → innate magno startle BEFORE I
            # name it. The threat detector: a fast approach jolts NE on top of motion/surprise.
            try:
                looming = _looming(prev, arr)
                if looming >= self.looming_threshold:       # approaching fast enough → startle
                    self.rt._appraise_and_apply(0.7)        # looming startle (NE jolt, угроза)
            except Exception:
                pass
        self._prev_frame = arr
        # innate FACE schema — a face is special from birth (FFA): raises DA (social interest, draws
        # the gaze), detected BEFORE it's named. Two-eye template, resident, not learned.
        face = 0.0
        try:
            face = _face_score(arr)
            if face > self.face_threshold:
                st = self.rt.loop.state
                st.chem[0] = float(np.clip(st.chem[0] + 0.15, 0.05, 1.45))   # DA — social interest
        except Exception:
            pass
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
                "looming": round(float(looming), 2), "face": round(float(face), 2),
                "fixations": res.get("fixations", [])}

    def feed(self, frames: Iterable) -> list:
        """Run the whole stream; returns the per-frame trace (focus, prediction_error). The
        substrate LIVES the video — узнаёт знакомое, прогноз сходится на предсказуемом, рвётся и
        смещает фокус на неожиданном. The trace is what a demo plots (PE + focus over time)."""
        return [{"t": i, **self.feed_frame(fr)} for i, fr in enumerate(frames)]
