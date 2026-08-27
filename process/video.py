"""VideoStream — зрение как непрерывный ПОТОК: предсказали → кадр → невязка → поправили.

Здесь живут: канал (фаза ⊕ октавы ⊕ заработанная глубина) · сетчатка и её объявление · шаги тика ·
объектный этаж. Рамка тракта и законы каждого шага — `docs/vision-field.md` ⊕ `docs/vision-channel.md`.
"""
from __future__ import annotations

from typing import Iterable, Optional

import math
import os
import numpy as np

# ⊗ `process/retina_ops` СНЕСЁН ВМЕСТЕ С Ψ. Уцелевшее разошлось по хозяевам: фовея и фокус —
# у ГЛАЗА (обе величины его), карта чернил — у ЭТАЖА БУКВ (это орган чтения).
from adapters.eye import _grey, focal_px as _focal_px, fovea_deg  # noqa: E402
from utils.swallow import swallowed  # noqa: E402


def _lk(x):
    """ВЗГЛЯД из чего угодно: если пришёл взгляд — он же, если массив — взгляд на него."""
    from adapters.phase_visual import Look, look as _look
    return x if isinstance(x, Look) else _look(x)


PHASE_NOISE_RAD = 3.3e-4
"""⭐⭐⭐⭐⭐ СОБСТВЕННАЯ ОШИБКА ФАЗЫ ЕСТЬ УГОЛ, А НЕ ЧИСЛО ПИКСЕЛЕЙ.

Это единица измерения ПРИТЯЗАНИЯ канала: заявляя диспаритет `d` при когерентности `coh`, он заявляет
и свою ошибку `σ₀/coh` — и там, где ошибка больше самого `d`, он не свидетельствует ни о чём.

⇒ в пикселях паспорт ЕДЕТ С ВХОДОМ, в углах стои́т. То есть канал ограничен СОПОСТАВЛЕНИЕМ, а не
квантованием — ровно то, что 08-19 вывел из удвоения входа, — и ошибка есть постоянная ДОЛЯ той
величины, которую канал меряет. Держать её пикселями значит завышать притязание втрое при 1024 и
вдвое при 2048, а при смене источника — молча."""


def _gaze_pose(law, hw, gaze):
    """ВЗГЛЯД КАК ПОЗА ГЛАЗА — (наклон, поворот) в радианах, в системе ГОЛОВЫ."""
    if gaze is None or os.environ.get("BADDLE_EYE_POSE", "1") == "0":
        return (0.0, 0.0)          # ⊙ ручка ЗАМЕРА: глаз смотрит ПРЯМО — зажим для атрибуции
    f = _focal_px(law, 1)
    ar = float(hw[0]) / max(float(hw[1]), 1e-9)
    yaw = math.atan((float(gaze[0]) - float(law["heading_frac"])) / f)
    pit = math.atan((float(gaze[1]) - float(law["horizon_frac"])) * ar / f)
    return (pit, yaw)


def _frac_from_angle(law, hw, th_y, th_x):
    """УГОЛ → ДОЛЯ КАДРА — обратный `_gaze_pose`, и единственное место, где он делается."""
    f = _focal_px(law, 1)
    ar = float(hw[0]) / max(float(hw[1]), 1e-9)
    x = float(law["heading_frac"]) + f * math.tan(float(th_x))
    y = float(law["horizon_frac"]) + f * math.tan(float(th_y)) / max(ar, 1e-9)
    return (float(np.clip(x, 0.05, 0.95)), float(np.clip(y, 0.05, 0.95)))


def _up(t, size):
    """Билинейный подъём — то же, что делал `scipy.ndimage.zoom(order=1)`. У scipy при
    `grid_mode=False` крайние отсчёты закреплены, а это в точности `align_corners=True`
    (сверено на подъёме ×4: max|Δ| = 1.4e-14). ⚠ Поднимать так можно только ГЛАДКУЮ величину —
    диспаритет, согласие, точность; комплексный отклик нельзя, и его здесь и не поднимают."""
    import torch.nn.functional as F
    return F.interpolate(t[None, None], size=(int(size[0]), int(size[1])),
                         mode="bilinear", align_corners=True)[0, 0]


def _warp_scale(img, s: float, cy: float, cx: float):
    """Scale `img` by `s` about (cy, cx) — the un-zoom that removes forward-motion expansion."""
    from scipy.ndimage import affine_transform
    M = np.array([[1.0 / s, 0.0], [0.0, 1.0 / s]])
    off = [cy - cy / s, cx - cx / s]
    return affine_transform(img, M, offset=off, order=1, mode="nearest")


# ⊙ Заодно ушёл `select` из числа живых клиентов: `vision-primitive` §7 называл `_ground_flow`

def _warp_batch(imgs, s: float, cy: float, cx: float):
    """`_warp_scale` для СТОПКИ кадров одним проходом — та же карта, одни параметры на всех."""
    import torch
    import torch.nn.functional as F
    from adapters.phase_visual import _resolve_device
    a = np.stack([np.asarray(i, dtype=float) for i in imgs])
    n, h, w = a.shape
    dev = _resolve_device()
    t = torch.as_tensor(a, dtype=torch.float32, device=dev)[:, None]
    ys = torch.arange(h, dtype=torch.float32, device=dev)[:, None]
    xs = torch.arange(w, dtype=torch.float32, device=dev)[None, :]
    gy = (2.0 * ((ys - cy) / s + cy) / (h - 1) - 1.0).expand(h, w)
    gx = (2.0 * ((xs - cx) / s + cx) / (w - 1) - 1.0).expand(h, w)
    g = torch.stack([gx, gy], -1)[None].expand(n, h, w, 2)
    out = F.grid_sample(t, g, mode="bilinear", padding_mode="border", align_corners=True)[:, 0]
    return list(out.cpu().numpy())


def _motion_stack(frames):
    """The egomotion-compensated window as a mean-subtracted float stack (per-frame exposure removed),
    or None if too short / empty. BOTH motion signals read it: energy = its temporal std, coherence =
    its spatially-pooled std ratio — one window, one exposure-normalisation, two readouts."""
    if frames is None or len(frames) < 3:
        return None
    from process.letters import grey_stack
    stack = grey_stack(frames)
    return stack - stack.reshape(len(stack), -1).mean(1)[:, None, None]


def _mask_components(field, thr_k: float = 0.3, min_frac: float = 0.008, close_iter: int = 2):
    """Substrate-relative figure/ground: a scalar field → connected masks above its OWN mean+kσ, LARGEST
    first; [] if none. The SHARED segmentor for both motion readouts — temporal-activity ENERGY and motion
    COHERENCE — so a second signal reuses ONE substrate-relative cut, not a second magic threshold."""
    field = np.asarray(field, dtype=float)
    if field.size == 0 or field.max() < 1e-9:
        return []
    m = field > field.mean() + thr_k * field.std()
    try:
        from scipy.ndimage import binary_closing, binary_fill_holes, label
        from adapters.phase_visual import px as _px
        m = binary_fill_holes(binary_closing(m, iterations=_px(close_iter)))
        lbl, n = label(m)
        if n == 0:
            return []
        sizes = np.bincount(lbl.ravel()); sizes[0] = 0
        min_px = max(4, int(min_frac * m.size))
        comps = sorted([(int(sizes[i]), i) for i in range(1, n + 1) if sizes[i] >= min_px], reverse=True)
        return [lbl == i for _, i in comps]
    except Exception:
        return [m] if m.any() else []


def _temporal_activity(frames, thr_k: float = 0.3, min_frac: float = 0.008):
    """Objects from MOTION ENERGY — the emergent figure/ground primitive (no colour, no learned objectness).
    Per-pixel temporal VARIANCE over a frame window: a moving thing varies in time, the still background
    ~doesn't. Returns a LIST of boolean masks — every connected mover ≥ min_frac of the frame, LARGEST
    first; [] if none. Several movers → several objects (the click picks which is in focus). Assumes a
    still background — the caller egomotion-compensates the window first so only own-motion remains."""
    stack = _motion_stack(frames)
    if stack is None:
        return []
    return _mask_components(stack.std(0), thr_k, min_frac)


def _motion_coherence(frames, sig: float = 3.0):
    """MT motion COHERENCE — does the NEIGHBOURHOOD move together, not just «is there motion» (that's
    energy). On a motion-DEFINED form — a shape made only of coherently-moving noise, with no static edge
    (text-in-flicker) — energy (`_temporal_activity`'s std) fires EQUALLY on figure and ground: the form
    is invisible to it. Coherence = std_t(spatially-blurred stack) / blur(std_t(stack)): motion that agrees
    across a neighbourhood survives the spatial pool, independent flicker cancels. Returns a [0,1] map —
    the coherently-moving figure bright, incoherent noise dark — gated to where motion EXISTS (energy above
    its own mean; coherence is undefined in the still background). Still / too-short window → None.

    Energy and coherence see DIFFERENT things (probe 2026-07-13): energy draws a clean object but only
    noise on motion-text; coherence reads the text but smears a smooth object — two aspects of one motion
    (how much / how agreed), like magno/parvo of one light. So this ADDS a readout, it does not replace."""
    stack = _motion_stack(frames)
    if stack is None:
        return None
    e = stack.std(0)
    if e.max() < 1e-9:
        return None
    from scipy.ndimage import gaussian_filter
    blur = np.stack([gaussian_filter(f, sig) for f in stack])
    coh = gaussian_filter(blur.std(0) / (gaussian_filter(e, sig) + 1e-6), 2.0)
    coh = coh * (e > e.mean() + 0.3 * e.std())
    m = float(coh.max())
    return coh / m if m > 1e-9 else None


















class ObjectTracker:
    """Objects as RIDING attractors. An object is a belief_core node whose prototype SLIDES with it
    frame-to-frame; identity is the CONTINUITY of that chain (front→profile→back stays ONE object),
    NOT class-recognition (which can't bridge those views — front↔back overlap ~0.3 on the wave
    feature; 11 probes confirmed low-level class recognition fails on real backgrounds). observe():
    the current view resonates with a tracked object → SAME, ride its prototype; no clear winner →
    a NEW object is planted. The wave SETTLES onto the nearest object (substrate-relative); reuses
    belief_core — no separate matcher. This subsumes «invariant recognition»: not needed, continuity
    carries identity (probe br_track_wave: riding held 25/25 through a turn, static lost it)."""

    _STALE_TICKS = 40

    def __init__(self, n_units: int = 256, lr: float = 0.25, bar: float = 0.6, seed: int = 5):
        self._n = int(n_units)
        self.lr = float(lr)            # how fast the prototype rides toward the new view
        self.bar = float(bar)          # resonance below this = a different / new object
        self._seed = int(seed)
        self._protos: "dict[int, np.ndarray]" = {}     # object id → riding prototype feature
        self._thumbs: "dict[int, np.ndarray]" = {}     # object id → last-seen thumbnail (visual memory)
        self._chroma: "dict[int, np.ndarray]" = {}     # object id → last-seen opponent chroma (COLOUR memory)
        self._next = 0
        self._last_seen: "dict[int, int]" = {}
        self._tick = 0                 # monotonic observe counter (len(_frames) is capped → useless for recency)

    def _stands_out(self, feature):
        """⊙⊙⊙ WHAT STANDS OUT OF THE HABITUAL — the fourth floor to need this and the same law each
        time: the object address separates a thing from a stranger 0.277 raw and 1.022 as a residual,
        the view layout 0.165 and 0.896, a place only became readable as a residual. The tracker was
        the last one still comparing RAW features, and its symptom is the extreme case — on a driven
        street it collapsed to ONE identity over 300 frames, because at a fixed bar of 0.6 everything
        resonates with everything (two DIFFERENT city streets already sit at ~0.53).
        ⚠ Its own running mean, at its own rate: there is NO universal average view — measured, the
        mean of letters and the mean of a city are ANTI-correlated (−0.237), so each organ subtracts
        what IT habitually sees. First look has nothing to stand out against and passes through."""
        v = np.asarray(feature, dtype=float)
        m = getattr(self, "_habit", None)
        if m is None or m.shape != v.shape:
            self._habit = v.copy()
            return v
        self._habit = 0.98 * self._habit + 0.02 * v
        return v - self._habit

    def _resonance(self, feature):
        """Settle the feature onto the tracked-object attractors → (best_id, overlap, bar)."""
        if not self._protos:
            return None, 0.0, self.bar
        from core.belief_core import BeliefCore
        bc = BeliefCore(n_units=self._n, seed=self._seed)
        for oid, proto in self._protos.items():
            bc.plant_belief(str(oid), self._stands_out(proto))
        settled = bc._settle(bc._project(self._stands_out(feature)), 80)
        sims = {k: float(np.cos(settled - xi).mean()) for k, xi in bc._nodes.items()}
        if not sims:
            return None, 0.0, self.bar
        key = max(sims, key=sims.get)
        rest = [v for k, v in sims.items() if k != key]
        bar = (float(np.mean(rest) + np.std(rest)) if len(rest) >= 3 else self.bar)
        return int(key), float(sims[key]), bar

    def observe(self, feature, thumb=None, chroma=None):
        """Identify the object in this view — SAME tracked object (ride its prototype) or NEW (plant).
        Returns (object_id, is_new, overlap). Identity persists across views by the riding chain.
        `thumb` (a small crop) + `chroma` (the opponent a/b feature) are the VISUAL MEMORY — the held
        form ⊕ COLOUR refresh to the latest view, so a daydream / a glance away recalls it (form from the
        riding proto, colour wave-reconstructed from the held chroma — same L⊕ab as the live recall).

        ⊗ `allow_new=False` — вторая половина туннельного зрения — снята 08-21 вместе с туннелем:
        причину («пролетело — не заметил») снял V8, где прототип едет ДОЛЕЙ РАЗРЕШЁННОГО."""
        if feature is None or not np.any(feature):
            return None, False, 0.0
        feature = np.asarray(feature, dtype=float)
        self._tick += 1
        if self._protos:                                # forget objects long gone from view BEFORE the
            stale = [k for k, s in self._last_seen.items()   # resonance re-plants them — keeps it O(few)
                     if self._tick - s > self._STALE_TICKS]
            for k in stale:
                self._protos.pop(k, None); self._thumbs.pop(k, None)
                self._chroma.pop(k, None); self._last_seen.pop(k, None)
        oid, ov, _bar = self._resonance(feature)
        if oid is not None and ov >= _bar:
            self._protos[oid] = (1.0 - self.lr) * self._protos[oid] + self.lr * feature   # RIDE
            self._last_seen[oid] = self._tick
            if thumb is not None:
                self._thumbs[oid] = thumb               # refresh the held image to the latest view
            if chroma is not None:
                self._chroma[oid] = chroma              # refresh the held COLOUR (last view, not riding-averaged)
            return oid, False, ov
        nid = self._next
        self._next += 1
        self._protos[nid] = feature.copy()                  # a NEW object enters the scene
        self._last_seen[nid] = self._tick
        if thumb is not None:
            self._thumbs[nid] = thumb
        if chroma is not None:
            self._chroma[nid] = chroma
        return nid, True, ov

    @property
    def n_objects(self) -> int:
        return len(self._protos)


_CAM_PRESENT_ENTER = 0.04   # ≥4% of the frame in motion → a close body arrived (the rising edge)
_CAM_PRESENT_STILL = 0.01   # <1% → still or empty; sustained ⇒ they left
_CAM_GONE_FRAMES = 30       # frames of stillness before presence drops (~3-6 s at webcam cadence) —
#                             hysteresis so a still moment isn't «gone» and doesn't re-fire the greet


from process.letters import LettersFloor


class VideoStream(LettersFloor):
    """Drive the predictive vision loop over a frame sequence; report focus + prediction error."""

    def __init__(self, runtime, n_fixations: int = 1, parvo_window: int = 5,
                 looming_threshold: float = 0.1205, activity_window: int = 8):
        self.rt = runtime
        from process.body import Body
        self.body = Body()          # ③ КОРРЕКТОРЫ: своё движение и ритм, объявленные
        self.n_fixations = int(n_fixations)
        self.parvo_window = int(parvo_window)
        self._window: list = []                  # recent foci — the parvo integration window
        self._prev_parvo: Optional[str] = None
        self.looming_threshold = float(looming_threshold)
        self.body.pace = 0.0          # ТЕМП: доля проектного, сглаженная — единственное имя наружу
        self.body.pace_raw = 0.0          # ⊙окно: он же до сглаживания — читает `drive_reference_probe`
        self.activity_window = int(activity_window)
        self._frames: list = []                  # recent frames, warped into the latest frame's coords
        from adapters.phase_visual import default_adapter
        from adapters.phase_chromatic import ChromaticPhaseAdapter
        self._retina = default_adapter()
        self._chroma = ChromaticPhaseAdapter(grid=6)   # foveal colour for RECALL — finer than parvo-recognition
        #                                                grid 2 (which upsamples to ~monochrome) yet coarser than form 16
        self._tracker = ObjectTracker()
        self._shape_teacher_w = 1.0       # teacher-decay: 1 = leans on naming/DINO, →0 as shapes are learned
        self._sem_teacher_w = 1.0         # exposed maturation read: 1 = pure teacher, →0 as the eye earns it
        self._last_label = None           # что субстрат узнал в предмете ЭТОГО тика (показ читает)
        self._last_frame_arr = None
        self._coherence_map = None        # MT motion-coherence layer — bright on a motion-defined form (reading)
        self._declare_letters()          # состояние этажа букв объявляет сам этаж
        self._last_object_id = None
        self._last_chroma = None          # current foveal opponent chroma — the COLOUR half of recall (a/b)
        # What was learned in an earlier life — hydrated here rather than at load, so a runtime that
        self.learned_from_dict(getattr(runtime, "_vision_saved", None))

    # ── persistence — the alphabet and the shapes must outlive the process ────────────
    def learned_to_dict(self) -> dict:
        """Everything the eye LEARNED: what it recognises (letters, shapes) and what it can DRAW."""
        def _forms(d):
            return {k: [[round(float(v), 4) for v in row] for row in np.asarray(f)]
                    for k, f in (d or {}).items()}
        return {
            "letter_concepts": self._letter_concepts.to_dict(),
            "form_concepts": self._form_concepts.to_dict(),
            "letter_forms": _forms(self._letter_forms),
            "object_forms": _forms(self._object_forms),
            "word_memory": sorted(self._word_memory),
            # the teacher-decay curves — «вес к S1» is a lifetime measure, not a per-session one
            "read_teacher_w": float(getattr(self, "_read_teacher_w", 1.0)),
            "sem_teacher_w": float(getattr(self, "_sem_teacher_w", 1.0)),
            "shape_teacher_w": float(getattr(self, "_shape_teacher_w", 1.0)),
        }

    def learned_from_dict(self, d: "dict | None") -> None:
        """Wake up remembering. Deliberately NOT wrapped in a silent except: a swallowed error here
        looks exactly like «nothing was ever learned», and that is the one failure that must never be
        quiet — it hid this very bug (the ctor's parameter is `runtime`, not `rt`, so the lookup threw
        NameError and the whole learned life was dropped without a word)."""
        if not d:
            return
        from core.vision_concepts import VisionConcepts
        self._letter_concepts = VisionConcepts.from_dict(d.get("letter_concepts") or {})
        self._form_concepts = VisionConcepts.from_dict(d.get("form_concepts") or {})
        self._letter_forms = {k: np.asarray(f, dtype=float)
                              for k, f in (d.get("letter_forms") or {}).items()}
        self._object_forms = {k: np.asarray(f, dtype=float)
                              for k, f in (d.get("object_forms") or {}).items()}
        self._word_memory = set(d.get("word_memory") or [])
        self._read_teacher_w = float(d.get("read_teacher_w", 1.0))
        self._sem_teacher_w = float(d.get("sem_teacher_w", 1.0))
        self._shape_teacher_w = float(d.get("shape_teacher_w", 1.0))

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

    @staticmethod
    def _warp(f, dx, dy, s, cy, cx):
        """Shift ⊕ scale a held frame into the new frame's coordinates (egomotion compensation)."""
        out = np.roll(np.roll(f, int(dy), axis=0), int(dx), axis=1)
        if abs(s - 1.0) > 1e-3:
            try:
                out = _warp_scale(out, s, cy, cx)
            except Exception:
                swallowed()
        return out

    def _push_frame(self, arr, dx=None, dy=None, s=None):
        """Accrue an egomotion-COMPENSATED window: warp the held frames into the new frame's coords
        (сдвиг и зум — ОТ ТЕЛА, `_last_ego` ⊕ `_last_scale`) so the BACKGROUND is stable across the
        window and `_temporal_activity` sees only the object's OWN motion. Bounded to activity_window.
        The caller passes the already-computed self-motion (dx,dy,s) so it isn't recomputed per frame."""
        _l = _lk(arr)
        _kw = np.shape(_l.field)[1] / max(_l.shape[1], 1)       # пиксельные сдвиги — в единицы окна
        g = _l.grey if np.ndim(_l.field) == 3 else np.asarray(_l.field, dtype=float)
        prev = getattr(self, "_prev_frame", None)
        if self._frames and prev is not None and getattr(prev, "shape", None) == arr.shape:
            if dx is None:
                # ⇒ берётся ПОСЛЕДНЯЯ известная, а её отсутствие честно означает «своего
                dx, dy = self.body.ego_shift
                s = float(self.body.zoom or 1.0)
            dx, dy = float(dx) * _kw, float(dy) * _kw
            h, w = g.shape
            # ⊙ ОДНОЙ СТОПКОЙ, а не покадрово: параметры эгодвижения у всех кадров окна ОДНИ.
            rolled = [np.roll(np.roll(f, int(dy), axis=0), int(dx), axis=1) for f in self._frames]
            self._frames = (_warp_batch(rolled, s, h / 2.0, w / 2.0)
                            if abs(s - 1.0) > 1e-3 and rolled else rolled)
        self._frames.append(g)
        self._frames = self._frames[-self.activity_window:]

    # ⊗⊗⊗⊗ Ψ-ПОБУДИТЕЛЬ ВЗГЛЯДА СНЕСЁН (`_gaze_priority` ⊕ `_gaze_angles`, 40 строк). Он строил
    # карту «где я НЕ ЗНАЮ» из `Psi.q`/`Psi._noise` и, если строил, ПОБЕЖДАЛ заметность глаза —
    # то есть куда смотреть решала Ψ, а не тот, кто смотрит. ⭐ Мерено ПРОГОНОМ НА HEAD до правки
    # (worktree, 40 ездовых тиков): **карта 0 · None 40** — `_noise` не был конечен ни разу, и
    # ветвь не исполнялась НИКОГДА. Третий мёртвый провод Ψ за этот час, и все три молчали под
    # `if ... is None` / `getattr` с умолчанием.

    def _orbit(self, hw, law=None):
        """ПРЕДЕЛ ПОВОРОТА ГЛАЗА — докуда он может навестись, не выведя СВОЮ ФОВЕЮ за источник.

        Не зажим и не число: у глаза есть орбита, и здесь она выводится из уже объявленного —
        протяжённостей источника и углового радиуса фовеи. Прежде эту работу молча делал зажим
        доли кадра `0.05…0.95`, и он исчез вместе с долей."""
        _law = law or getattr(self, "_depth_law", None) or {}
        _h, _w = int(hw[0]), int(hw[1])
        _f = _focal_px(_law, _w)
        _r = math.radians(max(fovea_deg(), 1e-3))
        _up = math.atan(float(_law["horizon_frac"]) * _h / _f) - _r
        _dn = math.atan((1.0 - float(_law["horizon_frac"])) * _h / _f) - _r
        _lf = math.atan(float(_law["heading_frac"]) * _w / _f) - _r
        _rt = math.atan((1.0 - float(_law["heading_frac"])) * _w / _f) - _r
        return (max(_up, 0.0), max(_dn, 0.0), max(_lf, 0.0), max(_rt, 0.0))

    def _pose(self):
        """ПОЗА ГЛАЗА, как её видит сетчатка. ⊙окно ЗАМЕРА `BADDLE_EYE_POSE=0` — зажать взгляд
        прямо, чтобы парный замер шёл на одном населении клеток."""
        if os.environ.get("BADDLE_EYE_POSE", "1") == "0":
            return (0.0, 0.0)
        return getattr(self, "_gaze", None) or (0.0, 0.0)

    def _gaze_frac(self, hw):
        """ДВЕРЬ: поза глаза → доля кадра, для органов, что живут в пикселях источника (банк фазы,
        круг фовеи). Один перевод, и он назван."""
        _p = getattr(self, "_gaze", None) or (0.0, 0.0)
        return _frac_from_angle(getattr(self, "_depth_law", None) or {}, hw, _p[0], _p[1])

    def _select_gaze(self, arr):
        """GAZE SELECTION — ПЕРВОЕ, ЧТО ДЕЛАЕТ ТИК, и единственное, чего ждёт руль:
        saccade priority (contrast ⊕ colour ⊕ motion ⊕ centre) × the forward-gaze horizon band ×
        smooth pursuit → the fovea; plus depth-nearness at the gaze («близко впереди» → NE). Updates
        `_last_fovea` / `_gaze` / `_last_nearness` and returns (gx, gy, g, H, W).

        ⊗ КРУГ ФОВЕИ ЗДЕСЬ БОЛЬШЕ НЕ СТРОИТСЯ, и параметра `full` не стало. Маску умеет и строит
        ТОТ, КОМУ ОНА НУЖНА (`_track_object` — по уже выбранной позе), а здесь она была ПОЛЕМ
        КОРТЕЖА, которое на тонком ходу отдавалось `None`: мёртвым бывает не имя, а место в кортеже.
        ⊙ Близость читается по ДЕРЖАННОЙ глубине — с 08-27 взгляд выбирается ДО измерения, значит
        свежей у него и быть не может: глаз знает только то, что уже принёс.

        ⊙⊙⊙⊙ ВЫБОР ВЗГЛЯДА ЖИВЁТ НА ОПОРНОЙ СЕТКЕ. Выход отсюда — НОРМИРОВАННАЯ точка и два скаляра;
        ни одна из этих величин не становится точнее от шестнадцатикратной выборки. Мерено
        (`vision_scaling_probe`): при росте стороны вчетверо это место росло в 31 раз — больше всех."""
        from process.saccade import priority_map
        _l = _lk(arr)
        arr = _l.src                                    # ⊙ ДВЕРЬ: фовея живёт в пикселях источника
        fld = _l.field                                  # ПОЛЕ — одна выборка на кадр, на всех
        H, W = fld.shape[0], fld.shape[1]                # величины ниже — В ЕДИНИЦАХ ПОЛЯ
        click, age = getattr(self, "_focus_point", None), float(getattr(self, "_focus_age", 0))
        if click is not None and age > 0:               # a click saccade holds the gaze ~1.5s of REAL time
            gx, gy = click                              # (age counts 180ms design ticks; a slow cadence
            self._focus_age = age - self.body.dt_rel   # burns them faster, not longer)
        else:
            try:
                # ⊙ ПОБУДИТЕЛЬ ОДИН — ЗАМЕТНОСТЬ ГЛАЗА. Вторым стоял Ψ-«где я не знаю», и он
                #   ПОБЕЖДАЛ этот, когда строился; мерено — не строился ни разу (см. выше).
                prio = priority_map(fld, self._frames[-2] if len(self._frames) >= 2 else None)
                from process.saccade import hold_gaze
                st = getattr(self.rt, "_gaze_hold", None)
                if st is None:
                    st = self.rt._gaze_hold = {}
                pose = _gaze_pose(getattr(self, "_depth_law", None) or {},
                                  (H, W), hold_gaze(prio, st))
            except Exception:
                pose = (0.0, 0.0)
        # ⭐ ВЗГЛЯД ЕСТЬ ПОЗА ГЛАЗА, В РАДИАНАХ. Прежде он хранился ДОЛЕЙ КАДРА, рождаясь углом на
        # карте и читаясь обратно углом — два перевода на одну величину, и у неё было ДВЕ единицы
        # под одним именем (`_phase_at` ждал долю, `_fovea_cells` — радианы).
        _up, _dn, _lf, _rt = self._orbit(np.shape(arr)[:2])
        # ⊙окно ЗАМЕРА `BADDLE_EYE_POSE=random` — СОПЕРНИК, который ходит, но ВСЛЕПУЮ. Читает его
        #   `gaze_truth_probe`: обход даётся даром и случайный обязан его выиграть, а прицел — нет.
        if os.environ.get("BADDLE_EYE_POSE", "") == "random":
            pose = (float(np.random.uniform(-_up, _dn)), float(np.random.uniform(-_lf, _rt)))
        self._gaze = (float(np.clip(pose[0], -_up, _dn)), float(np.clip(pose[1], -_lf, _rt)))
        gx, gy = _frac_from_angle(getattr(self, "_depth_law", None) or {},
                                  np.shape(arr)[:2], self._gaze[0], self._gaze[1])
        from process.saccade import fovea_radius as _fov_r
        sh, sw = arr.shape[0], arr.shape[1]             # ИСТОЧНИК: фовея объявлена в ЕГО пикселях
        _lw_f = getattr(self, "_depth_law", None) or {}
        rad = max(6, int(_fov_r((sh, sw), _lw_f)))      # круг фовеи в пикселях ЭТОЙ сетки
        self._last_fovea = {"cx": round(gx, 3), "cy": round(gy, 3), "r": round(rad / min(sh, sw), 3)}
        # ⊙ БЛИЗОСТЬ ЗДЕСЬ БОЛЬШЕ НЕ ЧИТАЕТСЯ: она переехала к тому, кто её видит (`_own_motion_step`,
        #   где `Sight` уже в руках). Контракт тот же — глаз знает только то, что уже принёс.
        return gx, gy, _l, sh, sw

    def _track_object(self, frame, gaze):
        """Active FOVEATION (biology) → (object_id, is_new). The gaze lands on the most INTERESTING point
        (see `_select_gaze` — the fast half); the FOVEA is a ROUND high-acuity patch there, and ONLY it
        enters the wave — the periphery is suppressed (the input IS the aperture, no extra denoise).
        Tracked as a riding attractor. Other movers are SEEN (peripheral outlines `_last_masks`), drawn
        dim, not the focus. Blank fovea → (None, False).

        `gaze=(gx, gy)` — ПОЗА, УЖЕ ВЫБРАННАЯ ГЛАЗОМ в начале тика. Здесь она только ЧИТАЕТСЯ:
        круг фовеи строится на ЭТОМ кадре в этой точке, и ни поза, ни близость не трогаются.
        ⊗ Прежде параметр был необязательным, и на пустом значении вещь ВЫБИРАЛА ВЗГЛЯД САМА —
        второй писатель одной величины, из-за которого поза бралась на 87% пути тика."""
        _l = _lk(frame)
        arr = np.asarray(_l.src, dtype=np.float32)      # ⊙ ДВЕРЬ: грани объявлены полными
        from process.saccade import fovea_radius as _fov_r   # нужен ОБЕИМ ветвям ниже
        H, W = np.shape(arr)[0], np.shape(arr)[1]
        gx, gy = float(gaze[0]), float(gaze[1])
        rad = max(6, int(_fov_r((H, W), getattr(self, "_depth_law", None) or {})))
        cx, cy = int(gx * W), int(gy * H)
        yy, xx = np.mgrid[0:H, 0:W]
        fov = ((xx - cx) ** 2 + (yy - cy) ** 2) <= rad ** 2
        # ⊗⊗⊗⊗ ЗДЕСЬ СТОЯЛ МАСОЧНЫЙ ЭТАЖ Ψ, И ОН ОТДАВАЛ ПУСТОЙ СПИСОК. Маски резались из `Psi.q`
        # (`_scene_masks`), фовейная клетка искала среди них свою, и из победившей выводились форма,
        # цвет и фактура вещи. Мерено: масок НОЛЬ на всех кадрах ⇒ `_last_shape`/`_last_form_colour`/
        # `_last_texture` были `None` ВСЕГДА, а `name_object`, который их сплавляет, не мог вернуть
        # ничего кроме False. Снесено вместе с Ψ: у честного глаза масок нет вовсе.
        self._coherence_map = _motion_coherence(self._frames)
        self._read_step(_l)          # этаж БУКВ: есть ли тут страница и что на ней
        self._last_masks = []
        # ⊙ Рамка фовеи ИЗВЕСТНА арифметически: она круг радиуса `rad` вокруг (cx, cy), и сканировать
        _rr = int(max(1, round(_fov_r((H, W), getattr(self, "_depth_law", None) or {}))))
        _cx2, _cy2 = int(round(gx * W)), int(round(gy * H))
        y0, y1 = max(0, _cy2 - _rr), min(H, _cy2 + _rr + 1)
        x0, x1 = max(0, _cx2 - _rr), min(W, _cx2 + _rr + 1)
        if y1 <= y0 or x1 <= x0:
            ys, xs = np.where(fov)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        # ⊙ Серый ПОЭЛЕМЕНТЕН, поэтому `grey(кроп)` и `grey(кадр)[кроп]` совпадают БИТ В БИТ —
        _gc = _grey(np.asarray(arr)[y0:y1, x0:x1])
        c = self._retina.encode_local(_gc * fov[y0:y1, x0:x1], grid=16)   # round foveal patch → wave (periphery
        #                                          off); grid 16 (not 6) — a sharper recall («о чём думает» was too blurry)
        feat = np.concatenate([c.real, c.imag]) if np.any(np.abs(c) > 1e-9) else None
        self._last_feat = feat                          # the CURRENT foveal wave — the recall reconstructs THIS
        #                                                 (sharp, one view) not the riding-averaged proto (mush)
        self._last_frame_arr = arr
        if feat is None:
            self._last_object_id = None
            self._last_chroma = None
            return None, False
        rgb = arr if arr.ndim == 3 else np.stack([arr] * 3, axis=-1)
        sq = (rgb * fov[..., None])[y0:y1, x0:x1]
        self._last_chroma = self._chroma.encode_complex(sq)   # hold the fovea's opponent colour for recall
        try:
            from PIL import Image as _Im
            thumb = np.asarray(_Im.fromarray(np.clip(sq, 0, 255).astype("uint8")).resize((44, 44), _Im.BILINEAR), "uint8")
        except Exception:
            thumb = None
        # ⊙ И замер, которым туннель снесён, шёл при уже ОТКРЫТОМ гейте (при σ = 1.2/(1+2.2·темп)
        oid, new, _ov = self._tracker.observe(feat, thumb=thumb, chroma=self._last_chroma)
        self._last_object_id = oid
        return oid, new

    # ⊗⊗⊗⊗ ЛИЦЕВОЙ ЭТАЖ ВЕЩИ СНЕСЁН ВМЕСТЕ С Ψ (`name_object` · `learn_object_properties` ·
    # `describe_object` · `describe_scene` · `_texture_decorr`, 112 строк). Он читал ФОРМУ, ЦВЕТ и
    # ФАКТУРУ из масок Ψ, а масок нет: `_last_shape`/`_last_form_colour`/`_last_texture` были `None`
    # ВСЕГДА с 08-27. ⚠ И это не «стало бы мёртвым», а БЫЛО СЛОМАНО: четыре функции сплавления
    # (`_fuse_recognition` · `_shape_signature` · `_mask_chroma` · `_object_texture`) в модуле НЕ
    # ОПРЕДЕЛЕНЫ ВОВСЕ — `name_object` кидал NameError в чатовом крючке (проглочен `except`), а
    # `describe_scene` — внутри своего `try`. Мёртвый код прятал сломанный.
    # ⊘ Замена НЕ построена: у честного глаза граней нет, есть моды при взгляде. Личность вещи —
    # открытый пункт «вещь есть то, за что голосует скан».

    def _sense_camera_presence(self, prev, cur) -> None:
        """A close moving body in a REAL camera = the user is here — the third presence channel
        beside chat + typing. This is where camera presence is EARNED honestly: the raw «any frame
        marks the user active» was cut (a saccade scan / a driven car POV / an empty-room webcam
        are not a user), so presence now comes from a PERSON. Motion FRACTION is the closeness cue
        (a near person fills much of the frame). While a body is present → mark_user_activity (the
        user is here); on the ARRIVAL edge → mark_user_arrived («looked up when someone walked in»
        — greet-first if they'd been missed). Held through stillness (rarely gone the instant they
        stop moving). Only called on a bare monocular frame — a driven POV declares a depth_law and
        is filtered at the call site."""
        # ⊙ Выход отсюда — ДОЛЯ движущегося в кадре, то есть величина, которой плотность не нужна:
        a = np.asarray(_lk(cur).field, dtype=float); p = np.asarray(_lk(prev).field, dtype=float)
        if a.shape != p.shape or a.size == 0:
            return
        if a.ndim == 3:                                      # RGB camera → luminance
            a = _grey(a); p = _grey(p)
        rng = float(a.max() - a.min()) + 1e-6
        moving = float(np.mean(np.abs(a - p) > 0.15 * rng))  # fraction of the frame in motion
        if moving > _CAM_PRESENT_ENTER:
            if not getattr(self, "_cam_present", False):
                self._cam_present = True
                try:
                    self.rt.mark_user_arrived()              # the meeting edge — greet-first if missed
                except Exception:
                    swallowed()
            self._cam_quiet = 0
        elif getattr(self, "_cam_present", False):
            if moving < _CAM_PRESENT_STILL:
                self._cam_quiet = getattr(self, "_cam_quiet", 0) + 1
                if self._cam_quiet > _CAM_GONE_FRAMES:
                    self._cam_present = False                # sustained stillness ⇒ they left
            else:
                self._cam_quiet = 0
        if getattr(self, "_cam_present", False):
            try:
                self.rt._mark_user_activity()                # a body is here → the user is present
            except Exception:
                swallowed()

    def _own_motion_step(self, frame, frame_right, depth_law, rel_thick, _dt_b):
        """ШАГ ТИКА: УЗНАТЬ СВОЁ ДВИЖЕНИЕ — «куда и насколько я сам сдвинулся с прошлого кадра»."""
        dx = dy = 0; scale = 1.0
        _f_ego = _focal_px(depth_law or getattr(self, "_depth_law", None),
                           np.shape(frame)[1])
        dx = int(round(float(self.body.ego_dx)))      # ⊙ ТА ЖЕ величина, что читало стерео выше
        self.body.yaw_acc = 0.0                       # интеграл принадлежит ОДНОМУ толстому интервалу
        dy = 0                                    # тангажа у жёстко посаженной камеры нет
        # ⭐⭐⭐ ДАЛЬНОСТЬ СПРАШИВАЕТСЯ У ГЛАЗА. Прежде её давала Ψ (`psi.q`), и это был ЕДИНСТВЕННЫЙ
        # её живой потребитель во всём тике: масок она не даёт (мерено — ноль), ритм тонкий/толстый
        # по ней не работает (шесть толстых из шести), поля проходимости нет с 08-25. То есть
        # полторы тысячи строк Ψ крутились ради ОДНОГО числа — медианной дальности сцены, из которой
        # выходит зум окна кадров, зажатый в ±4%.
        # ⊙ У глаза эта дальность теперь своя и СВЕДЁННАЯ: `Sight.disparity` абсолютен, и медиана по
        # клеткам с парой есть та же величина, только добытая тем органом, которым субстрат смотрит.
        _zmed = None
        try:
            _, _, _pre = self.rt._eye_frame(frame, frame_right)
            # ⚠ И СПРАШИВАТЬ НАДО У ТЕХ, КТО МОЖЕТ ОТВЕТИТЬ. Первая редакция брала медиану по ВСЕМ
            # клеткам с парой и получила 111.7 м при истине 32.0 — потому что поле сетчатки 150°, и
            # половина клеток смотрит в небо, где диспаритет ПОДПИКСЕЛЬНЫЙ. Такая клетка говорит не
            # «настолько далеко», а «дальше моего стерео», и в медиану её брать нельзя — это ровно
            # правило дома про медиану по населению, которое не может ответить.
            # ⊙ Предел свой, не назначенный: диспаритет меньше ПИКСЕЛЯ источника не есть измерение
            # (тот же закон, которым живёт `indep`). Мерено: 29.1 м против истины 32.0 и Ψ 31.6.
            _d = _pre.disparity
            _ok = np.isfinite(_d) & (_d >= 1.0)
            if _ok.any() and _pre.focal_px > 0:
                _b = float((getattr(self, "_depth_law", None) or {}).get("baseline", 0.0) or 0.0)
                if _b > 0.0:
                    _zmed = float(np.median(_pre.focal_px * _b / _d[_ok]))
            # ⊙⊙⊙⊙ «БЛИЗКО ВПЕРЕДИ» — ТОТ ЖЕ ВОПРОС, НО У ТОГО, КТО ВИДИТ. Он жил в `_select_gaze`
            # и сравнивал фовею с медианой сцены по `Psi.q`. Мерено на шестидесяти ездовых тиках:
            # величина выходила РОВНО НОЛЬ на каждом — при живой `q` со 100% конечных клеток, то
            # есть провод был мёртв, и ни `_feel("near")`, ни строка UI не срабатывали ни разу.
            # ⚠ ПОЛОСА ФОВЕИ СПРАШИВАЕТСЯ У ОРГАНА (`_BAND_EDGES`), а не режется срезом по номерам:
            # ровно этим срезом (`[:2]`) 08-27 был куплен ложный «регресс сведения».
            from adapters.eye import _BAND_EDGES          # полоса — у ОРГАНА, не срезом по номерам
            _fov = _d[:_BAND_EDGES[1]]
            _fov = _fov[np.isfinite(_fov)]
            if _fov.size and np.isfinite(_d).any():
                _near = float(np.mean(_fov)) - float(np.nanmedian(_d))
                self._last_nearness = round(_near, 2)
                self.rt._feel("near", max(0.0, _near) / (float(np.nanstd(_d)) + 1e-6))
        except Exception:
            _zmed = None
        _tr_b = float(self.body.v) * float(_dt_b) * float(rel_thick)
        scale = 1.0 / max(1.0 - min(_tr_b / _zmed, 0.5), 1e-3) if _zmed and _zmed > 1e-3 else 1.0
        scale = float(np.clip(scale, 0.96 ** rel_thick, 1.04 ** rel_thick))
        self.body.zoom = scale                  # ⊙ окну активности — та же величина, не своя
        self.body.ego_shift = (dx, dy)                 # ⊙ окну активности — та же величина, не своя
        return dx, dy, scale



    def _recognise_step(self, frame, frame_right, frame_wide, expected, expected_conf):
        """ШАГ ТИКА: УЗНАТЬ, ЧТО ЭТО — перцептивный вход, которому уже всё подано готовым.

        ⭐ И ПАРА ГЛАЗ ИДЁТ СЮДА ЖЕ. Прежде вторым доводом ехала `depth_now` — карта дальности,
        заработанная Ψ, — и ездовой тик передавал в неё `None`, то есть восприятие СТЕРЕО НЕ
        ВИДЕЛО ВОВСЕ. Теперь сюда идёт правый КАДР, и дальность вынимает сам глаз своим сведением."""
        ahead = self.rt.what_is_ahead(steps=1)
        if ahead.get("expect"):
            expected, expected_conf = ahead["expect"], float(ahead.get("confidence") or 0.0)
        self.rt._ahead_expect = (ahead.get("expect"), float(ahead.get("confidence") or 0.0))
        res = self.rt.feed_visual_field(frame, n_fixations=self.n_fixations,
                                        frame_right=frame_right, frame_wide=frame_wide,
                                        expect=expected, mu=float(expected_conf),
                                        gaze=self._gaze_frac(np.shape(frame)[:2]))
        scene = res.get("scene", [])
        return scene, res

    def _motion_field_step(self, depth_law, lk, parvo, rel):
        """ШАГ ТИКА: ПОЛЕ ДВИЖЕНИЯ — «как течёт картинка», из чего потом читается чужое движение."""
        # ⊙ Значение по умолчанию — ПРОШЛОЕ надвигание: тонкий тик может не считать поле,
        looming = float(getattr(self, "_last_looming", 0.0))
        if not parvo:
            prev_any = getattr(self, "_prev_any_frame", None)
            if prev_any is not None and prev_any.shape == lk.shape:
                if depth_law is None:                           # bare mono frame = a real webcam, not a
                    try:                                        # car POV (drive declares its sensor contract);
                        self._sense_camera_presence(prev_any, lk)  # → «someone is here» (3rd presence channel)
                    except Exception:
                        swallowed()
            self._prev_any_frame = lk
            mfd = getattr(self, "_motion_field", None)
            if mfd is None:
                from process.motion_field import MotionField
                mfd = self._motion_field = MotionField(scale=4)
            _mo = mfd.feed(np.asarray(lk.grey, dtype=np.float32))
            if _mo is not None:
                self._motion_vxy = _mo          # ⊙окно: считывания берут СВЕЖУЮ, короткую задержку;
                _vx, _vy, _cf = _mo
                _b = max(4, min(_vx.shape) // 8)   # без краёв: свёртка там врёт по построению
                from process.motion_field import MotionField as _MF
                _sl = (slice(_b, -_b), slice(_b, -_b))
                _sc = 1.0 + _MF.expansion(_vx[_sl], _vy[_sl], _cf[_sl])
                looming = (_sc - 1.0) / rel      # расширение за интервал → темп за проектный тик
                if looming >= self.looming_threshold:
                    self.rt._appraise_and_apply(
                        min(1.0, 0.5 * looming / max(1e-6, self.looming_threshold)))
                self._last_looming = float(looming)
        return looming

    def _intake_frame_step(self, depth_law, dt, frame, frame_wide, parvo, wide_law):
        """ШАГ ТИКА: ПРИНЯТЬ КАДР — взгляд, закон источника и своё движение от ТЕЛА."""
        lk = _lk(frame)
        if lk.ndim >= 2:
            from adapters.phase_visual import set_retina
            set_retina(lk.shape[1])
        rel = float(np.clip((float(dt) if dt else 0.18) / 0.18, 0.25, 8.0))
        if not parvo:
            self.body.dt_rel = rel          # the thin/lockstep cadence owns the live-rate state; a parallel
            #                             parvo tick measures thick-to-thick via the accumulator below
            self.body.dt_acc = float(self.body.dt_acc) + (float(dt) if dt else 0.18)
        _bl = depth_law or getattr(self, "_depth_law", None) or {}
        g_lon = float(_bl.get("g_lon", 0.0))
        g_lat = float(_bl.get("g_lat", 0.0))
        self.body.v = max(0.0, float(self.body.v)
                           + float(g_lon) * (float(dt) if dt else 0.18))
        _dt_b = float(dt) if dt else 0.18
        _w = _bl.get("yaw_rate")
        if _w is None:
            _w = (float(g_lat) / self.body.v) if self.body.v > 0.5 else 0.0
        self.body.yaw = float(_w) * _dt_b
        # ⊙ ТОЛСТОМУ ПОТРЕБИТЕЛЮ — ИНТЕГРАЛ, как и у измеренного: углы за тонкие тики складываются.
        self.body.yaw_acc = float(self.body.yaw_acc) + self.body.yaw
        self.body.ego_dx = (_focal_px(depth_law or getattr(self, "_depth_law", None),
                                  np.shape(frame)[1]) * math.tan(self.body.yaw_acc)
                        if abs(self.body.yaw_acc) < 1.2 else 0.0)
        if frame_wide is not None:
            self._frame_wide = frame_wide
        if wide_law is not None:
            self._wide_law = wide_law
        if depth_law is not None:                            # the source's sensor contract
            self._depth_law = depth_law
            from adapters.phase_visual import set_optics
            set_optics(fov_deg=depth_law.get("fov_deg"), eye_h=depth_law.get("eye_h"),
                       baseline=depth_law.get("baseline"),
                       horizon_frac=depth_law.get("horizon_frac"))
        # ⇒ дальность у субстрата ровно одна — заработанная парой (`_earn_depth_step`), и если пары
        return _dt_b, lk, rel

    def feed_frame(self, frame, frame_right=None, depth_law=None, dt: float = 0.18,
                   parvo: bool = False, frame_wide=None, wide_law=None) -> dict:
        # ⊗ `semantic` и `nav` СНЯТЫ: их читал `_world_step`, которого больше нет. Учитель
        #   меток и подсказка навигатора — вход ЭТАЖА, а не сетчатки; вернутся туда,
        #   где их спрашивают, а не будут ездить мимо всех как мёртвый параметр.
        """One stream tick — perceive a frame (saccade + recognise + loop), then judge it against the
        TEMPORAL prediction. The cross-frame followed_by lives HERE, not in feed_image: предсказали
        следующий фокус → увидели → ошибка. A focus the wave didn't expect (cut, cyclist) spikes
        prediction error and an NE jolt, so the loud new thing steals focus. Returns the per-frame
        trace {scene, focus, prediction_error}.

        ⭐⭐⭐⭐⭐ ТОЛСТЫЙ ЛИ ТИК, РЕШАЕТ САМ ТРАКТ, И РЕШАЕТ ДОСТАТОЧНОСТЬЮ (08-26). Прежде это было
        РАСПИСАНИЕ у зовущего (`thin=(i % 3 != 0)`) — рукодельный ритм, который дом запрещает
        держать снаружи органа. Честная форма уже была записана в `Scene.carry`: «сцена сама
        скажет, когда её пора мерить, а не когда наступил третий тик по счёту». Мерить стои́т,
        когда ПЕРЕНОС состарился на СВОЮ ЖЕ ШИРИНУ — проехав её, я вижу другую сцену.
        ⊙ Между измерениями идёт тонкий ход: сцена ПРОДОЛЖАЕТСЯ (`carry`), взгляд выбирается,
        надвигание читается — то, чем живёт руль.

        parvo=True — the same full perception running on a WORKER thread BESIDE the thin ticks (the
        magno/parvo split is parallel in a brain too). The magno channel belongs to thin: no looming,
        no gaze write (the tracker consumes a SNAPSHOT of the thin-owned gaze), no live-depth blanking
        — the parvo tick computes and then PUBLISHES held state (field, tracker, concepts, windows) by
        plain assignment."""
        _dt_b, lk, rel = self._intake_frame_step(
            depth_law, dt, frame, frame_wide, parvo, wide_law)
        looming = self._motion_field_step(depth_law, lk, parvo, rel)
        # ⭐⭐⭐⭐⭐ ГЛАЗ САККАДИРУЕТ ДО ИЗМЕРЕНИЯ, А НЕ ПОСЛЕ НЕГО. Прежде выбор взгляда стоял в
        # `_track_object`, то есть НА 87% ПУТИ ТИКА (мерено `stage_clock`), а все тяжёлые ступени
        # читали позу через `self._pose()` — ПРОШЛУЮ. Причинно это и невозможно: выбрать, куда
        # смотреть, ПО ИЗМЕРЕНИЮ, которого ещё не сделал, нельзя. Глаз выбирает по тому, что у него
        # ЕСТЬ, и уже потом мерит там, куда встал.
        # ⊙ И это первая ступень конвейера: лёгкий ход (вход · надвигание · взгляд) стои́т 13 мс
        #   и больше не ждёт тяжёлого — он ПРЕФИКС тика, а не его хвост.
        self._select_gaze(lk)
        # ⊙ ДВЕ ПРИЧИНЫ ИЗМЕРИТЬ, И ОБЕ — В СОБСТВЕННЫХ ЕДИНИЦАХ ОРГАНА:
        #   ① ВЗГЛЯД повернулся больше своей ФОВЕИ — на густой центр упал другой кусок мира;
        #   ② КАРТИНКА поехала больше клетки — мир сменился сам, и продолжать нечего.
        # Ни одного расписания: стои́шь и смотришь в одну точку — мерить незачем, и тракт молчит.
        # ⊗⊗⊗⊗ ТРЕТЬЕЙ ПРИЧИНОЙ СТОЯЛА «ПЕРЕНОС СОСТАРИЛСЯ НА СВОЮ ШИРИНУ» (`Psi.act.age` против
        # `LAM_CARRY`), и она ушла вместе с Ψ. Ушла БЕЗ ЗАМЕНЫ, и это мерено, а не решено на слух:
        # за 120 ездовых тиков возраст переноса дошёл до 1.11 при пороге 1.20 — то есть НИ РАЗУ не
        # заставил измерить. Тонким тик держали ровно ① и ②, и они остались как были.
        # ⊙ А «есть ли что продолжать» спрашивается теперь у СОБСТВЕННОГО ПРОШЛОГО ЗАМЕРА, а не у
        #   живости Ψ: не мерил ещё ни разу — мерить обязан. Не знаю, стояла ли картинка (поле
        #   движения ещё не заговорило), — тоже мерить: «не знаю» не есть «стояло».
        _gz_now = getattr(self, "_gaze", None)
        _gz_at = getattr(self, "_gaze_at_measure", None)
        _turn = (abs(float(_gz_now[0]) - float(_gz_at[0])) + abs(float(_gz_now[1]) - float(_gz_at[1]))
                 if (_gz_now is not None and _gz_at is not None) else float("inf"))
        _fov_frac = math.radians(fovea_deg())
        _mv = getattr(self, "_motion_vxy", None)
        _moved = float("inf") if _mv is None else float(
            np.nanmedian(np.hypot(np.asarray(_mv[0], float), np.asarray(_mv[1], float))))
        thin = bool(_turn < _fov_frac and _moved < 1.0)
        if thin:                                       # взгляд уже выбран выше — рулю есть что читать
            return {"thin": True, "looming": round(float(looming), 2),
                    "n_objects": self._tracker.n_objects}
        self._gaze_at_measure = getattr(self, "_gaze", None)   # ⊙ от него считается поворот
        rel_thick = float(np.clip(float(self.body.dt_acc) / 0.18, 0.25, 8.0))
        # ⊙ И доказательство есть не только чтением: мёртвый вызов шёл как `carry(travel, dt=dt)`, а
        self.body.dt_acc = 0.0
        prev = getattr(self, "_prev_frame", None)
        dx, dy, scale = self._own_motion_step(frame, frame_right, depth_law, rel_thick, _dt_b)
        # ⊙ СВОЯ СКОРОСТЬ — ОТ ТЕЛА (`_v_body`, интеграл продольного ускорения), а не из картинки:
        _law = getattr(self, "_depth_law", None) or {}
        _vb = float(self.body.v) / max(float(_law["eye_h"]), 1e-6)
        # ⊙окно: `_pace_raw` — темп ДО сглаживания, читают `drive_reference_probe` и
        self.body.pace_raw = self.body.pace = float(
            _vb / max(float(_law["v_design"]), 1e-6))
        self.rt.hear_self_motion(float(np.clip(self.body.pace, 0.05, 1.0)))
        self.body.pub = (int(self.body.pub[0]) + 1,
                         float(dx), float(dy), float(scale))
        self._push_frame(lk, dx, dy, scale)               # accrue the compensated window (RAW inter-frame
        if prev is not None and prev.shape == lk.shape:
            h, w = lk.shape[:2]
            self.rt._spatial.shift(np.array([dx / w, dy / h]))
        self._prev_frame = lk
        # ⊙ ВЕЩЬ ПОТРЕБЛЯЕТ ВЗГЛЯД, А НЕ ВЫБИРАЕТ ЕГО. Двух писателей позы больше нет: глаз встал
        #   в начале тика, здесь читается его поза — и на ветке `parvo` это было верно и раньше.
        object_id, object_new = self._track_object(lk, self._gaze_frac(np.shape(frame)[:2]))
        if object_new and object_id is not None and object_id > 0:   # a new object (not the first seen)
            self.rt._appraise_and_apply(0.0, novelty=1.0)
        expected, expected_conf = (self.rt.vision_concepts.next_after(self._prev_parvo)
                                   if self._prev_parvo else (None, 0.0))   # what I expect to see next
        scene, res = self._recognise_step(frame, frame_right, frame_wide, expected, expected_conf)
        focus = self._focus(res.get("fixations", []), expected)   # MAGNO — loudest wave (recognition + PE boost)
        # PARVO integration window — узнавание накапливается за окно (~200ms), осознание устойчиво и
        self._window.append(focus)
        self._window = self._window[-self.parvo_window:]
        voted = [w for w in self._window if w]
        parvo = max(set(voted), key=voted.count) if voted else None
        # MAGNO startle — the fast focus diverged from the slow parvo awareness («вижу новое, ещё не
        magno_startle = 1.0 if (focus and parvo and focus != parvo) else 0.0
        if self._prev_parvo and parvo and self._prev_parvo != parvo:
            self.rt.vision_concepts.learn_transition(self._prev_parvo, parvo)
        prediction_error = 0.0
        if expected and parvo and parvo != expected:
            prediction_error = float(expected_conf)
            try:
                self.rt._appraise_and_apply(min(1.0, float(expected_conf)))
            except Exception:
                swallowed()
        self._prev_parvo = parvo or self._prev_parvo
        if depth_law is not None:                    # a driven POV declares its sensor contract — I am moving
            _resid = max(float(prediction_error),
                         min(1.0, float(looming) / max(1e-6, float(self.looming_threshold))))
            self.rt._relay_attend("visual", _resid)
        predicted_next, predicted_conf = (
            self.rt.vision_concepts.next_after(parvo) if parvo else (None, 0.0))
        self.rt._relay_expected_visual = float(predicted_conf or 0.0)   # top-down: is the next view confidently expected?
        return {"scene": scene, "focus": focus, "parvo": parvo,
                "field_err": getattr(self, "_field_err", None),
                "spatial": res.get("spatial", []),   # «что где» — objects' layout, read from the grid field
                "magno_startle": magno_startle, "prediction_error": prediction_error,
                "looming": round(float(looming), 2),
                "object_id": object_id, "object_new": bool(object_new),
                "n_objects": self._tracker.n_objects,
                "predicted_next": predicted_next,
                "predicted_conf": round(float(predicted_conf), 3),
                # the two «учитель отмирает» maturation curves (weight to S1) — the field's semantic
                "sem_teacher_w": float(getattr(self, "_sem_teacher_w", 1.0)),
                "shape_teacher_w": float(getattr(self, "_shape_teacher_w", 1.0)),
                "motion_coherence": self._coherence_summary(),   # MT согласованность движения — есть ли форма
                "fixations": res.get("fixations", [])}

    def _coherence_summary(self) -> dict:
        """Compact trace read of the motion-coherence layer: is a motion-defined figure present (a
        shape that moves TOGETHER where energy sees only flicker), and its area fraction. The full
        map is served for preview via `coherence_preview()`; the trace carries only this summary."""
        coh = getattr(self, "_coherence_map", None)
        if coh is None:
            return {"present": False}
        movers = _mask_components(coh, thr_k=0.5)
        frac = float(sum(int(m.sum()) for m in movers) / coh.size) if movers else 0.0
        return {"present": bool(movers) and frac > 0.02, "figure_frac": round(frac, 3)}

    def coherence_preview(self):
        """The motion-coherence layer as a uint8 map (drive preview / reading input) — bright where
        motion is spatially AGREED (a motion-defined form), dark on incoherent flicker. None until
        a window exists."""
        coh = getattr(self, "_coherence_map", None)
        if coh is None:
            return None
        return (np.clip(coh, 0.0, 1.0) * 255).astype(np.uint8)


    def feed(self, frames: Iterable) -> list:
        """Run the whole stream; returns the per-frame trace (focus, prediction_error). The
        substrate LIVES the video — узнаёт знакомое, прогноз сходится на предсказуемом, рвётся и
        смещает фокус на неожиданном. The trace is what a demo plots (PE + focus over time)."""
        return [{"t": i, **self.feed_frame(fr)} for i, fr in enumerate(frames)]
