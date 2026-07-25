"""Saccades — active foveation. The eye does NOT encode the whole frame: a small high-res
FOVEA jumps across a PRIORITY MAP, and the sequence of fixations IS the scene.

Why (probed on real video, catdogs.mp4): a single full-frame envelope drowns the object in
background (cat vs dog ~68%); a foveal crop on the animal resolves it (~97%). But WHERE to look?
- bottom-up saliency (contrast + colour + motion) alone misses the object — the porch edges
  out-shout the animal (vision_pose / saliency probe).
- TOP-DOWN familiarity finds it: the fovea is pulled to whatever RESONATES with a known concept
  (probe _topdown: peak on the animal both frames). Attention is PREDICTIVE, not just reactive.

So the priority map is BOTH: bottom-up saliency + a centre-bias propose candidates (cold-start —
an infant looks at contrast/motion/centre), and top-down recognition re-ranks and HOLDS the
familiar (the «вес к S1» shift as concepts are learned). Inhibition-of-return drives the next
jump, so the fixations are DISTINCT — that sequence is the source of visual co-occurrence (scene
topology, `role_topology`'s star: animal=figure, porch=ground) and of `followed_by` causality —
which a single whole-frame read never had.

Reuse: the foveate callback is the existing vision recognition (feed_image's envelope ⊕ colour),
so saccades add no recogniser — only WHERE the fovea lands. No new engine, just the eye moving.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter


def _luminance(frame: np.ndarray) -> np.ndarray:
    a = np.asarray(frame, dtype=float)
    if a.ndim == 3:
        a = a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114
    return a


def _saturation(frame: np.ndarray) -> np.ndarray:
    a = np.asarray(frame, dtype=float)
    if a.ndim != 3 or a.shape[2] < 3:
        return np.zeros(a.shape[:2])
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return np.sqrt((r - g) ** 2 + (0.5 * (r + g) - b) ** 2)   # |colour opponency|


def _norm(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=float)
    lo, hi = float(m.min()), float(m.max())
    return (m - lo) / (hi - lo) if hi > lo else np.zeros_like(m)


_CENTRE_BIAS: dict = {}                                # soft-Gaussian centre weight per frame shape (frame-independent)


def _centre_bias(H: int, W: int) -> np.ndarray:
    c = _CENTRE_BIAS.get((H, W))
    if c is None:
        yy, xx = np.mgrid[0:H, 0:W]
        c = np.exp(-(((yy - H / 2) / (H * 0.4)) ** 2 + ((xx - W / 2) / (W * 0.4)) ** 2))
        _CENTRE_BIAS[(H, W)] = c
    return c


def priority_map(frame: np.ndarray, prev: "np.ndarray | None" = None, win: int = 9) -> np.ndarray:
    """Bottom-up attention field: local contrast (edges) + colour saturation + motion (if a prev
    frame is given) + a central bias. Each normalised so none dominates by raw scale. This is the
    cold-start map — WHERE the fovea is drawn before anything is recognised."""
    L = _luminance(frame)
    if L.max() > 1.0:
        L = L / 255.0
    contrast = np.sqrt(np.maximum(uniform_filter(L * L, win) - uniform_filter(L, win) ** 2, 0.0))
    colour = uniform_filter(_saturation(frame / 255.0 if np.asarray(frame).max() > 1.0 else frame), win)
    sal = _norm(contrast) + _norm(colour)
    if prev is not None:
        pL = _luminance(prev)
        if pL.shape == L.shape:
            sal = sal + _norm(uniform_filter(np.abs(L - (pL / 255.0 if pL.max() > 1.0 else pL)), win))
    # central bias — the object of interest tends toward the centre of gaze (a soft Gaussian, cached per shape)
    return _norm(sal) * (0.4 + 0.6 * _centre_bias(*L.shape))  # centre-weighted, never fully zero


def saccade(frame: np.ndarray, foveate, n_fixations: int = 3,
            prev: "np.ndarray | None" = None,
            fovea_frac: "tuple[float, float]" = (0.55, 0.40),
            bias: "tuple[float, float, float] | None" = None):
    """Jump the fovea across the priority map; foveate (recognise) each fixation; inhibit-of-return.

    `foveate(crop) -> (concept|None, score)` is the existing vision recognition — saccades only
    choose WHERE it looks. Returns the fixation sequence, each: {pos, concept, score, foveal}.
    Sequence order = scan order, so consecutive recognised concepts are a co-occurrence /
    followed_by pair (scene topology).

    `bias=(x, y, strength)` — the TOP-DOWN re-rank, now explicit (it used to be claimed «implicit»,
    which meant it did not exist): the caller's STANDING expectation of what comes next, aimed at
    where that thing has been seen (SpatialMap.where). It MULTIPLIES the bottom-up field rather than
    replacing it — salience still wins on a loud surprise — and `strength` is the prediction's own
    confidence, so a sure expectation pulls the gaze and a vague one barely tilts it. This is what
    makes the eye SAMPLE its prediction (active inference) instead of only judging it afterwards."""
    a = np.asarray(frame)
    H, W = a.shape[:2]
    fh, fw = max(1, int(H * fovea_frac[0])), max(1, int(W * fovea_frac[1]))
    prio = priority_map(a, prev)
    if bias is not None:
        bx, by, bstr = float(bias[0]), float(bias[1]), max(0.0, float(bias[2]))
        if bstr > 0.0:
            yy, xx = np.mgrid[0:H, 0:W]
            pull = np.exp(-(((yy - by * H) / (H * 0.3)) ** 2 + ((xx - bx * W) / (W * 0.3)) ** 2))
            prio = prio * (1.0 + bstr * pull)
    fixations = []
    for _ in range(max(1, n_fixations)):
        if not np.any(prio > 0):
            break
        py, px = np.unravel_index(int(np.argmax(prio)), prio.shape)
        y = int(np.clip(py - fh // 2, 0, max(0, H - fh)))
        x = int(np.clip(px - fw // 2, 0, max(0, W - fw)))
        crop = a[y:y + fh, x:x + fw]
        try:
            res = foveate(crop)
            concept, score = res[0], res[1]
            feats = res[2] if len(res) > 2 else None      # foveate may return cached features (Gabor dedup)
        except Exception:
            concept, score, feats = None, 0.0, None
        fixations.append({"pos": (int(px), int(py)), "concept": concept,
                          "score": float(score), "foveal": crop, "features": feats})
        # inhibition of return — suppress the foveated region so the next saccade lands elsewhere
        prio[max(0, py - fh // 2):py + fh // 2, max(0, px - fw // 2):px + fw // 2] = 0.0
    return fixations


def reading_scan(read_map, thr_k: float = 0.5, min_row: int = 5):
    """The saccadic READING path over a reading-map (motion-defined letters bright, `_read_coherence`).

    Reading is not object-saccades: the letters don't SEGMENT (they're one motion field, no gaps between
    them — probe 2026-07-13), so there is nothing to inhibit-of-return between. Instead the eye SWEEPS a
    line. Find text ROWS (a Y-projection of the bright text mask → contiguous bands), then within each row
    the fovea steps LEFT→RIGHT by ~the row height (a letter is about as wide as the line is tall). The
    fovea is SIZED to the row, not a fixed frame fraction — so on small text it doesn't swallow a whole
    word (Igor #1: the 30%-fovea was smaller than a world object yet bigger than a letter). Rows top→bottom,
    columns left→right = the reading order. Returns [{x, y, r, row}] fixations (px, r = fovea radius).

    No recogniser here — just WHERE the reading eye lands; the caller foveal-encodes each fixation."""
    m = np.asarray(read_map, dtype=float)
    if m.ndim != 2 or m.size == 0:
        return []
    H, W = m.shape
    text = m > (m.mean() + thr_k * m.std())              # substrate-relative: the letters over their own map
    if not text.any():
        return []
    from scipy.ndimage import gaussian_filter, binary_closing, binary_opening
    text = binary_opening(binary_closing(text, iterations=1), iterations=1)
    rowp = gaussian_filter(text.sum(1).astype(float), 1.5)
    active = rowp > rowp.max() * 0.2
    bands, s = [], None
    for y in range(H):
        if active[y] and s is None:
            s = y
        elif not active[y] and s is not None:
            bands.append((s, y)); s = None
    if s is not None:
        bands.append((s, H))
    bands = [(a, b) for a, b in bands if b - a >= min_row]
    fix = []
    prev_band_end = None
    for ri, (y0, y1) in enumerate(bands):
        rh = y1 - y0
        cy = (y0 + y1) // 2
        # ⊙ the LEADING before this line, in line-heights — a paragraph break shows up here as the
        # same kind of outlier a sentence break is between words. One quantity, three floors.
        lead = 0.0 if prev_band_end is None else (y0 - prev_band_end) / max(1.0, rh)
        prev_band_end = y1
        colp = gaussian_filter(text[y0:y1].sum(0).astype(float), 1.5)
        on = colp > colp.max() * 0.15
        xs = np.where(on)[0]
        if xs.size == 0:
            continue
        # Split the row into COMPONENTS at any gap (a run of «off» columns). A clean page separates letters
        # by small gaps → each glyph is its own component → the eye lands ONE fixation on its CENTRE (whole
        # glyph, as a human fixates), which recognises far better than an off-centre sweep slice (probe: 67%
        # swept → ~100% centred). A WIDE gap (≥0.55·row-height) is a word SPACE (a blank fixation). A wide
        # COMPONENT (a motion-defined blob where letters don't separate) is SWEPT left-to-right as before —
        # motion text genuinely reads coarser than a clean page, one honest mechanism for both.
        r = max(3, rh // 2)
        splits = np.where(np.diff(xs) > max(2, int(rh * 0.12)))[0]
        comps = np.split(xs, splits + 1)
        prev_end = None
        for ci, comp in enumerate(comps):
            if comp.size == 0:
                continue
            c0, c1 = int(comp[0]), int(comp[-1])
            if prev_end is not None and (c0 - prev_end) >= max(4, int(rh * 0.55)):
                fix.append({"x": (prev_end + c0) // 2, "y": int(cy), "r": r, "row": ri, "space": True})
            width = c1 - c0
            _ = lead                                     # (carried on the row via see_page_words)
            if width <= int(rh * 1.4):                   # one glyph → a single centred fixation (whole letter)
                # ⊘ Sizing the crop to the GLYPH's own width instead of the row was tried (07-25) and
                # is WRONG: it reads plausible for proportional type, but the hand's own strokes are
                # not laid out like print, and drawing recall fell to 19% while word reading did not
                # improve. The row-height crop is shared by print and handwriting; that is why it wins.
                fix.append({"x": (c0 + c1) // 2, "y": int(cy), "r": r, "row": ri, "comp": ci,
                            "lead": lead,
                            "gap": (0.0 if prev_end is None else (c0 - prev_end) / max(1.0, rh))})
            else:                                        # merged / motion blob → sweep it letter by letter
                # ⊙ The sweep keeps saying WHICH component it is walking. A printed word is one
                # component (its letter gaps fall under the split), so «which component» IS «which
                # word» — the boundary the reader needs to know where one word ends, and the only
                # place it is still known. Nothing is segmented here that was not already computed.
                x = c0
                first = True
                while x <= c1:
                    fix.append({"x": int(x), "y": int(cy), "r": r, "row": ri, "comp": ci,
                                "lead": lead,
                                "gap": ((0.0 if prev_end is None else (c0 - prev_end) / max(1.0, rh))
                                        if first else 0.0)})
                    first = False
                    x += max(4, int(rh * 0.8))
            prev_end = c1
    return fix
