"""ChromaticPhaseAdapter — the parvocellular COLOUR stream. The «what is it» pathway.

Where RetinalPhaseAdapter is the MAGNO stream (achromatic Gabor edges → motion / pose /
presence, «что движется»), this is the PARVO stream: colour opponency (red-green, blue-yellow)
→ CATEGORY. Real video proved why it's needed (catdogs.mp4: cat-vs-dog by edges 68%, by colour
100%; the substrate startles on the dog 5.4× in colour, ~not at all in edges). The cat/dog
distinction lives in COLOUR — the orientation envelope is blind to it. Two streams, one
substrate (Igor's §1 magno/parvo, §A «цветовая доминанта»).

Colour is naturally a PHASE: hue is CYCLIC (the colour wheel), so the opponent pair maps to a
phasor a+ib → phase = hue, magnitude = saturation — exactly the envelope·e^{iφ} convention of
the cochlear / retinal paths, so it drops onto a cortical slot like every other channel and
binds with meaning via the SAME cross-time STDP (no new engine). Parvo colour is spatially
COARSER than form, so a small grid («which colour where») is the honest resolution, not per-pixel.

API parity with RetinalPhaseAdapter:
  encode(image)         → (CHROMATIC_DIM,) hue phases ∈ [0, 2π)
  encode_complex(image) → (CHROMATIC_DIM,) complex (saturation · e^{i·hue}) per grid cell
  greyscale / empty / no-colour → zeros (a silent channel — no opponent signal, no suppression).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.ndimage import zoom

# Parvo colour is coarse spatially — a small grid is the honest resolution. GRID×GRID cells,
# one opponent phasor each. CHROMATIC_DIM is the cortical slot width (single source of truth),
# like VISUAL_DIM / PHONEMIC_DIM.
GRID = 2
CHROMATIC_DIM = GRID * GRID   # 4


def _opponent(img: np.ndarray) -> "tuple[np.ndarray, np.ndarray]":
    """RGB → the two cone-opponent axes (parvo/koniocellular): a = red−green, b = yellow−blue.
    Saturation falls out as |a+ib|, hue as its angle — the opponent colour wheel, biologically the
    midget/bistratified ganglion outputs (not a full CIELAB transform; the opponency IS the signal)."""
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    a = r - g                       # red (+) ↔ green (−)
    yb = 0.5 * (r + g) - b          # yellow (+) ↔ blue (−)
    return a, yb


class ChromaticPhaseAdapter:
    """Coarse colour-opponency grid → per-cell (saturation · e^{i·hue}). The parvo cochlea."""

    def __init__(self, grid: int = GRID):
        self.grid = int(grid)
        self.n_channels = self.grid * self.grid

    def encode_complex(self, image: Optional[np.ndarray]) -> np.ndarray:
        """(CHROMATIC_DIM,) complex — saturation · e^{i·hue} per grid cell. A grey frame (no colour
        channels, or zero opponency) returns zeros: a silent channel, exactly like a flat retinal /
        cochlear field, so similarity metrics discount it and it exerts no top-down pull."""
        if image is None:
            return np.zeros(self.n_channels, dtype=np.complex128)
        img = np.asarray(image, dtype=np.float64)
        if img.ndim != 3 or img.shape[2] < 3 or img.size == 0:
            return np.zeros(self.n_channels, dtype=np.complex128)   # greyscale → no parvo signal
        if img.max() > 1.0:
            img = img / 255.0
        a, yb = _opponent(img[..., :3])
        gy = np.linspace(0, a.shape[0], self.grid + 1).astype(int)
        gx = np.linspace(0, a.shape[1], self.grid + 1).astype(int)
        out = np.zeros(self.n_channels, dtype=np.complex128)
        k = 0
        for i in range(self.grid):
            for j in range(self.grid):
                ca = a[gy[i]:gy[i + 1], gx[j]:gx[j + 1]].mean()
                cb = yb[gy[i]:gy[i + 1], gx[j]:gx[j + 1]].mean()
                out[k] = ca + 1j * cb          # phase = hue, magnitude = saturation
                k += 1
        return out

    def encode(self, image: Optional[np.ndarray]) -> np.ndarray:
        """(CHROMATIC_DIM,) hue phases ∈ [0, 2π) — the cortical-input form (adapter parity). Grey /
        empty → zeros (a silent channel: no colour means no opponent phase to write)."""
        c = self.encode_complex(image)
        if not np.any(np.abs(c) > 1e-9):
            return np.zeros(self.n_channels)
        return np.angle(c) % (2 * np.pi)

    def reconstruct_rgb(self, chroma, lightness, gain: float = 2.5) -> "Optional[np.ndarray]":
        """Colour the magno silhouette with the HELD opponent chroma — wave COLOUR recall (the LAB pair
        completed: the magno `reconstruct_silhouette` gives L, this adds a/b). `chroma` = the (grid²,)
        complex opponent feature (a + i·b per cell) the substrate holds for the object; `lightness` =
        the (H, W) uint8 magno silhouette. Upsamples the coarse opponent grid and inverts the opponency
        at each pixel given its L (a = r−g, b = ½(r+g)−bl) → RGB. So «рыжая кошка» recalls its colour
        from the WAVE, not from a stored thumbnail (#5 — recall is reconstruction, not a photo, for
        colour too; colour memory is honestly COARSE — a few opponent cells, not per-pixel). → (H,W,3)
        uint8, or None if the feature/lightness don't match."""
        c = np.asarray(chroma)
        g = int(round(c.size ** 0.5)) if c.size else 0
        if c.size == 0 or g * g != c.size:
            return None
        L = np.asarray(lightness, dtype=float)
        if L.ndim != 2 or L.size == 0:
            return None
        h, w = L.shape
        Ln = L / 255.0
        a = zoom(np.clip(c.real, -1.0, 1.0).reshape(g, g), (h / g, w / g), order=1) * gain
        b = zoom(np.clip(c.imag, -1.0, 1.0).reshape(g, g), (h / g, w / g), order=1) * gain
        r = Ln + 0.5 * a + b / 3.0
        gr = Ln - 0.5 * a + b / 3.0
        bl = Ln - 2.0 * b / 3.0
        rgb = np.clip(np.stack([r, gr, bl], axis=-1), 0.0, 1.0)
        return (255.0 * rgb).astype(np.uint8)
