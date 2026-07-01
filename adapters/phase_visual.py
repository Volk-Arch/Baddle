"""RetinalPhaseAdapter — Gabor edge bank → per-orientation phase. The visual cochlea.

Where the cochlea (`phase_cochlear`) tiles SOUND with gammatone filters on the ERB scale,
the retina+V1 tiles an IMAGE with Gabor filters across ORIENTATIONS × spatial frequencies —
the literal V1 receptive field. Each channel = «is there a line at this angle and scale,
and at what phase». The output is a phase vector that feeds the cortical resonator on its
own slot, exactly like the phonemic / semantic / audio paths: one substrate, more channels.

Two scales double as fovea ⊕ periphery: low spatial frequency = periphery (coarse, wide),
high = fovea (fine). One pass, two resolutions — no separate streams (Igor's intuition #1).
A SINGLE frame is near-meaningless; the substrate reads the DIFFERENCE between frames
(motion) as prediction-error surprise through the existing appraisal apparatus (#3/#4).
Faces and other strong patterns are LEARNED attractors (belief_core), not a hard-coded
template menu — the visual phase resonates with «огонь» the way text/audio do.

Validated probe-first before wiring: `scripts/vision_resonance_probe.py` (Gabor→phase
separates orientations + motion→surprise) + `vision_binding_probe.py` (visual→meaning via
cortical STDP). Design: memory project_vision_design_20260628.

API parity with `CochlearPhaseAdapter`:
  encode(image)         → (n_channels,) real phases ∈ [0, 2π)   — the cortical-input form
  encode_complex(image) → (n_channels,) complex (envelope·e^iφ) — for weighted similarity
  flat / empty input → zeros (a silent channel — no top-down signal, no suppression).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.ndimage import zoom
from scipy.signal import fftconvolve

# Orientation × spatial-frequency bank. Low freq = periphery (coarse/wide), high = fovea
# (fine) — one pass, two resolutions. VISUAL_DIM is the cortical channel width (single
# source of truth for cortical_input_width + runtime slot layout), like PHONEMIC_DIM.
N_ORIENTATIONS = 8
SPATIAL_FREQS = (0.10, 0.25)
VISUAL_DIM = N_ORIENTATIONS * len(SPATIAL_FREQS)   # 16


def _gabor(theta: float, freq: float, sigma: float = 3.0, size: int = 21) -> np.ndarray:
    """Complex Gabor kernel — a carrier (cos + i·sin) under a Gaussian envelope. The V1
    simple-cell receptive field; the visual analog of the cochlea's gammatone impulse."""
    half = size // 2
    y, x = np.mgrid[-half:half + 1, -half:half + 1]
    x_t = x * np.cos(theta) + y * np.sin(theta)
    y_t = -x * np.sin(theta) + y * np.cos(theta)
    env = np.exp(-(x_t ** 2 + y_t ** 2) / (2 * sigma ** 2))
    return env * np.exp(1j * 2 * np.pi * freq * x_t)


def _fftconv(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """FFT equivalent of scipy.ndimage.convolve(img, kernel, mode='reflect') — O(N·logN) not O(N·k²),
    ~6× faster for the 21×21 bank. `symmetric` pad matches ndimage's edge-repeating reflect exactly, so
    it is phase-identical to the spatial path (probe-verified Δφ=0, cos-sim=1.0): recognition unchanged,
    pure speed. Gabor is the eye's cost — encode runs ~9×/frame across saccades, each a bank of 16 kernels."""
    half = kernel.shape[0] // 2
    imgp = np.pad(img, half, mode="symmetric")
    return fftconvolve(imgp, kernel, mode="same")[half:-half, half:-half]


class RetinalPhaseAdapter:
    """Gabor edge bank → per-(orientation × frequency) phase. The visual cochlea.

    Build the bank once at construction (kernels are static); encode() is then a handful
    of 2-D convolutions, ~few ms for a small frame. Output convention mirrors the cochlear
    adapter: (n_channels,) envelope-weighted circular-mean phase per channel.
    """

    def __init__(
        self,
        n_orientations: int = N_ORIENTATIONS,
        freqs: tuple[float, ...] = SPATIAL_FREQS,
        kernel_size: int = 21,
    ):
        self.n_orientations = int(n_orientations)
        self.freqs = tuple(freqs)
        self.n_channels = self.n_orientations * len(self.freqs)
        # freq-major, then orientation — so periphery (low f) and fovea (high f) sit in
        # contiguous blocks if a caller ever wants to read one scale.
        self._kernels = [
            _gabor(np.pi * i / self.n_orientations, f, size=kernel_size)
            for f in self.freqs
            for i in range(self.n_orientations)
        ]

    def encode_complex(self, image: Optional[np.ndarray]) -> np.ndarray:
        """(n_channels,) complex — envelope · e^iφ per Gabor channel.

        Magnitude = how strongly that orientation/scale fired over the field; phase = the
        line's position in cycle terms (envelope-weighted circular mean of the Gabor
        response phase). Quiet channels have near-zero magnitude so similarity metrics
        built on this naturally discount them — exactly like the cochlear path."""
        if image is None:
            return np.zeros(self.n_channels, dtype=np.complex128)
        img = np.asarray(image, dtype=np.float64)
        if img.ndim == 3:                       # colour → luminance (V1 edges are achromatic)
            img = img.mean(axis=2)
        if img.ndim != 2 or img.size == 0:
            return np.zeros(self.n_channels, dtype=np.complex128)
        std = float(img.std())
        if std < 1e-9:                          # flat field — nothing to see
            return np.zeros(self.n_channels, dtype=np.complex128)
        img = (img - img.mean()) / std          # z-norm like the cochlear path
        out = np.zeros(self.n_channels, dtype=np.complex128)
        for i, k in enumerate(self._kernels):
            # env·e^{i·φ} ≡ resp  (|z|·e^{i·arg z} = z) — the abs/angle/exp were a costly no-op; the
            # channel value is just the mean complex Gabor response over the field.
            out[i] = (_fftconv(img, k.real) + 1j * _fftconv(img, k.imag)).mean()
        return out

    def encode(self, image: Optional[np.ndarray]) -> np.ndarray:
        """(n_channels,) phases ∈ [0, 2π) — the cortical-input form (CochlearPhaseAdapter
        parity). Per-channel envelope-weighted circular-mean phase, validated to separate
        orientations in vision_resonance_probe. Flat / empty → zeros (a silent channel)."""
        c = self.encode_complex(image)
        if not np.any(np.abs(c) > 1e-9):
            return np.zeros(self.n_channels)
        return np.angle(c) % (2 * np.pi)

    def encode_local(self, image: Optional[np.ndarray], grid: int = 6) -> np.ndarray:
        """(n_channels·grid·grid,) complex — env-weighted phase per PATCH per channel. RETINOTOPIC:
        keeps WHERE each oriented line sits, where encode()/encode_complex() pool the whole field into
        ONE phase per channel (losing position — fine for «is this orientation present», blind to
        configuration). A silhouette's LOCAL phase configuration changes SMOOTHLY under a slow turn, so
        an object's riding attractor follows it frame-to-frame (object tracking). Flat / empty → zeros."""
        n = self.n_channels * grid * grid
        if image is None:
            return np.zeros(n, dtype=np.complex128)
        img = np.asarray(image, dtype=np.float64)
        if img.ndim == 3:
            img = img.mean(axis=2)
        if img.ndim != 2 or img.size == 0:
            return np.zeros(n, dtype=np.complex128)
        std = float(img.std())
        if std < 1e-9:
            return np.zeros(n, dtype=np.complex128)
        img = (img - img.mean()) / std
        h, w = img.shape
        ys = np.linspace(0, h, grid + 1).astype(int)
        xs = np.linspace(0, w, grid + 1).astype(int)
        out = np.zeros(n, dtype=np.complex128)
        for c, k in enumerate(self._kernels):
            resp = _fftconv(img, k.real) + 1j * _fftconv(img, k.imag)   # env·e^{iφ} ≡ resp → per-patch mean
            for i in range(grid):
                for j in range(grid):
                    out[c * grid * grid + i * grid + j] = resp[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].mean()
        return out

    def reconstruct_silhouette(self, feature, out_hw: tuple[int, int] = (64, 64)) -> Optional[np.ndarray]:
        """Inverse of `encode_local` — the substrate's HELD wave image, made viewable («что субстрат
        смутно помнит»). Upsample each channel's patch field (the [Re, Im] vector a belief_core node
        holds) to full res, re-project through the same Gabor, sum the real parts: a blurry SILHOUETTE,
        not a stored photo — memory is phase, recall is reconstruction (#5, probe-validated; the lattice
        mush was a blocky stamp, not the encoding). The bluriness is HONEST — exactly the spatial detail
        the held feature carries, no more (densifying for prettiness would store detail cognition doesn't
        use). `feature` = the [real, imag] concat of encode_local; grid inferred from its length. → uint8
        grayscale (H, W), contrast-stretched; None if the vector doesn't match this bank."""
        feat = np.asarray(feature, dtype=float)
        if feat.size < 2 * self.n_channels:
            return None
        half = feat.size // 2
        c = feat[:half] + 1j * feat[half:]
        grid = int(round((c.size / self.n_channels) ** 0.5))
        if grid < 1 or self.n_channels * grid * grid != c.size:
            return None
        c = c.reshape(self.n_channels, grid, grid)
        h, w = out_hw
        out = np.zeros((h, w))
        for ch, k in enumerate(self._kernels):
            up_r = zoom(c[ch].real, (h / grid, w / grid), order=1)
            up_i = zoom(c[ch].imag, (h / grid, w / grid), order=1)
            out += _fftconv(up_r, k.real) - _fftconv(up_i, k.imag)
        lo, hi = np.percentile(out, 2), np.percentile(out, 98)
        out = np.clip((out - lo) / (hi - lo + 1e-9), 0, 1)
        return (255 * out).astype(np.uint8)
