"""MarketPhaseAdapter — a price/return window → a spectral phase fingerprint.

Cochlear-style (mirrors adapters/phase_cochlear.py). Where the cochlear adapter
runs a gammatone filter bank over audio and maps each band's ENERGY to a phase
via log → z-score → tanh → [0, 2π), this adapter does the same to the FFT of the
RETURN series: bin the power spectrum into N log-spaced frequency bands and encode
each band's log-energy as a phase. The output is a SPECTRAL FINGERPRINT — «which
timescales carry this window's energy»:

  • trend / drift   → energy in the DC / low band   (slow component)
  • cycle / range   → energy in the mid bands       (an oscillation timescale)
  • choppy / vol    → energy in the high bands       (fast component)
  • random walk     → no recurring shape             (a fresh fingerprint each window)

This adapter is the ONLY new code for the «substrate as predictor» direction — the
missing input modality. Regime recall, regime-shift anomaly and the honest
noise-detection all EMERGE from the substrate's existing resonance machinery
(`phase_proximity` / `circular_similarity`, input surprise, `locus_coeruleus`),
exactly as text / audio do. It is a regime / anomaly RESONATOR + associative
memory, NOT a price forecaster (baddle-position-paper.md §7): on an efficient
(random-walk) series each window yields a fresh, non-recurring fingerprint, so no
stable regime memory forms — it flags irreducibility rather than hallucinating a signal.

NB on direction: the energy reduction (like the cochlea) is sign-blind — an
up-trend and a down-trend share a DC-loud fingerprint. `encode_complex` keeps the
per-band phase (the DC-band phase carries drift sign) for callers that need it.
"""
from __future__ import annotations

import numpy as np


def _band_edges(n_bins: int, n_bands: int) -> np.ndarray:
    """Monotonic log-spaced bin-index edges over [0, n_bins]; band 0 holds DC.

    Returns an array of edges (length ≤ n_bands+1 after de-duplication for short
    windows). Geometric spacing puts fine resolution on the slow timescales (where
    trend / cycle structure lives) and lumps the fast tail — the cochlear ERB idea.
    """
    edges = np.geomspace(1, max(n_bins, 2), n_bands).astype(int)
    edges = np.unique(np.concatenate([[0], edges, [n_bins]]))
    return edges


class MarketPhaseAdapter:
    """Return-series window → (n_bands,) spectral phase fingerprint ∈ [0, π]
    (energy is one-sided → the half-circle; see `encode`).

    Deterministic; no learned params. `encode` returns phases (cochlear parity);
    `encode_complex` returns band-amplitude · e^{i·band_phase} for envelope-weighted
    similarity (a quiet band shouldn't dominate distance).
    """

    def __init__(self, n_bands: int = 10, seg_len: int = 64):
        self.n_bands = int(n_bands)
        self.seg_len = int(seg_len)

    def _band_power(self, prices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (band_density, band_phase) over log-spaced FFT bands.

        Welch-style estimate: average the periodogram over overlapping segments so a
        single noisy realisation doesn't masquerade as a strong dominant-band regime.
        A real regime reads as a STABLE spectral shape (recurs window-to-window); a
        random walk still yields a fresh, non-recurring fingerprint each window — it
        forms no stable memory (scripts/market_probe.py M4). Segments are rectangular
        (NOT Hann-windowed)
        so the DC bin survives — DC = the segment's net drift, the TREND signal a Hann
        taper would erase.

        band_density[k] = RMS power per bin = sqrt(mean |X|² over the band) — DENSITY,
        not total, so a flat spectrum reads flat across bands of unequal width.
        band_phase[k] = angle of the band's averaged complex spectrum. Array length =
        actual band count (no trailing empty band). Degenerate input → empty.
        """
        p = np.asarray(prices, dtype=float).reshape(-1)
        if p.size < 8 or np.any(~np.isfinite(p)):
            return np.zeros(0), np.zeros(0)
        r = np.diff(np.log(np.clip(p, 1e-12, None)))   # log-returns; X[0] (DC) = drift
        n = r.size
        L = min(self.seg_len, n)
        hop = max(L // 2, 1)
        starts = list(range(0, n - L + 1, hop)) or [0]
        psd = np.zeros(L // 2 + 1)             # averaged power spectrum
        csum = np.zeros(L // 2 + 1, dtype=complex)  # averaged complex (for band phase)
        for s in starts:
            X = np.fft.rfft(r[s:s + L])
            psd += np.abs(X) ** 2
            csum += X
        psd /= len(starts)
        csum /= len(starts)
        edges = _band_edges(psd.size, self.n_bands)
        nb = edges.size - 1
        amp = np.zeros(nb)
        pha = np.zeros(nb)
        for k in range(nb):
            lo, hi = int(edges[k]), int(edges[k + 1])
            if hi <= lo:
                continue
            amp[k] = float(np.sqrt(np.mean(psd[lo:hi])))           # density (per bin)
            pha[k] = float(np.angle(np.sum(csum[lo:hi])))
        return amp, pha

    def encode(self, prices: "np.ndarray | list[float]") -> np.ndarray:
        """(n_bands,) phases ∈ [0, π]. Cochlear parity: per-band ENERGY → log
        compression → signal-internal z-score → tanh → phase. Energy is one-sided,
        so we map to the HALF-circle: a loud band → π, a quiet band → 0, an average
        band → π/2. A flat (white-noise) spectrum → every band average → all phases
        ≈ π/2 (the «no structure» fingerprint). The half-circle also avoids the
        loud≡quiet wrap at 0≡2π that a full-circle map would collapse onto one phase.
        """
        amp, _ = self._band_power(prices)
        mask = amp > 1e-12
        if int(mask.sum()) < 2:
            return np.full(amp.size, np.pi / 2.0)  # nothing to contrast → all mid
        log_e = np.log(amp[mask])              # cochlear-style log compression
        mu, sigma = float(log_e.mean()), float(log_e.std())
        out = np.full(amp.size, np.pi / 2.0)   # empty bands stay neutral (no standout,
        if sigma < 1e-9:                       #   never poison the z-score)
            return out
        z = (log_e - mu) / sigma               # which bands are loud RELATIVE to self
        out[mask] = (np.tanh(z) + 1.0) * (np.pi / 2.0)
        return out

    def encode_complex(self, prices: "np.ndarray | list[float]") -> np.ndarray:
        """(n_bands,) complex — band amplitude · e^{i·band_phase}. Magnitude = the
        band's spectral presence; angle = its dominant phase (DC band's angle ≈ 0
        for an up-drift, ≈ π for a down-drift)."""
        amp, pha = self._band_power(prices)
        return amp * np.exp(1j * pha)
