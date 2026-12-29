"""Слуховая кора Baddle-Zero: обратная кохлея `M_aud` (10D волна H ↔ log-mel спектрограмма ↔ WAV).
Без текста, без фонем, без LLM."""
from __future__ import annotations

import numpy as np
from scipy.signal import istft, stft

from hearing.cochlea import SR
from house.device import torch_device
from house.laws import TWO_PI
from memory.crystal import N_UNITS

N_FFT = 512
HOP_LEN = 220
SPEC_FRAMES = 72
N_AUD = 1024


def wav_to_logspec(wav: np.ndarray, frames: int = SPEC_FRAMES) -> np.ndarray:
    x = np.asarray(wav, dtype=np.float32).reshape(-1)
    if x.size < N_FFT:
        x = np.pad(x, (0, N_FFT - x.size))
    _, _, Zxx = stft(x, fs=SR, nperseg=N_FFT, noverlap=N_FFT - HOP_LEN)
    mag = np.abs(Zxx).astype(np.float32)
    out = np.zeros((mag.shape[0], frames), dtype=np.float32)
    c = min(mag.shape[1], frames)
    out[:, :c] = mag[:, :c]
    return np.log1p(12.0 * out)


def logspec_to_wav(log_spec: np.ndarray, n_iter: int = 32) -> np.ndarray:
    mag = np.maximum(np.expm1(np.clip(log_spec, 0.0, 8.0)) / 12.0, 0.0).astype(np.float32)
    if float(mag.max()) < 1e-6:
        return np.zeros(int(0.25 * SR), dtype=np.float32)
    rng = np.random.default_rng(7)
    S = mag * np.exp(1j * rng.uniform(0.0, TWO_PI, size=mag.shape)).astype(np.complex64)
    for _ in range(n_iter):
        _, x = istft(S, fs=SR, nperseg=N_FFT, noverlap=N_FFT - HOP_LEN)
        _, _, S_est = stft(x, fs=SR, nperseg=N_FFT, noverlap=N_FFT - HOP_LEN)
        T = min(S_est.shape[1], mag.shape[1])
        S = np.zeros_like(S)
        S[:, :T] = mag[:, :T] * np.exp(1j * np.angle(S_est[:, :T]))
    _, x = istft(S, fs=SR, nperseg=N_FFT, noverlap=N_FFT - HOP_LEN)
    return x.astype(np.float32)


class AuditoryCortex:
    """Голографическая обратная кохлея `M_aud` (48 log-mel × 72 кадра) без текста и фонем."""

    def __init__(self, n: int = N_UNITS):
        torch, dev = torch_device()
        self.n = int(n)
        self.F = N_FFT // 2 + 1
        self.M_BANDS = 48
        self.T = SPEC_FRAMES
        self.D = self.M_BANDS * self.T
        self.n_aud = min(N_AUD, self.n)
        step = max(1, self.n // self.n_aud)
        self._aud_idx = torch.arange(0, self.n, step, device=dev)[: self.n_aud]
        self._fb = self._build_mel_bank(self.F, self.M_BANDS, SR)
        self._fb_pinv = np.linalg.pinv(self._fb).astype(np.float32)
        self.M_aud = torch.zeros((self.D, self.n_aud), dtype=torch.complex64, device=dev)
        self._has_aud = False
        self.traces = 0

    @staticmethod
    def _build_mel_bank(n_freq: int, n_mels: int, sr: int) -> np.ndarray:
        f_min, f_max = 60.0, sr / 2.0
        m_min = 2595.0 * np.log10(1.0 + f_min / 700.0)
        m_max = 2595.0 * np.log10(1.0 + f_max / 700.0)
        m_pts = np.linspace(m_min, m_max, n_mels + 2)
        f_pts = 700.0 * (10.0 ** (m_pts / 2595.0) - 1.0)
        freqs = np.linspace(0.0, sr / 2.0, n_freq)
        fb = np.zeros((n_mels, n_freq), dtype=np.float32)
        for i in range(n_mels):
            lo, mid, hi = f_pts[i], f_pts[i + 1], f_pts[i + 2]
            up = (freqs - lo) / max(mid - lo, 1e-6)
            dn = (hi - freqs) / max(hi - mid, 1e-6)
            fb[i] = np.maximum(0.0, np.minimum(up, dn))
            s = float(fb[i].sum())
            if s > 1e-6:
                fb[i] /= s
        return fb

    def _to_wave(self, wave):
        torch, dev = torch_device()
        z = wave.to(dev).to(torch.complex64) if hasattr(wave, "numel") else torch.as_tensor(wave, dtype=torch.complex64, device=dev)
        nrm = torch.linalg.vector_norm(z).clamp_min(1e-9)
        return z * (float(np.sqrt(self.n)) / nrm)

    def imprint(self, wave, wav: np.ndarray) -> None:
        if wav is None or np.asarray(wav).size == 0:
            return
        torch, dev = torch_device()
        spec = wav_to_logspec(wav, self.T)
        mel = (self._fb @ spec).astype(np.float32).reshape(-1)
        z = self._to_wave(wave)[self._aud_idx]
        target = torch.as_tensor(mel, dtype=torch.float32, device=dev)
        err = target - self.M_aud @ z
        self.M_aud.add_(torch.outer(err / torch.vdot(z, z).real.clamp_min(1e-12), z.conj()))
        self._has_aud = True
        self.traces += 1

    def decode_audio(self, wave, n_iter: int = 32) -> tuple[int, np.ndarray]:
        if not self._has_aud or wave is None:
            return SR, np.zeros(int(0.25 * SR), dtype=np.float32)
        torch, _ = torch_device()
        nrm = float(torch.linalg.vector_norm(wave)) if hasattr(wave, "numel") else float(np.linalg.norm(wave))
        if nrm <= 1e-6:
            return SR, np.zeros(int(0.25 * SR), dtype=np.float32)
        z = self._to_wave(wave)[self._aud_idx]
        mel = torch.real(self.M_aud @ z).clamp_min(0.0).reshape(self.M_BANDS, self.T).cpu().numpy()
        spec = np.maximum(self._fb_pinv @ mel, 0.0)
        return SR, logspec_to_wav(spec, n_iter=n_iter)

    def to_dict(self) -> dict:
        return {"n": self.n, "traces": self.traces, "M_aud": self.M_aud.to("cpu", copy=True).numpy() if self._has_aud else None}

    @classmethod
    def from_dict(cls, d: dict) -> "AuditoryCortex":
        inst = cls(n=int(d["n"]))
        inst.traces = int(d["traces"]) if "traces" in d else 0
        arr = d["M_aud"] if "M_aud" in d else None
        if arr is not None:
            torch, dev = torch_device()
            inst.M_aud.copy_(torch.as_tensor(np.asarray(arr), dtype=torch.complex64, device=dev))
            inst._has_aud = True
        return inst
