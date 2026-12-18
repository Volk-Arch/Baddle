"""Каузальная улитка и запаздывающая волна. Границы пакетов не являются событиями."""
from __future__ import annotations

import numpy as np
from scipy.signal import sosfilt

from hearing.cochlea import CHANNELS, FRAME_S, SR, _erb_centre_freqs
from hearing.ear import KNEE
from house.device import torch_device
from memory.core import GRAIN_S, TAU_S


class SoundStream:
    """Одно ухо на источник. Частота входа неизменна до конца потока."""

    def __init__(self, bc, sr=SR):
        torch, dev = torch_device()
        self.core = bc
        self.sr = int(sr)
        if self.sr * FRAME_S < 1:
            raise ValueError("Частота ниже частоты кадров улитки")
        # Комплексный гамматон четвёртого порядка. Два каскада по два полюса.
        f = _erb_centre_freqs(80., 8000., CHANNELS)
        f = f[f < self.sr / 2]
        if not f.size:
            raise ValueError("Нет доступных полос улитки")
        width = 1.019 * 24.7 * (1 + 0.00437 * f)
        p = np.exp(2*np.pi * (1j*f - width) / self.sr)
        self.filters = [np.tile([(1-abs(q))**2, 0, 0, 1, -2*q, q*q], (2, 1)) for q in p]
        self.state = np.zeros((len(f), 2, 2), dtype=complex)
        self.pending = np.empty(0)
        self.frames = 0
        self.level = self.energy = 0.0
        self.previous = np.zeros(len(f))
        self.projection = torch.as_tensor(bc.prepare(len(f)), device=dev)
        self.read, self.write, self.weights, length = bc._lat.delays
        self.history = [torch.zeros_like(bc.H)] * length
        self.trace = torch.zeros_like(bc.H)
        self.tail = np.empty(0)
        self.peak = self.quiet = 0
        self.voice = []
        self.chord = 0

    def interfere(self, j):
        """К полю приходит ток предыдущего такта, включая пути через развилки."""
        torch, _ = torch_device()
        incoming = torch.stack(self.history).flatten().index_select(0, self.read) * self.weights
        past = torch.zeros_like(j).index_add_(0, self.write, incoming)
        self.history = [j + past] + self.history[:-1]
        return j * past.conj()

    def feed(self, pcm):
        """Моно PCM → (след, сила входа) в конце каждого полного зерна мира. Незавершённое остаётся в ухе."""
        torch, _ = torch_device()
        x = np.concatenate((self.pending, np.asarray(pcm, dtype=float).reshape(-1)))
        rate = self.sr * FRAME_S
        offset = round(self.frames * rate)
        edges = np.rint(np.arange(self.frames, self.frames + int(len(x)/rate) + 3) * rate).astype(int) - offset
        edges = edges[edges <= len(x)]
        self.pending = x[edges[-1]:].copy()
        out = []
        if len(edges) < 2:
            return out
        env = np.empty((len(edges)-1, len(self.filters)))
        for i, filt in enumerate(self.filters):
            y, self.state[i] = sosfilt(filt, x[:edges[-1]], zi=self.state[i])
            env[:, i] = np.add.reduceat(np.abs(y), edges[:-1]) / np.diff(edges)
        # Возбуждает изменение сжатой огибающей. Покой постоянного фона не даёт тока.
        root = np.sqrt(env)
        delta = np.diff(root, axis=0, prepend=self.previous[None])
        self.previous = root[-1].copy()
        drive = torch.as_tensor(delta, dtype=self.trace.dtype, device=self.trace.device) @ self.projection.T
        keep = float(np.exp(-FRAME_S / TAU_S))
        for j, power in zip(drive.unbind(), (delta**2).sum(1)):
            self.energy += power
            self.level = keep * self.level + (1-keep) * power
            self.trace = keep * self.trace + self.interfere(j)
            self.frames += 1
            if self.frames % round(GRAIN_S / FRAME_S) == 0:
                mean = self.energy / round(GRAIN_S / FRAME_S)
                out.append((self.trace, float(mean / (mean + self.level + 1e-20))))
                self.energy = 0.0
        return out

    def listen(self, pcm, final=False):
        """Вход поля и следы для MC. Границы записи никогда не сбрасывают поле."""
        from hearing.cortex import SPEC_FRAMES, HOP_LEN
        x = np.concatenate((self.tail, np.asarray(pcm, dtype=float).reshape(-1)))
        # Заканчиваем полное зерно. Только конец источника разрешает дописать тишину.
        start = self.frames // round(GRAIN_S / FRAME_S)
        period = self.sr * GRAIN_S
        edges = np.rint(np.arange(start, start + int(len(x)/period) + 3) * period).astype(int)
        edges -= edges[0]
        n = np.searchsorted(edges, len(x), side="right") - 1
        if final and edges[n] < len(x):
            n += 1
            x = np.pad(x, (0, edges[n] - len(x)))
        self.tail = x[edges[n]:].copy()
        previous = self.trace
        grains = self.feed(x[:edges[n]])
        marks = []

        def seal(at):
            if self.voice:
                wav = np.concatenate(self.voice)
                if self.sr != SR:
                    wav = np.interp(np.arange(0, len(wav), self.sr/SR), np.arange(len(wav)), wav)
                marks.append((at, self.chord, wav))
                self.voice, self.chord = [], 0

        decay = float(np.exp(-GRAIN_S / TAU_S))
        for i, (wave, _) in enumerate(grains, 1):
            block = x[edges[i-1]:edges[i]]
            rms = float(np.sqrt(np.mean(block**2)))
            self.peak = max(rms, self.peak * decay)
            self.quiet = self.quiet + 1 if rms <= KNEE * self.peak else 0
            if self.quiet < round(.09 / GRAIN_S) and (self.voice or not self.quiet):
                self.voice.append(block.copy())
                self.chord = self.chord + wave - decay * previous
            previous = wave
            # Только ёмкость обратной кохлеи ограничивает длину одного отпечатка.
            if self.quiet >= round(.09 / GRAIN_S) or len(self.voice) >= int(SPEC_FRAMES * HOP_LEN / (SR*GRAIN_S)):
                seal(i)
            if self.quiet == round(.45 / GRAIN_S):
                marks.append((i, None, None))
        if final:
            seal(n)
            marks.append((n, None, None))
        return grains, marks
