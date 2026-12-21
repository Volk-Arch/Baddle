"""Каузальная улитка и запаздывающая волна. Границы пакетов не являются событиями."""
from __future__ import annotations

import numpy as np
from scipy.signal import sosfilt

from hearing.cochlea import CHANNELS, FRAME_S, PICKUP_HZ, SR, _erb_centre_freqs
from hearing.ear import KNEE
from house.device import torch_device
from house.laws import cancellation_gain
from memory.core import GRAIN_S, TAU_S


class Cochlea:
    """Причинные комплексные волны по возрастанию частоты, до свёртки во времени."""

    def __init__(self, sr=SR):
        self.sr = int(sr)
        if self.sr * FRAME_S < 1:
            raise ValueError("Частота ниже частоты кадров улитки")
        # Комплексный гамматон четвёртого порядка. Два каскада по два полюса.
        f = _erb_centre_freqs(80., 8000., CHANNELS)
        f = f[f < self.sr / 2]
        if not f.size:
            raise ValueError("Нет доступных полос улитки")
        self.hz = f
        width = 1.019 * 24.7 * (1 + 0.00437 * f)
        p = np.exp(2*np.pi * (1j*f - width) / self.sr)
        self.filters = [np.tile([(1-abs(q))**2, 0, 0, 1, -2*q, q*q], (2, 1)) for q in p]
        self.state = np.zeros((len(f), 2, 2), dtype=complex)

    def bands(self, pcm, pickup=None, offset=0):
        """Волна на каждой полосе. На медленных контактах снимаем комплексную
        огибающую в системе самой несущей, по всем отсчётам без пропусков."""
        x = np.asarray(pcm, dtype=float).reshape(-1)
        if pickup is not None:
            edges = np.rint((offset + np.arange(len(pickup)+1)) * self.sr / PICKUP_HZ).astype(int)
            phase = -2j*np.pi * (edges[0] + np.arange(len(x))) / self.sr
            edges -= edges[0]
            edges = edges.clip(0, len(x))
            edges[-1] = len(x)
        for i, filt in enumerate(self.filters):
            if x.size:
                y, self.state[i] = sosfilt(filt, x, zi=self.state[i])
                if pickup is not None:
                    demod = y * np.exp(self.hz[i]*phase)
                    integrals = np.cumsum(np.r_[0j, demod])
                    pickup[:, i] = np.diff(integrals[edges]) / np.maximum(1, np.diff(edges))
                yield y
            else:
                yield np.empty(0, complex)


class SoundStream:
    """Одно ухо на источник. Частота входа неизменна до конца потока."""

    def __init__(self, bc, sr=SR):
        torch, dev = torch_device()
        self.core = bc
        self.cochlea = Cochlea(sr)
        self.sr, f = self.cochlea.sr, self.cochlea.hz
        self.lag = np.zeros((len(f), round(self.sr * GRAIN_S)), dtype=complex)
        self.modes = np.pi * np.arange(1, len(f)+1)
        self.pending = np.empty(0)
        self.frames = 0
        self.level = self.energy = 0.0
        self.previous = np.zeros(len(f))
        self.projection = torch.as_tensor(bc.prepare(len(f)), device=dev)
        length = bc._lat.delays[-1]
        self.history = [torch.zeros_like(bc.H)] * length
        self.trace = torch.zeros_like(bc.H)
        self.tail = np.empty(0)
        self.peak = self.quiet = 0
        self.voice = []
        self.chord = 0

    def interfere(self, j):
        """К полю приходит ток предыдущего такта, включая пути через развилки."""
        past = self.core._lat.arrive(self.history)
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
        # Координата отсчёта внутри кадра. Квадратура различает атаку и спад
        # даже при одинаковой экспозиции. Границы пакетов на неё не влияют.
        width = np.diff(edges)
        pos = np.arange(edges[-1]) - np.repeat(edges[:-1], width)
        offset_s = ((pos + .5) / np.repeat(width, width) - .5) * FRAME_S
        moment = np.sin(self.core._lat.omega * offset_s)
        env = np.empty((len(width), len(self.cochlea.hz)))
        turn = np.empty_like(env)
        coherence = np.empty_like(env)
        for i, y in enumerate(self.cochlea.bands(x[:edges[-1]])):
            amplitude = np.abs(y)
            env[:, i] = np.add.reduceat(amplitude, edges[:-1]) / width
            turn[:, i] = np.add.reduceat(amplitude * moment, edges[:-1]) / width
            # Насколько волна согласна со своей копией зерно назад при любом общем сдвиге фазы.
            delayed = np.concatenate((self.lag[i], y))
            self.lag[i] = delayed[len(y):]
            past = delayed[:len(y)]
            cross = np.add.reduceat(y * past.conj(), edges[:-1])
            power = np.add.reduceat(np.abs(y)**2 + np.abs(past)**2, edges[:-1])
            coherence[:, i] = cancellation_gain(2*np.abs(cross), power)
        # Согласованность общая для всех высот. В квадратуре каждая полоса
        # возвращает собственное движение огибающей до сложения на кристалле.
        shared = (env[:, :, None] * np.cos(coherence[:, :, None] * self.modes)).mean(1)
        modes = (shared + 1j * turn) * np.sqrt(2 / self.core.n)
        root = np.sqrt(env)
        delta = np.diff(root, axis=0, prepend=self.previous[None])
        self.previous = root[-1].copy()
        drive, echo = (torch.as_tensor(x, dtype=self.trace.dtype, device=self.trace.device) @ self.projection.T
                       for x in (delta, modes))
        keep = float(np.exp(-FRAME_S / TAU_S))
        for j, returned, power in zip(drive.unbind(), echo.unbind(), (delta**2).sum(1)):
            self.energy += power
            self.level = keep * self.level + (1-keep) * power
            self.trace = keep * self.trace + self.interfere(j) + returned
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
