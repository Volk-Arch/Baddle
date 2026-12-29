"""Каузальная улитка и запаздывающая волна. Границы пакетов не являются событиями."""
from __future__ import annotations

import numpy as np
from scipy.signal import sosfilt

from hearing.cochlea import CHANNELS, FRAME_S, PICKUP_HZ, SR, _erb_centre_freqs
from hearing.ear import KNEE
from house.device import torch_device
from house.laws import cancellation_gain
from memory.core import GRAIN_S, TAU_S, grain_of, grain_weights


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


def _interaural(mid, side):
    """Чётная и нечётная части когерентности двух улиток при одной мощности.

    M = (L+R)/2, S = (L−R)/2. При обмене ушами 2 S conj(M) меняет знак.
    Действительная часть измеряет разность мощностей, мнимая — фазовый сдвиг.
    Квадраты модулей чётной и нечётной частей дают в сумме RMS².
    """
    rms = np.hypot(np.abs(mid), np.abs(side))
    # Комплексное деление NumPy может вычислить 1/rms первым и переполниться
    # на субнормальном хвосте фильтра. У каждой вещественной дроби модуль ≤ 2.
    q = np.zeros_like(side)
    np.divide(2*side.real, rms, out=q.real, where=rms > 0)
    np.divide(2*side.imag, rms, out=q.imag, where=rms > 0)
    return rms, rms - (q * side.conj()).real, q * mid.conj()


def _delayed(y, lag):
    delayed = np.concatenate((lag, y))
    lag[:] = delayed[len(y):]
    past = delayed[:len(y)]
    return y * past.conj(), np.abs(y)**2 + np.abs(past)**2


class SoundStream:
    """Один акустический поток, моно или пара L/R с общими часами."""

    def __init__(self, bc, sr=SR):
        torch, dev = torch_device()
        self.core = bc
        self.cochlea = Cochlea(sr)
        self.sr, f = self.cochlea.sr, self.cochlea.hz
        self.lag = np.zeros((len(f), round(self.sr * GRAIN_S)), dtype=complex)
        self.side = None
        self.modes = np.pi * np.arange(1, len(f)+1)
        self.pending = np.empty((0, 2))
        self.frames = 0
        self.level = self.energy = 0.0
        self.previous = np.zeros(len(f))
        self.projection = torch.as_tensor(bc.prepare(len(f)), device=dev)
        length = bc._lat.delays[-1]
        self.history = [torch.zeros_like(bc.H)] * length
        self.trace = torch.zeros_like(bc.H)
        self.last_grain = self.trace
        self._fresh = 0.
        self.exposure_power = 0.
        self.tail = np.empty((0, 2))
        self.peak = self.quiet = 0
        self.voice = []
        self.chord = 0

    def interfere(self, j):
        """К полю приходит ток предыдущего такта, включая пути через развилки."""
        past = self.core._lat.arrive(self.history)
        self.history = [j + past] + self.history[:-1]
        return j * past.conj()

    def _samples(self, pcm):
        x = np.asarray(pcm, dtype=float)
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2 or x.shape[1] not in (1, 2):
            raise ValueError("Ожидается моно PCM или пары (отсчёт, L/R)")
        if x.shape[1] == 2 and self.side is None:
            self.side = Cochlea(self.sr)
            self.side_lag = np.zeros_like(self.lag)
        return np.broadcast_to(x, (len(x), 2))

    def feed(self, pcm):
        """PCM → (след, сила входа) в конце каждого полного зерна мира. Незавершённое остаётся в ухе."""
        return self._advance(self._samples(pcm))[0]

    def _contact(self, power):
        # Единичная шкала входа не даёт нормировке растянуть слабый
        # звук до полного хода. В кристалл входит амплитуда.
        return self.trace, float(np.sqrt(power / (1 + power + self.level)))

    def _advance(self, pcm, window=None, currents=None):
        torch, _ = torch_device()
        x = np.concatenate((self.pending, pcm))
        rate = self.sr * FRAME_S
        offset = round(self.frames * rate)
        edges = np.rint(np.arange(self.frames, self.frames + int(len(x)/rate) + 3) * rate).astype(int) - offset
        edges = edges[edges <= len(x)]
        self.pending = x[edges[-1]:].copy()
        out, exposed = [], []
        if len(edges) < 2:
            return out, exposed
        # Координата отсчёта внутри кадра. Квадратура различает атаку и спад
        # даже при одинаковой экспозиции. Границы пакетов на неё не влияют.
        width = np.diff(edges)
        pos = np.arange(edges[-1]) - np.repeat(edges[:-1], width)
        offset_s = ((pos + .5) / np.repeat(width, width) - .5) * FRAME_S
        moment = np.sin(self.core._lat.omega * offset_s)
        env = np.empty((len(width), len(self.cochlea.hz)))
        turn = np.empty_like(env)
        coherence = np.empty_like(env)
        # Линейные фильтры позволяют разложить давление на сумму и разность
        # до улитки. Нелинейность появляется только при встрече двух волн.
        left, right = x[:edges[-1]].T
        side = self.side.bands((left - right)/2) if self.side is not None else None
        common = env if side is None else np.empty_like(env)
        if side is not None:
            odd = np.empty_like(env, dtype=complex)
        for i, y in enumerate(self.cochlea.bands((left + right)/2)):
            product, energy = _delayed(y, self.lag[i])
            if side is None:
                amplitude = np.abs(y)
            else:
                s = next(side)
                extra, carried = _delayed(s, self.side_lag[i])
                product += extra
                energy += carried
                amplitude, even, difference = _interaural(y, s)
                common[:, i] = np.add.reduceat(even, edges[:-1]) / width
                odd[:, i] = np.add.reduceat(difference, edges[:-1]) / width
            env[:, i] = np.add.reduceat(amplitude, edges[:-1]) / width
            turn[:, i] = np.add.reduceat(amplitude * moment, edges[:-1]) / width
            # Насколько волна согласна со своей копией зерно назад при любом общем сдвиге фазы.
            cross = np.add.reduceat(product, edges[:-1])
            power = np.add.reduceat(energy, edges[:-1])
            coherence[:, i] = cancellation_gain(2*np.abs(cross), power)
        # Согласованность общая для всех высот. В квадратуре каждая полоса
        # возвращает собственное движение огибающей до сложения на кристалле.
        shared = (common[:, :, None] * np.cos(coherence[:, :, None] * self.modes)).mean(1)
        modes = (shared + 1j * turn) * np.sqrt(2 / self.core.n)
        root = np.sqrt(env)
        delta = np.diff(root, axis=0, prepend=self.previous[None])
        self.previous = root[-1].copy()
        drive, echo = (torch.as_tensor(x, dtype=self.trace.dtype, device=self.trace.device) @ self.projection.T
                       for x in (delta, modes))
        if side is not None:
            # Встречная мода той же частотной проводки. Один контакт и один бюджет мощности.
            current = torch.as_tensor(odd * np.sqrt(2 / self.core.n), dtype=echo.dtype, device=echo.device)
            echo = echo + current @ self.projection.mH
        keep = float(np.exp(-FRAME_S / TAU_S))
        # Производная огибающей возбуждает волну, но не измеряет её уровень.
        # У тона A·cos(ωt) в своей полосе огибающая A/2, мощность A²/2.
        # Складываем мощности полос до адаптации контакта, в единицах PCM.
        powers = 2 * (env**2).sum(1)
        # Улитка работает по часам PCM даже при редких кадрах. Контакт тела
        # интегрирует мощность на общей с кожей сетке. R — состояние, поэтому
        # читаем его на правой границе зерна и не суммируем повторно его хвост.
        contacts = {}
        if window is not None:
            for k, w in grain_weights(*window, len(powers)):
                self.exposure_power += float(w @ powers)
                if k < grain_of(window[1]):
                    contacts[int(np.flatnonzero(w)[-1])] = self.exposure_power
                    self.exposure_power = 0.
        for i, (j, returned, power) in enumerate(zip(drive.unbind(), echo.unbind(), powers)):
            self.energy += power
            self.level = keep * self.level + (1-keep) * power
            incoming = self.interfere(j) + returned
            self.trace = keep * self.trace + incoming
            # Тот же ход с нуля от предыдущей границы контакта. Разность
            # больших следов после паузы потеряла бы тихую атаку.
            self._fresh = keep * self._fresh + incoming
            self.frames += 1
            complete = self.frames % round(GRAIN_S / FRAME_S) == 0
            if complete:
                mean = self.energy / round(GRAIN_S / FRAME_S)
                out.append(self._contact(mean))
                self.last_grain = self.trace
                self.energy = 0.0
            if i in contacts:
                exposed.append(self._contact(contacts[i]))
            if i in contacts or (window is None and complete):
                if currents is not None:
                    currents.append(self._fresh)
                self._fresh = 0.
        return out, exposed

    def listen(self, pcm, final=False, *, window=None, currents=None):
        """Вход поля и следы для MC. Границы записи никогда не сбрасывают поле.
        В currents, если передан, пишем приток каждой экспозиции без хвоста R.
        """
        from hearing.cortex import SPEC_FRAMES, HOP_LEN
        carried = len(self.tail)
        x = np.concatenate((self.tail, self._samples(pcm)))
        # Заканчиваем полное зерно. Только конец источника разрешает дописать тишину.
        first = self.frames
        per_grain = round(GRAIN_S / FRAME_S)
        start = first // per_grain
        period = self.sr * GRAIN_S
        edges = np.rint(np.arange(start, start + int(len(x)/period) + 3) * period).astype(int)
        edges -= edges[0]
        n = np.searchsorted(edges, len(x), side="right") - 1
        if final and edges[n] < len(x):
            n += 1
            x = np.pad(x, ((0, edges[n] - len(x)), (0, 0)))
        self.tail = x[edges[n]:].copy()
        # Хвост для отпечатка уже прошёл через фильтры до последнего полного
        # кадра. Досылаем только новый PCM, включая финальное дополнение.
        previous = self.last_grain
        grains, exposed = self._advance(x[carried:], window, currents)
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
            # Для монофонического воспроизведения сохраняем общее давление.
            # Оба канала уже прошли через улитки до этого среза.
            block = x[edges[i-1]:edges[i]].mean(axis=1)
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
        if window is not None:
            # Границы отсчитываются на часах улитки. Округление половины
            # отсчёта PCM не должно отложить отметку на целое зерно.
            t0, t1 = window
            step = (t1 - t0) / max(1, self.frames - first)

            def slot(i):
                time = t0 + (i * per_grain - first % per_grain) * step
                return -grain_of(-time) - grain_of(t0)

            marks = [(slot(i), z, wav) for i, z, wav in marks]
            return exposed, marks
        return grains, marks
