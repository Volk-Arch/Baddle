"""Поверхность CrystalBody. Органы знают свои координаты, внутри тела меток нет."""
import heapq
from itertools import count

import numpy as np

from body.acts import BODY_LINKS
from body.vestibular import AXES
from hearing.cochlea import CHANNELS, SR
from hearing.stream import Cochlea
from house.laws import BODY_HZ
from vision.eye import ORIENTS, VIEW_PARTS, cell_dirs, default_eye, view_at


def _faces(xyz):
    """Квадрат в проекции. На каждом луче берём крайний узел тела."""
    sites = {tuple(row): i for i, row in enumerate(xyz)}
    # У среза бывают ступени. Строгое неравенство исключает общие рёбра граней.
    tips = {}
    for z, x, y in xyz:
        if z > max(abs(x), abs(y)):
            tips[x, y] = max(z, tips.get((x, y), 0.))
    axis = np.unique([x for x, y in tips if y == 0])
    while len(axis) and any((x, y) not in tips for x in axis for y in axis):
        axis = axis[1:-1]
    if len(axis)**2 < CHANNELS:
        raise ValueError("Недостаточно места для улитки. Подходит CrystalBody(extent=5).")

    def face(normal, side):
        def site(x, y):
            pos = [x, y]
            pos.insert(normal, side*tips[x, y])
            return sites[tuple(pos)]
        return np.array([[site(x, y) for x in axis] for y in axis])
    return [face(k, side) for side in (-1, 1) for k in range(3)]


def _spiral(face):
    """Соседние полосы идут по соседним лучам от центра наружу."""
    y = x = len(face)//2
    dx, dy = 1, 0
    path = [face[y, x]]
    length = 1
    while len(path) < CHANNELS:
        for _ in range(2):
            for _ in range(min(length, CHANNELS-len(path))):
                x, y = x+dx, y+dy
                path.append(face[y, x])
            dx, dy = -dy, dx
        length += 1
    return np.array(path)


class Anatomy:
    def __init__(self, body, sr=SR):
        self.body, self.cochlea = body, Cochlea(sr)
        ear, eye, skin, voice, motor, gaze = _faces(body.xyz)
        c = len(eye)//2
        retina = default_eye()
        # Расстояние вдоль сетчатки измеряем кольцами, сохраняя увеличение в фовее.
        u, v = cell_dirs((np.arange(retina.rings)+.5)/retina.rings, retina.alpha)
        xy = np.rint(np.stack((v, u))*c).astype(int)+c
        cells, self.pixel = np.unique(xy[0]*len(eye)+xy[1], return_inverse=True)
        self.pixel = self.pixel.reshape(u.shape)
        # Кольца мелких клеток сходятся к центру того же диска.
        nr, ns = VIEW_PARTS
        dx, dy = cell_dirs([1.], 2*np.pi*np.arange(ns)/ns)
        rings = np.arange(1, nr+1)[:, None, None] * np.rint(np.stack((dy, dx), -1))
        target = np.vstack((rings.reshape(-1, 2), [0, 0]))
        grid = np.stack(np.divmod(cells, len(eye)), -1) - c
        self.fovea = np.argmin(np.linalg.norm(target[:, None] - grid, axis=-1), axis=1)
        self.axis = np.exp(2j*np.pi*np.arange(ORIENTS)/ORIENTS) / np.sqrt(ORIENTS)
        self.inputs = dict(ear=_spiral(ear)[:len(self.cochlea.hz)], eye=eye.flat[cells],
                           skin=skin[1:].ravel(), balance=skin[0, :len(AXES)], heart=skin[0, -1:])
        self.outputs = dict(voice=_spiral(voice), motor=motor[c, c-1:c-1+len(BODY_LINKS)],
                            gaze=gaze.flat[cells])

    def retina(self, sight):
        """Когерентная сумма видимых мод. Взгляд на выходе имеет те же адреса."""
        z = np.where(sight.seen[..., None], sight.z, 0)
        field = np.zeros(len(self.inputs['eye']), complex)
        np.add.at(field, self.pixel, z.sum(axis=-1))
        field /= np.sqrt(z.shape[-1]*np.bincount(self.pixel.ravel()))
        if sight.fine is not None:
            # На периферии остаётся фаза движения. В фовее ориентации θ и θ+π
            # совпадают, их естественная фаза 2θ. В центре — цветовой тон.
            v = view_at(sight, [sight.gaze], None, None, VIEW_PARTS)[0]
            field[self.fovea] = np.r_[v[:-2].reshape(-1, ORIENTS) @ self.axis, complex(*v[-2:])]
        return field

    def drive(self, organ, frames, *, start=None, period=None):
        """Без меток берём один кадр на срез с событием органа. Каждый контакт
        принимает свою часть один раз, когда до него доходит очередь."""
        if start is not None and not np.isfinite(start):
            raise ValueError("Нужно конечное начало сигнала")
        if period is not None and not (np.isfinite(period) and period > 0):
            raise ValueError("Нужен конечный положительный период источника")
        if period is not None and start is None:
            start = self.body.time
        # У совместного кадра один источник, даже если часть поверхности молчит.
        organs = (organ,) if isinstance(organ, str) else organ
        sites = np.concatenate([self.inputs[name] for name in organs])
        rows = iter(frames)
        pending = np.zeros(len(sites), complex)
        index, last = 0, None

        def available(t):
            if period is None:
                return last != t
            return start + index*period <= t

        def sample(t, k):
            nonlocal index, last
            if start is not None and t < start:
                return 0j
            while available(t):
                try:
                    frame = next(rows)
                except StopIteration:
                    if not pending[k]:
                        raise
                    break
                pending[:] += np.asarray(frame).reshape(len(sites))
                index += 1
                last = t
            value, pending[k] = pending[k], 0j
            return value

        for k, site in enumerate(sites):
            self.body.connect(site, lambda t, k=k: sample(t, k))

    def hear(self, packets, **timing):
        """Поток пакетов моно PCM. Если источник задаёт период, он относится к отсчёту."""
        def bands():
            for pcm in packets:
                yield from np.stack(list(self.cochlea.bands(pcm)), axis=1)
        self.drive('ear', bands(), **timing)

    def see(self, sights, **timing):
        self.drive('eye', map(self.retina, sights), **timing)

    def outlet(self, organ, receive):
        """Приёмник получает время, индекс канала и амплитуду."""
        for k, site in enumerate(self.outputs[organ]):
            self.body.outlet(site, None if receive is None else lambda t, z, k=k: receive(t, k, z))


class BodyStream(Anatomy):
    """Общая граница работающего дома. Время дома ограничивает только доступный вход."""

    def __init__(self):
        from memory.crystal import CrystalBody
        super().__init__(CrystalBody(5))
        self.until = self.offset = 0.
        self._audio = []
        self._serial = count()
        # Последняя секунда ушедших волн. Чтение не возвращает энергию в тело.
        self._stamp = np.full(BODY_HZ + 1, -1, np.int64)
        self._record = {name: np.zeros((len(self._stamp), len(ids)), complex)
                        for name, ids in self.outputs.items()}
        self._energy = {name: np.zeros(buf.shape) for name, buf in self._record.items()}
        for name in self.outputs:
            self.outlet(name, lambda t, k, z, name=name: self._emit(name, t, k, z))

    def _emit(self, name, t, k, z):
        tick = int(t)
        i = tick % len(self._stamp)
        if self._stamp[i] != tick:
            self._stamp[i] = tick
            for key in self.outputs:
                self._record[key][i] = 0
                self._energy[key][i] = 0
        self._record[name][i, k] += z
        self._energy[name][i, k] += abs(z)**2

    def snapshot(self):
        return dict(until=self.until.hex(), crystal=self.body.snapshot())

    @classmethod
    def from_snapshot(cls, data):
        new = cls()
        if data is not None:
            new.until = float.fromhex(data['until'])
            if not np.isfinite(new.until) or new.until < 0:
                raise ValueError("Неверное время тела")
            new.body.restore(data['crystal'], new.until)
        return new

    def window(self, name, seconds=1., *, energy=False):
        """Полные интервалы выхода, включая паузы. Не продвигает время."""
        end = int(self.until)
        ticks = np.arange(end - min(BODY_HZ, max(1, round(seconds*BODY_HZ))), end)
        i = ticks % len(self._stamp)
        data = self._energy if energy else self._record
        return np.where(((ticks >= 0) & (self._stamp[i] == ticks))[:, None], data[name][i], 0)

    def sound(self, bands, period=1):
        """Огибающие нескольких голосов могут перекрываться в одном ухе."""
        if not np.isfinite(period) or period <= 0:
            raise ValueError("Нужен положительный период сигнала")
        if len(bands):
            heapq.heappush(self._audio, (round(self.until, 9) + period, next(self._serial), period, iter(bands)))

    def advance(self, clock):
        end = round(self.offset + clock * BODY_HZ, 9)
        if not np.isfinite(end):
            raise ValueError("Нужна конечная граница времени")
        while self._audio and self._audio[0][0] <= end:
            t, seq, period, rows = heapq.heappop(self._audio)
            row = next(rows, None)
            if row is not None:
                self.body.advance(t)
                self.body.push(self.inputs['ear'][:len(row)], row)
                heapq.heappush(self._audio, (t+period, seq, period, rows))
        self.body.advance(end)
        self.until = max(self.until, end)

    def sense(self, law, touch):
        gravity = float(law['gravity'])
        self.body.push(self.inputs['balance'], np.array([law['g_lat'], law['g_lon'],
                       law.get('g_vert', gravity) - gravity]) / gravity)
        if touch:
            skin = self.inputs['skin']
            self.body.push(skin, 1 / np.sqrt(len(skin)))

    def look(self, sight, dt):
        self.body.push(self.inputs['eye'], self.retina(sight))
        # Обратная геометрия контакта, каждому рецептору его доля мощности.
        power = self.window('gaze', dt, energy=True).sum(0)
        return np.sqrt(power / np.bincount(self.pixel.ravel()))[self.pixel]

    def movement(self, dt):
        signal = self.window('motor', dt)
        return signal.sum(axis=0) / np.sqrt(len(signal))

    def voice(self):
        """Вернуть несущие на фактический выход голосовых контактов."""
        from scipy.signal import resample_poly
        bands = resample_poly(self.window('voice'), SR, BODY_HZ, axis=0)
        # Фаза несущих принадлежит телу и не должна начинаться заново при чтении.
        t = int(self.until) / BODY_HZ - 1 + np.arange(len(bands)) / SR
        carrier = np.exp(2j*np.pi * np.outer(t, self.cochlea.hz))
        return SR, (bands * carrier).real.sum(1).astype(np.float32)
