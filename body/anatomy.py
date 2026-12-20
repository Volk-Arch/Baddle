"""Поверхность CrystalBody. Органы знают свои координаты, внутри тела меток нет."""
import numpy as np

from body.acts import BODY_LINKS
from body.vestibular import AXES
from hearing.cochlea import CHANNELS, SR
from hearing.stream import Cochlea
from vision.eye import cell_dirs, default_eye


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
        self.inputs = dict(ear=_spiral(ear)[:len(self.cochlea.hz)], eye=eye.flat[cells],
                           skin=skin[1:].ravel(), balance=skin[0, :len(AXES)], heart=skin[0, -1:])
        self.outputs = dict(voice=_spiral(voice), motor=motor[c, c-1:c-1+len(BODY_LINKS)],
                            gaze=gaze.flat[cells])

    def retina(self, sight):
        """Когерентная сумма видимых мод. Взгляд на выходе имеет те же адреса."""
        z = np.where(sight.seen[..., None], sight.z, 0)
        field = np.zeros(len(self.inputs['eye']), complex)
        np.add.at(field, self.pixel, z.sum(axis=-1))
        return field / np.sqrt(z.shape[-1]*np.bincount(self.pixel.ravel()))

    def drive(self, organ, frames, *, start=None, period=1.):
        """Каждый импульс входит один раз, при ближайшем событии своего контакта."""
        if start is None:
            start = self.body._head[0]
        if not (np.isfinite(start) and np.isfinite(period) and period > 0):
            raise ValueError("Нужны конечное начало и положительный период сигнала")
        sites, rows = self.inputs[organ], iter(frames)
        pending = np.zeros(len(sites), complex)
        index = 0

        def sample(t, k):
            nonlocal index
            while start + index*period <= t:
                try:
                    frame = next(rows)
                except StopIteration:
                    if not pending[k]:
                        raise
                    break
                pending[:] += np.asarray(frame).reshape(len(sites))
                index += 1
            value, pending[k] = pending[k], 0j
            return value

        for k, site in enumerate(sites):
            self.body.connect(site, lambda t, k=k: sample(t, k))

    def hear(self, packets, **timing):
        """Поток пакетов моно PCM. Период задаётся для одного отсчёта."""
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
