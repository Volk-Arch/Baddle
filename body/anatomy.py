"""Поверхность CrystalBody. Органы знают свои координаты, внутри тела меток нет."""

import numpy as np

from body.acts import BODY_LINKS
from body.vestibular import AXES
from hearing.cochlea import CHANNELS, SR
from hearing.stream import Cochlea
from vision.eye import ORIENTS, VIEW_PARTS, cell_dirs, default_eye, view_at


def turns(frames):
    """Начало движения или разворот любой квадратуры на рецепторе.
    Момент события — первый отсчёт в новом направлении. Плато его не меняет."""
    previous = direction = 0
    for frame in frames:
        z = np.asarray(frame, complex)
        current = np.stack((z.real, z.imag))
        step = np.sign(current - previous)
        moving = step != 0
        changed = np.any(moving & (step != direction), axis=0)
        direction = np.where(moving, step, direction)
        previous = current
        yield changed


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

    def ear_events(self, packets):
        """Развороты |z|² и |Δz|² на каждой полосе. Обе величины не зависят
        от выбора нулевой фазы. На стыке пакетов шаг продолжается."""
        def energies():
            previous = 0.
            for pcm in packets:
                z = np.stack(list(self.cochlea.bands(pcm)), axis=1)
                if len(z):
                    step = np.diff(z, axis=0, prepend=previous)
                    previous = z[-1:].copy()
                    yield from np.abs(z)**2 + 1j*np.abs(step)**2
        return turns(energies())

    def hear(self, packets, **timing):
        """Поток пакетов моно PCM. Если источник задаёт период, он относится к отсчёту."""
        self.drive('ear', self.ear_events(packets), **timing)

    def see(self, sights, **timing):
        self.drive('eye', turns(map(self.retina, sights)), **timing)
