"""Сравнение старого звукового события с полным потоком ESC-50. Метки видит только проверка."""
import argparse
import gc
import threading
from types import SimpleNamespace
from copy import deepcopy
from pathlib import Path
import sys
from urllib.request import urlretrieve

import cv2
import numpy as np
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hearing.ear import Ear
from hearing.stream import SoundStream
from house.device import host_threads, torch_device
from memory.core import TAU_S
from memory.field import BeliefCore, GRAIN_S
from memory.things import ThingFloor
from vision.colliculus import Gaze
from vision.eye import default_eye
from vision.look import Vision
from scripts.bench_animals import FILES, ROOT, WAV, stimuli

# Fold 5, одна запись на исходный файл, чередуем собаку и кошку.
CHECK = [
    "5-203128-A-0", "5-169983-A-5",
    "5-208030-A-0", "5-172299-A-5",
    "5-212454-A-0", "5-172639-A-5",
    "5-213855-A-0", "5-177614-A-5",
    "5-217158-A-0", "5-214759-A-5",
    "5-231762-A-0", "5-256452-A-5",
    "5-9032-A-0", "5-259169-A-5",
]


class Instant(SoundStream):
    """То же пространственное ребро без задержки и без пути через предыдущие такты."""

    def interfere(self, j):
        return j * self.core._lat.front(j).conj()


class Meetings(SoundStream):
    """Контроль. На следующий переход уходит вход вместе с результатом встречи."""

    def interfere(self, j):
        event = j * self.core._lat.arrive(self.history).conj()
        self.history = [j + event] + self.history[:-1]
        return event


def port_echo(lat, field, ports, ticks):
    """Поле и выходы идут вперёд. В их проекции остаётся разность прошедших времён."""
    torch, _ = torch_device()
    samples = []
    for _ in range(ticks):
        samples.append(ports.conj() @ field)
        field = lat.step(field)
        ports = lat.step(lat.step(ports))
    return torch.stack(samples, dim=-1)


def contact_signals(bc, folder):
    """Одна фиксация, 480 мс звука и поворот с изменением боковой и продольной нагрузки."""
    from body.vestibular import Vestibular
    torch, _ = torch_device()
    body = Vestibular(42, bc.n)
    episodes = []
    for i, (stem, name) in enumerate(FILES):
        image = cv2.imread(str(folder / name))
        if image is None:
            raise FileNotFoundError(folder / name)
        pic = cv2.resize(image, (52, 52), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        _, m, _ = next(look(scene([(pic, 0)]), 1))
        view = bc._z(bc.project(floor(bc).cortex.code(m["view"], dt=16*GRAIN_S)))
        sr, pcm = wavfile.read(folder / (stem + ".wav"))
        x = pcm.astype(float) / 32768.
        width = round(sr * GRAIN_S)
        start = np.clip(np.argmax(abs(x)) - 6*width, 0, len(x) - 16*width)
        prev, frames = 0, []
        for t, (z, level) in enumerate(SoundStream(bc, sr).feed(x[start:start+16*width])):
            sound = (z - prev).sgn() * level
            prev = z * np.exp(-GRAIN_S / TAU_S)
            angle = 2*np.pi*(i/len(FILES) + t/32)
            loads, _ = body.moment(dict(gravity=9.81, g_lat=4*np.cos(angle), g_lon=4*np.sin(angle)))
            felt = sum(bc._z(ph)*s for _, ph, s in loads)
            frames.append(torch.stack([view, sound, felt]))
        episodes.append(torch.stack(frames))
    return torch.stack(episodes)


def contact_sites(n, width=1):
    """Крайние точки по трём направлениям через 120°, окрестности в полной геометрии."""
    from memory.crystal import cut
    pts = cut(n)[0]
    angle = np.arange(3) * (2*np.pi/3)
    axes = np.stack((np.cos(angle), np.sin(angle)), axis=1)
    anchors = (axes @ pts[:, 1:3].T).argmax(1)
    distances = np.linalg.norm(pts[anchors, None] - pts[None], axis=2)
    return distances.argsort(axis=1)[:, :width].copy()


# Порядок строк docs/brain-map.ru.md. Соседство для размещения, направления опущены.
PORTS = ("thalamus", "visual", "auditory", "somatic", "vestibular", "smell/taste",
         "insula/ACC", "hypothalamus", "amygdala", "medial-temporal", "control",
         "default", "language", "basal", "cerebellum", "motor/stem")
NEAR = ((1, 2, 3, 4, 5, 10, 13, 14, 15), (8, 9, 10, 12), (8, 9, 12), (10, 14, 15),
        (14, 15), (6, 8), (7, 8, 10), (8, 15), (9, 15), (10, 11), (11, 12, 13, 15),
        (), (15,), (15,), (15,), ())


def atlas(lat, spacing, width=1, *, anchor=0):
    """Вписать схему в граф U. Держим расстояния только от уже занятых центров."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra
    from memory.crystal import cut
    m = len(PORTS)
    if width < 1 or width * m > lat.n or spacing <= 0:
        raise ValueError("Контакты должны помещаться в кристалл, шаг положителен")
    links = np.zeros((m, m))
    for i, row in enumerate(NEAR):
        links[i, list(row)] = 1
    target = spacing * dijkstra(links, directed=False, unweighted=True)
    i, j = np.nonzero(lat.weights.cpu().numpy())
    graph = csr_matrix((np.ones(len(i)), (i, lat.neighbors.cpu().numpy()[i, j])), shape=(lat.n, lat.n))
    points = cut(lat.n)[0]
    used = np.zeros(lat.n, bool)
    sites = np.empty((m, width), dtype=int)
    dist = np.zeros((m, lat.n))
    placed = []
    for _ in PORTS:
        # Сначала узел с наибольшим числом уже размещённых соседей.
        degree = (links + links.T)[:, placed].sum(1)
        degree[placed] = -1
        p = degree.argmax()
        error = ((dist[placed] - target[placed, p, None])**2).sum(0)
        error[used] = np.inf
        center = error.argmin() if placed else anchor
        if not np.isfinite(error[center]):
            raise ValueError("Недостаточно доступных узлов в связной компоненте")
        sites[p, 0] = center
        used[center] = True
        dist[p] = dijkstra(graph, indices=center, unweighted=True)
        placed.append(p)
    for p, center in enumerate(sites[:, 0]):
        r = np.linalg.norm(points - points[center], axis=1)
        r[used] = np.inf
        sites[p, 1:] = r.argsort(kind="stable")[:width-1]
        used[sites[p]] = True
    return sites, dist[:, sites[:, 0]]


def ring(lat, sites, ticks=100, area=None):
    """По одному единичному импульсу на центр. Строка — источник, столбец — приёмник."""
    torch, dev = torch_device()
    centers = torch.as_tensor(sites[:, 0], device=dev)
    h = torch.zeros((len(sites), lat.n), dtype=torch.complex64, device=dev)
    h[torch.arange(len(sites), device=dev), centers] = 1
    received = 0
    for _ in range(ticks):
        h = lat.step(h, area=area)
        received = received + h[:, centers].abs().square()
    amplitude = h.abs()
    return (received / ticks).cpu().numpy(), (amplitude @ amplitude.T).cpu().numpy()


def order_probe(lat, sites, seeds, *, pause=0, random_phase=False):
    """После каждого порядка импульсов гасим поле и прозваниваем только оставшуюся геометрию."""
    from memory.crystal import Resonator
    scores = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        seq = rng.permutation(len(sites))
        medium = Resonator(lat, sites)
        pulse = medium.field.new_zeros(sites.shape)
        for i in seq:
            pulse[i, 0] = complex(np.exp(2j*np.pi*rng.random())) if random_phase else 1
            medium.step(pulse)
            pulse[i, 0] = 0
        for _ in range(pause):
            medium.step()
        power, _ = ring(lat, sites, area=medium.area)
        p = power[np.ix_(seq, seq)]
        np.fill_diagonal(p, 0)
        scores.append([*((p.diagonal(-k) > p.diagonal(k)).mean() for k in (1, 2, 8)),
                       (p[1:].argmax(1) == np.arange(len(p)-1)).mean()])
    return np.mean(scores, axis=0)


def replay_pairs(lat, sites, signals, pause=32):
    """Одни входы, два сочетания. После сброса поля для чтения остаётся только геометрия."""
    from memory.crystal import Resonator
    torch, dev = torch_device()
    x = signals[..., :sites.shape[1]]
    x = x / x.norm(dim=(1, 3), keepdim=True).clamp_min(1e-12)
    if len(x) % 2:
        raise ValueError("Для попарной перестановки нужно чётное число эпизодов")
    same = torch.arange(len(x), device=dev)
    swap = same ^ 1
    view, sound, body = x.unbind(2)
    contacts = torch.as_tensor(sites, device=dev)

    def read(p, cues, area=None):
        # Во всех четырёх историях одни и те же пробы с H=0.
        h = x.new_zeros(len(x), lat.n)
        out = []
        for t in range(x.shape[1] + pause):
            h = lat.step(h, area=area)
            if t < x.shape[1]:
                h[:, contacts[p]] += cues[:, t]
            out.append(h[:, contacts[2]])
        return torch.stack(out, 1).flatten(1)

    def live(eyes, ears):
        medium = Resonator(lat, sites)
        drive = x.new_zeros((len(x), x.shape[1], *sites.shape))
        drive[:, :, 1], drive[:, :, 2], drive[:, :, 4] = view[eyes], sound[ears], body
        for episode in drive:
            for frame in episode:
                medium.step(frame)
            for _ in range(pause):
                medium.step()
        return read(1, view, medium.area)

    audio = read(2, sound)
    # Смешанная разность устраняет сдвиги, зависящие только от одного потока.
    delta = ((live(same, same) - live(same, swap)) - (live(swap, same) - live(swap, swap))) / 2
    match = (delta * (audio - audio[swap]).conj()).real.sum(1)
    return float(delta.norm()/len(x)**.5), int((match > 0).sum())


def scan_atlas(folder, trials):
    from memory.crystal import cut, lattice
    lat = lattice(2048, 32)
    seeds = range(32, 32 + trials)
    points = cut(lat.n)[0]
    local = np.linalg.norm(points - points[0], axis=1).argsort(kind="stable")[:len(PORTS), None]
    print(f"Nearest sites without map | predecessor strongest: "
          f"{order_probe(lat, local, seeds)[-1]:.1%}", flush=True)
    signals = None
    if all((folder / path).is_file() for stem, image in FILES for path in (image, stem + ".wav")):
        signals = contact_signals(BeliefCore(n_units=lat.n, k_bonds=32), folder)
    else:
        print("No local image/WAV set. Running impulse tests only.")
    for gap in (.5, 1., 1.5, 2.):
        sites, d = atlas(lat, gap, 8)
        power, overlap = ring(lat, sites)
        pairs = np.triu_indices(len(PORTS), 1)
        print(f"spacing {gap:g} | mean hops {d[pairs].mean():.2f} | "
              f"median transfer {np.median(power[pairs]):.3g} | "
              f"median overlap {np.median(overlap[pairs]):.1%}", flush=True)
        one, two, eight, best = order_probe(lat, sites, seeds)
        print(f"  backward > forward at lags 1/2/8: {one:.1%}/{two:.1%}/{eight:.1%} | "
              f"predecessor strongest of 15: {best:.1%}", flush=True)
        if signals is not None:
            rms, hits = replay_pairs(lat, sites, signals)
            print(f"  joint effect {rms:.3g} | audio preference {hits}/{len(signals)}", flush=True)
        if gap == 1.:
            np.fill_diagonal(power, 0)
            for i, name in enumerate(PORTS):
                j = power[:, i].argmax()
                print(f"  {name:16} <- {PORTS[j]:16} hops {d[i,j]:.0f}  "
                      f"power {power[j,i]:.3g}  share {power[j,i]/power[:, i].sum():.1%}")


def contact_flow(lat, signals, sites, silence):
    """Шаг U для всех входов. Ось источника оставлена для измерения вкладов по линейности."""
    torch, _ = torch_device()
    mask = signals.real.new_zeros((len(sites), lat.n))
    mask.scatter_(1, torch.as_tensor(sites, device=signals.device), 1.)
    j = signals * mask
    # Сравниваем расположение при равной энергии входов за весь эпизод.
    j = j / j.norm(dim=(1, 3), keepdim=True).clamp_min(1e-12)
    h = torch.zeros_like(j[:, 0])
    for x in j.unbind(1):
        h = lat.step(h) + x
        yield h
    for _ in range(silence):
        h = lat.step(h)
        yield h


def field_turn(lat, history):
    """Ориентированная площадь на рёбрах для всего прошедшего поля с сохранением амплитуд."""
    old = next(history).sum(1)
    src = lat.gather(old).conj()
    area = 0
    for parts in history:
        wave = parts.sum(1)
        new = lat.gather(wave).conj()
        area = area + (src[:, lat.nbr] * wave[..., None] - new[:, lat.nbr] * old[..., None])
        src, old = new, wave
    return area


def regional_transfer(folder, n=16384, k=96, seed=47):
    """Сдвиг при обмене входами, форма (3 оси, обычный и перемешанный вход, новые записи)."""
    from memory.crystal import cut
    torch, dev = torch_device()
    ear = BeliefCore(n, k_bonds=k)
    keep = np.exp(-GRAIN_S / TAU_S)
    train, probes = ([], []), []
    paths = sorted((folder / "esc-fresh").glob("[1-4]-*-[05].wav"))
    for path in paths + [folder / (s + ".wav") for s in CHECK]:
        sr, pcm = wavfile.read(path)
        width = round(sr * GRAIN_S)
        if pcm.ndim != 1 or pcm.dtype != np.int16 or len(pcm) < 16 * width:
            raise ValueError(f"Нужен фрагмент ESC-50 в моно PCM16, получен {path}")
        pcm = pcm.astype(float) / 32768.
        start = np.clip(np.argmax(abs(pcm)) - 6*width, 0, len(pcm) - 16*width)
        prev, frames = 0, []
        for z, a in SoundStream(ear, sr).feed(pcm[start:start+16*width]):
            if a > 0:
                frames.append(((z - prev).sgn(), a))
                prev = keep * z
        if len(frames) != 16:
            raise ValueError(f"Для сравнения нужны 16 звучащих тактов в {path}")
        group = int(path.stem.endswith("-5"))
        if int(path.stem[0]) <= 2:
            train[group].append(frames)
        else:
            probes.append((1 - 2*group, frames))
    del ear
    for clips in train:
        np.random.default_rng(seed).shuffle(clips)
    if not all(train) or not probes:
        raise ValueError("Нужны оба класса в folds 1–2 и отдельные записи для проверки")

    def response(mask):
        bc = BeliefCore(n, k_bonds=k)
        # Равное число показов обоих классов. Сила входа одинакова при обмене сторон.
        for left, right in zip(*train):
            bc.wake_at(0)
            raw = 0
            for (u, a), (v, b) in zip(left, right):
                raw = keep * raw + mask * (a*u) + (1-mask) * (b*v)
                bc.incident(raw, np.hypot(a, b) / np.sqrt(2))
                bc.live_to(bc.lived_to + GRAIN_S)
        bc.wake_at(0)
        # На проверке каждый звук приходит на все узлы. Веса связей зафиксированы.
        rows = []
        for sign, frames in probes:
            work = 0
            for (u, a), (v, b) in zip(frames, frames[1:]):
                reply = bc._reflection(bc._lat.hop(u), a, 1.)
                work = work + b * (reply * v.conj()).real
            rows.append(sign * work / sum(b for _, b in frames[1:]))
        return torch.stack(rows)

    axes = torch.as_tensor(cut(n)[0][:, 1:4].T, device=dev, dtype=torch.float32)
    perm = torch.as_tensor(np.random.default_rng(seed).permutation(n), device=dev)
    result = []
    for axis in axes:
        mask = .5 * (1 + axis / axis.abs().max())
        for m in (mask, mask[perm]):
            shift = response(m) - response(1-m)
            result.append(shift[:, axis > 0].mean(1) - shift[:, axis < 0].mean(1))
    return torch.stack(result).view(3, 2, -1).cpu().numpy()


def order_readout(stream, pcm, width=64):
    """Независимые моносигналы (запись × время). Смотрим, что встретит следующий отсчёт."""
    torch, dev = torch_device()
    a = torch.as_tensor(pcm, dtype=torch.float32, device=dev).abs().diff().sign()
    n = stream.core.n
    stream.history = [a.new_zeros((len(a), n))] * len(stream.history)
    events = a.new_empty((*a.shape, n))
    for j, out in zip(a.T, events.unbind(1)):
        stream.interfere(j[:, None])
        out.copy_(stream.history[0])
    # Каждая строка — сдвиг к будущему на 1…width. На правом краю нет продолжения.
    future = torch.nn.functional.pad(a, (0, width)).unfold(1, a.shape[1], 1)[:, 1:]
    return future @ events


class UnitDelay(SoundStream):
    """Контроль с одним тактом на каждом ребре."""

    def interfere(self, j):
        past = self.core._lat.front(self.history[0])
        self.history[0] = j + past
        return j * past.conj()


DT = 3 * GRAIN_S
FOV = 30
OFFSET = 5.5
OWN = dict(turn=(0., 0.), neck=None, ahead=0., step_s=DT)


def scene(images):
    frame = np.full((240, 320, 3), 128, np.uint8)
    for picture, angle in images:
        x = 160 + round(160 * np.tan(np.radians(angle)) / np.tan(np.radians(FOV/2)))
        frame[94:146, x-26:x+26] = picture
    return frame


def look(frame, count):
    gc.collect()
    vision, gaze = Vision(), Gaze()
    gaze.eye = (0., 0.)
    # Сначала заполняем стоячее поле. Движение и вход в память разрешены с шестого кадра.
    for j in range(5 + count):
        g, shift, saccade = gaze.now(OWN["turn"], False)
        m = vision.see(frame, None, g, shift, saccade, OWN, dict(fov_deg=FOV), lambda *_: (None, None))
        if j >= 5:
            yield gaze, m, np.degrees(g)


def floor(bc):
    return ThingFloor(SimpleNamespace(substrate=SimpleNamespace(belief_core=bc),
                                     _core=threading.RLock(), _frame_dt=DT, _clock=0.))


def hear(bc, signal):
    for wave, level in signal:
        bc.incident(wave, level)
        bc.live_to(bc.lived_to + GRAIN_S)


def voice(bc, folder, stem):
    sr, pcm = wavfile.read(folder / (stem + ".wav"))
    return SoundStream(bc, sr).feed(pcm / 32768.)


def learn(folder, files):
    bc = BeliefCore(2048, k_bonds=32)
    bc._use_labels = False
    things = floor(bc)
    photos, views, signals = [], [], []
    for stem, name in files:
        image = cv2.imread(str(folder / name))
        if image is None:
            raise FileNotFoundError(name)
        photos.append(cv2.resize(image, (52, 52), interpolation=cv2.INTER_AREA)[:, :, ::-1])
        _, m, _ = next(look(scene([(photos[-1], 0)]), 1))
        views.append(m["view"])
        signals.append(voice(bc, folder, stem))
        bc.wake_at(0)
        things.rt._frame_dt = len(signals[-1]) * GRAIN_S
        things.moment(m["view"], m["at"], True, m["field"].shift_at)
        hear(bc, signals[-1])
    bc.wake_at(0)
    return bc.to_dict(), things.to_dict(), photos, views, signals


def search(state, cortex, frame, views, signal):
    bc = BeliefCore.from_dict(state)
    things = floor(bc)
    things.wake(cortex)
    start = len(signal)//2
    hear(bc, signal[:start])
    path, jumps = [], []
    weights = things.template(views)
    for gaze, m, position in look(frame, 12):
        things.rt._clock = bc.lived_to
        things.moment(m["view"], m["at"], m["saccade"], m["field"].shift_at)
        template = things.template if things.minded() else None
        gaze.next(m, None, template, None, None, None, None, OWN, DT)
        path.append(position)
        jumps.append(m['saccade'])
        hear(bc, signal[start:start+3])
        start += 3
    return np.array(path), np.array(jumps), np.array(weights)


def contact(path, angles):
    return np.hypot(path[:, :1] - angles, path[:, 1:]) <= np.degrees(default_eye().thf)


def gaze(folder, download):
    """Взгляд получает кадр и первую половину записи, звук продолжается во время движения."""
    if download:
        stimuli(folder, True)
    for swap in (0, 1):
        counts = np.zeros(4, int)
        for k in range(0, len(FILES), 2):
            pair = [(FILES[k+(i ^ swap)][0], FILES[k+i][1]) for i in range(2)]
            state, cortex, photos, views, signals = learn(folder, pair)
            for flip in (1, -1):
                angles = np.array([-OFFSET, OFFSET]) * flip
                frame = scene(zip(photos, angles))
                for i, signal in enumerate(signals):
                    path, jumps, w = search(state, cortex, frame, views, signal)
                    hits = contact(path, angles)
                    first = hits.any() and hits[hits.any(axis=1)][0, i]
                    target = hits[:, i]
                    left = target[:-1] & jumps[1:] & ~target[1:]
                    counts += [w[i] > w[1-i], first, target.any(), left.any()]
            print("swap", swap, "template, first, ever, left by saccade", counts, "of", 2*(k+2), flush=True)


def flow(folder):
    """Один проход без границ в памяти. Файлы знает только измеритель."""
    torch, _ = torch_device()
    ref = [stem for stem, _ in FILES]
    audio = [wavfile.read(folder / (stem + ".wav")) for stem in ref + CHECK]
    sr = audio[0][0]
    assert all(rate == sr and len(x) == 5*sr for rate, x in audio)
    pcm = [x / 32768. for _, x in audio]

    def stream(bc, signals):
        ear = SoundStream(bc, sr)
        return [p for block in signals for p in ear.feed(block)]

    # Другое окружение и сдвиг сетки зёрен. Внутри записей время идёт вперёд.
    test = stream(BeliefCore(2048, k_bonds=32), reversed(pcm))
    r = torch.stack([z for z, _ in test])
    a = r.real.new_tensor([w for _, w in test])
    z = r.clone()
    z[1:] -= np.exp(-GRAIN_S / TAU_S) * r[:-1]
    z = z.sgn()
    edges = np.rint(np.arange(len(pcm)+1)*5 / GRAIN_S).astype(int)
    rng = np.random.default_rng(8807)
    order = [np.arange(i, min(j, len(z))) for i, j in zip(edges[:-1], edges[1:])]
    shuffled = [rng.permutation(ix) for ix in order]

    def measure(bc, known):
        # Фиксированные связи. Волна в i предсказывает продолжение без доступа к i+1.
        y = torch.stack([bc._bond_read(bc._ME_tot, x) for x in z])
        y = y / y.norm(dim=1, keepdim=True).clamp_min(1e-12) / np.sqrt(bc.n)

        def score(ix):
            w = a[ix[:-1]] * a[ix[1:]]
            f = (z[ix[1:]].conj() * y[ix[:-1]]).real.sum(1)
            b = (z[ix[:-1]].conj() * y[ix[1:]]).real.sum(1)
            return (w @ (f-b)) / w.sum().clamp_min(1e-12)

        results = []
        for rows in (order, shuffled):
            d = torch.stack([score(ix) for ix in reversed(rows)]).cpu().numpy()
            results.append(int((d[known, None] > d[None, ~known]).sum()))
        return results

    for known in (np.arange(len(pcm)) < len(ref), np.arange(len(pcm)) >= len(ref)):
        bc = BeliefCore(2048, k_bonds=32)
        hear(bc, stream(bc, (x for x, keep in zip(pcm, known) if keep)))
        before = measure(bc, known)
        bc = BeliefCore.from_dict(bc.to_dict())
        bc.wake_at(0, slept=8*3600)
        print(f"flow {known.sum()} recordings, ordered and shuffled of {len(ref)*len(CHECK)}, "
              f"awake {before}, restored after sleep {measure(bc, known)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "scratchpad")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--gaze", action="store_true")
    parser.add_argument("--atlas", nargs="?", type=int, const=1, metavar="N",
                        help="16 контактов кристалла, N порядков импульсов на каждое расстояние")
    args = parser.parse_args()
    host_threads()
    if args.atlas is not None:
        if args.atlas < 1:
            parser.error("Нужен хотя бы один порядок импульсов")
        return scan_atlas(args.folder, args.atlas)
    if args.gaze:
        return gaze(args.folder, args.download)
    torch, _ = torch_device()
    bc = BeliefCore(n_units=2048, k_bonds=32)
    ear = Ear()
    ear.read("собака кошка")
    ref = [stem for stem, _ in FILES]
    readings = []
    for stem in ref + CHECK:
        path = args.folder / (stem + ".wav")
        if args.download and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            urlretrieve(WAV + path.name, path)
        sr, x = wavfile.read(path)
        x = x / 32768.
        events = deepcopy(ear).hear_audio_events(x, sr)
        peak = max(events, key=lambda e: np.mean(e["wav"]**2))
        row = {"peak": bc._z(bc.project(peak["code"]))}
        for cls in (Instant, UnitDelay, Meetings, SoundStream):
            stream = cls(bc, sr)
            row[cls.__name__] = sum(z for z, _ in stream.feed(x))
        row["end"] = stream.trace
        readings.append(row)

    for name in readings[0]:
        x = torch.stack([r[name] for r in readings])
        x = x / x.norm(dim=1, keepdim=True).clamp_min(1e-20)
        sim = (x @ x.conj().T).real.cpu().numpy()
        for part, group in [("dev", range(len(ref))), ("fold5", range(len(ref), len(x)))]:
            margins = np.array([[sim[i, j] - sim[i, j ^ 1]
                                 for j in range(i % 2, len(ref), 2) if i != j] for i in group])
            hits = np.count_nonzero(margins > 0)
            votes = np.count_nonzero(margins.mean(1) > 0)
            print(f"{part} {name}: {hits}/{margins.size}, mean per recording {votes}/{len(group)}")
    flow(args.folder)


if __name__ == "__main__":
    main()
