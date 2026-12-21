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
from memory.field import BeliefCore, GRAIN_S, THING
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


def sound_frames(bc, path, *, whole=False):
    """Полная запись для порядка, прежнее окно для сравнений на коротких звуках."""
    sr, pcm = wavfile.read(path)
    x = pcm.astype(float) / 32768.
    if not whole:
        width = round(sr * GRAIN_S)
        start = np.clip(np.argmax(abs(x)) - 6*width, 0, len(x) - 16*width)
        x = x[start:start+16*width]
    prev = 0
    for z, level in SoundStream(bc, sr).feed(x):
        yield z, level, (z - prev).sgn() * level
        prev = z * np.exp(-GRAIN_S / TAU_S)


def contact_signals(bc, folder, listeners=(), *, whole=False):
    """Одна фиксация, звук и поворот с изменением боковой и продольной нагрузки."""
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
        heard = list(sound_frames(bc, folder / (stem + ".wav"), whole=whole))
        duration = len(heard)*GRAIN_S
        view = bc._z(bc.project(floor(bc).cortex.code(m["view"], dt=duration)))
        live = listeners if i < len(FILES)//2 else ()
        for core in live:
            core.input(THING, view.angle().cpu().numpy(), core.lived_to, core.lived_to + duration)
        frames = []
        for t, (z, level, sound) in enumerate(heard):
            angle = 2*np.pi*(i/len(FILES) + t/32)
            loads, _ = body.moment(dict(gravity=9.81, g_lat=4*np.cos(angle), g_lon=4*np.sin(angle)))
            for core in live:
                end = core.lived_to + GRAIN_S
                core.incident(z, level)
                for key, ph, strength in loads:
                    core.feel(key, ph, core.lived_to, end, strength)
                core.live_to(end)
            felt = sum(bc._z(ph)*s for _, ph, s in loads)
            frames.append(torch.stack([view, sound, felt]))
        episodes.append(torch.stack(frames))
    return torch.stack(episodes)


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
            medium.step(pulse[i], ports=int(i))
        for _ in range(pause):
            medium.step()
        power, _ = ring(lat, sites, area=medium.area)
        p = power[np.ix_(seq, seq)]
        np.fill_diagonal(p, 0)
        scores.append([*((p.diagonal(-k) > p.diagonal(k)).mean() for k in (1, 2, 8)),
                       (p[1:].argmax(1) == np.arange(len(p)-1)).mean()])
    return np.mean(scores, axis=0)


def replay_pairs(lat, sites, x, pause=32, *, repeats=1):
    """Одни входы, два сочетания. После сброса поля для чтения остаётся только геометрия."""
    from memory.crystal import Resonator
    torch, dev = torch_device()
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
                h[:, contacts[p]] = cues[:, t]
            out.append(h[:, contacts[1]])
        return torch.stack(out, 1).flatten(1)

    def live(eyes, ears):
        medium = Resonator(lat, sites)
        drive = torch.stack((view[eyes], sound[ears], body), dim=2)
        for _ in range(repeats):
            for episode in drive:
                for frame in episode:
                    medium.step(frame)
                for _ in range(pause):
                    medium.step()
        return read(0, view, medium.area)

    audio = read(1, sound)
    # Смешанная разность устраняет сдвиги, зависящие только от одного потока.
    delta = ((live(same, same) - live(same, swap)) - (live(swap, same) - live(swap, swap))) / 2
    match = (delta * (audio - audio[swap]).conj()).real.sum(1)
    return float(delta.norm()/len(x)**.5), int((match > 0).sum())


def next_wave(lat, frames, *, depth=4, freeze=None):
    """Поток [независимые опыты, узлы]. После каждого входа отдаём прогноз следующего.
    Два контроля, каждый порядок отдельно, все порядки вместе, средняя память.
    """
    torch, _ = torch_device()
    if depth < 1:
        raise ValueError("Нужен хотя бы текущий фронт")
    for t, wave in enumerate(frames):
        if not t:
            batch, n = wave.shape
            history = wave.new_zeros(batch, depth, n)
            separate = wave.new_zeros(batch, depth+2, n, lat.k)
            joint = torch.zeros_like(separate[:, 2:])
            mean = torch.zeros_like(joint)
            last = torch.zeros_like(wave)
        elif freeze is None or t < freeze:
            # Минимальная поправка вдоль прошлого прихода. Событие t меняет
            # прогноз t+1, а прогноз самого t уже вышел на предыдущем шаге.
            power = key.abs().square().sum(-1, keepdim=True)
            error = wave[:, None] - controls
            separate += key.conj() * error[..., None] / power.masked_fill(power == 0, 1)
            total = power[:, 2:].sum(1, keepdim=True)
            joint += key[:, 2:].conj() * (wave-full)[:, None, :, None] / total.masked_fill(total == 0, 1)
            mean += (joint-mean) / t

        front = lat.hop(wave)
        add, together = history[:, 0] + front, lat.hop(last + wave)
        # Более длинная история получается встречей с предыдущей, без списка событий.
        history = torch.cat([front[:, None], front[:, None] * history[:, :-1].conj()], 1)
        key = torch.cat([add[:, None], together[:, None], history], 1)[..., lat.nbr]
        last = wave.clone()
        controls = (separate * key).sum(-1)
        full = (joint * key[:, 2:]).sum((1, 3))
        average = (mean * key[:, 2:]).sum((1, 3))
        yield torch.cat([controls, full[:, None], average[:, None]], 1)


def next_world(views, sounds, seed, kind, novel=None, count=96):
    """Мир знает границы сцен и два возможных исхода. Прогноз получает только волны."""
    torch, _ = torch_device()
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, 2, (2, count))
    v = views[rng.permutation(len(views))]
    s = sounds[rng.permutation(len(sounds))]
    first, sound = v[i], s[j]
    middle = [sound.sum(1).sgn()]
    answer = i ^ j
    if kind == 'sound':
        answer = j
    elif kind == 'view':
        answer = i
    elif kind == 'repeat':
        middle, answer = [first], i
    elif kind == 'order':
        a = rng.integers(0, 3, count)
        first, middle, answer = v[a], [v[(a+2*i-1) % 3]], i
    elif kind == 'random':
        answer = rng.integers(0, 2, count)
    elif kind == 'noise':
        answer ^= rng.random(count) < .125
    elif kind == 'change':
        answer ^= np.arange(count) >= count//2
    elif kind.startswith('gap'):
        middle = [v[4].expand_as(first)] * int(kind[3:]) + middle
    elif kind == 'stream':
        middle = list(sound.unbind(1))
    elif kind in ('familiar', 'novel'):
        # После обучения каждая запись звучит по разу в каждом контексте.
        # Между пробами нет ни записи связей, ни предъявления правильного исхода.
        code = sounds.sum(1).sgn()
        train = code[j + 2*rng.integers(len(code)//2, size=count)]
        test = code if kind == 'familiar' else novel
        context = np.repeat([0, 1], len(test))
        answer = np.r_[answer, context ^ (np.arange(len(context)) % 2)]
        first = torch.cat([first, v[context]])
        middle = [torch.cat([train, test, test])]
    elif kind != 'pair':
        raise ValueError(kind)
    answer ^= seed % 2
    targets = v[-2:]
    stream = torch.stack([first, *middle, targets[answer]], 1)
    return stream, targets, torch.as_tensor(answer, device=v.device)


def next_scores(lat, worlds, *, depth=4, freeze=None, hide=True):
    torch, _ = torch_device()
    stream, targets, answer = [torch.stack(items) for items in zip(*worlds)]
    stride = stream.shape[2]
    actual = stream[:, :, -1].clone()
    if freeze is not None and hide:
        stream[:, freeze:, -1] = 0
    frames = stream.flatten(1, 2).unbind(1)
    forecasts = next_wave(lat, frames, depth=depth, freeze=None if freeze is None else freeze*stride)
    forecast = torch.stack([p for i, p in enumerate(forecasts) if i % stride == stride-2], 1)
    # Только при оценке переводим волну в координату на отрезке двух исходов.
    delta = targets[:, 1] - targets[:, 0]
    dist = delta.abs().square().sum(1)[:, None, None]
    prob = ((forecast-targets[:, None, None, 0])*delta[:, None, None].conj()).real.sum(-1)/dist
    prob = prob.clamp(0, 1)
    truth = answer[:, :, None]
    hit = ((prob > .5) == truth).float()
    hit[prob == .5] = .5
    mse = (forecast-actual[:, :, None]).abs().square().mean(-1)
    return torch.stack([hit, (prob-truth).square(), mse], -1).cpu().numpy()


def arrival_order(times, src, dst):
    """У каждого приёмника сравниваем приходы с местным. Равенство — третий исход."""
    turns = np.sign(times[:, src] - times[:, dst]).astype(np.int8)
    # Упаковываем без потерь. В дальнейшем нужна лишь проверка равенства
    # двух порядков на тех же самых входящих рёбрах.
    stars = []
    for end in np.unique(dst):
        row = np.ascontiguousarray(turns[:, dst == end])
        stars.append(row.view(f'S{row.shape[1]}').ravel())
    return np.column_stack(stars), turns


def order_predictions(stars, signals, freeze=None):
    """Прогноз после события t. Три выбора истории — один срез, все хвосты, уже встреченные."""
    steps, places = stars.shape
    limit = steps if freeze is None else freeze
    if not places or len(signals) != steps or not 1 <= limit <= steps:
        raise ValueError('Нужна общая непустая история приходов и исходов')
    shared = np.zeros((limit, places), np.int32)
    seen = np.zeros_like(shared)
    sizes = np.zeros(limit)
    errors = np.zeros((limit, 3, signals.shape[1]))
    prediction = np.zeros(errors.shape[1:])
    for t in range(steps):
        if 0 < t < limit:
            errors[t-1] = signals[t] - prediction
        n = min(t, limit-1)
        if n:
            same = stars[:n] == stars[t]
            shared[1:n] = shared[:n-1] + 1
            shared[0] = 1
            shared[:n] *= same
            if t < limit:
                seen[t] = shared[:n].max(0)
                sizes[t] = seen[t].sum()
            # Если хвост встречался до s и совпал в t, он уже встречался до t.
            # Для пересечения достаточно ограничить длину со стороны s.
            overlap = np.minimum(shared[:n], seen[:n]).sum(1)
            response = np.stack([same.mean(1), shared[:n].mean(1)/np.arange(1, n+1),
                                 overlap/np.maximum(1, sizes[:n])], 1)
            prediction = np.einsum('sk,skd->kd', response, errors[:n])
        yield prediction


def order_scores(cone, world, *, freeze=None, jitter=0., seed=0):
    src, dst, sites = [x.cpu().numpy() for x in (cone.src, cone.dst, cone.site)]
    # Допущение на границе. Чем больше вещественная компонента, тем раньше приход.
    # Совпавшие проекции получают среднее, так же как в _Cone.step.
    def encode(x, reference=False):
        pooled = np.zeros((cone.size, len(x)), dtype=float)
        np.add.at(pooled, sites, x.real.T)
        times = -pooled.T / np.bincount(sites)
        if jitter and not reference:
            times += jitter * np.random.default_rng(seed).standard_normal(times.shape) * np.any(x, axis=1)[:, None]
        return arrival_order(times, src, dst)

    return _score_order(world, encode, freeze)


def _score_order(world, encode, freeze):
    seq, targets, truth = [x.cpu().numpy() for x in world]
    _, stride, width = seq.shape
    frames = seq.reshape(-1, width).copy()
    limit = None if freeze is None else freeze*stride
    if limit is not None:
        frames[limit+stride-1::stride] = 0
    gen = order_predictions(*encode(frames), freeze=limit)
    pred = np.stack([p for t, p in enumerate(gen) if t % stride == stride-2])
    _, alternatives = encode(targets, True)
    a, b = alternatives.astype(float)
    dist = np.sum((b-a)**2)
    prob = np.clip((pred-a) @ (b-a) / dist, 0, 1) if dist else np.full(pred.shape[:2], .5)
    hit = np.where(prob == .5, .5, (prob > .5) == truth[:, None])
    mse = ((pred-alternatives[truth, None])**2).mean(-1)
    return np.stack([hit, (prob-truth[:, None])**2, mse], -1)


def next_check(folder, seeds):
    torch, _ = torch_device()
    core = BeliefCore(512, k_bonds=16)
    data = contact_signals(core, folder)
    views, sounds = data[:, 0, 0], data[:, :, 1]
    novel = torch.stack([torch.stack([z for _, _, z in sound_frames(core, folder / (stem+'.wav'))]).sum(0).sgn()
                         for stem in CHECK])
    nearest = (novel @ sounds.sum(1).sgn().mH).real.argmax(1).cpu().numpy()
    print('nearest sound', (nearest % 2 == np.arange(len(novel)) % 2).sum(), '/', len(novel))
    print('accuracy/Brier/wave MSE | add together current phase chain3 chain4 joint average')
    kinds = ('sound', 'view', 'pair', 'order', 'repeat', 'gap1', 'gap2', 'gap3',
             'noise', 'random', 'change', 'familiar', 'novel')
    cases = [(k, 4) for k in kinds] + [('stream', d) for d in (4, 16, 17, 24, 32)]
    for name, depth in cases + [('frozen', 32), ('hidden', 32)]:
        kind = 'stream' if name in ('frozen', 'hidden') else name
        freeze = 48 if name in ('familiar', 'novel', 'frozen', 'hidden') else None
        rows, ordinal = [], []
        for start in range(0, len(seeds), 8):
            count = 48 if kind in ('familiar', 'novel') else 96
            worlds = [next_world(views, sounds, s, kind, novel, count) for s in seeds[start:start+8]]
            rows.append(next_scores(core._lat, worlds, depth=depth, freeze=freeze, hide=name != 'frozen'))
            if depth == 4 or name == 'hidden':
                ordinal.extend(order_scores(core._lat.layers, w, freeze=freeze) for w in worlds)
        scores = np.concatenate(rows)[:, 48:]
        stats = scores.mean((0, 1))
        if depth != 4:
            stats = stats[-2:]
        print(name, depth, ' '.join(f'{p:.3f}/{b:.3f}/{e:.3f}' for p, b, e in stats), flush=True)
        if ordinal:
            stats = np.stack(ordinal)[:, 48:].mean((0, 1))
            print('  order | now all recurring', ' '.join(f'{p:.3f}/{b:.3f}/{e:.3f}' for p, b, e in stats),
                  flush=True)
        if kind == 'novel':
            print('joint by recording', scores[:, :, -2, 0].reshape(-1, len(novel)).mean(0).round(3))


def regions(lat, sites, energy):
    """Только наблюдение. Каждая точка вне контактов поднимается к локальному максимуму."""
    power = energy.sum(0).copy()
    power[np.asarray(sites).ravel()] = 0
    j = lat.neighbors.cpu().numpy()
    levels = np.where(lat.weights.cpu().numpy() != 0, power[j], 0)
    root = np.arange(lat.n)
    above = j[root, levels.argmax(1)]
    root = np.where((power > 0) & (power[above] > power), above, root)
    while not np.array_equal(root, root[root]):
        root = root[root]
    return np.where(power > 0, root, -1)


def regional_response(lat, sites, x, area=None, ticks=100):
    """Независимые пробы в одной замороженной геометрии, без учителя внутри поля."""
    torch, dev = torch_device()
    rows = torch.arange(len(sites), device=dev)[:, None]
    ports = torch.as_tensor(sites, device=dev)
    h = x.new_zeros((len(x), len(sites), lat.n))
    for frame in x.unbind(1):
        h = lat.step(h, area=area)
        h[:, rows, ports] = frame
    energy = 0
    for _ in range(ticks):
        h = lat.step(h, area=area)
        energy = energy + h.abs().square().sum(0)
    energy = energy / energy.sum(1, keepdim=True).clamp_min(1e-12)
    return energy.cpu().numpy()


def path_outputs(folder, lat, sites, x, roots, early):
    """Первые четыре эпизода выбирают участки. Остальные проверяют передачу при размыкании."""
    from hearing.cortex import AuditoryCortex
    from vision.imagery import VisualCortex
    torch, dev = torch_device()
    eye, ear, _ = torch.as_tensor(sites, device=dev)

    def probe(blocked=None):
        h = x.new_zeros(len(x), lat.n)
        trace = []
        for t in range(x.shape[1] + 100):
            h = lat.step(h, blocked=blocked)
            if t < x.shape[1]:
                h[:, eye] = x[:, t, 0]
            trace.append(h[:, ear])
        return h, torch.stack(trace)

    # Отдельные преобразователи калибруются на исходном H. Измеряем чувствительность,
    # не распознавание. В ходе сравнений не обновляем MM и не посылаем команды в мир.
    reference, whole = probe()
    power = whole.abs().square().sum()
    ear_out = AuditoryCortex(lat.n, k_bonds=lat.k)
    image = VisualCortex(lat.n)
    motor = BeliefCore(lat.n, k_bonds=lat.k)
    channels = ["руль", "газ"]
    for i, (h, (stem, name)) in enumerate(zip(reference, FILES[len(FILES)//2:], strict=True)):
        sr, pcm = wavfile.read(folder / (stem + ".wav"))
        pcm = pcm / 32768.
        start = max(0, np.argmax(abs(pcm)) - sr//4)
        ear_out.imprint(stem, h, wav=pcm[start:start+sr])
        image.imprint(stem, h, cv2.imread(str(folder / name)), full_frame=True)
        motor.motor_step(channels, cue=h)
        motor.motor_step(channels, reward=1 if i % 2 else -1)

    def outputs(fields):
        return (np.stack([ear_out.decode_logspec(h) for h in fields]),
                np.stack([image.imagine(h) for h in fields]).astype(float),
                np.array([list(motor.motor_read(channels, cue=h).values()) for h in fields]))

    base = outputs(reference)
    for peak in (early[0]*early[1]).argsort()[:-3:-1]:
        blocked = torch.as_tensor(roots == peak, device=dev)
        fields, bypass = probe(blocked)
        # Разность содержит все пути, хотя бы раз прошедшие через участок.
        via = whole - bypass
        cross = 2 * (via * bypass.conj()).real.sum()
        diff = [np.linalg.norm(a-b) / max(np.linalg.norm(a), 1e-12)
                for a, b in zip(base, outputs(fields))]
        print(f"  cut {peak} ({int(blocked.sum())}) | bypass {float(bypass.abs().square().sum()/power):.1%} "
              f"via {float(via.abs().square().sum()/power):.1%} cross {float(cross/power):+.1%} | "
              f"change spectrum/image/motor {np.round(diff, 3)}", flush=True)


def scan_atlas(folder, trials):
    from memory.crystal import Resonator, contact_sites, cut, lattice
    lat = lattice(2048, 32)
    points = cut(lat.n)[0]
    local = np.linalg.norm(points - points[0], axis=1).argsort(kind="stable")[:16, None]
    print(f"16 adjacent probes | predecessor strongest: "
          f"{order_probe(lat, local, range(32, 32 + trials))[-1]:.1%}", flush=True)
    listeners = [BeliefCore(lat.n, k_bonds=lat.k) for _ in range(2)]
    listeners[1].medium = Resonator(lat, contact_sites(lat.n, lat.k, spread=True), unit=np.sqrt(lat.n))
    media = all((folder / path).is_file() for stem, image in FILES for path in (image, stem + ".wav"))
    if media:
        signals = contact_signals(BeliefCore(lat.n, k_bonds=lat.k), folder, listeners)
    else:
        print("No local image/WAV set. Using random phases.")
        torch, dev = torch_device()
        a = np.random.default_rng(42).uniform(0, 2*np.pi, (8, 16, 3, lat.n))
        signals = torch.as_tensor(np.exp(1j*a), device=dev, dtype=torch.complex64)
    for spread, core in enumerate(listeners):
        medium = core.medium
        sites = medium.sites.cpu().numpy()
        x = medium.project(signals)
        x = x / x.norm(dim=(1, 3), keepdim=True).clamp_min(1e-12)
        if not media:
            for frame in x[:4].flatten(0, 1):
                medium.step(frame * medium.unit)
        for area in (None, medium.area):
            a = regional_response(lat, sites, x[:4], area)
            b = regional_response(lat, sites, x[4:], area)
            if area is None:
                baseline = b
            else:
                print(f"  relative change {np.linalg.norm(b-baseline)/np.linalg.norm(baseline):.2%}")
            roots = regions(lat, sites, a)
            mask = roots >= 0

            def pool(e):
                return np.stack([np.bincount(roots[mask], row[mask], minlength=lat.n) for row in e])

            early, late = pool(a), pool(b)
            if media and not spread and area is None:
                path_outputs(folder, lat, sites, x[4:], roots, early)
            power = late.sum(0)
            share = late[early.argmax(0), np.arange(lat.n)].sum() / power.sum()
            peaks = np.unique(roots[mask])
            print(f"spread={spread} lived={area is not None} | peaks {len(peaks)} | "
                  f"effective {power.sum()**2/(power@power):.1f} | outside {power.sum()/b.sum():.1%} | "
                  f"held-out source {share:.1%}")
            for peak in power.argsort()[:-5:-1]:
                print(f"  {peak:4d} {power[peak]/power.sum():.1%} | eye/ear/body "
                      f"{np.round(late[:, peak]/power[peak], 3)}")
        rms, hits = replay_pairs(lat, sites, x)
        print(f"joint effect {rms:.3g} | audio preference {hits}/{len(x)}", flush=True)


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
                        help="Свободная карта отклика, N порядков контрольных импульсов")
    parser.add_argument("--next", nargs="+", type=int, metavar="SEED",
                        help="Прогноз следующей волны по истории на локальных связях WaveCore")
    args = parser.parse_args()
    if args.next:
        return next_check(args.folder, args.next)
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
