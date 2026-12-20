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


def sound_frames(bc, path):
    """Одинаковое окно уха для знакомых и новых записей."""
    sr, pcm = wavfile.read(path)
    x = pcm.astype(float) / 32768.
    width = round(sr * GRAIN_S)
    start = np.clip(np.argmax(abs(x)) - 6*width, 0, len(x) - 16*width)
    prev = 0
    for z, level in SoundStream(bc, sr).feed(x[start:start+16*width]):
        yield z, level, (z - prev).sgn() * level
        prev = z * np.exp(-GRAIN_S / TAU_S)


def contact_signals(bc, folder, listeners=()):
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
        live = listeners if i < len(FILES)//2 else ()
        for core in live:
            core.input(THING, view.angle().cpu().numpy(), core.lived_to, core.lived_to + 16*GRAIN_S)
        frames = []
        for t, (z, level, sound) in enumerate(sound_frames(bc, folder / (stem + ".wav"))):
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


def phase_record(lat, sites, frames, keep, *, feedback=0., paired=False):
    """Непрерывная запись по суммарному полю. None отпускает контакты на один такт."""
    h = area = None
    j = lat.neighbors

    def coherence():
        amplitude = energy.sqrt()
        scale = amplitude[..., :, None] * amplitude[..., j]
        return flux.masked_fill(lat.weights == 0, 0) / scale.masked_fill(scale == 0, 1)

    for frame in frames:
        if h is None:
            if frame is None:
                continue
            shape = (*frame.shape[:-2], lat.n)
            energy = frame.real.new_zeros(shape)
            flux = energy.new_zeros((*shape, j.shape[1]))
            h = frame.new_zeros((*frame.shape[:-2], 2, lat.n) if paired else shape)
            if paired:
                area = flux.clone()
        h = keep * (paired_step(lat, area)(h) if paired else lat.step(h, area=area))
        if frame is not None:
            h[..., sites] = frame.unsqueeze(-3) / np.sqrt(2) if paired else frame
        # В двух слоях ребро идёт из p в q и из q в p. Суммируем оба тока.
        field = h if paired else h.unsqueeze(-2)
        energy.add_(field.abs().square().sum(-2))
        flux.add_((field[..., :, None] * field.flip(-2)[..., j].conj()).imag.sum(-3))
        if feedback:
            area = feedback * coherence()  # Только для следующего такта.
    if h is None:
        return lat.weights.new_zeros(j.shape)
    return coherence()


def phase_echo(lat, sites, current, probe, pause, keep, *, area=None):
    """F† iJ F. Только проба и след. Возвращаем волну на всех контактах во времени."""
    torch, _ = torch_device()
    length = probe.shape[-3]
    h = probe.new_zeros((*probe.shape[:-3], lat.n))
    path = []
    for t in range(length + pause):
        h = keep * lat.step(h, area=area)
        if t < length:
            h[..., sites] = probe[..., t, :, :]
        path.append(h)
    # Сопряжённый ход. Заданный вход перекрывал прежнюю волну в точках подачи.
    g = 0
    result = []
    for t in reversed(range(len(path))):
        g = g + 1j * (path[t][..., lat.neighbors] * current).sum(-1)
        if t < length:
            result.append(g[..., sites])
            g[..., sites] = 0
        if t:
            g = keep * lat.step(g, backward=True, area=area)
    return torch.stack(result[::-1], dim=-3)


def phase_mirror(lat, sites, area, probe, pause, *, restore=True):
    """Замкнутая проба. В обе стороны работает один и тот же прямой ход."""
    torch, _ = torch_device()
    h = probe.new_zeros((*probe.shape[:-3], lat.n))
    displaced = []
    for frame in probe.unbind(-3):
        h = lat.step(h, area=area)
        # Обмен с контактом обратим, если вернуть вытесненную волну.
        displaced.append(h[..., sites].conj() if restore else 0)
        h[..., sites] = frame
    for _ in range(pause):
        h = lat.step(h, area=area)
    h = h.conj()
    for _ in range(pause):
        h = lat.step(h, area=area)
    reply = []
    for outgoing in reversed(displaced):
        reply.append(h[..., sites])
        h[..., sites] = outgoing
        h = lat.step(h, area=area)
    # Квадратура отклонения от точного возврата. В пустой среде оно равно нулю.
    return 1j * (torch.stack(reply[::-1], dim=-3).conj() - probe)


def paired_step(lat, area, opposed=True):
    """Две волны. Встречный ход в базисе p,q соединяет слои через M и Mᵀ."""
    torch, _ = torch_device()
    w = lat.weights * (1 + area.square()).rsqrt()
    a = area if opposed else 1j * area
    weights = torch.stack((w*(1+a), w*(1-a)), dim=-3)

    def action(h):
        v = (h[..., lat.neighbors] * weights).sum(-1)
        return v.flip(-2) if opposed else v

    return lambda h: lat.evolve(h, action)


def cavity(lat, sites, area, probe, pause, *, boundary="open", opposed=True):
    """Непрерывный прямой ход. На выходе только волна после окончания пробы."""
    if boundary not in ("open", "closed", "delay"):
        raise ValueError(boundary)
    step = paired_step(lat, area, opposed)
    h = probe.new_zeros((*probe.shape[:-3], 2, lat.n))
    for frame in probe.unbind(-3):
        h = step(h)
        h[..., sites] = frame.unsqueeze(-3) / np.sqrt(2)
    outside = 0
    response = []
    for _ in range(pause):
        h = step(h)
        outgoing = h[..., sites]
        p, q = outgoing.unbind(-3)
        response.append((p-q) * ((1 if opposed else 1j) / np.sqrt(2)))
        if boundary != "closed":
            h[..., sites] = outside
            if boundary == "delay":
                outside = outgoing
    torch, _ = torch_device()
    return torch.stack(response, dim=-3)


def changes(x):
    """Рост, спад или покой каждой квадратуры, включая выход в тишину."""
    silence = x[:, :1] * 0
    delta = x.diff(dim=1, prepend=silence, append=silence)
    return delta.real.sign() + 1j * delta.imag.sign()


class OrderEcho:
    """Один такт на прямое следствие. Запись не вмешивается в ход по порядку."""

    def __init__(self, events, ports, links="all"):
        from memory.crystal import _covers
        torch, dev = torch_device()
        site, copies, i, j, _ = _covers(events)
        self.size = len(copies)
        contacts = site[ports]
        self.ports = torch.as_tensor(contacts, device=dev)
        if links != "all":
            direct = np.isin(i, contacts) & np.isin(j, contacts)
            select = {"direct": direct, "indirect": ~direct}[links]
            i, j = i[select], j[select]
        w = 1 / np.sqrt(np.bincount(i)[i] * np.bincount(j)[j])
        # Убираем недостижимые рёбра только после нормировки. Они не лежат
        # ни на одном пути от контакта, в том числе при сопряжённом чтении.
        active = np.zeros(self.size, bool)
        active[contacts] = True
        reached = active.copy()
        self.depth = 0
        while active[i].any():
            following = j[active[i]]
            active.fill(False)
            active[following] = True
            reached |= active
            self.depth += 1
        keep = reached[i]
        self.i, self.j = (torch.as_tensor(k[keep], device=dev) for k in (i, j))
        self.w = torch.as_tensor(w[keep], dtype=torch.float32, device=dev)
        if links == "direct":
            # Остаются только сдвинутые на такт корреляции самих входов.
            self.w.zero_()
            self.depth = 0

    def reflections(self, pulse, ticks):
        """Один импульс глаза. На каждом конце ребра отражаем относительно среднего."""
        torch, _ = torch_device()
        # У каждого провода собственный вход даже при совпадении проекций.
        src, slot = torch.where(self.ports[0, :, None] == self.i)
        dst = self.j[slot]
        degree = torch.bincount(src, minlength=pulse.shape[-1]).clamp_min(1).float()
        incoming = torch.bincount(dst, minlength=self.size).clamp_min(1).float()
        edge = pulse[:, src] / degree[src].sqrt()
        path = []
        for _ in range(ticks):
            path.append(torch.zeros_like(pulse).index_add_(1, src, edge) / degree.sqrt())
            for node, count in ((dst, incoming), (src, degree)):
                total = edge.new_zeros(len(edge), len(count)).index_add_(1, node, edge)
                edge = 2 * (total / count)[:, node] - edge
        return torch.stack(path, 1)

    def walk(self, h, reverse=False):
        i, j = (self.j, self.i) if reverse else (self.i, self.j)
        return h.new_zeros(h.shape).index_add_(-1, j, h.index_select(-1, i) * self.w)

    def record(self, frames):
        h = None
        for frame in frames:
            if h is None:
                if frame is None:
                    continue
                h = frame.new_zeros(len(frame), self.size)
                energy = self.w.new_zeros(h.shape)
                flux = self.w.new_zeros(len(frame), len(self.i))
            old, h = h, self.walk(h)
            if frame is not None:
                h.index_add_(-1, self.ports.flatten(), frame.flatten(1))
            energy += h.abs().square()
            flux += (h[:, self.j] * old[:, self.i].conj()).imag
        if h is None:
            raise ValueError("Нужен хотя бы один кадр входа")
        scale = (energy[:, self.i] * energy[:, self.j]).sqrt()
        return flux / scale.masked_fill(scale == 0, 1)

    def echo(self, trace, probe):
        """G† iJ G на соседних тактах. По исчерпании порядка поле пусто."""
        torch, _ = torch_device()
        frames = probe.unbind(1)
        h = probe.new_zeros(len(probe), self.size)
        path = []
        for t in range(len(frames) + self.depth):
            h = self.walk(h)
            if t < len(frames):
                h.index_add_(-1, self.ports.flatten(), frames[t].flatten(1))
            path.append(h)
        g = h.new_zeros(len(trace), *h.shape)
        current = 1j * trace[:, None]
        result = []
        for t in reversed(range(len(path))):
            g = self.walk(g, reverse=True)
            if t:
                g.index_add_(-1, self.j, current * path[t-1][:, self.i])
            if t+1 < len(path):
                g.index_add_(-1, self.i, -current * path[t+1][:, self.j])
            if t < len(frames):
                result.append(g[..., self.ports])
        return torch.stack(result[::-1], 2)


def lag_scores(reply, sound):
    """Ненормированная корреляция с нулём вне окна. В центре нет сдвига."""
    torch, _ = torch_device()
    length = sound.shape[1]
    scores = []
    for lag in range(1-length, length):
        left, right = max(-lag, 0), max(lag, 0)
        r = reply[:, :, left:length-right].flatten(2)
        s = sound[:, right:length-left].flatten(1)
        scores.append((r @ s.conj().T).real)
    return torch.stack(scores, -1)


def echo_check(lat, sites, x, pause=32, seed=314, novel=None, *, study=None, offsets=None):
    """Каждое фото встречается с каждым звуком ровно в одной из независимых историй."""
    torch, dev = torch_device()
    n = len(x)
    keep = np.exp(-GRAIN_S / TAU_S)
    rng = np.random.default_rng(seed)
    perm = torch.as_tensor(rng.permutation(n), device=dev)
    idx = torch.arange(n, device=dev)
    pairs = perm[(idx[:, None] + idx) % n]
    view, sound, body = x.unbind(2)
    order = rng.permutation(n).tolist()
    first = order[:n//2]

    def frames(sequence=order):
        for i in sequence:
            audio = sound[pairs[:, i]]
            yield from torch.stack((view[i].expand_as(audio), audio, body[i].expand_as(audio)), 2).unbind(1)
            for _ in range(pause):
                yield None

    def measure(label, read):
        for src, dst, expected in [(0, 1, pairs), (1, 0, pairs.argsort(1))]:
            probe = torch.zeros_like(x)
            probe[:, :, src] = x[:, :, src]
            reply = read(probe)[:, :, :, dst]
            if study == "closure":
                # Все полные окна после подачи, без подбора лучшей задержки.
                reply = reply.unfold(2, x.shape[1], 1).sum(2).transpose(-1, -2)
            reply = reply.flatten(2)
            # Кандидаты доступны только измерителю. Ничья не считается успехом.
            def wins(scores):
                target = scores.gather(2, expected[..., None]).squeeze(-1)
                rival = scores.scatter(2, expected[..., None], -torch.inf).amax(2)
                return target, target > rival

            candidates = x[:, :, dst].flatten(1)
            match = reply @ candidates.conj().T
            target, hits = wins(match.real)
            norm = reply.norm(dim=-1) * candidates.norm(dim=-1)[expected]
            by_view = hits.gather(1, pairs) if src == 1 else hits
            controls = ""
            if study == "closure":
                checks = (match.real.roll(1, 0), -match.real, match.imag, -match.imag, match.abs())
                counts = [int(wins(s)[1].sum()) for s in checks]
                controls = f"| other/−Re/Im/−Im/abs {counts} "
            if study == "order":
                controls = f"| other {int(wins(match.real.roll(1, 0))[1].sum())} "
                if dst == 1:
                    r = reply.unflatten(2, (x.shape[1], x.shape[-1]))
                    inside = (r[:, :, 1:-1].flatten(2) @ x[:, 1:-1, dst].flatten(1).conj().T).real
                    controls += f"| inside {int(wins(inside)[1].sum())} "
                    if lat.depth == 3:
                        # Два такта с каждого края могут нести отклик на границы.
                        a, b = r[:, :, 3:-3], sound[expected][:, :, 3:-3]
                        gap = (a * (b-b.flip(2)).conj()).real.sum((2, 3))
                        gap /= (a.norm(dim=(2, 3))*b.norm(dim=(2, 3))).clamp_min(1e-10)
                        controls += f"| order/ties {int((gap>1e-5).sum())}/{int((gap.abs()<=1e-5).sum())} "
            print(f"  {label} {src}→{dst} | strict top 1 {int(hits.sum())}/{n*n} "
                  f"{controls}| first {int(by_view[:, first].sum())}/{n*len(first)} "
                  f"| mean cosine {float((target / norm.clamp_min(1e-12)).mean()):.3f}", flush=True)

    def echo(label, trace, gain=0.):
        area = gain * trace[:, None] if gain else None
        measure(label, lambda p: phase_echo(lat, sites, trace[:, None], p, pause, keep, area=area))

    if study != "order":
        print(f"seed {seed} ω={lat.omega:.2f} pause {pause}", flush=True)
    if study == "closure":
        gain = 1 - keep
        area = gain * phase_record(lat, sites, frames(), keep, feedback=gain, paired=True)[:, None]
        for wall in ("open", "closed", "delay"):
            measure(wall, lambda p: cavity(lat, sites, area, p, pause, boundary=wall))
        measure("parallel", lambda p: cavity(lat, sites, area, p, pause, opposed=False))
        return
    if study == "order":
        trace = lat.record(frames())
        measure("order", lambda p: lat.echo(trace, p))
        if offsets is not None:
            for delay, eye in offsets.items():
                probe = torch.zeros_like(x)
                probe[:, :-1, 0] = eye
                scores = lag_scores(lat.echo(trace, probe)[:, :, :, 1], sound)
                best, where = scores.max(-1)
                center = sound.shape[1]-1
                hit = best.argmax(2) == pairs
                found = where.gather(2, pairs[..., None]).squeeze(-1) == center + delay
                fixed, aligned = (scores[..., k].argmax(2) == pairs for k in (center, center + delay))
                print(f"  delay {delay} | fixed {int(fixed.sum())} known {int(aligned.sum())} "
                      f"any {int(hit.sum())} joint {int((hit & found).sum())}", flush=True)
    else:
        current = phase_record(lat, sites, frames(), keep)
        echo("echo", current)
    if study == "mirror":
        from itertools import chain, repeat
        rest = repeat(None, len(first)*(x.shape[1]+pause))
        echo("rest", phase_record(lat, sites, chain(frames(first), rest, frames(order[len(first):])), keep))
        echo("repeat", phase_record(lat, sites, frames(first + order), keep))
        echo("late", current, 1.)
        echo("live", phase_record(lat, sites, frames(), keep, feedback=1.), 1.)
        gain = 1 - keep
        trace = phase_record(lat, sites, frames(), keep, feedback=gain)
        echo("weak", trace, gain)
        area = gain * trace[:, None]
        measure("mirror", lambda p: phase_mirror(lat, sites, area, p, pause))
        measure("other", lambda p: phase_mirror(lat, sites, area.roll(1, 0), p, pause))
        measure("discard", lambda p: phase_mirror(lat, sites, area, p, pause, restore=False))
    if novel is not None:
        # Ответ сопоставляется с классом того звука, который звучал с выбранным видом.
        probe = x.new_zeros((len(novel), *x.shape[1:]))
        probe[:, :, 1] = novel
        if study == "order":
            response = lat.echo(trace, probe)
        elif study == "mirror":
            response = phase_mirror(lat, sites, area, probe, pause)
        else:
            response = phase_echo(lat, sites, current[:, None], probe, pause, keep)
        scores = (response[:, :, :, 0].flatten(2) @ view.flatten(1).conj().T).real
        labels = torch.as_tensor([int(stem.endswith("-5")) for stem, _ in FILES], device=dev)
        expected = torch.as_tensor([int(stem.endswith("-5")) for stem in CHECK], device=dev)
        chosen = scores.argmax(2)
        correct = labels[pairs.gather(1, chosen)] == expected
        other = labels[pairs.gather(1, chosen.roll(1, 0))] == expected
        direct = (novel.flatten(1) @ sound.flatten(1).conj().T).real.argmax(1)
        print(f"  unseen audio → image class {int(correct.sum())}/{chosen.numel()} "
              f"| other {int(other.sum())}/{chosen.numel()} "
              f"| nearest audio {int((labels[direct] == expected).sum())}/{len(novel)}", flush=True)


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


def novel_audio(core, folder):
    paths = [folder / (stem + ".wav") for stem in CHECK]
    if not all(path.is_file() for path in paths):
        return None
    torch, _ = torch_device()
    sounds = [torch.stack([v for _, _, v in sound_frames(core, path)]) for path in paths]
    novel = core.medium.project(torch.stack(sounds))
    return novel / novel.norm(dim=(1, 2), keepdim=True).clamp_min(1e-12)


def order_check(core, x, novel, seeds):
    """События и часы фиксированы. Меняем пространственную метрику и расположение входов."""
    from memory.crystal import TAU as t, cut
    points, shadow = cut(core.n)
    time = points[:, 0]
    # Ортонормированные столбцы. Шесть осей икосаэдра дополняют три исходных.
    ico = np.array([[1, t, 0], [-1, t, 0], [0, 1, t], [0, -1, t], [t, 0, 1], [t, 0, -1]]) / np.sqrt(2*(1+t*t))
    mixed = (shadow[:, 1:4] + shadow[:, 4:] @ ico) / np.sqrt(2)
    # Плоскость пяти направлений, без генерации новой мозаики Пенроуза.
    angle = 2*np.pi*np.arange(5)/5
    star = np.stack((np.cos(angle), np.sin(angle)), 1) * np.sqrt(2/5)
    five = np.column_stack((shadow[:, [1, 2, 4, 5, 6]] @ star, shadow[:, 3])).round(10)
    rotation = np.linalg.qr(np.random.default_rng(42).standard_normal((9, 3)))[0]
    # Одинаковая ожидаемая квадратичная длина с проекцией девяти осей на три.
    s = shadow[:, 1:] / np.sqrt(3)
    fixed = core.medium.sites.cpu().numpy()
    events = changes(x)
    unseen = changes(novel) if novel is not None else None
    # Контроль длительности. Энергия двух границ неподвижного вида за всю фиксацию.
    held = events.clone()
    held[:, :-1, 0] = events[:, :1, 0] * np.sqrt(2 / x.shape[1])
    held[:, -1, 0] = 0
    for seed in seeds:
        rng = np.random.default_rng([seed, 1])
        ports = rng.permutation(core.n)[:fixed.size].reshape(fixed.shape)
        simultaneous = rng.permutation(np.flatnonzero(time == 0))[:fixed.size].reshape(fixed.shape)

        def run(label, coords, contact, drive=events, check=None, *, links="all", delays=()):
            channel = OrderEcho(np.column_stack((time, coords)), contact, links)
            print(f"seed {seed} {label} | sites {channel.size} edges {len(channel.i)} depth {channel.depth}", flush=True)

            def measure(mode, inputs, novel=None, offsets=None):
                print(f"  {mode}", flush=True)
                # После последнего достижимого слоя дальнейшая тишина ничего не меняет.
                echo_check(channel, contact, inputs, pause=max(1, channel.depth), seed=seed,
                           novel=novel, study="order", offsets=offsets)

            if not delays:
                measure("input", drive, check)
                return
            # Одинаковая энергия вида, один импульс и естественный ход на его рёбрах.
            length = x.shape[1]
            path = channel.reflections(events[:, 0, 0], length + max(delays))
            energy = events[:, :, 0].norm(dim=(1, 2), keepdim=True)
            probes = {}
            for k in delays:
                y = path[:, k:k+length]
                probes[k] = y * (energy / y.norm(dim=(1, 2), keepdim=True).clamp_min(1e-12))
            moving = held.clone()
            moving[:, :-1, 0] = probes[0]
            if unseen is not None:
                # Отдельная запись четырёх пар с идентичными краями. Внутри каждой
                # пары различается только порядок уже спроецированных изменений.
                ids = np.random.default_rng([seed, 2]).permutation(len(unseen))[:4]
                twins = unseen[ids].repeat_interleave(2, dim=0)
                twins[1::2, 3:-3] = twins[1::2, 3:-3].flip(1)
            for mode, inputs in (("edges", events), ("held", held), ("reflected", moving)):
                measure(mode, inputs, check, probes if mode == "reflected" and len(delays) > 1 else None)
                if unseen is not None:
                    other = inputs.clone()
                    other[:, :, 1] = twins
                    measure(mode+" twins", other)

        run("3+1 fixed", points[:, 1:4], fixed)
        run("3+1", points[:, 1:4], ports)
        run("9D", points[:, 1:] / np.sqrt(3), ports)
        run("shadow fixed", s, fixed)
        run("shadow analog", s, ports, x, novel)
        run("shadow", s, ports, events, unseen)
        run("direct", s, ports, links="direct")
        run("indirect", s, ports, links="indirect")
        # Все входы на одном срезе. Прямых причинных рёбер между ними нет.
        for name, coords in (("3+1", points[:, 1:4]), ("shadow", s), ("unscaled", shadow[:, 1:]),
                             ("five", five), ("random", shadow[:, 1:] @ rotation), ("ico", mixed)):
            run("slice "+name, coords, simultaneous, events, unseen if name == "ico" else None,
                delays=(0, 1, 2, 4, 8) if name == "ico" else (0,))


def scan_atlas(folder, trials=1, *, seeds=None, study="mirror"):
    from memory.crystal import Resonator, contact_sites, cut, lattice
    lat = lattice(2048, 32)
    # Среднеквадратичная начальная скорость импульса за зерно равна единице.
    rate = float(lat.local_rate().square().mean().sqrt())
    fast = lattice(lat.n, lat.k, omega=lat.omega / (GRAIN_S * rate), order=24)
    if seeds:
        core = BeliefCore(lat.n, k_bonds=lat.k)
        x = core.medium.project(contact_signals(core, folder))
        x = x / x.norm(dim=(1, 3), keepdim=True).clamp_min(1e-12)
        if study == "order":
            return order_check(core, x, novel_audio(core, folder), seeds)
        novel = novel_audio(core, folder) if study == "mirror" else None
        for seed in seeds:
            echo_check(fast, core.medium.sites, x, seed=seed, study=study, novel=novel)
        return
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
        if not spread:
            echo_check(fast, medium.sites, x, novel=novel_audio(core, folder) if media else None)
            echo_check(fast, medium.sites, x, pause=0)
            echo_check(lat, medium.sites, x)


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
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--mirror", nargs="+", type=int, metavar="SEED",
                       help="Перестройка связей и возврат волны на локальных фото и WAV")
    study.add_argument("--closure", nargs="+", type=int, metavar="SEED",
                       help="Встречные волны и обмен на контактах без разворота пробы")
    study.add_argument("--order", nargs="+", type=int, metavar="SEED",
                       help="Поток изменений на прямых рёбрах порядка, разные проекции и контакты")
    args = parser.parse_args()
    host_threads()
    if args.order:
        return scan_atlas(args.folder, seeds=args.order, study="order")
    if args.closure:
        return scan_atlas(args.folder, seeds=args.closure, study="closure")
    if args.mirror:
        return scan_atlas(args.folder, seeds=args.mirror)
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
