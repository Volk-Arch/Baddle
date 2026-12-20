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


def phases(frames):
    """Текущая фаза каждого контакта. При нулевой амплитуде нет входа."""
    for frame in frames:
        yield frame.sgn()


def quadrants(z):
    """Положение каждой квадратуры относительно покоя."""
    return z.real.sign() + 1j * z.imag.sign()


def changes(frames):
    """Контроль из прежнего опыта. Знаки приращений двух квадратур."""
    previous = 0
    for frame in frames:
        delta = frame - previous
        previous = frame
        yield quadrants(delta)


class EdgeHistory:
    """Сжатые разности по всем парам тактов a < b. Одни часы для всей среды."""

    def __init__(self, order):
        self.i, self.j = order.i, order.j
        self.ticks = 0
        self.mean = self.energy = self.cross = 0

    def extend(self, sent, received):
        # Сумма Δy·conj(Δx) по парам равна T × сумме центрированных произведений.
        # Множитель T сокращается. Считаем за один проход, без списка пар.
        torch, _ = torch_device()
        self.ticks += 1
        delta = torch.stack((sent, received)) - self.mean
        self.mean = self.mean + delta / self.ticks
        weight = (self.ticks - 1) / self.ticks
        self.energy = self.energy + weight * delta.abs().square()
        self.cross = self.cross + weight * delta[1, :, self.j] * delta[0, :, self.i].conj()

    def overlap(self):
        if not self.ticks:
            raise ValueError("Нужен хотя бы один кадр входа")
        scale = (self.energy[0, :, self.i] * self.energy[1, :, self.j]).sqrt()
        return self.cross / scale.masked_fill(scale == 0, 1)


class OrderEcho:
    """Волны на прямых следствиях причинного порядка."""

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

    def walk(self, h, reverse=False, transfer=None):
        i, j = (self.j, self.i) if reverse else (self.i, self.j)
        w = self.w if transfer is None else transfer
        return h.new_zeros(h.shape).index_add_(-1, j, h.index_select(-1, i) * (w.conj() if reverse else w))

    def fields(self, frames):
        h = None
        for frame in frames:
            if h is None:
                if frame is None:
                    continue
                h = frame.new_zeros(*frame.shape[:-2], self.size)
            old, h = h, self.walk(h)
            if frame is not None:
                h.index_add_(-1, self.ports.flatten(), frame.flatten(-2))
            yield old, h

    def record(self, frames):
        """В открытом ходе читается только ток."""
        return self.overlap(self.fields(frames)).imag.contiguous()

    def overlap(self, pairs):
        history = EdgeHistory(self)
        for sent, received in pairs:
            history.extend(sent, received)
        return history.overlap()

    def direction(self, frames):
        """Знак последовательности на общих следствиях входов. Кадры — фазы или покой."""
        torch, _ = torch_device()
        contact = torch.isin(self.i, self.ports.flatten())
        degree = torch.bincount(self.j[contact], minlength=self.size).clamp_min(1)
        share = contact / degree[self.j]
        prev = transfer = torch.zeros_like(self.w)
        arrived = self.w.new_zeros(self.size)
        cross = energy = 0
        for frame in frames:
            x = frame.new_zeros(len(frame), self.size)
            x.index_add_(-1, self.ports.flatten(), frame.flatten(1))
            y = self.walk(x)
            # A†D − D†A на истории строго до кадра. Обе ветви знают одно прошлое.
            direct = self.walk(self.walk(x, transfer=transfer), reverse=True)
            inverse = self.walk(y, reverse=True, transfer=transfer)

            # Доля пришедших контактов. В тишине у этого узла нет нового соседа.
            power = x.abs().square()
            p = self.walk(power, transfer=share).clamp_max(1)
            a, b, step = x[:, self.i], y[:, self.j], p[:, self.j]
            cross = cross + step * (b * prev.conj() - arrived[..., self.j] * a.conj())
            prev = prev + step * (a - prev)
            arrived = arrived + p * (y - arrived)
            energy = energy + torch.stack((power, y.abs().square()))
            scale = (energy[0, :, self.i] * energy[1, :, self.j]).sqrt()
            transfer = self.w * cross / scale.masked_fill(scale == 0, 1)
            yield (direct - inverse)[:, self.ports]

    def stream(self, frames):
        """Обмен на движущихся модах истории. Один отклик на каждый кадр."""
        history = EdgeHistory(self)
        forward = back = previous = 0
        transfer = self.w.new_zeros(self.w.shape)
        for frame in frames:
            incident = frame.new_zeros(len(frame), self.size)
            incident.index_add_(-1, self.ports.flatten(), frame.flatten(1))
            incident += forward
            change = incident - back

            # B = Q†P известен до прихода кадра. Приёмник забирает проекцию Q
            # и передаёт её на следующий такт. Обратно идёт отражённый остаток.
            forward = self.walk(change, transfer=transfer)
            back = self.walk(forward, reverse=True, transfer=transfer) - incident

            # Новый отсчёт дополняет историю на обоих концах. Старое поле
            # ортогонально новому направлению, переносим его в новый базис P.
            history.extend(incident, self.walk(change))
            energy = history.energy[0]
            back *= (previous / energy.masked_fill(energy == 0, 1)).sqrt()
            previous = energy
            transfer = self.w * history.overlap()
            yield back[:, self.ports]

    def circulate(self, frames, overlap=None):
        """Внешняя волна входит на отправлении. После её прекращения ход обратим."""
        # P и Q вкладывают отправления и приходы в пространство (ребро, пара тактов).
        # B = Q†P. Вместо двух отражений полного поля достаточно его проекций u, v.
        transfer = None if overlap is None else self.w * overlap
        u = v = None
        for frame in frames:
            if frame is not None:
                x = frame.new_zeros(*frame.shape[:-2], self.size)
                x.index_add_(-1, self.ports.flatten(), frame.flatten(-2))
                y = self.walk(x, transfer=transfer)
                u, v = (x, y) if u is None else (u + x, v + y)
            if u is None:
                continue
            yield u, v
            u = 2 * self.walk(v, reverse=True, transfer=transfer) - u
            v = 2 * self.walk(u, transfer=transfer) - v

    def closed(self, overlap, probe):
        """Один импульс. Пробу видим на контактах после каждого полного оборота."""
        from itertools import chain, repeat
        # Общие пробы либо свой набор проб у каждой истории, как в echo.
        probe = probe.expand(len(overlap), *probe.shape[-3:])
        turns = self.circulate(chain((probe,), repeat(None)), overlap[:, None])
        next(turns)  # В момент подачи оборота ещё не было.
        for u, _ in turns:
            yield u[..., self.ports]

    def read(self, trace, frames):
        """G† iJ G. Ответ за t готов к t + depth + 1, без разворота записи."""
        from collections import deque
        current = 1j * trace[:, None]
        sources = deque(maxlen=self.depth + 1)
        before = None
        for old, h in self.fields(frames):
            if before is not None:
                # Источник за предыдущий такт зависит от двух соседних полей.
                b = h.new_zeros(len(trace), *h.shape[-2:])
                b.index_add_(-1, self.j, current * before[..., self.i])
                b.index_add_(-1, self.i, -current * h[..., self.j])
                sources.append(b)
                if len(sources) == sources.maxlen:
                    reverse = reversed(sources)
                    g = next(reverse)
                    for earlier in reverse:
                        g = earlier + self.walk(g, reverse=True)
                    yield g[..., self.ports]
            before = old

    def finite(self, stream):
        """Доставляем последние следствия только после конца всего потока."""
        from itertools import chain, repeat
        torch, _ = torch_device()
        rest = repeat(torch.zeros_like(stream[..., 0, :, :]), self.depth + 1)
        return chain(stream.unbind(-3), rest)

    def echo(self, trace, probe, encode=iter):
        torch, _ = torch_device()
        return torch.stack(list(self.read(trace, encode(self.finite(probe)))), 2)


def echo_check(lat, sites, x, pause=32, seed=314, novel=None, *, study=None):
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
            print(f"  {label} {src}→{dst} | strict top 1 {int(hits.sum())}/{n*n} "
                  f"{controls}| first {int(by_view[:, first].sum())}/{n*len(first)} "
                  f"| mean cosine {float((target / norm.clamp_min(1e-12)).mean()):.3f}", flush=True)

    def echo(label, trace, gain=0.):
        area = gain * trace[:, None] if gain else None
        measure(label, lambda p: phase_echo(lat, sites, trace[:, None], p, pause, keep, area=area))

    print(f"seed {seed} ω={lat.omega:.2f} pause {pause}", flush=True)
    if study == "closure":
        gain = 1 - keep
        area = gain * phase_record(lat, sites, frames(), keep, feedback=gain, paired=True)[:, None]
        for wall in ("open", "closed", "delay"):
            measure(wall, lambda p: cavity(lat, sites, area, p, pause, boundary=wall))
        measure("parallel", lambda p: cavity(lat, sites, area, p, pause, opposed=False))
        return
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
        if study == "mirror":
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


def peak_orders(folder, seeds):
    """Вместо кодов 10D только отношение строгого прошлого на пиках полос уха."""
    from scipy.spatial.distance import cdist
    from body.anatomy import Anatomy
    from hearing.stream import Cochlea
    from house.laws import BODY_HZ
    from memory.crystal import CrystalBody
    torch, _ = torch_device()
    body = CrystalBody(5)
    xyz = body.xyz[Anatomy(body).inputs['ear']]
    peaks = []
    for stem in [name for name, _ in FILES] + CHECK:
        sr, x = wavfile.read(folder / (stem+'.wav'))
        peaks.append([np.argmax(abs(w))*BODY_HZ/sr for w in Cochlea(sr).bands(x / 32768.)])
    t = np.asarray(peaks)
    past = t[:, :, None] - t[:, None, :] > cdist(xyz, xyz)
    bank = torch.as_tensor(past.reshape(len(t), -1), dtype=torch.float32)

    def encode(x, _reference=False):
        rows = np.ascontiguousarray(x, dtype=np.int8)
        return rows.view(f'S{len(xyz)}'), rows

    n = len(FILES)
    for kind in ('pair', 'order', 'gap3', 'random', 'familiar', 'novel'):
        freeze = 48 if kind in ('familiar', 'novel') else None
        worlds = (next_world(bank[n:2*n], bank[:n, None], s, kind, bank[2*n:], freeze or 96) for s in seeds)
        stats = np.stack([_score_order(w, encode, freeze)[48:] for w in worlds]).mean((0, 1))
        print('peaks', kind, ' '.join(f'{p:.3f}/{b:.3f}/{e:.3f}' for p, b, e in stats), flush=True)


def causal_mass(energy, distance):
    """Масса пар событий s→t в строгом конусе, по двум контактам. Время в отсчётах."""
    past = np.vstack([np.zeros(energy.shape[1]), energy.cumsum(0)])
    lag = np.floor(distance).astype(int)
    mass = np.zeros_like(distance, dtype=float)
    for d in np.unique(lag):
        if d < len(energy):
            pairs = energy[d:].T @ past[:len(energy)-d]
            mass[lag == d] = pairs[lag == d]
    return mass


def order_parts(mass):
    """Сумма и разность направлений. Амплитуда пары делится пропорционально её вкладам."""
    back = mass.swapaxes(-2, -1)
    together = np.sqrt(mass + back)
    turn = np.divide(mass-back, together, out=np.zeros_like(together), where=together > 0)
    return together, turn


def energy_path(energy, steps, measure='bands'):
    """Спектр вдоль истории. Каждая непустая полоса проходит путь от 0 до 1."""
    path = np.vstack([np.zeros(energy.shape[1]), energy.cumsum(0)])
    total = path[-1].sum()
    if total == 0:
        return np.zeros((steps, energy.shape[1]))
    if measure == 'bands':
        coordinate = path @ np.divide(1., path[-1], out=np.zeros_like(path[-1]), where=path[-1] > 0)
    elif measure == 'energy':
        coordinate = path.sum(1)
    elif measure == 'clock':
        coordinate = np.arange(len(path))
    else:
        raise ValueError(measure)
    cuts = np.linspace(0, coordinate[-1], steps+1)
    sampled = np.stack([np.interp(cuts, coordinate, band) for band in path.T], axis=1)
    return np.sqrt(np.diff(sampled, axis=0).clip(0) / total)


def window_overlap(points, radius):
    """Доля пересечения пространственных шаров одинакового радиуса."""
    from scipy.spatial.distance import cdist
    x = cdist(points, points) / (2*radius)
    return np.maximum(1-x, 0)**2 * (1+x/2)


def continuation(context, sound, target, probes, queries):
    """Из (вид, звук) прогнозируем следующую сетчатку. Все входные векторы единичные.
    Произведение перекрытий равно перекрытию тензорных произведений двух приходов.
    """
    from scipy.linalg import solve_triangular
    gram = (context @ context.T) * (sound @ sound.T)
    errors = solve_triangular(gram, target, lower=True, unit_diagonal=True)
    # Обычный отклик и среднее состояний после каждого показа.
    count = len(errors)
    weight = np.arange(count, 0, -1)[:, None] / count
    return np.einsum('pi,qi,kij->kpqj', probes @ context.T, queries @ sound.T,
                     np.stack([errors, errors*weight]), optimize=True)


def transfer_trials(views, audio, labels, folds, seeds, *, shuffled=False, groups=None):
    """У каждой записи своя тестовая группа. В обоих контекстах память заморожена."""
    scores = np.empty((len(seeds), len(labels), 2, 3))
    if groups is None:
        groups = np.zeros_like(labels)
    for f in np.unique(folds):
        test = folds == f
        train = [[np.flatnonzero(~test & (labels == c) & (groups == g)) for c in (0, 1)]
                 for g in np.unique(groups)]
        for row, seed in enumerate(seeds):
            rng = np.random.default_rng(seed)
            i, j = rng.integers(0, 2, (2, 48))
            # В смешанном опыте чередуем одиночные записи и пары. Группу видит только мир.
            ids = np.empty_like(j)
            for g, (left, right) in enumerate(train):
                slots = slice(g, None, len(train))
                size = len(j[slots])
                ids[slots] = np.where(j[slots], rng.choice(right, size), rng.choice(left, size))
            v = views[rng.permutation(len(views))]
            targets = v[-2:]
            outcome = i ^ j ^ (seed % 2)
            if shuffled:
                rng.shuffle(outcome)
            pred = continuation(v[i], audio[ids], targets[outcome], v[:2], audio[test])
            y = np.arange(2)[:, None] ^ labels[test] ^ (seed % 2)
            delta = targets[1]-targets[0]
            p = np.clip((pred-targets[0]) @ delta / (delta @ delta), 0, 1)
            hit = np.where(p == .5, .5, (p > .5) == y)
            mse = ((pred-targets[y])**2).sum(-1)
            scores[row, test] = np.stack([hit, (p-y)**2, mse], -1).mean(1).transpose(1, 0, 2)
    return scores.mean(0)


def transfer_check(folder, seeds):
    from scipy.optimize import brentq
    from scipy.spatial.distance import cdist
    from body.anatomy import Anatomy
    from hearing.stream import Cochlea
    from house.laws import BODY_HZ, unit_rows
    from memory.crystal import CrystalBody
    from scripts.render import look as fixate
    from vision.optics import frames

    measures = ('bands', 'energy', 'clock')

    def unit(x):
        return unit_rows(np.asarray(x).reshape(len(x), -1))

    paths = [folder/(s+'.wav') for s in [name for name, _ in FILES] + CHECK]
    paths += sorted((folder/'esc-fresh').glob('[1-4]-*-[05].wav'))
    if len({p.stem.split('-')[1] for p in paths}) != len(paths):
        raise ValueError("Нужна одна запись на исходный файл ESC-50")
    labels = np.array([int(p.stem.endswith('-5')) for p in paths])
    folds = np.array([int(p.stem[0]) for p in paths])
    body = CrystalBody(5)
    organs = Anatomy(body)
    ear = organs.inputs['ear']
    xyz, shadow = body.xyz[ear], body.shadow[ear]
    distance = cdist(xyz, xyz)
    pictures = []
    for _, name in FILES:
        image = cv2.imread(str(folder/name))
        if image is None:
            raise FileNotFoundError(folder/name)
        frame = image[:, :, ::-1].copy()
        v = organs.retina(fixate(default_eye(), frames(frame), (0., 0.)))
        pictures.append(np.r_[v.real, v.imag])
    views = unit(pictures)
    peaks, raw, directed, scrambled, flat = [], [], [], [], []
    for path in paths:
        sr, pcm = wavfile.read(path)
        if pcm.ndim != 1 or pcm.dtype != np.int16 or not pcm.any():
            raise ValueError(f"Нужен непустой моно PCM16 в {path}")
        bands = np.abs(np.stack(list(Cochlea(sr).bands(pcm/32768.)), 1))
        if bands.shape[1] != len(ear):
            raise ValueError(f"Не все контакты уха доступны при {sr} Гц в {path}")
        t = np.argmax(bands, 0)*BODY_HZ/sr
        peaks.append(t[:, None]-t[None, :] > distance)
        edges = np.rint(np.arange(round(len(pcm)*BODY_HZ/sr))*sr/BODY_HZ).astype(int)
        energy = np.add.reduceat(bands**2, edges, axis=0)
        raw.append(energy)
        energy = energy / energy.sum()
        directed.append(causal_mass(energy, distance))
        flat.append(causal_mass(energy, np.zeros_like(distance)))
        scrambled.append(causal_mass(np.random.default_rng(277).permutation(energy), distance))
    a, m = np.array([e.sum(0)/e.sum() for e in raw]), np.array(directed)
    together, turn = order_parts(m)
    cues = dict(peak=peaks, spectrum=np.sqrt(a), pairs=np.sqrt(a[:, :, None]*a[:, None, :]),
                together=together, turn=turn, joint=together+turn, flat=sum(order_parts(np.stack(flat))),
                shuffled=sum(order_parts(np.stack(scrambled))))
    for name in measures:
        cues[name] = [energy_path(e, 32, name) for e in raw]
    # Сглаживание меняет только чтение. Конус всегда измерен в координатах тела.
    r = body._radius
    strength = np.linalg.norm(window_overlap(xyz, r))
    match = brentq(lambda rad: np.linalg.norm(window_overlap(shadow, rad)) - strength, r/100, r)
    random = np.random.default_rng(277).permutation(shadow)
    for name, points, radius in [('space', xyz, r), ('shadow', shadow, r), ('permuted', random, r),
                                 ('matched', shadow, match), ('permuted matched', random, match)]:
        overlap = window_overlap(points, radius)
        eig, basis = np.linalg.eigh(overlap)
        root = (basis*np.sqrt(eig.clip(0))) @ basis.T
        cues[name] = root @ cues['joint'] @ root

    def report(name, stats, truth):
        both = np.mean([stats[truth == c].mean(0) for c in (0, 1)], 0)
        print(name, ' '.join(f'{p:.3f}/{b:.3f}/{e:.3f}' for p, b, e in both), flush=True)

    print(f'{len(paths)} recordings | fast, average | balanced accuracy / Brier / squared image error')
    for name, cue in [*cues.items(), ('wrong outcomes', cues['joint'])]:
        report(name, transfer_trials(views, unit(cue), labels, folds, seeds, shuffled=name == 'wrong outcomes'), labels)

    # Между записями больше диаметра уха. Каждый отсчёт второй слышит всю первую.
    # В обоих порядках те же записи и та же группа. Ни один источник не пересекает границу проверки.
    i, j = np.nonzero((labels[:, None] == 0) & (labels[None, :] == 1) & (folds[:, None] == folds[None, :]))

    def sequence(word):
        past, mass = np.zeros_like(a[i]), np.zeros_like(m[i])
        for letter in word:
            k = i if letter == 'A' else j
            mass += m[k] + a[k, :, None]*past[:, None, :]
            past += a[k]
        return mass

    order, split = np.repeat([0, 1], len(i)), np.tile(folds[i], 2)
    for words in [('AB', 'BA'), ('AABA', 'ABAA'), ('AABBAA', 'ABAABA')]:
        print(len(i), 'pairs', *words)
        left, right = map(sequence, words)
        same, arrow = order_parts(np.concatenate([left, right]))
        # Одинаковые записи в разном порядке. Для пути без выравнивания
        # сначала соединяем исходные энергии, затем один раз строим координату.
        trials = dict(together=same, turn=arrow, joint=same+arrow, equal=[])
        trials.update({name: [] for name in measures})
        for word in words:
            for dog, cat in zip(i, j):
                parts = [raw[dog if letter == 'A' else cat] for letter in word]
                trials['equal'].append(energy_path(np.vstack([p/p.sum() for p in parts]), 32, 'energy'))
                joined = np.vstack(parts)
                for name in measures:
                    trials[name].append(energy_path(joined, 32, name))
        for name, cue in trials.items():
            report(name, transfer_trials(views, unit(cue), order, split, seeds), order)
        if words[0] == 'AB':
            for name in ('joint', 'bands'):
                combined = unit(np.concatenate([cues[name], trials[name]]))
                mixed = transfer_trials(views, combined, np.r_[labels, order], np.r_[folds, split], seeds,
                                        groups=np.arange(len(combined)) >= len(labels))
                report(name+' mixed class', mixed[:len(labels)], labels)
                report(name+' mixed order', mixed[len(labels):], order)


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
    peak_orders(folder, seeds)


def history_response(ear, eye, *, start=0, interval=110, lag=0, pause=350, duration=125):
    """Две перестановки, две пробы и пять производных на одном порядке 3+1.
    Строки результата — всё тело с выходами и только выходы. Столбцы —
    две накопленные плотности, разность мгновенных, две со снятым собственным вкладом.
    """
    from body.anatomy import Anatomy
    from memory.crystal import CrystalBody
    if not (np.isfinite(start+interval+lag+pause+duration) and 0 <= start and
            0 <= lag < interval and pause >= 0 and duration > 0):
        raise ValueError("Нужны упорядоченные моменты опыта")
    body = CrystalBody(5, probes=15)
    a = Anatomy(body)
    ear, eye = np.asarray(ear), np.asarray(eye)
    ea, vi = a.inputs["ear"], a.inputs["eye"]
    if ear.shape != (2, len(ea)) or eye.shape != (2, len(vi)):
        raise ValueError("Нужны две пары сигналов на контактах уха и глаза")
    mass = np.zeros((len(body.xyz), 2))
    vector = np.zeros_like(mass)
    emitted, work = np.zeros(5), np.zeros(5)

    # 0:2 — истории, 2:4 — пробы, 4:9 — их вариации, 9:15 — две тройки направлений.
    def enter(sites, z):
        xyz = body.xyz[sites]
        normal = -np.sign(xyz) * np.eye(3)[np.argmax(abs(xyz), axis=1)]
        body._pending[sites, :2] += z
        body._pending[sites, 9:] += (z[:, :, None]*normal[:, None, :]).reshape(len(sites), -1)

    def observe(t, z):
        emitted[:] -= (z[3].conj() * z[4:9]).imag

    for site in np.concatenate(list(a.outputs.values())):
        body.outlet(site, observe)

    def advance(t):
        while body.time < t:
            _, ids = body.step()
            intensity = abs(body._field[ids])**2
            mass[ids] += intensity[:, :2]
            vector[ids] += intensity[:, 9:].reshape(-1, 2, 3).sum(2)

    # Поля двух историй идут независимо. Меняется только порядок образов.
    body.advance(start)
    for i in range(2):
        advance(start + i*interval)
        enter(ea, np.repeat(ear[i, :, None], 2, axis=1))
        advance(start + i*interval + lag)
        enter(vi, eye[[i, 1-i]].T)
    advance(start + interval + lag + pause)

    # В пробах нет остатка от показа. Старые волны нужны только третьему контролю.
    body._pending[ea, 2] = ear[0] - ear[1]
    body._pending[vi, 3] = eye[0] - eye[1]
    stop = body.time + duration
    while body.time < stop:
        _, ids = body.step()
        h, g, x, y = body._field[ids, :4].T
        rate = np.column_stack((mass[ids], abs(h)**2 - abs(g)**2, mass[ids]-vector[ids]))
        # Производная exp(-i ε rate) при ε = 0. Поправка остаётся на месте
        # до следующей встречи и распространяется тем же рассеянием.
        body._field[ids, 4:9] -= 1j * rate * x[:, None]
        work += rate.T @ (x*y.conj()).real
    full = emitted.copy()
    for z in (body._field, body.flight):
        full -= (z[:, 3].conj() @ z[:, 4:9]).imag
    # Изометрия даёт независимое чтение по локальным встречам.
    np.testing.assert_allclose(full, work, atol=1e-12, rtol=1e-10)
    return np.stack((full, emitted))


def history_stream(ear, eye, start):
    """Две сцены по 500 мс. Одна и та же проба разностей на разных участках порядка."""
    from memory.crystal import CrystalBody, TAU
    from body.anatomy import Anatomy
    body = CrystalBody(5, probes=7)
    a = Anatomy(body)
    for sites in a.outputs.values():
        for site in sites:
            body.outlet(site, lambda t, z: None)
    ea, vi = a.inputs["ear"], a.inputs["eye"]
    sound, image = ear[0]-ear[1], eye[0]-eye[1]

    def cycle(t0, record=False):
        body._field.fill(0)
        body._pending.fill(0)
        body.flight.fill(0)
        body.advance(t0)
        m = np.zeros((len(body.xyz), 4))
        for t in range(1350 if record else 1351):
            i, j = divmod(t, 500)
            if record and i < 2:
                if j < len(sound):
                    body._pending[ea, 0] += ear[i, j]
                if j % 50 == 0:
                    body._pending[vi, 1:3] += eye[[i, 1-i]].T
            for d in (0, 1):
                if 0 <= t-d < 1000:
                    j = (t-d) % 500
                    if j < len(sound):
                        body._pending[ea, 3+d] += sound[j]
                    if j % 50 == 0:
                        body._pending[vi, 5+d] += image
            while body.time < t0+t+1:
                _, ids = body.step()
                z = body._field[ids]
                # При перпендикулярных нормалях след равен 2 Re(ухо* глаз).
                if record:
                    m[ids, :2] += 2*(z[:, :1].conj()*z[:, 1:3]).real
                m[ids, 2:] += (z[:, 3:5].conj()*z[:, 5:]).real * [t < 1350, t > 0]
        return m

    # Первый сдвиг √τ τ^k длиннее всего показа. Вторая кратность
    # оставляет время для контроля сразу после показа. У часов нет сброса.
    period = np.sqrt(TAU)
    while period < 1350:
        period *= TAU
    trace = cycle(start, True)
    q = np.column_stack((trace[:, 2], cycle(start+1350)[:, 2], cycle(start+2*period)[:, 2:]))
    return q.T @ trace[:, :2]


def history_check(folder, seeds):
    """Одиночные импульсы и поток на контактах, по две перестановки на старт."""
    from scipy.signal import resample_poly
    from body.anatomy import Anatomy
    from hearing.cochlea import SR, CHANNELS
    from hearing.stream import Cochlea
    from memory.crystal import CrystalBody
    from scripts.render import look as fixate
    from vision.optics import frames

    def run(pair, name):
        for lag in (0, 40):
            trials = []
            for seed in seeds:
                x, y = pair(np.random.default_rng(seed), seed % 2)
                trials.append(history_response(x, y, start=40 + seed*19 % 127, lag=lag))
            direct, swapped, live, first, second = np.stack(trials).T
            single = (direct > 0).sum(1) + (swapped < 0).sum(1)
            jointly = (first > 0).sum(1) + (second < 0).sum(1)
            print(f"{name} lag={lag} n={len(seeds)} | full, ports | paired {(direct > swapped).sum(1)} "
                  f"| live {(live > 0).sum(1)} | single / {2*len(seeds)} {single} | normal {jointly}", flush=True)

    a = Anatomy(CrystalBody(5))
    run(lambda rng, _: [np.exp(2j*np.pi*rng.random((2, n)))/np.sqrt(n)
                        for n in (len(a.inputs["ear"]), len(a.inputs["eye"]))], "phase")
    audio, pics = [], []
    stems = sorted([f for f, _ in FILES] + CHECK)
    if not all((folder / p).is_file() for p in [s+".wav" for s in stems] + [p for _, p in FILES]):
        print("Для опыта с записями нужны локальные WAV и фото из FILES и CHECK")
        return
    for stem in stems:
        sr, x = wavfile.read(folder / (stem + ".wav"))
        x = resample_poly(x.astype(float)/32768., SR, sr)
        width = round(.48*SR)
        i = (len(x)-width)//2
        bands = np.zeros((480, CHANNELS), complex)
        list(Cochlea().bands(x[i:i+width], bands))
        if np.any(bands):
            audio.append(bands)
    for name in sorted((p for _, p in FILES), key=str.lower):
        frame = cv2.imread(str(folder / name))[:, :, ::-1].copy()
        pics.append(a.retina(fixate(default_eye(), frames(frame), (0., 0.))))
    print(f"{len(audio)} nonempty sounds, {len(pics)} photos")
    if len(audio) < 4:
        raise ValueError("Нужны четыре непустые записи для двух независимых половин")
    audio, pics = np.stack(audio), np.stack(pics)
    spectra = np.linalg.norm(audio, axis=1)

    def media(rng, fold, sounds=spectra):
        # Оба предъявления из одной половины, средний фон только из другой.
        for bank in (sounds, pics):
            mask = np.arange(len(bank)) % 2 == fold
            x = bank[mask][rng.choice(mask.sum(), 2, replace=False)] - bank[~mask].mean(0)
            yield x/np.linalg.norm(x, axis=tuple(range(1, x.ndim)), keepdims=True)

    run(media, "media")
    stream = []
    for seed in seeds:
        x, y = media(np.random.default_rng(seed), seed % 2, audio)
        stream.append(history_stream(x, y/np.sqrt(10), 40 + seed*19 % 127))
    direct, swapped = np.stack(stream).T
    print(f"stream | same, next, return, return+1 | paired {(direct > swapped).sum(1)} "
          f"| single / {2*len(seeds)} {(direct > 0).sum(1) + (swapped < 0).sum(1)}")


def pair_channels(body):
    """Пути встречи. Последние каналы — новые пустые выходы текущего среза."""
    n = len(body.xyz)
    legs = np.flatnonzero((body._due < body.time) & body._active[body._dst])
    exits = np.flatnonzero(body._active & body._open)
    paths = np.r_[body._sites, n+legs, n+len(body.flight)+np.arange(len(exits))]
    return paths, np.r_[body._sites, body._dst[legs], exits]


def pair_layers(body, stop):
    """Группы приходов из штатного порядка. Обратное чтение требует закрытого тела."""
    if body._open.any():
        raise ValueError("Открытый выход уносит часть парной амплитуды")
    while body.time < stop:
        paths, sites = pair_channels(body)
        t, _ = body.step()
        yield t, paths, sites


def scatter_pair(pair, paths, sites, *, shared=True):
    """Две различимые истории. На общем событии проверяем одно отражение на d² путях."""
    from scipy import sparse
    size = len(pair)
    count = np.bincount(sites)
    inc = sparse.csr_matrix((1/np.sqrt(count[sites]), (sites, paths)), shape=(len(count), size))
    owner = np.empty(size, dtype=int)
    owner[paths] = sites
    common = inc.T @ inc
    diag = np.ones(size)
    diag[paths] = -1
    u = 2*common + sparse.diags(diag)
    result = (u @ (u @ pair).T).T
    if shared:
        # Для разных событий остаётся U ⊗ U. Общие блоки читаем до рассеяния.
        row, col = common.nonzero()
        group = owner[row]
        total = np.zeros(len(count), dtype=pair.dtype)
        np.add.at(total, group, pair[row, col])
        result[row, col] = 2*total[group]/count[group]**2 - pair[row, col]
    return result


def open_step(pair, single, paths, sites, *, shared=True):
    """Две оси парной амплитуды. После ухода партнёра ведём остатки осей раздельно."""
    n = len(pair)
    extra = max(0, paths.max()+1-n)

    def advance(x, joint=False):
        if extra:
            x = np.pad(x, ((0, extra),)*2)
        return scatter_pair(x, paths, sites, shared=joint)

    pair = advance(pair, shared)
    remaining = []
    flux = np.empty((extra, 2))
    for axis, (rho, x) in enumerate(zip(single, (pair, pair.T), strict=True)):
        rho = advance(rho)
        flux[:, axis] = (abs(x[n:])**2).sum(1) + rho.diagonal()[n:].real
        if extra:
            # Вышла вторая координата x. Суммируем по её выходам, сохраняя первую.
            a = x[:n, n:]
            rho = rho[:n, :n] + a @ a.conj().T
        remaining.append(rho)
    return pair[:n, :n], remaining, flux


def protected_fraction(xyz, outlets, source):
    """Нижняя граница доли, невидимой всем выходам, из симметрий куба."""
    from itertools import permutations, product
    orbit = (np.sort(abs(xyz), axis=1) == np.sort(abs(xyz[source]))).all(1)
    points = xyz[orbit]
    index = {tuple(x): i for i, x in enumerate(points)}
    rows = []
    for port in xyz[outlets]:
        # У каждого выхода свои перестановки осей и знаков, оставляющие его на месте.
        equal = np.zeros((len(points), len(points)))
        for axes in permutations(range(3)):
            for signs in product((-1, 1), repeat=3):
                if np.array_equal(port[list(axes)]*signs, port):
                    ids = [index[tuple(x)] for x in points[:, axes]*signs]
                    equal[np.arange(len(ids)), ids] = 1
        rows.append(equal)
    # Замкнутая эволюция сохраняет нулевые суммы по каждой группе. Такому полю
    # открытие контактов ничего не меняет, поскольку из них и так ничего не выходит.
    if not rows:
        return 1.
    sums = np.unique(np.vstack(rows), axis=0)
    i = index[tuple(xyz[source])]
    visible = np.linalg.lstsq(sums, sums[:, i], rcond=None)[0]
    return 1-visible[i]


def read_history(body, probe, until, *, shared=True):
    """Первая колонка уже прожита, во вторую входит единичная проба.
    В самом теле продолжается контроль без взаимодействия, отдельно считаем общий выход.
    """
    old = np.r_[body._field[:, 0]+body._pending[:, 0], body.flight[:, 0]]
    probe = np.asarray(probe)
    if probe.shape != (len(body.xyz),) or not np.isclose(np.vdot(probe, probe), 1., rtol=1e-12, atol=0):
        raise ValueError("Нужна единичная волна на местах тела")
    q = np.pad(probe, (0, len(body.flight)))
    if not old.imag.any():
        old = old.real
    weight = np.vdot(old, old).real
    if weight > 1 + 1e-12:
        raise ValueError("Начальная история должна иметь единичную норму")
    ids = np.flatnonzero(probe)
    body.push(ids, np.outer(probe[ids], [0., 1.]))
    pair = np.outer(old, q)
    # Если первая волна уже ушла, проба всё равно приходит.
    single = (np.zeros_like(pair), max(0., 1-weight)*np.outer(q, q.conj()))
    received = []
    while body.time < until:
        paths, sites = pair_channels(body)
        pair, single, flux = open_step(pair, single, paths, sites, shared=shared)
        received.extend(flux)
        body.step()
    received = np.asarray(received).reshape(-1, 2)
    both = np.vdot(pair, pair).real
    solo = np.array([rho.trace().real for rho in single])
    np.testing.assert_allclose(received.sum(0)+both+solo, [weight, 1.], rtol=1e-10, atol=1e-12)
    return received, 1-both-solo.sum()


def probe_shadow(pair, single, ports):
    """Доля подавления выхода третьей волны за одну встречу. Пустой выход входит в d.
    Когда хотя бы один прошлый путь поперечен общей моде, знак уже меняется
    на всём блоке. Проба остаётся на своём канале. Считаем объединение проекций.
    """
    ids = ports[ports < len(pair)]
    q = np.eye(len(ids)) - 1/len(ports)
    a, b = pair[ids], pair[:, ids]
    block = a[:, ids]
    both = np.vdot(a, q @ a) + np.vdot(b, b @ q) - np.vdot(block, q @ block @ q)
    return both.real, np.trace(q @ single[np.ix_(ids, ids)]).real


def open_check():
    """С двух сторон входят независимые волны. Читаем третьей на выходе +z."""
    from memory.crystal import CrystalBody
    b = CrystalBody(2)
    b.advance(400)
    r = abs(b.xyz).max()
    outlets = [b.contact(*p) for p in [(0, 0, r), (0, 0, -r), (0, r, 0), (0, -r, 0)]]
    for k in outlets:
        b.outlet(k, lambda t, z: None)
    n = len(b.xyz)+len(b.flight)
    pair = np.zeros((n, n))
    pair[b.contact(-r, 0, 0), b.contact(r, 0, 0)] = 1.
    single = (np.zeros_like(pair), np.zeros_like(pair))
    emitted = 0.
    print("ms | both inside, one inside, both gone | probe loss from pair, single")
    for wait in (100, 300, 900, 1800):
        loss = np.zeros(2)
        empty = 0.
        while b.time < 400+wait:
            paths, sites = pair_channels(b)
            ports = paths[sites == outlets[0]]
            if len(ports):
                # Независимые пробы из местного канала. Каждая читает свой срез один раз.
                power = 4/len(ports)**2
                loss += power*np.array(probe_shadow(pair, sum(single), ports))
                empty += power
            pair, single, flux = open_step(pair, single, paths, sites)
            emitted += flux.sum()
            b.step()
        p, s = np.vdot(pair, pair), sum(rho.trace() for rho in single)
        np.testing.assert_allclose(2*p+s+emitted, 2., atol=1e-10, rtol=0)
        print(wait, np.round([p, s, 1-p-s], 7), (loss/empty).round(9), flush=True)

    basis = np.eye(len(b.xyz))
    left, right, center, y, z = [basis[b.contact(*p)] for p in
        [(-r, 0, 0), (r, 0, 0), (0, 0, 0), (-r, 1, 0), (-r, 0, 1)]]
    odd, even = (left-right)/np.sqrt(2), (left+right)/np.sqrt(2)
    print("history/probe | retained | emitted old,new shared/free | both gone | Y-Z shared/free | half L1")
    for name, history, probe in [
            ('odd/center', odd, center), ('even/center', even, center),
            ('Y/center', y, center), ('Z/center', z, center),
            ('odd/even', odd, even), ('odd/odd', odd, odd), ('left/right', left, right),
            ('Y/right', y, right), ('Z/right', z, right)]:
        held, measured, free, gone, axis = release_trial(history, probe, outlets)
        output, baseline = measured.sum(1), free.sum(1)
        print(name, round(held, 7), measured.sum(0).round(7), free.sum(0).round(7), round(gone, 7),
              np.round([axis @ output, axis @ baseline], 7), abs(output-baseline).sum()/2, flush=True)


def release_trial(history, probe, outlets, *, start=400, wait=1800, duration=300):
    """Не меняем выходы между записью и пробой. Линейный контроль идёт по тем же событиям."""
    from memory.crystal import CrystalBody
    b = CrystalBody(2, probes=2)
    b.advance(start)
    free = []
    for k in outlets:
        b.outlet(k, lambda t, z, k=k: free.append((k, *abs(z)**2)))
    ids = np.flatnonzero(history)
    b.push(ids, np.outer(history[ids], [1., 0.]))
    b.advance(start+wait)
    free.clear()
    held = sum(b.energy().values()) + np.vdot(b._pending, b._pending).real
    measured, gone = read_history(b, probe, start+wait+duration)
    events = np.asarray(free).reshape(-1, 3)
    axis = np.where(np.isin(events[:, 0], outlets[2:]), 1., -1.)
    return held, measured, events[:, 1:], gone, axis


def symmetry_check():
    """Обычное линейное тело. Независимые импульсы считаются по колонкам."""
    from body.anatomy import Anatomy
    from memory.crystal import CrystalBody
    for extent, layout in [(2, 'axes'), (2, 'shifted'), (5, 'plane'), (5, 'organs')]:
        b = CrystalBody(extent)
        if extent == 2:
            src = np.arange(len(b.xyz))
            r = abs(b.xyz).max()
            out = [b.contact(*p) for p in [(0, 0, r), (0, 0, -r), (0, r, 0),
                                           (int(layout == 'shifted'), -r, 0)]]
        else:
            organs = Anatomy(b)
            src = organs.inputs['ear']
            out = np.concatenate(list(organs.outputs.values()))
            if layout == 'plane':
                plane = np.flatnonzero(b.xyz[:, 0] == 0)
                out = plane[np.argsort(-(b.xyz[plane]**2).sum(1), kind='stable')[:len(out)]]
        predicted = np.array([protected_fraction(b.xyz, out, i) for i in src])
        b = CrystalBody(extent, probes=len(src))
        b.advance(400)
        for i in out:
            b.outlet(i, lambda t, z: None)
        b.push(src, np.eye(len(src)))
        b.advance(6800)
        held = (abs(b.read())**2).sum(0) + (abs(b.flight)**2).sum(0)
        print(layout, "sources, mean held, max gap to bound", len(src), held.mean(),
              abs(held-predicted).max(), flush=True)
        if extent == 5:
            # Крайние собственные значения — границы энергии для любой единичной
            # суперпозиции 24 одновременных входов, включая относительные фазы.
            state = np.vstack((b.read(), b.flight))
            inside = np.linalg.eigvalsh(state.conj().T @ state)
            for i in out[:len(src)]:
                b.outlet(i, None)
            energy = np.zeros((len(src), len(src)))
            gram = np.zeros_like(energy, dtype=complex)
            shifted, previous = np.zeros_like(gram), np.zeros_like(gram)

            def record(k, z):
                energy[k] += abs(z)**2
                gram[:] += np.outer(z.conj(), z)
                shifted[:] += np.outer(previous[k].conj(), z)
                previous[k] = z

            for k, i in enumerate(organs.outputs['voice']):
                b.outlet(i, lambda t, z, k=k: record(k, z))
            b.advance(7100)
            print("energy bounds | inside, voice", inside[[0, -1]], np.linalg.eigvalsh(gram)[[0, -1]])
            hits = [(abs(x).argmax(0) == np.arange(len(src))).sum() for x in (energy, gram, shifted)]
            print("voice | peak, adjoint, shifted by one event, mean energy", *hits,
                  energy.sum(0).mean(), flush=True)


def pair_check():
    """Квадратичный по числу каналов эталон только для малого кристалла."""
    from memory.crystal import CrystalBody
    body = CrystalBody(2, probes=2)
    start = 400
    body.advance(start)
    center, near = body.contact(0, 0, 0), body.contact(1, 0, 0)
    body.push([center, near], np.eye(2))
    size = len(body.xyz) + len(body.flight)
    target = np.zeros((size, size))
    target[center, center] = 1
    pair = target.copy()
    neighbor = np.zeros_like(pair)
    neighbor[near, near] = 1
    layers, samples = [], []
    direct = 1.
    for t, paths, sites in pair_layers(body, start+900):
        pair = scatter_pair(pair, paths, sites)
        neighbor = scatter_pair(neighbor, paths, sites)
        d = np.count_nonzero(sites == center)
        if d:
            direct *= (2/d**2-1)**2
        a, b = body.read([center, near]).diagonal()
        samples.append([t-start, pair[center, center]**2, abs(a)**4, direct,
                        neighbor[near, near]**2, abs(b)**4])
        if t < start+100:
            layers.append((paths, sites))
    samples = np.array(samples)
    print("ms | center shared/free/no return | neighbor shared/free")
    for lo, hi in [(0, 100), (100, 300), (300, 600), (600, 900)]:
        rows = samples[(samples[:, 0] >= lo) & (samples[:, 0] < hi)]
        print(lo, hi, rows[:, 1:].mean(0).round(7))

    # Обратный ход от цели. На старте разрешены только местные поля с разных сторон.
    left, right = np.flatnonzero(body.xyz[:, 0] < 0), np.flatnonzero(body.xyz[:, 0] > 0)
    print("100 ms | retained, best two sites, best product, direct check")
    for shared in (False, True):
        back = target
        for layer in reversed(layers):
            back = scatter_pair(back, *layer, shared=shared)
        block = back[np.ix_(left, right)]
        u, s, vh = np.linalg.svd(block, full_matrices=False)
        probe = np.zeros_like(target)
        probe[np.ix_(left, right)] = np.outer(u[:, 0], vh[0])
        for layer in layers:
            probe = scatter_pair(probe, *layer, shared=shared)
        print("shared" if shared else "free", back[center, center]**2,
              np.max(block**2), s[0]**2, probe[center, center]**2)
    open_check()
    symmetry_check()


def body_atlas(extent=5, start=0, duration=64, pulse=(1.,), *, distributed=True):
    """Независимые пробы из покоя. Внутренних меток и обратной подачи нет."""
    from body import wire
    from memory.crystal import CrystalBody
    if not (np.isfinite(start) and start >= 0 and np.isfinite(duration) and duration > 0):
        raise ValueError("Нужны конечные начало и длительность наблюдения")
    body = CrystalBody(extent)
    if distributed:
        from body.anatomy import Anatomy
        p = Anatomy(body)
        inputs, outputs = list(p.inputs.values()), list(p.outputs.values())
    else:
        p = wire(body)
        inputs = [p.ear, p.eye, p.skin, p.balance, p.heart]
        outputs = [p.voice, p.motor, p.gaze]
    edges = body.edges
    n = len(body.xyz)
    incoming, outgoing = np.zeros((len(inputs), n)), np.zeros((len(outputs), n))
    pulse, end = tuple(pulse), start + duration

    def probe(unit):
        return (unit * sample for sample in pulse)

    # Линейное рассеяние позволяет провести несколько независимых проб за
    # один обход событий. Ограничиваем ширину пакета независимо от размера тела.
    sources = np.concatenate([np.atleast_1d(s) for s in inputs])
    order = np.r_[sources, np.setdiff1d(np.arange(n), sources)]
    width = 192
    for begin in range(0, n, width):
        sites = order[begin:begin+width]
        body = CrystalBody(extent, probes=len(sites))
        for k, sinks in enumerate(outputs):
            def collect(t, wave, row=k):
                outgoing[row, sites] += np.abs(wave)**2
            for sink in np.atleast_1d(sinks):
                body.outlet(sink, collect)
        body.advance(start)
        for site, unit in zip(sites, np.eye(len(sites))):
            body.connect(site, probe(unit))
        last = np.full(n, start, dtype=float)
        groups = np.array([np.isin(sites, s) for s in inputs], dtype=float)
        measure = begin < len(sources)
        power = np.zeros_like(incoming)
        while body.time < end:
            t, i = body.step()
            if measure:
                incoming[:, i] += (t - last[i]) * power[:, i]
                last[i] = t
                power[:, i] = groups @ (np.abs(body.read(i).T)**2)
        if measure:
            incoming += (end - last) * power
    return SimpleNamespace(xyz=body.xyz, edges=edges, inputs=inputs, outputs=outputs,
                           incoming=incoming, outgoing=outgoing)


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


def order_trial(channel, x, seed, encode=phases):
    """По одной непрерывной записи и пробе. Границы примеров видит только оценка."""
    torch, dev = torch_device()
    n, length = x.shape[:2]
    rng = np.random.default_rng(seed)
    perm = torch.as_tensor(rng.permutation(n), device=dev)
    idx = torch.arange(n, device=dev)
    pairs = perm[(idx[:, None] + idx) % n]
    order = torch.as_tensor(rng.permutation(n), device=dev)
    # Те же начало и конец восьмёрки. Все внутренние переходы другие.
    sequences = torch.stack((order, torch.cat((order[::2], order[1::2]))))
    history = x[order].expand(n, -1, -1, -1, -1).clone()
    history[:, :, :, 1] = x[pairs[:, order], :, 1]

    trace = channel.record(encode(channel.finite(history.flatten(1, 2))))
    for src, dst, expected in ((0, 1, pairs), (1, 0, pairs.argsort(1))):
        probes = torch.zeros_like(x)
        probes[:, :, src] = x[:, :, src]
        cues = sequences if src == 0 else pairs[:, sequences]
        reply = channel.echo(trace, probes[cues].flatten(-4, -3), encode)
        # Оценка видит только ответ искомого органа. Шаблонов в ходе нет.
        target = torch.stack(list(encode(x[:, :, dst].unbind(1))), 1).flatten(1)
        wave = reply[..., dst, :].unflatten(2, (n, length))
        match = (wave.flatten(3) @ target.conj().T).real

        def wins(mapping):
            answer = mapping[idx[:, None, None], cues].unsqueeze(-1)
            right = match.gather(3, answer).squeeze(3)
            other = match.scatter(3, answer, -torch.inf).amax(3)
            return (right > other).sum((0, 2)).tolist()

        print(f"  {encode.__name__} {src}→{dst} "
              f"| same/new {wins(expected)} of {n*n} | other {wins(expected.roll(-1, 0))}", flush=True)


def center_hits(scores, labels):
    """Знакомый центр должен строго обойти все остальные."""
    target = labels[..., None]
    best = scores.gather(2, target).squeeze(2)
    rival = scores.scatter(2, target, -float("inf")).amax(2)
    return int((best > rival).sum())


def changing_surround(channel, scenes, cues, center, ids):
    """Один поток. После первой серии меняем центры первого кольца на противоположные."""
    torch, _ = torch_device()
    n = ids.shape[1]
    rng = np.random.default_rng(34002)
    changed = scenes.clone()
    changed[:, :4, 1] = scenes[:, :4, 1].roll(2, 1)
    new = ids.clone()
    new[:, :4] = ids[:, :4].roll(2, 1)
    series = (scenes, cues) + (changed, cues) * 3
    schedule = [(torch.as_tensor(rng.permutation(n), device=ids.device),
                 rng.permutation(np.arange(3, 3 + n)).tolist()) for _ in series]

    def frames():
        for pictures, (order, lengths) in zip(series, schedule):
            for frame, length in zip(pictures[:, order].unbind(1), lengths):
                for _ in range(length):
                    yield frame

    replies = channel.stream(frames())
    result = []
    for index, (order, lengths) in enumerate(schedule):
        # Границы знает только измеритель. В оценку входят все такты показа.
        response = torch.stack([sum(next(replies)[:, 1] for _ in range(k)) for k in lengths], 1)
        if index % 2 == 0:
            continue
        scores = (response[:, order.argsort()] @ center.conj().T).real

        labels = ids if index == 1 else new
        result.append((center_hits(scores[:, :4], ids[:, :4]), center_hits(scores[:, :4], new[:, :4]),
                       center_hits(scores[:, 4:], ids[:, 4:]), center_hits(scores, labels.roll(1, 0))))
    return result


def ordered_surround(channel, scenes, cues, center, ids, show):
    """Раздельно показываем края и центр. Вторая половина пачки видит обратный фильм."""
    torch, _ = torch_device()
    order = torch.as_tensor(np.random.default_rng(925).permutation(len(show)), device=ids.device)
    sides = scenes[:, show].clone()
    sides[:, :, 1] = 0
    pair = torch.stack((sides, scenes[:, show] - sides), 2).flatten(1, 2)
    study = torch.cat((pair, pair.flip(1)))
    probes = torch.cat((cues[:, order], cues[:, order]))
    ticks = 6

    def frames():
        for movie in (study, probes):
            for frame in movie.unbind(1):
                for _ in range(ticks):
                    yield frame

    replies = channel.direction(frames())
    for _ in range(study.shape[1] * ticks):
        next(replies)
    response = torch.stack([sum(next(replies)[:, 1] for _ in range(ticks)) for _ in range(len(show))], 1)
    forward, reverse = (response[:, order.argsort()][:, show] @ center.conj().T).real.chunk(2)
    targets = ids[:, show]

    # В прямой истории перед первой подсказкой ничего не было.
    return (center_hits(forward, targets), center_hits(reverse, targets),
            center_hits(forward[:, 1:], targets[:, :-1]), center_hits(reverse[:, 1:], targets[:, :-1]),
            center_hits(forward, targets.roll(1, 0)))


def surround_check(core, folder, seeds):
    """Три участка одного глаза. Узнать пропущенную середину по её окружению."""
    from memory.crystal import cut
    torch, dev = torch_device()
    pictures = []
    for _, name in FILES:
        image = cv2.imread(str(folder / name))
        pic = cv2.resize(image, (52, 52), interpolation=cv2.INTER_AREA)[:, :, ::-1]
        pictures.append(scene([(pic, 0)]))
    cortex = floor(core).cortex
    views_by_angle = []
    for angle in (0., .15, .4):
        views = [next(look(frame, 1, angle))[1]["view"] for frame in pictures]
        views_by_angle.append(torch.exp(1j * core.project_rows(cortex.codes(views))))
    waves = torch.stack(views_by_angle)

    # Два кольца по четыре фото. Напротив те же соседи в обратном порядке.
    n = len(pictures)
    orders = [np.random.default_rng(s).permutation(n) for s in range(2200, 2208)]
    ids = torch.as_tensor(np.stack(orders), device=dev)
    rings = ids.unflatten(1, (-1, 4))
    left, right = (rings.roll(k, 2).flatten(1) for k in (1, -1))
    show = torch.as_tensor(np.random.default_rng(1001).permutation(n), device=dev)
    points, shadow = cut(core.n)
    time, space = points[:, 0], shadow[:, 1:]
    axes = np.linalg.qr(np.random.default_rng(42).standard_normal((9, 3)))[0]
    # Вложенные проекции одной тени. Равная ожидаемая квадратичная длина.
    for seed in seeds:
        plane = np.random.default_rng(seed).permutation(np.flatnonzero(time == 0))
        for dim in (2, 3, 9):
            coords = space if dim == 9 else space @ axes[:, :dim]
            events = np.column_stack((time, coords * np.sqrt(3 / dim)))
            for width in (32, 256):
                ports = plane[:3*width].reshape(3, width)
                channel = OrderEcho(events, ports)
                eye = waves[..., :width]
                center = eye[0]
                triplets = torch.stack((center[left], center[ids], center[right]), 2)
                train = triplets[:, show].repeat_interleave(round(.18/GRAIN_S), 1)
                trace = channel.record(channel.finite(train))

                def hits(a, b, memory):
                    probe = torch.stack((a, torch.zeros_like(a), b), 2)
                    reply = channel.echo(memory, probe.unsqueeze(2))[:, :, 0, 1]
                    return center_hits((reply @ center.conj().T).real, ids)

                found = [hits(z[left], z[right], trace) for z in eye]
                a, b = eye[1, left], eye[1, right]
                both = (a+b)/2
                print(f"surround {seed} {dim}+1 ×{width} | 0/.15/.4 {found} of {ids.numel()} "
                      f"| merged {hits(both, both, trace)} other {hits(a, b, trace.roll(1, 0))}",
                      flush=True)

                def returns(memory, cue, targets):
                    # Измеритель суммирует энергию во всех оборотах, без выбора пика.
                    field = channel.closed(memory, cue)
                    counts = []
                    for _ in range(2):
                        power = 0
                        for _ in range(32):
                            power = power + (next(field)[:, :, 1] @ targets.conj().T).abs().square()
                        counts.append(center_hits(power, ids))
                    return counts

                cue = torch.stack((a, torch.zeros_like(a), b), 2)
                print("  stream (old, new, unchanged, other)", changing_surround(channel, triplets, cue, center, ids),
                      flush=True)
                print("  direction (next ±, previous ±, other)",
                      ordered_surround(channel, triplets, cue, center, ids, show), flush=True)
                overlap = channel.overlap(channel.circulate(train.unbind(1)))
                rest = channel.overlap(channel.circulate(quadrants(train).unbind(1)))
                delta = channel.overlap(channel.circulate(changes(train.unbind(1))))
                signs, templates = quadrants(cue), quadrants(center)
                print(f"  closed 1–32/33–64 | phase {returns(overlap, cue, center)} "
                      f"sign {returns(rest, signs, templates)} delta {returns(delta, signs, templates)} "
                      f"other {returns(overlap.roll(1, 0), cue, center)} "
                      f"bare {returns(torch.ones_like(overlap), cue, center)}", flush=True)


def order_check(core, x, seeds):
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
    shape = core.medium.sites.shape
    count = core.medium.sites.numel()
    for seed in seeds:
        rng = np.random.default_rng([seed, 1])
        ports = rng.permutation(core.n)[:count].reshape(shape)
        plane = rng.permutation(np.flatnonzero(time == 0))

        def run(label, coords, contact, links="all"):
            channel = OrderEcho(np.column_stack((time, coords)), contact, links)
            print(f"seed {seed} {label} | contacts {channel.ports.unique().numel()}/{count} "
                  f"sites {channel.size} edges {len(channel.i)} depth {channel.depth}", flush=True)
            order_trial(channel, x, seed)
            if label in ("shadow", "ico"):
                order_trial(channel, x, seed, changes)

        for label, coords in (("3+1", points[:, 1:4]), ("five", five),
                              ("random", shadow[:, 1:] @ rotation), ("ico", mixed)):
            run(label, coords, plane[:count].reshape(shape))
            # Контроль слияния в проекции. Сохраняем порядок той же жеребьёвки.
            _, first = np.unique(coords[plane], axis=0, return_index=True)
            distinct = np.sort(first)[:count]
            if len(distinct) == count and distinct[-1] >= count:
                run(label+"-distinct", coords, plane[distinct].reshape(shape))
        run("shadow", s, ports)
        run("direct", s, ports, "direct")
        run("indirect", s, ports, "indirect")


def scan_atlas(folder, trials=1, *, seeds=None, study="mirror"):
    from memory.crystal import Resonator, contact_sites, cut, lattice
    lat = lattice(2048, 32)
    # Среднеквадратичная начальная скорость импульса за зерно равна единице.
    rate = float(lat.local_rate().square().mean().sqrt())
    fast = lattice(lat.n, lat.k, omega=lat.omega / (GRAIN_S * rate), order=24)
    if seeds:
        core = BeliefCore(lat.n, k_bonds=lat.k)
        x = core.medium.project(contact_signals(core, folder, whole=study == "order"))
        if study == "order":
            surround_check(core, folder, seeds)
            return order_check(core, x, seeds)
        x = x / x.norm(dim=(1, 3), keepdim=True).clamp_min(1e-12)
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


def look(frame, count, angle=0.):
    gc.collect()
    vision, gaze = Vision(), Gaze()
    gaze.eye = (np.radians(angle), 0.)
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
    study.add_argument("--pair", action="store_true", help="Удержание пары, открытые выходы и чтение следа")
    study.add_argument("--transfer", nargs="+", type=int, metavar="SEED",
                       help="Перенос прогноза на другие записи ESC-50 по группам источников")
    study.add_argument("--next", nargs="+", type=int, metavar="SEED",
                       help="Прогноз следующей волны по истории на локальных связях WaveCore")
    study.add_argument("--history", nargs="+", type=int, metavar="SEED",
                       help="Перестановка пар уха и глаза и чувствительность переноса к истории")
    study.add_argument("--mirror", nargs="+", type=int, metavar="SEED",
                       help="Перестройка связей и возврат волны на локальных фото и WAV")
    study.add_argument("--closure", nargs="+", type=int, metavar="SEED",
                       help="Встречные волны и обмен на контактах без разворота пробы")
    study.add_argument("--order", nargs="+", type=int, metavar="SEED",
                       help="Пропущенный центр и связь вида со звуком на разных проекциях порядка")
    args = parser.parse_args()
    host_threads()
    if args.pair:
        return pair_check()
    if args.transfer:
        return transfer_check(args.folder, args.transfer)
    if args.next:
        return next_check(args.folder, args.next)
    if args.history:
        return history_check(args.folder, args.history)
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
