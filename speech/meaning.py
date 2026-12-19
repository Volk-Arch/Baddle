"""Резонанс на причинных связях. MC разворачивает только вход и выбранные ответы."""
from __future__ import annotations

import math

from house.device import torch_device
from memory import echo
from memory.core import BODY, PLACE, THING, WORD


def population(bc, row):
    """Одновременная активность детекторов после развёртки времени."""
    torch, dev = torch_device()
    x = torch.zeros(bc._m, device=dev)
    if row in bc._spectral:
        cells, strengths = echo.peaks(bc, row)
        x.scatter_reduce_(0, cells, strengths, reduce="amax")
    elif int(bc.area[row]) == WORD:
        x[row] = 1
    else:
        x[bc.replay_echo(row)] = 1
    return x.clamp_max(1)


def residual_power(bc, rows, incoming):
    """Остаточная доля энергии после когерентной компенсации входа."""
    torch, _ = torch_device()
    q = bc.Z[incoming] / bc.n**0.5
    dual = torch.linalg.pinv(q @ q.mH)
    # Норма ортогонального остатка через теорему Пифагора.
    dots = torch.cat([bc.Z[group] @ q.mH for group in rows.split(128)]) / bc.n**0.5
    return (1 - ((dots @ dual) * dots.conj()).real.sum(1)).clamp_min(0)


def context_power(bc, rows, incoming):
    """Одинаковый для всех фон MK сокращается. Совпадение обстановки поддерживает эпизод."""
    torch, _ = torch_device()

    area = bc.area[:bc._m]
    env = (bc.live[:bc._m] & ((area == THING) | (area == PLACE) | (area == BODY))).nonzero().flatten()
    if not env.numel():
        return 1.
    z = bc.Z[env]

    def context(row):
        wave = bc._bond_read(bc._MK_tot, bc._row_phase(row))
        return bc._projection(wave, z)

    background = sum(map(context, incoming))
    waves = torch.stack([context(r) for r in rows])
    similarity = (waves @ background) / (waves.norm(dim=1) * background.norm()).clamp_min(1)
    power = 1 + similarity.square()
    return power / power.max()


def excite(bc, src, dst, adjoint=False):
    """Детекторы на другом конце волны. Порог единичного вклада и фона поля."""
    torch, _ = torch_device()
    scale = max(1, bc.MP.numel())
    peaks = []
    for group in src.split(16):
        y = bc.pulse(group, adjoint)
        noise = y.norm(dim=1, keepdim=True) * math.sqrt(math.log(max(2, len(dst)))) / scale
        signal = (y @ dst.mH).real / scale
        peaks.append(signal.masked_fill(signal <= noise.clamp_min(0.5), 0).clamp_max(1))
    return torch.cat(peaks)


def resonance(bc, hc, episodes):
    torch, dev = torch_device()
    keys = list(hc.sentences(bc))
    incoming = [bc._r(k) for k in episodes if k in bc]
    if not incoming or not keys or not bc._mc_active:
        return []
    rows = [bc._r(k) for k in keys]
    gain = residual_power(bc, torch.tensor(rows, device=dev), incoming)
    if bc._mk_active:
        gain *= context_power(bc, rows, incoming)

    # Только вход разворачивается во времени. Встречные сигналы проходят
    # по тем же связям, которыми эпизод записан при закрытии фразы.
    word = (bc.live[:bc._m] & (bc.area[:bc._m] == WORD)).nonzero().flatten()
    q = torch.stack([population(bc, r) for r in incoming]).amax(0)[word]
    if not q.any():
        return []
    words = bc.Z[word] * torch.stack([bc._row_phase(r) for r in word.tolist()])
    wholes = torch.stack([bc._row_phase(r) for r in rows])
    duration = bc.span[word]
    amplitude = duration * q.norm() / (q * duration).norm().clamp_min(1e-8)
    size = torch.tensor([bc._spectral.get(r) or 1 for r in rows], device=dev).float()
    heard = []
    spent = q > 0
    drive = q * amplitude.square()
    while (active := drive > 0).any():
        response = excite(bc, words[active], wholes) * gain
        energy = response * drive[active, None]
        energy = energy.masked_fill(energy <= 0.5, 0)
        lit = energy.sum(0) > 0
        if not lit.any():
            break
        signal = energy / response.norm(dim=1, keepdim=True).clamp_min(1) / size.pow(0.25)
        while signal.any():
            score, row = signal.sum(0).max(0)
            heard.append((keys[int(row)], float(score)))
            signal[signal[:, row] > 0] = 0

        # Не возвращаем волну по тому же пути. Только перекрёстные
        # члены мощности от разных соседей возбуждают новое окружение.
        near = excite(bc, wholes[lit], words, True).amax(0)
        near[spent] = 0
        if not near.any():
            break
        paths = excite(bc, words[near > 0], wholes) * near[near > 0, None]
        cross = paths.sum(0).square() - paths.square().sum(0)
        # Доля когерентной энергии, общая для двух окружений.
        transfer = (cross.relu() / (near.square().sum() * size)).sqrt() * gain
        bridge = (transfer > 0.5) & ~lit
        if not bridge.any():
            break
        spent |= near > 0
        back = excite(bc, wholes[bridge], words, True)
        drive = (back * transfer[bridge, None]).amax(0)
        drive[spent] = 0
        spent |= drive > 0
    return heard
