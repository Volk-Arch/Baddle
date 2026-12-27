"""Временная фаза звучащей речи. В MC накапливаются комплексные амплитуды, без ленты слов."""
from __future__ import annotations

import math

from house.device import torch_device
from memory.crystal import EAR


def imprint(bc, row, cue):
    """Одна локальная связь на сравнимую пару. Волна до паузы уже прошла по конусу."""
    lat = bc._lat
    bc.MP.add_(bc._row_phase(row)[lat.future] * lat.order(cue)[lat.past].conj())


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


def onset(bc, stream, row, floor=1, start=None):
    """Один слой причинной цепи голоса. Все прежние вклады проходят один и тот же шаг."""
    key = stream, floor
    start, height, wave, cue = bc._echoes.get(key, (bc._k if start is None else start, 0, 0, 0))
    cue = cue + bc.Z[row] * bc._row_phase(row)
    bc._echoes[key] = start, height + 1, bc._advance * wave + bc.Z[row], cue


def _scene_step(trace, wave, span):
    """Сумма и ориентированная разность по всем парам зёрен, включая паузы."""
    if trace is None and wave is None:
        return None
    total, turn = trace if trace is not None else (0, 0)
    x = wave if wave is not None else 0
    return total + x, turn + (span * x - total)


def _scene_wave(trace, span):
    if trace is None:
        return None
    total, turn = trace
    # В фазе остаётся доля экспозиции, в квадратуре — сдвиг к концу фразы.
    return (total + 1j * (turn / span)) / span


def observe(bc, on, body, free):
    """Два встречных тока за одно зерно фразы. Внешний вход и достроенное полем."""
    from memory.core import _AREAS, PLACE, THING, WORD
    streams = {s for _, _, s, _ in bc._incident if s is not None}
    streams.update(e.stream for e in on if e.wave is not None and bc._key_at[e.row].startswith(_AREAS[WORD]))
    if not streams:
        return
    senses = [a*bc.medium.wire(z.sgn(), EAR) for z, a, _, _ in bc._incident]
    senses.extend(a*z for z, k, _, a in bc._light if k == bc._k)
    senses.extend(bc.Z[r] * (a*bc.x_min) for r, a in body.items() if a > 0.)
    inside = []
    for r, _, _, z, dream, _, derived in on:
        if dream or derived:
            inside.append(bc.Z[r] if z is None else z)
        elif bc._key_at[r].startswith(_AREAS[PLACE]):
            senses.append(bc.Z[r] if z is None else z)
        elif z is not None and bc._key_at[r].startswith(_AREAS[THING]):
            senses.append(z)
    # Прогноз до записи встречи, после вычитания предъявленного. Учитываем лишь ожившие сборки.
    if bc._forecast is not None:
        activity = bc.x[:bc._m] * free[:bc._m]
        if body:
            activity[list(body)] = 0  # афферентный вход тела идёт отдельно от зажатых строк
        rows = activity.nonzero().flatten()
        if rows.numel():
            torch, _ = torch_device()
            # Как в L2, общий фон популяции не свидетельствует о конкретной мысли.
            z = bc.Z[rows] - bc._axes()[rows]
            w = torch.minimum(bc.x[rows], bc._projection(bc._forecast, z))
            inside.append(w.to(z.dtype) @ z)
    heard = sum(senses) if senses else None
    thought = sum(inside) if inside else None
    for stream in streams:
        span, outer, inner = bc._scene.get(stream, (0, None, None))
        bc._scene[stream] = (span + 1, _scene_step(outer, heard, span),
                             _scene_step(inner, thought, span))


def close(bc, stream, floor):
    from memory.core import CHUNK, GRAIN_S
    scene = bc._scene.pop(stream, None) if floor == 1 else None
    pending = bc._echoes.pop((stream, floor), None)
    if pending is None:
        return None
    start, height, wave, cue = pending
    field = wave * bc._advance.conj() ** (height - 1)
    phase = field.angle()
    span, outer, inner = scene or (0, None, None)
    outer, inner = _scene_wave(outer, span), _scene_wave(inner, span)
    if outer is not None or inner is not None:
        # Встречные токи сдвигают фазу целого относительно золотых часов. В MC остаётся исходная речь.
        context = (0 if outer is None else outer) - (0 if inner is None else inner)
        shift = (context * bc._advance.conj()).imag / (1 + context.norm() * bc.x_min)
        phase = phase + shift.atan()
    phase = phase.cpu().numpy()
    key = bc._coherent(CHUNK, phase, floor)
    row = bc._r(key)
    if outer is not None or inner is not None:
        address = bc._row_phase(row)
        if outer is not None:
            bc._bond_write_both(bc.MK[0], bc._MK_tot, address, outer)
        if inner is not None:
            # Та же связь, записанная навстречу адресу. Читается сопряжённым ходом.
            delta = address[:, None] * inner[bc._lat.nbr].conj()
            bc._deposit(bc.MK[0], bc._MK_tot, delta)
        bc._mk_active = True
    if row not in bc._spectral:
        bc.MC = bc._bond_write(bc.MC, bc._row_phase(row), field)
        imprint(bc, row, cue)
        bc._spectral[row] = height
        bc.span[row] = max(1, bc._k - start) * GRAIN_S
        bc.lvl[row] = float(floor)
        bc._restructure()
    bc._input(row, phase, bc._k, bc._k + 1, False)
    if floor < 3:
        onset(bc, stream, row, floor + 1, start)
    return key


def read(bc, row):
    """Одна и та же волна MC для живого хода и чтения всей фразы."""
    wave = bc._bond_read(bc.MC, bc._row_phase(row))
    axis = bc.Z[row]
    return axis * (wave * axis.conj()).real.clamp_min(0)


def start(bc, row):
    if row in bc._spectral:
        wave = read(bc, row)
        bc.H_play = wave if bc.H_play is None else bc.H_play + wave


def play(bc, free, keep):
    """Один ход MC. В следующий такт уходит лишь остаток после произнесённого."""
    from memory.core import WORD
    m = bc._m
    wave = bc.H_play
    if bc._incident:
        heard = bc.medium.wire(sum(a * z.sgn() for z, a, _, _ in bc._incident), EAR)
        wave = wave - bc._cancelled(wave, heard)
    score = (bc.Z[:m] @ wave.conj()).real / bc.n
    # У независимых единичных частей E/n оценивает оставшуюся длину.
    energy = wave.abs().square().sum()
    trials = (m * (energy / bc.n).clamp_min(1)).clamp_min(2)
    noise = (energy * trials.log()).sqrt() / bc.n
    hit = (score > noise.clamp_min(.5)) & bc.live[:m] & (bc.area[:m] == WORD)
    # Совпавшее со входом тоже погашено, но в поле вторично не излучается.
    reply = hit.to(wave.dtype) @ bc.Z[:m]
    rest = wave - bc._cancelled(wave, reply)
    bc.H_play = rest * bc._advance * keep if rest.norm() * bc.x_min * keep > .5 else None
    return score * hit * free[:m]


def peaks(bc, row, max_steps=None):
    """Согласованный фильтр по всем слоям. Возвращает строки и амплитуды пиков."""
    from memory.core import CHUNK, WORD
    torch, dev = torch_device()
    width = bc._spectral[row]
    advance = bc._advance
    if max_steps is not None:
        width = min(width, max_steps)
    floor = int(bc.lvl[row]) - 1
    cells = (bc.live[:bc._m] & (bc.lvl[:bc._m] == floor)
             & (bc.area[:bc._m] == (CHUNK if floor else WORD))).nonzero().flatten()
    if not cells.numel() or width <= 0:
        return cells[:0], bc.x[:0]
    residual = read(bc, row)
    winner = torch.full((width,), -1, device=dev, dtype=torch.long)
    amplitude = torch.zeros(width, device=dev)
    trials = max(2, cells.numel() * width)
    # Один столбец — один слой. Вычисление равносильно последовательным шагам D.
    kernel = (advance[:, None] ** torch.arange(width, device=dev)).cfloat()
    remaining = width
    while remaining:
        energy = residual.abs().square().sum()
        # Вычитание единичной волны уменьшает энергию при s > 1/2.
        # Случайное поле даёт дисперсию E/(2 n²) на реальной оси.
        noise = (energy * math.log(trials)).sqrt() / bc.n
        strength = torch.zeros_like(amplitude)
        best = torch.full_like(winner, -1)
        for group in cells.split(128):
            s, ix = ((bc.Z[group].conj() * residual) @ kernel).real.max(0)
            s = s / bc.n
            best = torch.where(s > strength, group[ix], best)
            strength = torch.maximum(strength, s)
        t = ((winner < 0) & (strength > noise.clamp_min(0.5))).nonzero().flatten()
        if not t.numel():
            break
        # Контрволна в исходном базисе. При сильной взаимной помехе
        # вычитаем только сильнейший отклик и пересчитываем остальных.
        prediction = torch.zeros_like(residual)
        for block in t.split(64):
            shift = kernel[:, block].mH
            prediction.add_((bc.Z[best[block]] * shift).sum(0))
        if (residual - prediction).abs().square().sum() >= energy:
            t = t[strength[t].argmax()].reshape(1)
            prediction = bc.Z[best[t[0]]] * kernel[:, t[0]].conj()
        residual = residual - prediction
        winner[t], amplitude[t] = best[t], strength[t]
        remaining -= t.numel()
    active = winner >= 0
    return winner[active], amplitude[active]
