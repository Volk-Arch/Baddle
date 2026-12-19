"""Временная фаза звучащей речи. В MC накапливаются комплексные амплитуды, без ленты слов."""
from __future__ import annotations

import math

from house.device import torch_device
from house.laws import TWO_PI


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
    bc.tag[row] = 0


def observe(bc, on, body, grains, xs, free):
    """Два встречных тока за один интервал фразы. Внешний вход и достроенное полем."""
    from memory.core import _AREAS, PLACE, THING, WORD
    streams = {s for _, _, s in bc._incident if s is not None}
    streams.update(s for r, _, _, z, _, s in on if z is not None and bc._key_at[r].startswith(_AREAS[WORD]))
    if not streams:
        return
    senses = [a*z for z, a, _ in bc._incident]
    senses.extend(bc.Z[r] * ((a-1)*bc.x_min) for r, a in body.items() if a > 1.)
    inside = []
    for r, _, _, z, dream, _ in on:
        if dream:
            inside.append(bc.Z[r] if z is None else z)
        elif bc._key_at[r].startswith(_AREAS[PLACE]):
            senses.append(bc.Z[r] if z is None else z)
        elif z is not None and bc._key_at[r].startswith(_AREAS[THING]):
            senses.append(z)
    # Прогноз до записи встречи, после вычитания предъявленного. Учитываем лишь ожившие сборки.
    if bc._forecast is not None:
        activity = xs * free[:bc._m]
        if body:
            activity[list(body)] = 0  # афферентный вход тела идёт отдельно от зажатых строк
        rows = activity.nonzero().flatten()
        if rows.numel():
            torch, _ = torch_device()
            # Как в L2, общий фон популяции не свидетельствует о конкретной мысли.
            z = bc.Z[rows] - bc._axes()[rows]
            w = torch.minimum(xs[rows] / grains, bc._projection(bc._forecast, z))
            inside.append(w.to(z.dtype) @ z)
    for stream in streams:
        span, outer, inner = bc._scene.get(stream, (0, None, None))
        if senses:
            outer = sum(senses) * grains + (0 if outer is None else outer)
        if inside:
            inner = sum(inside) * grains + (0 if inner is None else inner)
        bc._scene[stream] = span + grains, outer, inner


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
    if outer is not None or inner is not None:
        # Встречные токи сдвигают фазу целого относительно золотых часов. В MC остаётся исходная речь.
        context = ((0 if outer is None else outer) - (0 if inner is None else inner)) / span
        shift = (context * bc._advance.conj()).imag / (1 + context.norm() * bc.x_min)
        phase = phase + shift.atan()
    phase = phase.cpu().numpy()
    key = bc._coherent(CHUNK, phase, floor)
    row = bc._r(key)
    if outer is not None or inner is not None:
        address = bc._row_phase(row)
        if outer is not None:
            bc._bond_write_both(bc.MK[0], bc._MK_tot, address, outer / span)
        if inner is not None:
            # Та же связь, записанная навстречу адресу. Читается сопряжённым ходом.
            delta = address[:, None] * (inner / span)[bc._lat.nbr].conj()
            bc.MK[0].add_(delta)
            bc._MK_tot.add_(delta)
        bc._mk_active = True
        bc._mk_bg_cache = None
    if row not in bc._spectral:
        bc._bond_write(bc.MC, bc._row_phase(row), field)
        imprint(bc, row, cue)
        bc._mc_active = True
        bc._spectral[row] = height
        bc.span[row] = max(1, bc._k - start) * GRAIN_S
        bc.lvl[row] = float(floor)
        bc._restructure()
    bc.tag[row] = 0
    bc._just_wrapped_r = row
    bc._input(row, phase, bc._k, bc._k + 1, False)
    if floor < 3:
        onset(bc, stream, row, floor + 1, start)
    return key


def peaks(bc, row, max_steps=None):
    """Согласованный фильтр по всем слоям. Возвращает строки и амплитуды пиков."""
    from memory.core import CHUNK, GRAIN_S, WORD
    torch, dev = torch_device()
    width = bc._spectral[row]
    advance = bc._advance
    if not width:  # ранняя связка с периодическим носителем и временем в зёрнах
        from memory.crystal import TAU
        width = min(bc.n, max(1, round(float(bc.span[row]) / GRAIN_S)))
        step = round(bc.n / TAU)
        while math.gcd(step, bc.n) != 1:
            step += 1
        advance = torch.exp(1j * TWO_PI * (torch.arange(bc.n, device=dev).double() * step % bc.n) / bc.n)
    if max_steps is not None:
        width = min(width, max_steps)
    floor = int(bc.lvl[row]) - 1
    cells = (bc.live[:bc._m] & (bc.lvl[:bc._m] == floor)
             & (bc.area[:bc._m] == (CHUNK if floor else WORD))).nonzero().flatten()
    if not cells.numel() or width <= 0:
        return cells[:0], bc.x[:0]
    residual = bc._bond_read(bc.MC, bc._row_phase(row))
    # Фаза целого задаёт направление. Ортогональная компонента —
    # перекрёстная помеха других адресов MC.
    axis = bc.Z[row]
    residual = axis * (residual * axis.conj()).real.clamp_min(0)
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


def legacy(bc, row, limit):
    """Волны прежних файлов распространялись шагом Чебышёва по соседям."""
    from memory.core import GRAIN_S
    from memory.crystal import lattice, OMEGA_ECHO_RAD_S
    torch, _ = torch_device()
    pop = (bc.live[:bc._m] & (bc.lvl[:bc._m] < bc.lvl[row]) & bc._speech()).nonzero().flatten()
    if not len(pop):
        return []
    wave = bc._bond_read(bc.MC, bc._row_phase(row))
    step = lattice(bc.n, bc._lat.k, GRAIN_S, OMEGA_ECHO_RAD_S, order=8).step
    bar = 1.4 * max(3.6, math.sqrt(2 * math.log(len(pop)))) * wave.norm() / (bc.n * math.sqrt(2))
    z = bc.Z[pop]
    scores = []
    for _ in range(max(240, math.ceil(float(bc.span[row]) / GRAIN_S) + 1) if limit is None else limit):
        scores.append((z @ wave.conj()).real / bc.n)
        wave = step(wave)
    if not scores:
        return []
    s = torch.stack(scores)
    height, ix = s.max(1)
    local = torch.nn.functional.max_pool1d(s.T[None], 3, stride=1, padding=1)[0].T
    t = ((height > bar) & (height >= local.gather(1, ix[:, None]).flatten())).nonzero().flatten()
    return pop[ix[t]].tolist()
