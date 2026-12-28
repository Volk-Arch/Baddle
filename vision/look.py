"""Зрение (`rt.vision`): глаз ⊕ стоячее поле — что видит миг (`see`): взгляд ⊕ шаг стоячего поля ⊕ клетки пути одной записью
на устройстве (путь едет в ней седоком — `Cone.rider`), неожиданность шага и событие мира, вид вещи под фовеей, карта головы
для места. Взгляд один на всякий миг: первый взгляд источника — тот же шаг (новой камере магно сравнить нечего —
`InnerEye.step`). Что едет с миром (путь тела, торможение возврата), ставит дом по снимку мига (`house/moment`). Держит
прошлый взгляд и стоячее поле."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np


def head_contrast(out, gaze):
    """Measured parvo light in fixed head directions, before the standing field.

    Integrate solid angles, not cell counts. A fixation increases sampling
    density, but does not make that portion of the image brighter. No light
    is carried forward from a previous fixation or filled in from memory.
    """
    from vision.eye import cell_dirs, cell_of, default_eye, parvo_eye
    fine, coarse = parvo_eye(), default_eye()
    r, s, inside = cell_of(coarse, *cell_dirs(fine.ecc_of(), fine.alpha, gaze))
    visible = inside & out["fseen"].cpu().numpy()
    at = (r[visible] * coarse.spokes + s[visible])
    weights = fine.area()[np.where(visible)[0]]
    shape = (coarse.rings, coarse.spokes)

    def pool(values):
        return np.bincount(at, weights=weights * values, minlength=np.prod(shape)).reshape(shape)

    area = pool(1.)
    valid = area > 0.
    light = np.zeros((*shape, 2), np.complex64)
    if not valid.any():
        return light, valid
    y = out["flum"].cpu().numpy()[visible]
    chroma = out["fcol"]
    if chroma is not None:
        c = np.nan_to_num(chroma.cpu().numpy()[visible])
        light[..., 1] = pool(c.real) + 1j * pool(c.imag)
    # Remove spatially uniform illumination. A one-count dark floor keeps
    # quantisation noise in near darkness from becoming a full-strength cue.
    mean = y[0] + np.average(y - y[0], weights=weights)
    light[..., 0] = pool(y - mean)
    light[valid] /= area[valid, None]
    aperture = np.minimum(area, coarse.area()[:, None])
    light *= np.sqrt(aperture[..., None] / aperture.sum())
    light /= np.sqrt(1. + mean**2 + np.vdot(light, light).real)
    return light, valid


def retinal_current(before, after):
    """Ориентированная площадь между двумя отсчётами тех же клеток ⊕ межклеточный ток Рейхардта.

    Фазовое биение внутри клетки (`Im(conj(a)·b)`) точно меряет тонкие сдвиги (1–4 пкс),
    а антисимметричный ток огибающей между соседними клетками (`E_i(t₀)·E_j(t₁) − E_j(t₀)·E_i(t₁)`)
    устраняет заворот фазы (алиасинг знака) при быстрых движениях центра и поворотах камеры.
    Оба члена строго антисимметричны, обнуляются на покое/ровном свете и живут на общей апертуре.
    """
    from vision.eye import cell_dirs, default_eye
    eye = default_eye()
    area = eye.area()[:, None]
    aperture = (area * (before.seen | after.seen)).sum()
    if not aperture:
        return None
    common = before.seen & after.seen
    a, b = before.z, after.z
    # Im(conj(a) b). Явный определитель даёт точный ноль при a == b.
    turn = a.real * b.imag - a.imag * b.real
    phase_cur = (turn @ np.exp(-1j * eye.theta)) * common

    # Межклеточный антисимметричный коррелятор Рейхардта по амплитудной огибающей |z|
    # (1 и 2 шага по кольцам и спицам; деление на число шагов 2 оставляет масштаб без свободных констант).
    ea = np.sqrt((a.real * a.real + a.imag * a.imag).sum(axis=-1))
    eb = np.sqrt((b.real * b.real + b.imag * b.imag).sum(axis=-1))
    cx, cy = cell_dirs(eye.ecc_of(), eye.alpha)
    pos = cx + 1j * cy
    rings = eye.rings
    env_cur = np.zeros_like(phase_cur)
    for dr, ds in ((-1, 0), (1, 0), (0, -1), (0, 1), (-2, 0), (2, 0), (0, -2), (0, 2)):
        r0 = slice(max(0, -dr), rings - max(0, dr))
        r1 = slice(max(0, dr), rings - max(0, -dr))
        ea_n = np.roll(ea[r1], -ds, axis=1)
        eb_n = np.roll(eb[r1], -ds, axis=1)
        ok = common[r0] & np.roll(common[r1], -ds, axis=1)
        dpos = np.roll(pos[r1], -ds, axis=1) - pos[r0]
        u = dpos / np.maximum(np.abs(dpos), 1e-9)
        env_cur[r0] += (ea[r0] * eb_n - eb[r0] * ea_n) * ok * u
    return (phase_cur + 0.5 * env_cur) * np.sqrt(area / aperture)


def head_view(sight, amp, col) -> SimpleNamespace:
    """КАРТА ГОЛОВЫ: клетки головы берут громкость мод `amp` (R, S, O) и цвет поля `col` (R, S) у покрывающей клетки
    взгляда — куда бы ни смотрел глаз, место одно; сцену узнают по грубой периферии (Larson & Loschky 2009).
    → (amp, hue, back — клетка головы под каждой клеткой взгляда, −1 вне поля)."""
    from vision.eye import cell_dirs, cell_of, default_eye
    eye = default_eye()
    ecc, alpha = np.asarray(eye.ecc_of(), dtype=float), np.asarray(eye.alpha, dtype=float)
    g = (float(sight.gaze[0]), float(sight.gaze[1]))
    hx, hy = cell_dirs(ecc, alpha)                                  # центры клеток головы
    r, k, ok = cell_of(eye, hx - g[0], hy - g[1])                   # клетка взгляда, что их вмещает
    idx = r * eye.spokes + k
    a = np.asarray(amp)
    amp = np.where(ok[..., None], a.reshape(-1, a.shape[2])[idx], 0.0)
    hue = np.where(ok, np.asarray(col).reshape(-1)[idx], 0.0)
    br, bk, bok = cell_of(eye, *cell_dirs(ecc, alpha, g))          # клетки взгляда в системе головы
    return SimpleNamespace(amp=amp, hue=hue, back=np.where(bok, br * eye.spokes + bk, -1))


class Vision:
    """От света до снимка мига."""

    def __init__(self):
        self.interrupt()
        self._retina_io = None
        from vision.standing_field import InnerEye
        self._inner = InnerEye()         # стоячее поле

    def interrupt(self):
        """Через разрыв наблюдения нет пары ни для движения, ни для сведения."""
        self._sight = None
        self._current = None
        self._contrast = None
        self._field_seen = None
        self._travel = None

    @property
    def between_views(self):
        return self._travel is not None

    def prepare_stereo(self, shape, fov_deg, path):
        """Записать оба графа на пустых буферах без взгляда, переноса и входа в память."""
        from body.path import reader
        from vision.eye import default_eye, parvo_eye, source_of
        from vision.optics import stereo_buffers
        fr = stereo_buffers(shape, fov_deg)
        if fr is None:
            return
        eye = default_eye()
        spec = eye.look_spec(fr, fine=parvo_eye())
        args = path.cells_args(source_of(fr), True, 0., 0., 0., {}, np.zeros((eye.rings, eye.spokes)))
        self._inner.prepare(fr.geo, spec, reader, args, None)
        self._retina_graph(spec)

    def _retina_graph(self, spec):
        from house.device import capture, torch_device
        torch, dev = torch_device()
        io = self._retina_io
        if io is None or io.key != spec.key:
            io = self._retina_io = SimpleNamespace(
                key=spec.key, hold=spec.hold, graph=None,
                inp=torch.zeros(3, dtype=torch.float64, device=dev),
                host=torch.zeros(3, dtype=torch.float64, pin_memory=True))
            capture(io, lambda buf: spec.fn(buf.inp))
        return io

    def _read_light(self, spec, gaze, verge):
        """Обе сетчатки между шагами стоячего поля. Тот же Eye.look_spec, без записи поля."""
        from house.device import replay, torch_device
        if spec.key is None:
            torch, dev = torch_device()
            return spec.fn(torch.as_tensor((*gaze, verge), dtype=torch.float64, device=dev))
        io = self._retina_graph(spec)
        io.host.numpy()[:] = (*gaze, verge)
        io.inp.copy_(io.host, non_blocking=True)
        return replay(io)

    # ── что видит миг ──
    def see(self, frame, frame_right, gaze, eye, saccade: bool, own, law, rider, *, retinal_only=False) -> dict:
        """Один взгляд в `gaze` (рад, система головы), ШАГОМ ПОЛЯ: глаз читает кадр, поле шагает прочитанным, путь едет
        седоком (`rider`: источник, есть ли пара, шаг → его читатель или (None, None)) — одной записью на устройстве. Сведение —
        диспаритет прошлого взгляда там, куда глаз пришёл (у зверя вергенция идёт с саккадой; остаток меряет фовея); новый
        источник — новый вид: прошлого взгляда нет, сведения нет. `saccade` — копия команды скачка глаза (`Gaze.now`): с
        новым источником она в снимке тем, кто учится видом. `own` — своё движение головы (`Head.feel`: поворот — приор
        хода, `ahead` — куда идёт тело в голове, фокус расширения); набегает только на идущее тело — без отолитов (`g_lat`
        закона `law`) тела нет. Вещь — докуда от фовеи дошла волна группировки (`InnerEye.grouping`). → снимок мига: всё,
        что нужно пути, памяти, акту и взгляду, не заглядывая в живые органы."""
        from body.self_motion import lives
        from memory.places import layout
        from vision.eye import VIEW_PARTS, default_eye, parvo_eye, source_of, view_at
        from vision.optics import frames, optics_of
        # раскладка кадра пары — каждый кадр новый миг света; оптика — закона источника (`optics_of`: чего закон не
        #   объявил — глаз тела `CAM`); сетка размечена в углах (`docs/eye.md` §4)
        fr = frames(np.asarray(frame), None if frame_right is None else np.asarray(frame_right), **optics_of(law))
        src = source_of(fr)
        g = (float(gaze[0]), float(gaze[1]))
        same = (self._sight is not None and self._sight.source == src
                and self._sight.paired == (fr.right is not None))
        saccade = bool(saccade) or not same                       # новая камера — новый вид, как скачок
        verge = self._sight.verge_for(g) if same else 0.0
        # Ток сравнивает соседние экспозиции. Перенос поля сравнивает два
        # шага поля и учитывает ВСЕ промежуточные повороты головы и глаз.
        if not same:
            self._field_seen = self._travel = None
        turn, span, jumped = own["turn"], own["step_s"], saccade
        if self._travel is not None:
            head0, eye0, elapsed, jump0 = self._travel
            turn, eye = np.add(head0, turn), np.add(eye0, eye)
            span += elapsed
            jumped |= jump0
        spec = default_eye().look_spec(fr, fine=parvo_eye())
        if retinal_only:
            self._travel = turn, eye, span, jumped
            out = self._read_light(spec, g, verge)
        else:
            pitch = float(law.get("neck_pitch", 0.0))
            forward = None
            if lives(law):
                ahead = float(own["ahead"])
                forward = (float(np.arctan2(np.sin(ahead), np.cos(ahead) * np.cos(pitch))), -pitch)
            reader, rargs = rider(src, fr.right is not None, span)
            fld = self._inner
            surprise, cells = fld.step(fr.geo, spec, g, verge, turn, eye, jumped,
                                       forward, reader, rargs, self._field_seen, span, pitch=pitch)
            out = fld.look_out
        sight = default_eye().sight_of(SimpleNamespace(out=out, fr=fr, g=g, v=verge, source=src))
        light, visible = head_contrast(out, g)
        delta = None
        if same and self._contrast is not None:
            prior, was = self._contrast
            delta = (light - prior) * (visible & was)[..., None]
        self._contrast = light, visible
        current = None if saccade else retinal_current(self._sight, sight)
        # MM predicts a change between successive receptor fronts. After a
        # saccade there is no pair in a common retinal frame yet.
        change = None if current is None or self._current is None else current - self._current
        self._current = current
        self._sight = sight
        measured = dict(sight=sight, contrast=light, contrast_change=delta, current=current,
                        current_change=change, paired=bool(sight.paired))
        if retinal_only:
            return measured
        self._field_seen = sight.seen
        self._travel = None
        # личность вещи — вид у взгляда в маске волны группировки, парво (вентральный путь) с плотного слоя поля: тот же закон
        #   и то же чтение, что у кандидатов шаблона
        mask = fld.grouping()
        head = head_view(sight, np.abs(fld.V.detach().cpu().numpy()), fld.coarse_col())   # громкость мод ⊕ цвет
        # `paired` — у глаза, не у передавшего кадры; без пары дальность nan, сведение 0
        return {**measured, "step_s": span, "turn": turn,
                "field": fld,                     # стоячее поле, как его оставил шаг: его чтения — взгляду, акту, пути
                "surprise": surprise,             # неожиданность шага, доля энергии вида в мере магно (от `TORN` — разрыв)
                "saccade": jumped,                # копия скачка глаза (и первый шаг источника)
                "cells": cells,                   # клетки пути, записанные шагом (`Cone.read`)
                "view": view_at(sight, [sight.gaze], mask, fld, VIEW_PARTS)[0],
                "view_mask": mask,
                # где вещь: направление взгляда, рад (та же вещь — по непрерывности взгляда)
                "at": (float(sight.gaze[0]), float(sight.gaze[1])),
                "head": head,                     # карта головы: ожидание места — взгляду
                "layout": layout(head)}
