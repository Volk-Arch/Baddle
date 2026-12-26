"""Зрение (`rt.vision`): глаз ⊕ стоячее поле — что видит миг (`see`): взгляд ⊕ шаг стоячего поля ⊕ клетки пути одной записью
на устройстве (путь едет в ней седоком — `Cone.rider`), неожиданность шага и событие мира, вид вещи под фовеей, карта головы
для места. Взгляд один на всякий миг: первый взгляд источника — тот же шаг (новой камере магно сравнить нечего —
`InnerEye.step`). Что едет с миром (путь тела, торможение возврата), ставит дом по снимку мига (`house/moment`). Держит
прошлый взгляд и стоячее поле."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np


def retinal_current(before, after):
    """Ориентированная площадь между двумя отсчётами тех же клеток.

    Квадратуры — вправо и вверх. Габор читает строки вниз, поэтому
    проекция его оси на вертикаль меняет знак. В квадрат нормы клетка
    входит со своей долей телесного угла общей апертуры.
    """
    from vision.eye import default_eye
    eye = default_eye()
    area = eye.area()[:, None]
    aperture = (area * (before.seen | after.seen)).sum()
    if not aperture:
        return None
    a, b = before.z, after.z
    # Im(conj(a) b). Явный определитель даёт точный ноль при a == b.
    turn = a.real * b.imag - a.imag * b.real
    return (turn @ np.exp(-1j * eye.theta)) * (before.seen & after.seen) * np.sqrt(area / aperture)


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
        self._sight = None               # прошлый взгляд: источник, видимое (окно поворота), сведение; None — не смотрел
        from vision.standing_field import InnerEye
        self._inner = InnerEye()         # стоячее поле

    def interrupt(self):
        """Через разрыв наблюдения нет пары ни для движения, ни для сведения."""
        self._sight = None

    # ── что видит миг ──
    def see(self, frame, frame_right, gaze, eye, saccade: bool, own, law, rider) -> dict:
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
        forward = (float(own["ahead"]), 0.0) if lives(law) else None
        reader, rargs = rider(src, fr.right is not None, own["step_s"])
        fld = self._inner
        surprise, cells = fld.step(fr.geo, default_eye().look_spec(fr, fine=parvo_eye()), g, verge, own["turn"], eye, saccade,
                                   forward, reader, rargs, self._sight.seen if same else None, own["step_s"])
        sight = default_eye().sight_of(SimpleNamespace(out=fld.look_out, fr=fr, g=g, v=verge, source=src))
        current = None if saccade else retinal_current(self._sight, sight)
        self._sight = sight
        # личность вещи — вид у взгляда в маске волны группировки, парво (вентральный путь) с плотного слоя поля: тот же закон
        #   и то же чтение, что у кандидатов шаблона
        mask = fld.grouping()
        head = head_view(sight, np.abs(fld.V.detach().cpu().numpy()), fld.coarse_col())   # громкость мод ⊕ цвет
        # `paired` — у глаза, не у передавшего кадры; без пары дальность nan, сведение 0
        return {"sight": sight,
                "current": current,                # локальное биение до переноса и узнавания
                "field": fld,                     # стоячее поле, как его оставил шаг: его чтения — взгляду, акту, пути
                "surprise": surprise,             # неожиданность шага, доля энергии вида в мере магно (от `TORN` — разрыв)
                "saccade": saccade,               # копия скачка глаза (и первый шаг источника)
                "cells": cells,                   # клетки пути, записанные шагом (`Cone.read`)
                "view": view_at(sight, [sight.gaze], mask, fld, VIEW_PARTS)[0],
                # где вещь: направление взгляда, рад (та же вещь — по непрерывности взгляда)
                "at": (float(sight.gaze[0]), float(sight.gaze[1])),
                "head": head,                     # карта головы: ожидание места — взгляду
                "layout": layout(head),           # раскладка — месту
                "paired": bool(sight.paired)}
