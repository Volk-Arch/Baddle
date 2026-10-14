"""Зрение (`rt.vision`): глаз ⊕ стоячее поле — что видит миг (`see`): взгляд ⊕ шаг стоячего поля ⊕ клетки пути одной записью
на устройстве (путь едет в ней седоком — `Cone.rider`), неожиданность шага и событие мира, вид вещи под фовеей, карта головы
для места. Взгляд один на всякий миг: первый взгляд источника — тот же шаг (шагом саккады: новой камере магно сравнить
нечего). Что едет с миром (путь тела, метки осмотра, файлы вещей), ставит дом по снимку мига (`house/moment`). Держит
прошлый взгляд, стоячее поле и историю неожиданности."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np


def ordinary():
    """«Из ряда вон» глаза: медиана ⊕ два робастных разброса своей истории в окне (кадр-разрыв бар не поднимает); не
    прожита — молчит."""
    from house.laws import EVENT_WINDOW_S, Lived
    return Lived(EVENT_WINDOW_S)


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
        self._surprise_hist = ordinary()  # прожитые неожиданности шага — «из ряда вон» глаза

    # ── кадр ──
    def eye_frame(self, image, right, optics: dict):
        """Раскладка кадра пары → разложение; каждый кадр — новый миг света. `right` — None у одноглазого источника; `optics`
        — оптика закона источника (`optics_of`: чего закон не объявил — глаз тела `CAM`), RGB."""
        from vision.optics import frames
        # сетка размечена в углах (`docs/eye.md` §4)
        return frames(np.asarray(image), None if right is None else np.asarray(right), **optics)

    def field(self):
        """Стоячее поле, в системе головы."""
        return self._inner

    # ── что видит миг ──
    def see(self, frame, frame_right, gaze, eye, saccade: bool, own, law, rider) -> dict:
        """Один взгляд в `gaze` (рад, система головы), ШАГОМ ПОЛЯ: глаз читает кадр, поле шагает прочитанным, путь едет
        седоком (`rider`: источник, есть ли пара, шаг → его читатель или (None, None)) — одной записью на устройстве. Сведение —
        диспаритет прошлого взгляда там, куда глаз пришёл (у зверя вергенция идёт с саккадой; остаток меряет фовея); новый
        источник — новый вид: шаг саккады, сведения нет. `own` — своё движение головы (`Head.feel`: поворот — приор хода,
        `ahead` — куда идёт тело в голове, фокус расширения); набегает только на идущее тело — без отолитов (`g_lat` закона
        `law`) тела нет. Вещь — докуда поле держит то же, что под фовеей (`InnerEye.reach`). → снимок мига: всё, что нужно
        пути, памяти, акту и взгляду, не заглядывая в живые органы."""
        from body.self_motion import lives
        from memory.places import layout
        from vision.eye import default_eye, parvo_eye, source_of
        from vision.optics import optics_of
        fr = self.eye_frame(frame, frame_right, optics_of(law))
        src = source_of(fr)
        g = (float(gaze[0]), float(gaze[1]))
        same = self._sight is not None and self._sight.source == src
        saccade = bool(saccade) or not same                       # новая камера — магно нечего сравнить
        verge = self._sight.verge_for(g) if same else 0.0
        forward = (float(own["ahead"]), 0.0) if lives(law) else None
        reader, rargs = rider(src, fr.right is not None, own["step_s"])
        fld = self._inner
        surprise, cells = fld.step(fr.geo, default_eye().look_spec(fr, fine=parvo_eye()), g, verge, own["turn"], eye,
                                   saccade, forward, reader, rargs, self._sight.seen if same else None)
        sight = default_eye().sight_of(SimpleNamespace(out=fld.look_out, fr=fr, g=g, v=verge, fine=parvo_eye()))
        self._sight = sight
        # событие — неожиданность из ряда вон; шаг саккады не судил и в историю не идёт
        hist = self._surprise_hist
        event = not saccade and hist.out_of_ordinary(surprise)
        if not saccade:
            hist.add(surprise, own["when"])
        # личность вещи — с поля, следом фовеи в протяжённости цели, парво (вентральный путь)
        reach = max(float(default_eye().thf), fld.reach())             # вещь — докуда поле держит то же
        head = head_view(sight, np.abs(fld.V.detach().cpu().numpy()), fld.coarse_col())   # громкость мод ⊕ цвет
        # `paired` — у глаза, не у передавшего кадры; без пары дальность nan, сведение 0
        return {"sight": sight,
                "field": fld,                     # стоячее поле, как его оставил шаг: его чтения — взгляду, акту, пути
                "surprise": surprise,             # неожиданность шага, доля энергии вида (0 на саккаде; от `TORN` — разрыв)
                "saccade": saccade,               # магно молчало: шаг саккады (и первый шаг источника)
                "cells": cells,                   # клетки пути, записанные шагом (`Cone.read`)
                "event": surprise if event else 0.0,   # событие мира — неожиданность, когда она из ряда вон; иначе 0
                "view": fld.view(reach),
                # где вещь: направление взгляда, рад (та же вещь — по непрерывности взгляда) ⊕ протяжённость, рад
                "at": (float(sight.gaze[0]), float(sight.gaze[1]), float(reach)),
                "head": head,                     # карта головы: ожидание места — взгляду
                "layout": layout(head),           # раскладка — месту
                "paired": bool(sight.paired)}
