"""Зрение (`rt.vision`): глаз ⊕ стоячее поле — что видит миг (`see`): взгляд ⊕ шаг стоячего поля ⊕ клетки пути одной записью
на устройстве (путь едет в ней седоком — `Cone.rider`), событие мира, вид вещи под фовеей, карта головы для места. Что едет
с миром (путь тела, метки осмотра, файлы вещей, шаг тела), ставит дом по снимку мига (`house/moment`). Держит взгляд, стоячее
поле, прожитое шага (`world`) и историю неожиданности."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np


def ordinary():
    """«Из ряда вон» глаза: медиана ⊕ два робастных разброса своей истории в окне (кадр-разрыв бар не поднимает); не
    прожита — молчит."""
    from house.laws import EVENT_WINDOW_S, OUT_OF_ORDINARY, Lived
    return Lived(EVENT_WINDOW_S, 30, OUT_OF_ORDINARY, robust=True)


def _look_cell(x, y) -> tuple:
    """Клетка сетчатки над направлением (x, y), рад → (номер, внутри ли поля)."""
    from house.laws import TWO_PI
    from vision.eye import default_eye
    eye = default_eye()
    n_r, n_s = eye.rings, eye.spokes
    e = np.hypot(x, y)
    a = np.remainder(np.arctan2(y, x), TWO_PI)
    r = np.searchsorted(np.asarray(eye.edge, dtype=float), e, side="right") - 1
    ok = (r >= 0) & (r < n_r)
    sp = np.remainder(np.floor(a / (TWO_PI / n_s) + 0.5).astype(np.int64), n_s)
    return np.clip(r, 0, n_r - 1) * n_s + sp, ok


def head_view(sight, amp, col) -> SimpleNamespace:
    """КАРТА ГОЛОВЫ: клетки головы берут громкость мод `amp` (R, S, O) и цвет поля `col` (R, S) у покрывающей клетки
    взгляда — куда бы ни смотрел глаз, место одно; сцену узнают по грубой периферии (Larson & Loschky 2009).
    → (amp, hue, back — клетка головы под каждой клеткой взгляда, −1 вне поля)."""
    from vision.eye import cell_dirs, default_eye
    eye = default_eye()
    ecc, alpha = np.asarray(eye.ecc_of(), dtype=float), np.asarray(eye.alpha, dtype=float)
    g = (float(sight.gaze[0]), float(sight.gaze[1]))
    hx, hy = cell_dirs(ecc, alpha)                                  # центры клеток головы
    idx, ok = _look_cell(hx - g[0], hy - g[1])
    a = np.asarray(amp)
    amp = np.where(ok[..., None], a.reshape(-1, a.shape[2])[idx], 0.0)
    hue = np.where(ok, np.asarray(col).reshape(-1)[idx], 0.0)
    back, bok = _look_cell(*cell_dirs(ecc, alpha, g))               # клетки взгляда в системе головы
    return SimpleNamespace(amp=amp, hue=hue, back=np.where(bok, back, -1))


class Vision:
    """От света до снимка мига."""

    def __init__(self):
        self._look = None                # (разложение, взгляд); прошлый даёт сведение
        self._inner = None               # стоячее поле
        self.world = None                # shift · surprise · explained · suppressed
        self._surprise_hist = None

    # ── кадр ──
    def eye_frame(self, image, right=None, optics=None):
        """Раскладка кадра пары → разложение; каждый кадр — новый миг света. `optics` — закон источника; без него — глаз тела
        `CAM`, RGB."""
        from vision.optics import frames, optics_of
        # сетка размечена в углах (`docs/eye.md` §4)
        return frames(np.asarray(image), None if right is None else np.asarray(right),
                      **(optics_of({}) if optics is None else optics))

    def _moment_look(self, fr, gaze):
        """Взгляд мига как часть записи мига (`Eye.recorded_look`): глаз читает кадр, поле шагает им и путь читает клетки одним
        повтором на устройстве; строка взгляда едет наружу после шага. Геометрия источника (острота, σ колец, есть ли пара) —
        прошлого взгляда: у источника она постоянна. → (запись взгляда, взгляд-заготовка, сведение, рад) или None — прошлого
        взгляда этого источника нет или раскладка не записана (первый взгляд читается целиком)."""
        from vision.eye import default_eye, parvo_eye
        if self._look is None:
            return None
        pf, prev = self._look
        if pf.optics != fr.optics or pf.cam_shape != fr.cam_shape or (pf.right is None) != (fr.right is None):
            return None
        spec = default_eye().recorded_look(fr, fine=parvo_eye())
        if spec is None:
            return None
        g = (float(gaze[0]), float(gaze[1]))
        sight = SimpleNamespace(gaze=np.array(g), acuity=prev.acuity, sigma=prev.sigma, seen=prev.seen, ecc=prev.ecc,
                                source=prev.source, paired=prev.paired, dev=None, fine=None)
        return spec, sight, prev.verge_for(g)

    def look(self, fr, gaze):
        """Одно чтение кадра на миг там, куда смотрит глаз (`gaze`, рад, система головы), магно и парво разом; сведение —
        диспаритет прошлого взгляда там, куда глаз пришёл (у зверя вергенция идёт с саккадой; остаток меряет фовея)."""
        from vision.eye import default_eye, parvo_eye
        prev = None if self._look is None else self._look[1]
        g = (float(gaze[0]), float(gaze[1]))
        sight = default_eye().look(fr, gaze=g, verge=prev.verge_for(g) if prev is not None else 0.0, fine=parvo_eye())
        self._look = (fr, sight)
        return sight

    def field(self):
        """Стоячее поле, в системе головы."""
        inner = self._inner
        if inner is None:
            from vision.standing_field import InnerEye
            inner = self._inner = InnerEye()
        return inner

    # ── шаг мира ──
    def world_step(self, sight, own, law, rider, eye=(0.0, 0.0), saccade: bool = False, look=None,
                   verge: float = 0.0) -> tuple:
        """Шаг мира раз на кадр: поле переносится ходом и впитывает взгляд, путь едет седоком той же записи (`rider`); поворот
        головы (`own`, `Head.feel`) — приор хода; `eye` — поворот глаза за шаг, рад; `saccade` — магно молчит. Набегает только
        на идущее тело: без отолитов (`g_lat` закона источника `law`) тела нет. → (прожитое шага {shift · surprise · explained ·
        suppressed}, клетки пути, событие — неожиданность из ряда вон)."""
        from body.self_motion import on_head
        # куда идёт тело в системе головы (фокус расширения): вперёд тела — против поворота шеи; обернулась — пространство
        #   тела разворачивается кругом
        forward = on_head(own["travel"], 0.0, own["head"])
        goes = law is not None and "g_lat" in law
        reader, rargs = rider(sight, own["step_s"])
        w = self.field().step(sight, turn=own["turn"], eye=eye, saccade=saccade, forward=forward if goes else None,
                              reader=reader, rargs=rargs, look=look, verge=verge)
        self.world = {"shift": (float(w["shift"][0]), float(w["shift"][1])),
                      "surprise": float(w["surprise"]), "explained": float(w["explained"]),
                      "suppressed": bool(w["suppressed"])}   # магно молчало (саккада)
        # событие — неожиданность из ряда вон; шаг саккады в историю не идёт
        hist = self._surprise_hist
        if hist is None:
            hist = self._surprise_hist = ordinary()
        sp = self.world["surprise"]
        event = bool(not w["suppressed"] and hist.out_of_ordinary(sp))
        if not w["suppressed"]:
            hist.add(sp, own["when"])
        return self.world, w["cells"], event

    # ── что видит миг ──
    def see(self, frame, frame_right, gaze, eye, saccade: bool, own, law, rider) -> dict:
        """Один взгляд в `gaze` (рад, система головы): поле шагает с путём седоком (`rider`), вид вещи — следом фовеи, карта
        головы — месту. `own` — своё движение головы (`Head.feel`); `law` — закон источника (оптика, отолиты); вещь — докуда
        поле держит то же, что под фовеей (`InnerEye.reach`). → снимок мига: всё, что нужно пути, памяти, акту и взгляду, не
        заглядывая в живые органы."""
        from memory.places import layout
        from vision.eye import default_eye, parvo_eye
        from vision.optics import optics_of
        fr = self.eye_frame(frame, frame_right, optics_of({} if law is None else law))
        # подряд на устройстве: взгляд → поле → путь
        pend = self._moment_look(fr, gaze)
        if pend is None:
            sight = self.look(fr, gaze)
            world, cells, event = self.world_step(sight, own, law, rider, eye, saccade)
        else:
            spec, ready, verge = pend
            world, cells, event = self.world_step(ready, own, law, rider, eye, saccade, look=spec, verge=verge)
            g = (float(ready.gaze[0]), float(ready.gaze[1]))
            sight = default_eye().sight_of(SimpleNamespace(out=self.field().look_out, fr=fr, g=g, v=verge, fine=parvo_eye()))
            self._look = (fr, sight)
        fld = self.field()
        # личность вещи — с поля, следом фовеи в протяжённости цели, парво (вентральный путь)
        reach = max(float(default_eye().thf), fld.reach())             # вещь — докуда поле держит то же
        head = head_view(sight, np.abs(fld.V.detach().cpu().numpy()), fld.coarse_col())   # громкость мод ⊕ цвет
        surprise = world["surprise"] if event else 0.0
        # `paired` — у глаза, не у передавшего кадры; без пары дальность nan, сведение 0
        return {"sight": sight,
                "field": fld,                     # стоячее поле, как его оставил шаг: его чтения — взгляду, акту, пути
                "world": world,
                "cells": cells,                   # клетки пути, записанные шагом (`Cone.read`)
                # событие мира — неожиданность шага, когда она из ряда вон (от `TORN` — разрыв); иначе 0; вход химии — то же,
                #   когда канал не плоский (плоский кадр молчит)
                "event": surprise, "startle": surprise if event and bool(sight.fine.z.abs().any()) else 0.0,
                "view": fld.view(reach),
                # где вещь: направление взгляда, рад (та же вещь — по непрерывности взгляда) ⊕ протяжённость, рад
                "at": (float(sight.gaze[0]), float(sight.gaze[1]), float(reach)),
                "head": head,                     # карта головы: ожидание места — взгляду
                "layout": layout(head),           # раскладка — месту
                "paired": bool(sight.paired)}
