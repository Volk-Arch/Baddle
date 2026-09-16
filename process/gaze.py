"""Взгляд сверху: что впереди, что в уме, и куда от этого тянет фовею.

Орган держит только снимок ожидания (`_expect_snap`), который выкладывает медленный путь конвейера; остальное
читает у места и вещи и отдаёт одной тягой (x, y, сила) для `saccade.bias_field`.
"""
from __future__ import annotations


class Gaze:
    """Ожидание мига и тяга взгляда сверху: место целит глаз, мысль целит глаз."""

    def __init__(self, rt):
        self.rt = rt
        self._expect_snap = None

    def _expectation(self) -> dict:
        """Что впереди и что в уме — для быстрого пути: снимок медленного пути (`_expect_snap`), а без конвейера —
        прямо из ядра (писать его одновременно некому). Быстрый путь не читает ядро, пока его пишет медленный."""
        snap = self._expect_snap
        return snap if snap is not None else self._expect_now()

    def _expect_now(self) -> dict:
        """{ahead: `what_is_ahead`, want: раскладка ожидаемого места (им целит глаз), held: вещи и места, которые
        держит ядро, с весом удержания (им целит мысль)} — одно чтение ядра на миг, под замком ядра: его пишут миг
        мысли, узнавание и речь из своих потоков."""
        with self.rt._core:
            ahead = self.what_is_ahead(steps=1)
            place = self.rt.place
            w = place._place_index(ahead["view"])
            want = place._places_core().mean(w) if w is not None else None
            bc = self.rt.substrate.belief_core
            held = [(k, float(bc._hold[k])) for k in bc.held_keys()] if bc is not None else []
            return {"ahead": ahead, "want": want, "held": held}

    def _gaze_bias(self, arr, ex: "dict | None" = None) -> "tuple | None":
        """Тяга взгляда сверху — (x, y долей кадра, сила) или None; прикладывает её `saccade.bias_field`.
        Целит место (`_ahead_gaze`: ожидаемая раскладка против нынешней), нет его — мысль (`_held_gaze`: держимая
        вещь с живым файлом). Заметность умножается сверху, и громкая неожиданность берёт своё. Источник тяги
        пишется в `_gaze_hold["pull"]`."""
        ex = ex if ex is not None else self._expectation()
        bias = self._ahead_gaze(arr, ex)         # the place aims the eye…
        pull = "ahead" if bias is not None else None
        if bias is None:
            bias = self._held_gaze(arr, ex)      # …or the thought: a held thing whose object file is alive
            pull = "held" if bias is not None else None
        self.rt._gaze_hold["pull"] = pull        # руль идёт за взглядом, который тянет ожидание места
        return bias

    def _held_gaze(self, frame, ex: "dict | None" = None) -> "tuple | None":
        """Вещь целит глаз — двумя правами. Мысль: вещь, которую держит общее ядро, тянет фовею туда, где её объектный
        файл стоит сейчас (`ThingField.where`, перевезённое ходом мира), пока файл жив (мир на его месте объяснён
        больше половины, `trace`); сила тяги — вес удержания. Глаз сам: живой объектный файл, за которым взгляд не
        стоит, тянет его к себе силой своей жизни — объектное внимание, которое у зверя держит предмет через саккады в
        сторону и возвращает к нему (Kahneman & Treisman 1992, объектные файлы; Pylyshyn 1989, слежение за несколькими
        предметами до ~4), и оно доязыковое: имени вещи не нужно. Не к месту, где вещь видели когда-то: на новой сцене
        взгляд ушёл бы к прошлой вещи."""
        t = self.rt.thing._things
        if t is None or t.where.shape[0] == 0:
            return None
        ex = ex if ex is not None else self._expectation()
        import numpy as _np
        from core.suppression_posterior import HALF_SATURATED
        from process.saccade import gaze_frac as _gfr
        for k, _wgt in ex["held"]:
            ks = str(k)
            if not ks.startswith("вещь:t") or not ks[len("вещь:t"):].isdigit():
                continue
            w = int(ks[len("вещь:t"):])
            if w >= t.where.shape[0] or t.trace[w] <= HALF_SATURATED or not _np.all(_np.isfinite(t.where[w])):
                continue
            _b = _gfr(t.where[w], _np.shape(frame)[:2])
            return (float(_b[0]), float(_b[1]), float(min(1.0, max(0.0, _wgt))))
        # глаз сам: самый живой файл, на котором взгляд сейчас не стоит (стоящий держит `hold_gaze`)
        att = self.rt._gaze_hold["well"]
        alive = (t.trace > HALF_SATURATED) & _np.isfinite(t.where).all(axis=1)
        if att is not None and 0 <= int(att) < alive.size:
            alive[int(att)] = False
        if not alive.any():
            return None
        w = int(_np.flatnonzero(alive)[_np.argmax(t.trace[alive])])
        _b = _gfr(t.where[w], _np.shape(frame)[:2])
        return (float(_b[0]), float(_b[1]), float(t.trace[w]))

    def _ahead_gaze(self, frame, ex: "dict | None" = None) -> "tuple | None":
        """Let the place the road is about to become aim the eye.

        A view has no position, but its layout is retinotopic: compare the expected layout against the current one
        cell by cell in the periphery, and look where the change is biggest. Returns `(x, y, strength)` in frame
        fractions, or None when there is nothing to expect."""
        import numpy as _np
        ex = ex if ex is not None else self._expectation()
        conf = float(ex["ahead"]["confidence"])
        # no layout before a place has been seen: nothing to aim at is an answer, not an error
        want = ex["want"]
        if want is None or conf <= 0.0:
            return None
        from adapters.eye import default_eye, RINGS, SPOKES, ORIENTS
        here = self.rt.place._scene_layout(frame)
        want = _np.asarray(want, dtype=float)
        nr = RINGS - 2 * RINGS // 3
        g = nr * SPOKES * ORIENTS                    # периферия глаза: кольцо × спица × ориентация
        if here.size < g or want.size < g:
            return None
        # разница живёт в клетке, а клетка есть направление: `_grid` переводит её угол в пиксели той же
        # сеткой, какой смотрит глаз
        a = _np.abs(here[:g]).reshape(nr, SPOKES, ORIENTS).mean(2)
        b = _np.abs(want[:g]).reshape(nr, SPOKES, ORIENTS).mean(2)
        d = _np.abs(b - a)
        if not _np.any(d):
            return None
        r, sp = _np.unravel_index(int(_np.argmax(d)), d.shape)
        _hw = _np.shape(frame)[:2]
        eye = default_eye()
        from adapters.eye import SHARP_CAM
        cx, cy, _sg, _oi, _ec, _in, _f, _e = eye._grid(_hw, SHARP_CAM[1], (0.0, 0.0))   # угол острой камеры — как у сетки `eye_frame`
        return (float(cx[2 * RINGS // 3 + r, sp] / max(_hw[1], 1)),
                float(cy[2 * RINGS // 3 + r, sp] / max(_hw[0], 1)), conf)

    def what_is_ahead(self, steps: int = 1) -> dict:
        """Что впереди — читается общим ядром: от узла нынешнего места `steps` направленных шагов по `W_asym` к
        сильнейшему узлу места; уверенность — произведение сил рёбер (каждая ≤ 1). Наружу: место (яма) и уверенность."""
        _empty = {"stretch": None, "view": None, "confidence": 0.0}
        bc = self.rt.substrate.belief_core
        place = self.rt.place
        cur = place._place_cur
        if bc is None or cur is None:
            return dict(_empty)
        key, conf = f"место:p{cur}", 1.0
        for _ in range(max(1, int(steps))):
            xf = bc._nodes.get(key)
            if xf is None:
                return dict(_empty)
            # то же чтение «что за чем», что у слов (`step_from`: деление хаба, усталость узла)
            k, sc = bc.step_from(xf, key, kind="место:", adapt=False)
            if k is None:
                return dict(_empty)
            key, conf = k, conf * min(1.0, sc)
        view = key[len("место:"):]
        return {"stretch": view, "view": view, "confidence": round(float(conf), 3)}
