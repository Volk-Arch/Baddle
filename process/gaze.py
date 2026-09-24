"""Взгляд сверху: что впереди, что в уме, и куда от этого идёт фовея.

Орган держит только снимок ожидания (`_expect_snap`), который выкладывает медленный путь конвейера; остальное
читает у места и вещи. Место впереди отдаёт ПРЕДСКАЗАНИЕ — ожидаемую раскладку, которая входит в ландшафт взгляда
остатком против памяти (`expected_layout` → `InnerEye.landscape`); вещь отдаёт ЦЕЛЬ — тягу (x, y, сила) для
`saccade.bias_field`; идущее тело целит взгляд ТУДА, КУДА ИДЁТ (`_going`) — первое звено цепи движений «глаз → руки».
"""
from __future__ import annotations


class Gaze:
    """Ожидание мига: место предсказывает взгляду, вещь целит его."""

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

    def expected_layout(self, ex: "dict | None" = None):
        """Ожидаемая раскладка периферии — средний вид места, куда ведёт ребро от нынешнего (`what_is_ahead`), или
        None, когда впереди ничего не ждётся. Входит в ландшафт взгляда ПРЕДСКАЗАНИЕМ (`InnerEye.landscape(want=…)`):
        где нынешняя раскладка расходится с ожидаемой, там мир меняется в место — а не множителем на ландшафт."""
        ex = ex if ex is not None else self._expectation()
        if float(ex["ahead"]["confidence"]) <= 0.0:
            return None
        return ex["want"]

    def _gaze_bias(self, arr, ex: "dict | None" = None) -> "tuple | None":
        """Тяга взгляда сверху — цель, не предсказание: (x, y долей кадра, сила) или None; прикладывает её
        `saccade.bias_field`. Целит вещь (`_held_gaze`: держимая мыслью или живая своим файлом). Заметность
        умножается сверху, и громкая неожиданность берёт своё."""
        ex = ex if ex is not None else self._expectation()
        return self._held_gaze(arr, ex)          # the thought or the eye's own object attention

    def way(self) -> "tuple | None":
        """КУДА УХОДИТ ПУТЬ — одна причина у глаза и у рук: глаз смотрит вдоль него (`_going`), руки доворачивают к нему колесо
        (`Wheel._motor_emit`), голова идёт за путём вперёд тела (`Wheel._neck`). Говорит его сам ВИД (`Vision.world["bend"]`: поворот на метр пути,
        сказанный от оси ГОЛОВЫ, — к оси тела его приводит проприоцепция шеи); вид молчит — пути никто не говорит. Память места
        рук не ведёт (Игорь 09-24: «движение рук ситуативное, а место лишь помогает быть увереннее в маршруте»; ⊗ память руля
        при виде как голос пути, пока вид молчит, — 09-23 живьём после объезда повторяла отворот этой же ноги и уводила тело
        на 4.9 м с дороги, 8 ударов о стоящее). → (дуга пути от
        оси ТЕЛА, 1/м, — None, если её никто не говорит; охват — докуда тело дойдёт за своё прожитое время до касания, м;
        темп — идёт тело или собралось идти; где голова стоит на теле, рад). None — тело не едет или его не возили."""
        vs, cb = self.rt._video_stream, self.rt._cerebellum
        if vs is None or cb is None or vs._depth_law is None or "eye_h" not in vs._depth_law:
            return None
        v, lim = float(vs.body.v), cb.loom_limit()
        # идёт тело — или собралось идти: нога уже жмёт газ (трогаясь, человек смотрит туда, куда поедет, ДО того как тронется)
        go = max(float(vs.body.pace), max(0.0, float(self.rt.wheel._motor_throttle)))
        own = cb.own_pace()
        if not lim or not go > 0.0 or (not (v == v and v > 0.0) and own is None):
            return None
        reach = max(v if v == v else 0.0, own if own is not None else 0.0) / float(lim)
        if not reach > 0.0:
            return None                    # охвата нет (стоящее тело, свой ход прожит нулём) — докуда идти, не сказано
        neck = float(vs._depth_law["neck"]) if "neck" in vs._depth_law else 0.0
        bend = self.rt.vision.world["bend"] if self.rt.vision.world is not None else None
        k = (float(bend) + 2.0 * neck / reach) if bend is not None else None
        return (None if k is None else float(k), float(reach), float(go), neck)

    def _going(self) -> "tuple | None":
        """Идущее тело смотрит туда, куда идёт: точка земли, до которой оно дойдёт за своё прожитое время до касания, на
        дуге пути (`way`; дугу никто не говорит — вдоль той, что держат руки). → (направление x, y в системе головы, рад;
        сила = темп тела): стоящее смотрит куда хочет, на ходу взгляд стянут к пути (у водителя с ходом взгляд сужается к
        дороге). Цель входит в ландшафт СЛАГАЕМЫМ своей клетки, не множителем: гладкая дорога объяснена и пуста, и множить
        на ней нечего (мерено 09-20: с множителем взгляд стоял на земле впереди 23…36% кадров)."""
        import math
        w = self.way()
        if w is None:
            return None
        k, reach, go, neck = w
        if k is None:
            k = float(self.rt.wheel.kappa_src)       # никто не говорит — глаз смотрит вдоль дуги, которую держат руки
        az = 0.5 * k * reach - neck                                             # точка дуги от оси тела → в систему головы
        dep = math.atan2(float(self.rt._video_stream._depth_law["eye_h"]), reach)
        return (float(az), -float(dep), float(go))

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
