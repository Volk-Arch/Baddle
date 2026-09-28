"""Взгляд сверху: что впереди, что в уме, и куда от этого идёт фовея.

Своего состояния у органа нет: ожидание мига он читает у ядра, места и вещи. Место впереди отдаёт ПРЕДСКАЗАНИЕ — ожидаемую раскладку, которая входит в ландшафт взгляда
остатком против памяти (`expected_layout` → `want_cells` → `saccade.saccade_field`); вещь отдаёт ЦЕЛЬ — тягу (x, y, сила) для
`saccade.bias_field`; идущее тело целит взгляд ТУДА, КУДА ИДЁТ (`_going`) — первое звено цепи движений «глаз → руки».
"""
from __future__ import annotations


class Gaze:
    """Ожидание мига: место предсказывает взгляду, вещь целит его."""

    def __init__(self, rt):
        self.rt = rt

    def _expectation(self) -> dict:
        """Что впереди и что в уме — {ahead: `what_is_ahead`, want: раскладка ожидаемого места (им целит глаз), held: вещи и
        места, которые держит ядро, с весом удержания (им целит мысль)} — одно чтение ядра на миг, под замком ядра: его
        пишут миг мысли и речь из своих потоков (узнавание — в такте глаза, подряд)."""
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
        None, когда впереди ничего не ждётся. Входит в ландшафт взгляда ПРЕДСКАЗАНИЕМ (`want_cells` → `saccade_field`):
        где нынешняя раскладка расходится с ожидаемой, там мир меняется в место — а не множителем на ландшафт."""
        ex = ex if ex is not None else self._expectation()
        if float(ex["ahead"]["confidence"]) <= 0.0:
            return None
        return ex["want"]

    def want_cells(self, hv, want) -> "np.ndarray | None":
        """Ожидание места против нынешней раскладки — на карте головы (`hv`, внешняя треть её колец: громкость мод единичным
        вектором, как у раскладки места), назад на клетки взгляда, каждой — её клетки головы: где раскладка расходится с
        ожидаемой, там мир меняется в место (слагаемым ландшафта, `saccade.saccade_field`). None — ожидания нет."""
        import numpy as np
        from adapters.eye import _BAND_EDGES
        if want is None:
            return None
        lo = _BAND_EDGES[2]
        a = hv.amp[lo:].ravel()
        w = np.asarray(want, dtype=float).ravel()[:a.size]
        na, nw = float(np.linalg.norm(a)), float(np.linalg.norm(w))
        if not (na > 1e-9 and nw > 1e-9 and w.size == a.size):
            return None
        mem = np.zeros(hv.amp.shape[:2])
        mem[lo:] = (na * np.abs(a / na - w / nw)).reshape(hv.amp[lo:].shape).sum(axis=2)
        return np.where(hv.back >= 0, mem.reshape(-1)[np.maximum(hv.back, 0)], 0.0)

    def _gaze_bias(self, ex: "dict | None" = None) -> list:
        """Тяги взгляда сверху — цели, не предсказание: [(x, y рад в системе головы, сила), …] (пусто — никто не тянет);
        прикладывает их `saccade.bias_field` пятнами карты. Целят вещи (`_held_gaze`: держимые мыслью и живые своими файлами).
        Заметность умножается сверху, и громкая неожиданность берёт своё."""
        ex = ex if ex is not None else self._expectation()
        return self._held_gaze(ex)               # the thought or the eye's own object attention

    def way(self) -> "tuple | None":
        """КУДА УХОДИТ ПУТЬ — одна причина у глаза, у головы и у рук (цепочка 09-21, бравшая изгиб кольца 5 ног из 5): глаз
        смотрит вдоль него (`_going`), голова идущего входит в него раньше тела (`Wheel._posture_senses`), руки доворачивают к
        нему колесо (`Wheel._motor_emit`). Говорит его сам ВИД — посул рукам (`Vision.world["bend"]`: поворот на метр, который
        тело почувствует за горизонт рук), сказанный от оси ГОЛОВЫ, — к оси тела его приводит проприоцепция шеи: дуга пути =
        посул ⊕ `2·шея/охват`. В ровном изгибе голова встаёт там, где вид вдоль неё говорит «прямо», и весь изгиб несёт шея —
        точно при любом угле; недоворачивает тело — голова всё дальше от его оси, руки крутят ещё. ⊗ Руль без дальней точки
        (09-24…28): ближние линии держат положение, а в изгибе подход внутренней кромки центровка читает «слишком близко» и
        толкает наружу — изгиб кольца не брала ни одна живая нога; ⊗ память руля при виде как голос пути (09-23 живьём: после
        объезда повторяла отворот и уводила тело на 4.9 м с дороги). → (охват — докуда тело дойдёт за своё прожитое время до
        касания, м; темп — идёт тело или собралось идти; где голова стоит на теле — шея, наклон, кивок, рад; дуга пути от оси
        тела, 1/м, — None, пока вид её не говорит). Время до касания не прожито (свежее тело) — охват бесконечен: идущее смотрит
        на ход тела (точку схода, фокус расширения; у человека точка схода сама тянет взгляд — Ebrahimpour и др. 2016), а не
        никуда. None — тело не едет или его не возили."""
        vs, cb = self.rt._video_stream, self.rt._cerebellum
        if vs is None or cb is None or vs._depth_law is None:
            return None
        v, lim = float(vs.body.v), cb.loom_limit()
        # идёт тело — или собралось идти: нога уже жмёт газ (трогаясь, человек смотрит туда, куда поедет, ДО того как тронется)
        go = max(float(vs.body.pace), max(0.0, float(self.rt.wheel._motor_throttle)))
        own = cb.own_pace()
        if not go > 0.0 or (not (v == v and v > 0.0) and own is None):
            return None
        reach = max(v if v == v else 0.0, own if own is not None else 0.0) / float(lim) if lim else float("inf")
        if not reach > 0.0:
            return None                    # охвата нет (стоящее тело, свой ход прожит нулём) — докуда идти, не сказано
        law = vs._depth_law                # где голова стоит на теле — проприоцепция шеи; тела без шеи голова прямо
        head = tuple(float(law[k]) if k in law else 0.0 for k in ("neck", "tilt", "nod"))
        iw = self.rt.vision.world
        bend = iw["bend"] if iw is not None and "bend" in iw else None
        arc = None if bend is None else float(bend) + 2.0 * head[0] / float(reach)   # от оси головы → от оси тела
        return (float(reach), float(go), head, arc)

    def _going(self) -> "tuple | None":
        """Идущее тело смотрит туда, куда идёт, — в ФОКУС РАСШИРЕНИЯ, откуда течёт мир (Gibson 1950; у человека точка схода
        сама тянет взгляд — Ebrahimpour и др. 2016), отведённый по дуге, которую держат руки, на охват тела (`way`). Направление
        — от оси тела в систему головы тем же законом, что фокус расширения поля (`body.on_head`); высоты у цели нет: у ровного
        хода фокус лежит на горизонте сам, тангажа знать не нужно — глаз держит мир стабилизацией (VOR ⊕ проскальзывание, что
        читает поле), а чуть ниже горизонта его сажает дальняя дорога. → (направление x, y в системе головы, рад; сила = темп
        тела): стоящее смотрит куда хочет, на ходу взгляд стянут к пути (у водителя с ходом взгляд сужается к дороге). Цель
        входит в ландшафт СЛАГАЕМЫМ своей клетки, не множителем: гладкая дорога объяснена и пуста, и множить на ней нечего
        (мерено 09-20: с множителем взгляд стоял на земле впереди 23…36% кадров). ⊗ Точка земли на прожитом времени до касания
        (09-20…09-28): её глубина — из высоты глаза и нормы набегания, вычисление из машины; с 09-20 руки шли за точкой земли
        под взглядом (`_gaze_kappa`) — потребителя давно нет, опускание осталось; живьём 09-28 (r8) на 7…10 м/с взгляд стоял на
        ней, p50 −15° (в пол), и фовея на ближней земле раздувала линии ×6 — центровка читала это сдвигом тела."""
        import math
        from process.body import on_head
        w = self.way()
        if w is None:
            return None
        reach, go, head, _arc = w
        lead = 0.5 * float(self.rt.wheel.kappa_src) * reach if math.isfinite(reach) else 0.0   # хорда дуги на охвате
        x, y = on_head(lead, 0.0, *head)
        return (float(x), float(y), float(go))

    def _held_gaze(self, ex: "dict | None" = None) -> list:
        """Вещь целит глаз — двумя правами. Мысль: вещь, которую держит общее ядро, тянет фовею туда, где её объектный
        файл стоит сейчас (`ThingField.where`, перевезённое ходом мира), пока файл жив (мир на его месте объяснён
        больше половины, `trace`); сила тяги — вес удержания. Глаз сам: живой объектный файл, за которым взгляд не
        стоит, тянет его к себе силой своей жизни — объектное внимание, которое у зверя держит предмет через саккады в
        сторону и возвращает к нему (Kahneman & Treisman 1992, объектные файлы; Pylyshyn 1989, слежение за несколькими
        предметами до ~4), и оно доязыковое: имени вещи не нужно. Не к месту, где вещь видели когда-то: на новой сцене
        взгляд ушёл бы к прошлой вещи. Тянут ВСЕ — каждая своей силой, как популяция (⊗ одна вещь: первая держимая мыслью или
        самый живой файл, до 09-25 — выбор, а не процесс; Игорь: «никаких аргмаксов»)."""
        t = self.rt.thing._things
        if t is None or t.where.shape[0] == 0:
            return []
        ex = ex if ex is not None else self._expectation()
        import numpy as _np
        from core.suppression_posterior import HALF_SATURATED
        pulls, thought = [], set()
        for k, _wgt in ex["held"]:
            ks = str(k)
            if not ks.startswith("вещь:t") or not ks[len("вещь:t"):].isdigit():
                continue
            w = int(ks[len("вещь:t"):])
            if w >= t.where.shape[0] or t.trace[w] <= HALF_SATURATED or not _np.all(_np.isfinite(t.where[w])):
                continue
            pulls.append((float(t.where[w, 0]), float(t.where[w, 1]), float(min(1.0, max(0.0, _wgt)))))
            thought.add(w)
        # глаз сам: живые файлы, на которых взгляд сейчас не стоит (стоящий держит процесс взгляда), — каждый силой своей жизни
        att = self.rt._gaze_hold["well"]
        alive = (t.trace > HALF_SATURATED) & _np.isfinite(t.where).all(axis=1)
        if att is not None and 0 <= int(att) < alive.size:
            alive[int(att)] = False
        for w in _np.flatnonzero(alive):
            if int(w) not in thought:
                pulls.append((float(t.where[w, 0]), float(t.where[w, 1]), float(t.trace[w])))
        return pulls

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
