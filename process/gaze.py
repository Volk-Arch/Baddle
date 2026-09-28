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
        """ИДЁТ ЛИ ТЕЛО — темп идущего и где голова стоит на теле: идёт тело — или собралось идти (нога уже жмёт газ: трогаясь,
        человек смотрит туда, куда поедет, ДО того как тронется). → (темп; шея, наклон, кивок, рад) или None — тело не едет."""
        vs, cb = self.rt._video_stream, self.rt._cerebellum
        if vs is None or vs._depth_law is None:
            return None
        # темп идущего — свой поток земли против своего хода (нижний дециль прожитого под газом): на своём ходу — полный, ниже —
        #   меньше (⊗ против обычного, медианы: поток дрожит вокруг неё, и тяга пути на взгляде дрожала — поворот ① 0.050° →
        #   0.074°, объяснено 0.664 → 0.609 на записи кольца)
        flow, own = float(vs.body.flow), (cb.own_pace() if cb is not None else None)
        pace = (min(1.0, flow / float(own)) if own else 1.0) if flow > 0.0 else 0.0
        go = max(pace, max(0.0, float(self.rt.wheel._motor_throttle)))
        if not go > 0.0:
            return None
        law = vs._depth_law                # где голова стоит на теле — проприоцепция шеи; тела без шеи голова прямо
        return float(go), tuple(float(law[k]) if k in law else 0.0 for k in ("neck", "tilt", "nod"))

    def _going(self) -> "tuple | None":
        """Идущее тело смотрит туда, куда идёт, — в ФОКУС РАСШИРЕНИЯ, откуда течёт мир (Gibson 1950; у человека точка схода
        сама тянет взгляд — Ebrahimpour и др. 2016), отведённый туда, куда открыт путь (`world["way"]` — направление, которое
        просят и руки): глаз читает дальнюю часть того же пути и потому опережает руки. Направление — от оси тела в систему
        головы тем же законом, что фокус расширения поля (`body.on_head`); высоты у цели нет: у ровного хода фокус лежит на
        горизонте сам, глаз держит мир стабилизацией (VOR ⊕ проскальзывание, что читает поле). → (направление x, y в системе
        головы, рад; сила = темп тела): стоящее смотрит куда хочет, на ходу взгляд стянут к пути. Цель входит в ландшафт
        СЛАГАЕМЫМ своей клетки, не множителем: гладкая дорога объяснена и пуста, и множить на ней нечего."""
        from process.body import on_head
        w = self.way()
        if w is None:
            return None
        go, head = w
        iw = self.rt.vision.world
        way = iw["way"] if iw is not None else None
        x, y = on_head(0.0 if way is None else float(way), 0.0, *head)
        return (float(x), float(y), float(go))

    def _held_gaze(self, ex: "dict | None" = None) -> list:
        """Вещь целит глаз — двумя правами. Мысль: вещь, которую держит общее ядро, тянет фовею туда, где её объектный
        файл стоит сейчас (`ThingField.where`, перевезённое ходом мира), пока файл жив (мир на его месте объяснён
        больше половины, `trace`); сила тяги — вес удержания. Глаз сам: живой объектный файл, за которым взгляд не
        стоит, тянет его к себе силой своей жизни — объектное внимание, которое у зверя держит предмет через саккады в
        сторону и возвращает к нему (Kahneman & Treisman 1992, объектные файлы; Pylyshyn 1989, слежение за несколькими
        предметами до ~4), и оно доязыковое: имени вещи не нужно. Не к месту, где вещь видели когда-то: на новой сцене
        взгляд ушёл бы к прошлой вещи. Тянут ВСЕ — каждая своей силой, как популяция."""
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
