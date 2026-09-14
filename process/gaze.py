"""ВЗГЛЯД СВЕРХУ — ЧТО ВПЕРЕДИ, ЧТО В УМЕ, И КУДА ОТ ЭТОГО ТЯНЕТ ФОВЕЮ.

⊙ Перенесено из `api/runtime_sensors` как есть. Орган держит одно — СНИМОК ОЖИДАНИЯ (`_expect_snap`),
который выкладывает медленный путь конвейера; всё остальное он читает у места, у вещи и у коры и
отдаёт наружу одной тягой (x, y, сила), которую прикладывает `saccade.bias_field`.
"""
from __future__ import annotations

from utils.swallow import swallowed


class Gaze:
    """Ожидание мига и тяга взгляда сверху: место целит глаз, мысль целит глаз, кора целит глаз."""

    def __init__(self, rt):
        self.rt = rt
        self._expect_snap = None

    def _expectation(self) -> dict:
        """ЧТО ВПЕРЕДИ И ЧТО В УМЕ — для быстрого пути: снимок, который медленный путь конвейера выкладывает после
        каждого узнавания (`_expect_snap`, `FreeRun`), а без конвейера — прямо из ядра: писать его одновременно
        некому. ⊗ Быстрый путь не ходит по ядру, пока его пишет медленный."""
        snap = self._expect_snap
        return snap if snap is not None else self._expect_now()

    def _expect_now(self) -> dict:
        """{ahead: `what_is_ahead`, want: раскладка ожидаемого места (им целит глаз), held: вещи и места, которые
        держит ядро, с весом удержания (им целит мысль)} — одно чтение ядра на миг."""
        try:
            ahead = self.what_is_ahead(steps=1)
        except Exception:
            swallowed()
            ahead = {}
        place = self.rt.place
        w = place._place_index(ahead.get("view"))
        want = place._places_core().mean(w) if w is not None else None
        bc = self.rt.substrate.belief_core
        held = [(k, float(bc._hold[k])) for k in bc.held_keys()] if bc is not None else []
        return {"ahead": ahead, "want": want, "held": held}

    def _gaze_bias(self, arr, ex: "dict | None" = None) -> "tuple | None":
        """ТЯГА ВЗГЛЯДА СВЕРХУ — (x, y долей кадра, сила) или None; прикладывает её `saccade.bias_field`.
        Целит МЕСТО (`_ahead_gaze`: ожидаемая раскладка против нынешней), нет его — МЫСЛЬ (`_held_gaze`: держимая
        вещь с живым файлом). Заметность умножается сверху, и громкая неожиданность берёт своё. Зовут двое: поток,
        выбирающий взгляд миг за мигом (`Stream._select_gaze`), и скан застывшего кадра (`feed_visual_field`).
        ⊗ 09-14: ожидание ВЕЩИ по слову (`_spatial.where(слово)`) снято — слова ожидания не писал никто с сноса
          `vision_concepts` (08-31), а карта актов ключевалась ямой, не словом; сама карта актов ушла с ним."""
        ex = ex if ex is not None else self._expectation()
        bias = self._ahead_gaze(arr, ex)         # nothing named to look for → let the PLACE aim the eye
        if bias is None:
            bias = self._held_gaze(arr, ex)      # …or let the THOUGHT aim it: a held thing with a known act
        if bias is None:
            bias = self.rt._cortex_gaze()        # …or let the CORTEX aim it: where the eye usually stands at this thought (40)
        return bias

    def _cortex_gaze(self) -> "tuple | None":
        """МЫСЛЬ ДВИГАЕТ ЗРЕНИЕ ЧЕРЕЗ КОРУ (40): достроенные по юнитам каналы взгляда моторного слота — куда глаз привык
        стоять при том, что держит поле и чувствует тело; засчитывается, когда уверенность достройки выступает над своей
        историей. Наружу — (x, y долей кадра, сила), как у места и мысли."""
        import numpy as _np
        from adapters.phase_motor import MOTOR_CHANNELS
        cr = self.rt.substrate.cortical_resonator
        s, e = self.rt.CORTICAL_MOTOR_SLOTS
        ph, conf = cr.complete(s, e)
        gi, gj = MOTOR_CHANNELS.index("gaze"), MOTOR_CHANNELS.index("gaze_y")
        c = float(min(conf[gi], conf[gj]))
        if not cr.completion_bar("gaze", c):
            return None
        gx = float(ph[gi]) / _np.pi - 1.0                     # обратно из фазы акта: [0, 2π] → [−1, 1]
        gy = float(ph[gj]) / _np.pi - 1.0
        return (0.5 + 0.5 * gx, 0.5 + 0.5 * gy, c)

    def _held_gaze(self, frame, ex: "dict | None" = None) -> "tuple | None":
        """МЫШЛЕНИЕ ЦЕЛИТ ГЛАЗ (Игорь 09-09, шестерёнка обратно): вещь, которую сейчас ДЕРЖИТ общее ядро
        («что в голове» — окно веры, по весу удержания), тянет фовею туда, где её ОБЪЕКТНЫЙ ФАЙЛ стои́т
        СЕЙЧАС (направление, перевезённое ходом мира, `ThingField.where`) — и только пока файл жив
        (мир на его месте объяснён больше половины, `trace`): сменилась сцена — файл стёрт, тянуть
        некуда. Ни одного нового канала и ни одного числа: узлы вещей уже в окне (`publish_thing`),
        направление и жизнь файла — у этажа вещи. Сила тяги — вес удержания; заметность умножается
        сверху, и громкая неожиданность берёт своё.
        ⊗ Первая редакция тянула к АКТУ карты (`_spatial.where`) — где вещь видели когда-то: на новой
          карточке взгляд шёл к месту прошлой буквы (голос прибытия 64 → 52%, мерено 09-09)."""
        t = self.rt.thing._things
        if t is None or t.where.shape[0] == 0:
            return None
        ex = ex if ex is not None else self._expectation()
        try:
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
        except Exception:
            swallowed()
        return None

    def _ahead_gaze(self, frame, ex: "dict | None" = None) -> "tuple | None":
        """Let the place the road is about to become AIM THE EYE — the top half of the loop.

        The object path already had this: expect a named thing, ask the map where such things sit,
        pull the fovea there. A place cannot use that — a view has no position, it IS the whole
        field. But the layout is RETINOTOPIC, so the predicted view says where the structure that
        makes it that place should appear: compare what is expected against what is here, cell by
        cell, and the biggest expected change is where to look.

        This closes the loop the landmark work needs — expect → look → bind → predict better. Until
        it was closed the gaze was chosen bottom-up on every pass, so nothing could firm up with
        repetition and a landmark had no way to select itself (probed: object similarity at the same
        place went 0.827 → 0.814 over four laps, drifting rather than settling).

        Returns `(x, y, strength)` for `saccade(bias=…)`, or None when there is nothing to expect.
        Salience still multiplies through, so a loud surprise keeps the right of way."""
        import numpy as _np
        ex = ex if ex is not None else self._expectation()
        conf = float(ex["ahead"].get("confidence") or 0.0)
        # …the layouts exist only once a place has been seen — an eye that has not looked yet has
        # nothing to aim at, which is an answer, not an error
        want = ex["want"]
        if want is None or conf <= 0.0:
            return None
        try:
            from adapters.eye import default_eye, RINGS, SPOKES, ORIENTS
            here = self.rt._scene_layout(frame)
            want = _np.asarray(want, dtype=float)
            nr = RINGS - 2 * RINGS // 3
            g = nr * SPOKES * ORIENTS                    # периферия глаза: кольцо × спица × ориентация
            if here.size < g or want.size < g:
                return None
            # ⊙ РАЗНИЦА ЖИВЁТ В КЛЕТКЕ, А КЛЕТКА ЕСТЬ НАПРАВЛЕНИЕ. Прежде она искалась в номере
            # ячейки равномерной сетки и переводилась в долю кадра делением; теперь у клетки есть
            # СВОЙ угол, и `_grid` переводит его в пиксели тем же телом, каким смотрит глаз.
            a = _np.abs(here[:g]).reshape(nr, SPOKES, ORIENTS).mean(2)
            b = _np.abs(want[:g]).reshape(nr, SPOKES, ORIENTS).mean(2)
            d = _np.abs(b - a)
            if not _np.any(d):
                return None
            r, sp = _np.unravel_index(int(_np.argmax(d)), d.shape)
            _hw = _np.shape(frame)[:2]
            eye = default_eye()
            cx, cy, _sg, _oi, _ec, _in, _f, _e = eye._grid(_hw, 90.0, (0.0, 0.0))
            return (float(cx[2 * RINGS // 3 + r, sp] / max(_hw[1], 1)),
                    float(cy[2 * RINGS // 3 + r, sp] / max(_hw[0], 1)), conf)
        except Exception:
            return None

    def what_is_ahead(self, steps: int = 1) -> dict:
        """ЧТО ВПЕРЕДИ — ЧИТАЕТСЯ ОБЩИМ ЯДРОМ: от узла нынешнего места один направленный шаг по `W_asym` к
        сильнейшему узлу места (та же мера ребра, что у вещь → слово), и так `steps` раз; уверенность —
        сила ребра. Наружу: место (яма), уверенность и протяжённость (путь, пройденный в нём, в единицах тела).
        ⊗ Прежде здесь ходил граф перегонов со счётчиками — второй орган последовательности рядом с
          ядром, у которого «что за чем» есть примитив. Перегон и есть место между событиями."""
        _empty = {"stretch": None, "view": None, "confidence": 0.0, "span": None, "members": []}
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
            # ⊙ 09-15: то же чтение «что за чем», что у слов, — с делением хаба и усталостью (`step_from`)
            k, sc = bc.step_from(xf, key, lambda kk: kk.startswith("место:"), adapt=False)
            if k is None:
                return dict(_empty)
            key, conf = k, conf * min(1.0, sc)
        view = key[len("место:"):]
        w = place._place_index(view)
        pf = place._places_core()
        span = float(pf.extent[w]) if (w is not None and w < pf.extent.size) else None
        return {"stretch": view, "view": view, "confidence": round(float(conf), 3), "span": span,
                "members": [view]}
