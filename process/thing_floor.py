"""Этаж вещи: ямы из целых видов фовеи ⊕ шестерёнка «вещь ↔ слово» в общем ядре.

Орган держит только своё ядро ям (`adapters/thing_field`). Слов здесь нет: узел слова и долговременное
ребро «вещь → слово» живут в общем ядре, а звук слова берётся у уха (`LearnedHearing.code`).
"""
from __future__ import annotations


class ThingFloor:
    """«Что это» одного дома: ямы вещей, их объектные файлы и шестерёнка вещь ↔ слово."""

    def __init__(self, rt):
        self.rt = rt
        self._things = None                # этаж вещи (`adapters/thing_field`)
        self._dug_at: dict = {}            # яма → где было тело, когда в неё лёг последний вид (x, y его одометрии)

    @property
    def n_things(self) -> int:
        t = self._things
        return int(t.n_wells) if t is not None else 0

    def _things_core(self):
        """Ядро вещей (`adapters/thing_field`), создаётся при первом обращении. Своё, как у места и у слова:
        периринальная кора (непространственная личность) отдельна от парагиппокампальной (место) и сходится
        с ней в энторинальной (`docs/brain-map.ru.md`). Слов в нём нет — слово живёт в общем ядре (`publish_thing`)."""
        t = self._things
        if t is None:
            from adapters.eye import _BAND_EDGES, default_eye
            from adapters.thing_field import ThingField
            from process.place_floor import _PLACE_STEP_VIEWS
            # норма шага вещи живёт в СВОИХ ШАГАХ, окном того же числа, что у места: вид ложится путём тела, а не
            #   кадром, и окно в секундах мира не набирало тридцати шагов — норма не проживалась, чтение не умело отказать
            t = self._things = ThingField(band=float(default_eye()._ang[1][_BAND_EDGES[1]]), span=_PLACE_STEP_VIEWS)
        return t

    def see_thing(self, views, label: "str | None" = None, at=None, extent: float = 0.0) -> dict:
        """Осмотр → яма вещи: рытьё (`_dig_thing`), затем чтение (`_read_dug`).

        Виды — одна вещь по непрерывности (живой объектный файл, `at_well`) либо по слову учителя
        (`thing_of_word`), никогда по сходству: слияние по сходству отравляет ямы.
        `at` — акт прибытия осмотра (рад от оси источника), `extent` — масштаб его посадки (рад), протяжённость
        объектного файла; у карточки их нет. → {key, name, known, n_things, share}: сравнение, не вердикт."""
        return self._read_dug(self._dig_thing(views, label, at, extent))

    def _dig_thing(self, views, label: "str | None" = None, at=None, extent: float = 0.0) -> "dict | None":
        """Быстрая половина осмотра: виды ложатся в яму по непрерывности (живой файл под актом) или по слову
        учителя. Отдаёт вырытое и орган до рытья (число видов, норма шага), чтобы `_read_dug` читал ядро таким,
        каким оно было до осмотра, когда бы ни шло. Часы нормы шага — свои виды органа. `None` — видов нет."""
        import numpy as _np
        t = self._things_core()
        vs = [v for v in (views or []) if v is not None and _np.any(_np.asarray(v))]
        if not vs:
            return None
        n0, bar0 = t.n, t.steps.width()
        word = str(label or "").strip()
        same = self.thing_of_word(word) if word else t.at_well(at)
        cur = self.rt.place._place_cur                            # место мига — контекст новой ямы и чтения
        place = -1 if cur is None else int(cur)
        # файл вещи — путь, не время (закон мест): вид ложится в новую яму, по слову учителя, у источника без тела —
        #   или когда тело прошло высоту глаза с прошлого вида этой ямы; между видами файл держится взглядом
        #   (`attend`). ⊗ Вид на каждый миг: за 150 с учителя 3001 вид в 544 ямах, связка — сотни мегабайт, а стоя
        #   одинаковые виды сжимали норму шага
        vs_ = self.rt._video_stream
        here = None if vs_ is None or vs_._depth_law is None or "eye_h" not in vs_._depth_law else (
            float(vs_.body.x), float(vs_.body.y))
        last = self._dug_at[int(same)] if same is not None and int(same) in self._dug_at else None
        if not word and here is not None and last is not None and _np.hypot(
                here[0] - last[0], here[1] - last[1]) < self.rt._source_eye_h():
            t.attend(int(same), at, extent)
            return {"w": int(same), "same": same, "n0": n0, "bar0": bar0, "views": vs, "word": word, "place": place}
        w = t.dig(vs, None, at=at, same=same, extent=extent, place=place)
        if here is not None:
            self._dug_at[int(w)] = here
        return {"w": int(w), "same": same, "n0": n0, "bar0": bar0, "views": vs, "word": word, "place": place}

    def _read_dug(self, dug) -> dict:
        """Медленная половина осмотра: оседание видов в ядре вещей, каким оно было до рытья (первые `n0` видов при
        норме шага того мига), и слово шестерёнкой. → {key, name, known, n_things, share}: сравнение, не вердикт."""
        t = self._things_core()
        if dug is None:
            return {"key": None, "name": None, "known": False, "n_things": t.n_wells, "share": 0.0}
        # место подсказывает вещь, как путь подсказывает место: сперва среди ям, вырытых в этом месте, при отказе —
        #   среди всех (чтение умеет отказать; яма этого же осмотра ещё не в счёте — `upto`)
        here = [int(w) for w in t.alive() if w < t.place.size and int(t.place[w]) == int(dug["place"])
                and int(w) != int(dug["w"])] if int(dug["place"]) >= 0 else []
        rw = None
        if here:
            rw, share, _ev, _hit = t.read(dug["views"], among=here, upto=dug["n0"], bar=dug["bar0"])
        if rw is None:
            rw, share, _ev, _hit = t.read(dug["views"], upto=dug["n0"], bar=dug["bar0"])
        read_key = f"t{rw}" if rw is not None else None
        key = f"t{dug['w']}"
        # имя — слово учителя, иначе слово ямы, в которую легло, иначе узнанной; каждое слово читается раз
        name = dug["word"] or (self.thing_word(key)[0] if dug["same"] is not None else None)
        if not name and read_key is not None and not (read_key == key and dug["same"] is not None):
            name = self.thing_word(read_key)[0]
        return {"key": key, "name": name,
                "known": dug["same"] is not None or read_key == key, "n_things": t.n_wells,
                "share": float(share) if rw is not None else 0.0}

    def publish_thing(self, key: "str | None", word: "str | None" = None, seen: "str | None" = None) -> bool:
        """Осевшая вещь садится узлом в общее ядро вместе со словом; → удалось ли.

        Вещь и слово («вещь:k», «слово:w») ложатся в одно окно удержания. Слово — от учителя этой публикации
        (`word`), иначе то, что шестерёнка уже знает. Слово учителя сажает от вещи к слову долговременное направленное
        ребро (`plant_edge(durable=…)`): его читает `thing_word`, обратно — `thing_of_word`; глубина ребра — сколько раз
        вещь назвали, а не сколько кадров на неё смотрели. Портрет ямы (`ThingField.portrait`) переводится в ширину ядра
        проекцией, не срезом.

        `seen` — слово, которым вещь УЗНАНА этим осмотром (`_read_dug`). Вещь, показанная заново, — новый файл
        (непрерывности с прошлым показом нет), и своего слова у него ещё нет; узнанное держится вместе с ним, но
        долговременного ребра не сажает: ребро есть счёт НАЗЫВАНИЙ учителем, а не узнаваний.

        Кого публиковать, решает зовущий (`Vision._recognise`: по праву — слово, имя или памятный кадр). Окно от глаза
        не сворачивает чанков (`chunk_min=0`): взгляды — не предложение, и чанк из них никто не читает; заряда узлам
        вещи не даётся — его читает только ночь чанков."""
        k = str(key or "").strip()
        bc = self.rt.substrate.belief_core
        if not k or bc is None:
            return False
        xi = self._thing_phases(k)
        if xi is None:
            return False
        taught = str(word or "").strip()
        w = taught or str(seen or "").strip() or (self.thing_word(k, xi)[0] or "")   # портрет вещи считается один раз
        items = [(f"вещь:{k}", xi)]
        wph = self._word_phases(w) if w else None
        if wph is not None:
            items.append((f"слово:{w}", wph))
        bc.accrete_window(items, chunk_min=0)                     # вещь ⊕ слово держатся вместе
        if wph is not None and taught:
            bc.plant_edge(xi, wph, durable=(f"вещь:{k}", f"слово:{w}"))   # вещь → слово: назвали — надолго
        return True

    def _thing_phases(self, key: "str | None"):
        """Портрет ямы в фазах общего ядра — проекцией портрета (`ThingField.portrait`)."""
        import numpy as _np
        k = str(key or "").strip()
        t = self._things
        bc = self.rt.substrate.belief_core
        if not k.startswith("t") or not k[1:].isdigit() or t is None or bc is None:
            return None
        pt = t.portrait(int(k[1:]))
        if pt is None:
            return None
        return bc._project(pt) % (2 * _np.pi)

    def _word_phases(self, word: str):
        """Фазы слова в общем ядре — код уха его звука (`LearnedHearing.code`; незнакомое слово произносит рот),
        спроецированный в ширину ядра. Нет рта → None: узла слова нет."""
        import numpy as _np
        c = self.rt.ear.hearing.code(word)
        if c is None:
            return None
        return self.rt.substrate.belief_core._project(_np.asarray(c, dtype=float)) % (2 * _np.pi)

    def thing_word(self, key: "str | None", xt=None) -> "tuple[str | None, float]":
        """Слово вещи — один направленный шаг по `W_asym` общего ядра от узла вещи (`step_from`); `xt` — фазы
        вещи, если уже посчитаны. → (слово, проекция); без ребра — (None, ≈0). Порог 0.5 — сходимость на один
        аттрактор (как у `causal_completion`), не бар отзыва."""
        bc = self.rt.substrate.belief_core
        k = str(key or "").strip()
        if bc is None or not k:
            return None, 0.0
        if xt is None:
            xt = bc._nodes.get(f"вещь:{k}")
        if xt is None:
            xt = self._thing_phases(k)
        if xt is None:
            return None, 0.0
        k, sc = bc.step_from(xt, f"вещь:{k}", kind="слово:")   # одно чтение «что за чем»
        return (k[len("слово:"):] if k is not None and sc > 0.5 else None), float(sc)

    def thing_of_word(self, word: "str | None") -> "int | None":
        """Обратная шестерёнка: слово учителя → живая яма вещи с сильнейшим ребром в узел слова. Незнакомое
        слово (узла нет) → None: новая вещь. Порог 0.5 — тот же, что у `thing_word`."""
        w = str(word or "").strip()
        t = self._things
        bc = self.rt.substrate.belief_core
        if not w or t is None or bc is None:
            return None
        xw = bc._nodes.get(f"слово:{w}")
        if xw is None:
            return None
        alive = set(t.alive().tolist())

        k, sc = bc.step_from(xw, f"слово:{w}", keys=[f"вещь:t{i}" for i in sorted(alive)], backward=True)   # то же чтение, назад по ребру
        return int(k[len("вещь:t"):]) if k is not None and sc > 0.5 else None

    def sleep_things(self) -> dict:
        """Ночь для вещей (`ThingField.night` → `downscaled`): не пережитое снова уходит. → {орган: {pruned, left}} —
        часть ответа `sleep_wave_organs`."""
        out: dict = {}
        t = self._things
        if t is not None:
            gone = t.night()
            out["things"] = {"pruned": len(gone), "left": t.n_wells}
        return out
