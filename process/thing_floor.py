"""ЭТАЖ ВЕЩИ — ЯМЫ ИЗ ЦЕЛЫХ ВИДОВ ФОВЕИ ⊕ ШЕСТЕРЁНКА СЛОВА В ОБЩЕМ ЯДРЕ.

⊙ Перенесено из `api/runtime_sensors` как есть. Орган держит одно — своё ядро ям (`adapters/thing_field`);
слово не хранится здесь НИКОГДА (узел ⊕ долговременное ребро «вещь → слово» живут в общем ядре), а
звук слова берётся у уха (`LearnedHearing.code`) — имя живёт у звука.
"""
from __future__ import annotations


class ThingFloor:
    """«Что это» одного дома: ямы вещей, их объектные файлы и шестерёнка вещь ↔ слово."""

    def __init__(self, rt):
        self.rt = rt
        self._things = None                # этаж вещи (`adapters/thing_field`)

    @property
    def n_things(self) -> int:
        t = self._things
        return int(t.n_wells) if t is not None else 0

    def _things_core(self):
        """ЯДРО ВЕЩЕЙ — своё, как у места и у слова, и это биология: периринальная кора берёт вход от
        областей, опознающих НЕПРОСТРАНСТВЕННУЮ личность, парагиппокампальная — пространственное;
        сходятся они дальше, в энторинальной коре (`planning/fields.md` §2). Орган —
        `adapters/thing_field`: ямы из целых видов, чтение оседанием, объектные файлы через кадры.
        ⚠ ЧЕГО ЗДЕСЬ НЕТ И БЫТЬ НЕ ДОЛЖНО — СЛОВ. Слово есть шестерёнка ОБЩЕГО ядра: узел ⊕ долговременное
        ребро «вещь → слово» (`publish_thing`); читается `thing_word`, обратно — `thing_of_word`.
        ⊗ 09-06 снесён этаж на словарях (`_thing_src`, `_thing_names`) с чтением «ближайший член ⊕ голос
          ⊕ тай-брейк» — альбом с вердиктом, а не поле (`planning/rejected.md`)."""
        t = self._things
        if t is None:
            from adapters.eye import _BAND_EDGES, default_eye
            from adapters.thing_field import ThingField
            t = self._things = ThingField(band=float(default_eye()._ang[1][_BAND_EDGES[1]]))
        return t

    def _read_thing(self, views) -> "tuple[str | None, str | None, float]":
        """(ключ ямы, слово шестерёнкой, доля массы) — оседание видов в ядре вещей."""
        t = self._things
        vs = [v for v in (views or []) if v is not None]
        if t is None or not vs:
            return None, None, 0.0
        w, share, _ev, _hit = t.read(vs)
        if w is None:
            return None, None, 0.0
        key = f"t{w}"
        return key, self.thing_word(key)[0], float(share)

    def see_thing(self, views, label: "str | None" = None, at=None, extent: float = 0.0) -> dict:
        """ОСМОТР → ЯМА ВЕЩИ. Виды осмотра суть ОДНА вещь по НЕПРЕРЫВНОСТИ — внутри осмотра и через
        кадры (объектный файл: направление ямы едет с ходом мира и гаснет его остатком, `ThingField.step`;
        новый осмотр в живом файле роет ту же яму, `at_well`) — либо по СЛОВУ учителя (обратная
        шестерёнка общего ядра, `thing_of_word`). Ни по какому сходству (09-02: слияние по сходству —
        отрава; «одно да дороже ста нет»). Чтение — оседание (`ThingField.read`), наружу СРАВНЕНИЕ:
        яма, в которую осело, и доля массы; вердикта здесь нет.
        `at` — акт прибытия осмотра (рад от оси источника), `extent` — масштаб его посадки (что клетка
        запуска увидела целиком, рад): протяжённость объектного файла; у карточки их нет.
        Отдаёт {key, name, known, n_things, share}."""
        return self.rt._read_dug(self.rt._dig_thing(views, label, at, extent))

    def _dig_thing(self, views, label: "str | None" = None, at=None, extent: float = 0.0) -> "dict | None":
        """РЫТЬ — быстрая половина осмотра: виды ложатся в яму по НЕПРЕРЫВНОСТИ (живой файл под актом, `at_well`)
        либо по слову учителя, ни по какому сходству. Наружу — что вырыто и каким орган был ДО рытья (число видов
        и норма одного шага): чтение (`_read_dug`) спрашивает ядро вещей таким, каким оно было до этого осмотра,
        когда бы оно ни шло. `None` — видов нет."""
        import numpy as _np
        t = self._things_core()
        vs = [v for v in (views or []) if v is not None and _np.any(_np.asarray(v))]
        if not vs:
            return None
        n0, steps0 = t.n, t.steps.to_list()
        word = str(label or "").strip()
        same = self.thing_of_word(word) if word else t.at_well(at)
        w = t.dig(vs, at=at, same=same, extent=extent)
        return {"w": int(w), "same": same, "n0": n0, "steps0": steps0, "views": vs, "word": word}

    def _read_dug(self, dug) -> dict:
        """ЧИТАТЬ — медленная половина осмотра: оседание видов в ядре вещей, каким оно было до рытья (первые `n0`
        видов при норме шага того мига, `ThingField.read`), и слово — шестерёнкой. Наружу — сравнение, не
        вердикт: {key, name, known, n_things, share}."""
        t = self._things_core()
        if dug is None:
            return {"key": None, "name": None, "known": False, "n_things": t.n_wells, "share": 0.0}
        rw, share, _ev, _hit = t.read(dug["views"], upto=dug["n0"], steps=dug["steps0"])
        read_key = f"t{rw}" if rw is not None else None
        read_name = self.thing_word(read_key)[0] if read_key is not None else None
        key = f"t{dug['w']}"
        name = dug["word"] or (self.thing_word(key)[0] if dug["same"] is not None else None) or read_name
        return {"key": key, "name": name,
                "known": dug["same"] is not None or read_key == key, "n_things": t.n_wells,
                "share": float(share) if rw is not None else 0.0}

    def publish_thing(self, key: "str | None", word: "str | None" = None) -> bool:
        """ОСЕВШАЯ ВЕЩЬ САДИТСЯ УЗЛОМ В ОБЩЕЕ ЯДРО, И ТУТ ЖЕ ПРОВОРАЧИВАЕТСЯ ШЕСТЕРЁНКА СЛОВА.

        ⭐⭐⭐⭐⭐ ШЕСТЕРЁНКИ, А НЕ ПЕРЕВОДЧИК (Игорь 08-31): «мышление при подаче портрета должно ВЫДАТЬ
        слово, а не хранить в зрении слова ещё». Сцепление в кору уже было: узел общего ядра →
        `held_portrait` → слот ВЕРЫ, 64 канала, 34% входа (`vision_loop_probe` ⓐ, ⓑ). Чего не было —
        самой шестерёнки: слово лежало ярлыком в ключе узла («вещь:А») и читалось из словаря.
        ⊙ ТЕПЕРЬ (09-02): слово учителя есть УЗЕЛ общего ядра («слово:А», фазы — проекция его же
          текстового вложения, тем же телом, каким имя чанка получает фазы), вещь и слово держатся в
          ОДНОМ окне (со-присутствие — `W_sym`, и чанкер вправе сложить их в одну метаяму), а от вещи к
          слову посажено НАПРАВЛЕННОЕ ребро: увидел — и слово ПОСЛЕДОВАЛО. Читается оно ровно тем, чем
          дом читает «что за чем» — `predict` по `W_asym` (`thing_word`), и у вещи без слова та же
          операция отдаёт ПУСТОТУ честно: ребра нет, проекция ≈ 0 — тот самый «пробел», из которого
          `causal_completion` растит вопрос «что это?».
        ⊙ РЕБРО ДОЛГОВРЕМЕННО (09-06): парная ассоциация «вещь → слово» входит в стоячую базу ядра вместе
          с обоими узлами (`plant_edge(durable=…)`) и переживает свап окна — как рёбра я-ядра. Прежде
          ребро жило только в окне и пересаживалось из СЛОВАРЯ имён в зрении при каждой публикации —
          то есть шестерёнка была декорацией над словарём. Слово приходит сюда от учителя ЭТОЙ
          публикации (`word`), а не из памяти зрения: у зрения памяти слов нет.
        Портрет ямы — суперпозиция её видов (`ThingField.portrait`), переведённая в ширину ядра
        проекцией, не срезом."""
        k = str(key or "").strip()
        bc = self.rt.substrate.belief_core
        if not k or bc is None:
            return False
        # слово этой публикации — от учителя, а без него — то, что шестерёнка уже знает об этой яме
        # (ребро и узел переписываются свежими фазами вместе, иначе они разъедутся)
        xi = self._thing_phases(k)
        if xi is None:
            return False
        w = str(word or "").strip() or (self.thing_word(k, xi)[0] or "")   # 42: портрет вещи считается один раз
        items = [(f"вещь:{k}", xi)]
        wph = self._word_phases(w) if w else None
        if wph is not None:
            items.append((f"слово:{w}", wph))
        bc.accrete_window(items, charge=1.0 if self.rt._frame_memorable else 0.0)   # вещь ⊕ слово держатся вместе
        if wph is not None:
            bc.plant_edge(xi, wph, durable=(f"вещь:{k}", f"слово:{w}"))   # вещь → слово, надолго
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
        """Фазы СЛОВА в общем ядре — от его ЗВУКА в своём голосе: код уха (`LearnedHearing.code`,
        траектория улитки в K кадров; незнакомое слово произносит рот), спроецированный в ширину ядра.
        Имя живёт у звука, а не у внешнего эмбеддера. Немое слово (рта нет) → None: узла нет, и это честно."""
        import numpy as _np
        c = self.rt.hearing.code(word)
        if c is None:
            return None
        return self.rt.substrate.belief_core._project(_np.asarray(c, dtype=float)) % (2 * _np.pi)

    def thing_word(self, key: "str | None", xt=None) -> "tuple[str | None, float]":
        """СЛОВО, ДО КОТОРОГО ПРОВОРАЧИВАЕТСЯ МЫШЛЕНИЕ ОТ ВЕЩИ — один направленный шаг по `W_asym`
        общего ядра от узла вещи (`predict`). Есть ребро — узел слова и проекция ≈ 1; нет — пустота:
        (None, ≈0). Порог тот же, каким `causal_completion` читает пробел (0.5 — сходимость оседания на
        ОДИН достигнутый аттрактор, не бар отзыва)."""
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
        k, sc = bc.step_from(xt, f"вещь:{k}", lambda kk: kk.startswith("слово:"))   # одно чтение «что за чем» (09-15)
        return (k[len("слово:"):] if k is not None and sc > 0.5 else None), float(sc)

    def thing_of_word(self, word: "str | None") -> "int | None":
        """ОБРАТНАЯ ШЕСТЕРЁНКА: слово учителя → яма вещи — та вещь, чьё ребро в узел слова сильнее всех.
        Слово, которого ядро не знает (узла нет), — ни к какой яме: новая вещь. Порог тот же, каким
        `causal_completion` читает пробел (0.5 — сходимость на ОДИН достигнутый аттрактор)."""
        w = str(word or "").strip()
        t = self._things
        bc = self.rt.substrate.belief_core
        if not w or t is None or bc is None:
            return None
        xw = bc._nodes.get(f"слово:{w}")
        if xw is None:
            return None
        alive = set(t.alive().tolist())

        def _thing(kk: str) -> bool:
            return kk.startswith("вещь:t") and kk[len("вещь:t"):].isdigit() and int(kk[len("вещь:t"):]) in alive
        k, sc = bc.step_from(xw, f"слово:{w}", _thing, backward=True)   # обратная шестерёнка тем же чтением (09-15)
        return int(k[len("вещь:t"):]) if k is not None and sc > 0.5 else None

    def sleep_things(self) -> dict:
        """НОЧЬ ДОХОДИТ ДО ВЕЩЕЙ — тем же множителем, что у ядра и уха, но плоско, без закона глубины (`ThingField.night`): не пережитое снова
        уходит. Возвращает {орган: {pruned, left}} — половину ответа `sleep_wave_organs`."""
        out: dict = {}
        t = self._things                      # ядро вещей спит тем же законом
        if t is not None:
            gone = t.night()
            out["things"] = {"pruned": len(gone), "left": t.n_wells}
        return out
