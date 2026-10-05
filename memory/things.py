"""Этаж вещи: объектные файлы ⊕ тождества периринальной коры ⊕ шестерёнка «вещь ↔ слово» в общем ядре.

«Та же вещь» в одной встрече — непрерывность объектного файла (`memory/visual.ObjectFiles`; слово файла не открывает и не
выбирает); «та самая» из другой встречи — индекс гиппокампа (сцена ⊕ код вещи, `Hippocampus.recall_thing`); «как её зовут» —
кора: тождества, которые кладёт ночь из индекса, и имя тождеству, выученное словом мира ошибкой (`Familiar`: зернистый
слой ⊕ тождества; знакомость градуирована). Имя звучит, когда индекс и кора согласны —
два источника (`docs/principles.md`, «Согласие двух источников»); отдельного решающего органа нет. Имя — лексема общего ядра: суперпозиция форм слова,
которые мир положил при вещи (`BeliefCore.lexeme_learn`), — «дом», «дома», «домом» учат одну знакомость; текста здесь нет,
слово — волна своего звука (`LearnedHearing.code`), метка — голос рта.
"""
from __future__ import annotations


class ThingFloor:
    """«Что это» одного дома: объектные файлы вещей, знакомость их видов по словам и шестерёнка вещь ↔ слово."""

    def __init__(self, rt):
        self.rt = rt
        self._things = None                # объектные файлы (`memory/visual.ObjectFiles`)
        self._fam = None                   # знакомость вида по словам (`memory/visual.Familiar`)

    def _things_core(self):
        """Объектные файлы вещей, создаются при первом обращении. Этаж свой, как у места и у слова: периринальная кора
        (непространственная личность) отдельна от парагиппокампальной (место) и сходится с ней в энторинальной
        (`docs/brain-map.ru.md`)."""
        t = self._things
        if t is None:
            from vision.eye import default_eye
            from memory.visual import ObjectFiles
            t = self._things = ObjectFiles(band=float(default_eye().thf))    # фовея — полоса файла
        return t

    def _familiar(self):
        f = self._fam
        if f is None:
            from memory.visual import Familiar
            f = self._fam = Familiar()
        return f

    def _dig_thing(self, views, label: "str | None" = None, at=None, extent: float = 0.0,
                   attended: "int | None" = None) -> "dict | None":
        """Быстрая половина осмотра: взгляд ложится в объектный файл по непрерывности — файл, который взгляд уже держит
        (`attended`, `name_attended`), или живой файл под актом (`at_well`), иначе открывается новый; ни по сходству, ни по
        слову: слово называет то, на что смотрят, а не выбирает файл. Слово учителя едет дальше — его волну кладёт в имя
        медленная половина (`_read_dug`). `None` — видов нет."""
        t = self._things_core()
        vs = [v for v in (views or []) if v is not None and bool(v.any())]
        if not vs:
            return None
        same = attended if attended is not None else t.at_well(at)
        if same is None:
            w = t.open(at, extent)
        else:
            w = int(same)
            t.attend(w, at, extent)
        return {"w": int(w), "same": same, "views": vs, "word": str(label or "").strip()}

    def _read_dug(self, dug, scene=None, toward=None) -> dict:
        """Медленная половина осмотра (под замком ядра): ИМЯ вещи. Что этот взгляд УЗНАЁТ (`seen`): индекс восстанавливает
        вещь другой встречи по сцене мига (`scene` — раскладка места) ⊕ коду вида, и её имя звучит, если кора согласна —
        это имя ей знакомее всех (`_seen`); без сцены (слово между взглядами) — что осел осмотр на этом файле
        (`Gaze.hold["name"]`). Слово учителя — форма, которую мир кладёт в имя (`_name_form`, узнанное — свидетель вида);
        без слова — имя файла по шестерёнке (непрерывность: та же названная вещь), иначе узнанное. Память знакомости пишут
        только мир и непрерывность (`lived`): своё узнавание её не пишет — узнанное по сходству отравляло бы её.
        Днём кора новых имён не учит (CLS): имя, данное миром, держит индекс гиппокампа, в кору его переносит ночь (`replay`).
        → {key, name (ключ имени), conf — его уверенность, known, cells — код вещи этого взгляда, lived — имя дал мир}."""
        self._things_core()                              # объектные файлы рождаются с первого чтения
        if dug is None:
            return {"key": None, "name": None, "conf": 0.0, "known": False, "cells": None, "lived": False, "heard": False}
        key = f"t{dug['w']}"
        fam = self._familiar()
        cells = fam.cells(dug["views"][-1])
        st = self.rt.gaze.hold
        seen, conf = self._seen(key, cells, scene, toward) if scene is not None else (st["name"], st["conf"])
        name = None
        if dug["word"]:
            name = self._name_form(key, dug["word"], seen)
        elif dug["same"] is not None:
            name = self.thing_word(key)[0]
        lived = name is not None
        if lived:
            conf = 1.0
            for v in dug["views"]:
                fam.cells(v, learn=True)                 # вид, прожитый под словом мира, входит в среднее кода
        else:
            name = seen
        return {"key": key, "name": name, "conf": float(conf), "known": dug["same"] is not None or name is not None,
                "cells": cells, "lived": lived, "heard": bool(dug["word"])}

    def _depth(self) -> float:
        """ГЛУБИНА ПОКОЯ «не знаю» — в разбросах «из ряда вон»; её держит один хозяин, ацетилхолин (ось `plasticity` химии;
        Hasselmo & Bower 1992: высокий ACh глушит припоминание ради записи): в покое химии (½) — бар дома, выше — глубже."""
        from chem.state import CHEM_AXES
        from house.laws import HALF_SATURATED, OUT_OF_ORDINARY
        return OUT_OF_ORDINARY * float(self.rt.loop.state.chem[CHEM_AXES.index("plasticity")]) / HALF_SATURATED

    def _seen(self, key: str, cells, scene, toward) -> "tuple[str | None, float]":
        """Имя, которое этот взгляд узнаёт, — два источника на одной глубине покоя (`_depth`): индекс восстанавливает вещь другой
        встречи по сцене ⊕ где вещь от тела (`toward`) ⊕ коду (`Hippocampus.recall_thing`; своя встреча себя не вспоминает) — её
        имя, если его дал мир; кора
        узнаёт тождество или вид (`Familiar.recognise`). Согласны — имя; один молчит — говорит другой; расходятся — никто:
        расхождение есть сигнал переориентировки, не среднее (`docs/principles.md`). → (имя | None, уверенность)."""
        depth = self._depth()
        ep, m_ep = self.rt.substrate.hippocampus.recall_thing(cells, scene, toward, besides=key, depth=depth)
        idx = None if ep is None else ep.trace["name"]
        ctx, m_ctx, _u = self._familiar().recognise(cells, depth)
        if idx is not None and ctx is not None:
            return (idx, max(m_ep, m_ctx)) if idx == ctx else (None, 0.0)
        return (idx, m_ep) if idx is not None else (ctx, m_ctx)

    def replay(self) -> dict:
        """НОЧЬ ПЕРЕНОСИТ ИНДЕКС В КОРУ (CLS — McClelland и др. 1995; Dumay & Gaskell 2007): каждый ещё не проигранный эпизод
        вещи ложится в тождество (`Familiar.consolidate`), его имя — в связь тождества с именем ошибкой. → {replayed, identities}."""
        fam = self._familiar()
        eps = self.rt.substrate.hippocampus.unslept_things()
        for ep, code in eps:
            fam.consolidate(code, ep.trace["name"], ep.trace["heard"])
            ep.trace["slept"] = True
        return {"replayed": len(eps), "identities": fam.n_units}

    def _name_form(self, key: str, word: str, seen: "str | None") -> "str | None":
        """МИР КЛАДЁТ ФОРМУ В ИМЯ: волна сказанного (рот говорит, ухо слышит) входит узлом поля слов; имя — то, которым файл
        уже назван (та же вещь), или то, чьим членом эта волна уже стала, иначе имя, на котором СОШЛИСЬ звук (волна выступает
        к нему, бар слияния дома: ошибочное слияние двух памятей не исправить) и вид (`seen` — что узнал взгляд), иначе
        новое. Один звук имён не сливает: у слов с подвижным ударением общего звука нет (кот/котом −0.00, мост/мостом +0.06,
        10-04), а созвучные чужие выступают из десятка близких к нулю перекрытий («пруд», «холм» ложились в «кот»).
        → ключ имени; None — рта нет, волны нет."""
        from house.laws import MERGE_K
        bc = self.rt.substrate.belief_core
        ph = self.rt.ear.wave(word)
        if ph is None or bc is None:
            return None
        member = bc.hear(ph, word)
        lex = self.thing_word(key)[0] or bc.lexeme_of(member)
        if lex is None:
            heard = bc.lexeme_read(ph, sigma_k=MERGE_K)[0]
            lex = heard if heard is not None and heard == seen else None
        return bc.lexeme_learn(lex, member, ph)

    def publish_thing(self, key: "str | None", name: "str | None" = None, taught: bool = False, view=None) -> bool:
        """Осевшая вещь садится узлом в общее ядро вместе со своим ИМЕНЕМ; → удалось ли.

        Вещь и имя («вещь:k», «имя:#n») ложатся в одно окно удержания. Имя — прочитанное осмотром (`_read_dug`: положенное
        словом учителя или узнанное), иначе то, что шестерёнка уже знает. Названная учителем (`taught`) сажает от вещи к имени
        долговременное направленное ребро (`plant_edge(durable=…)`): его читает `thing_word`, обратно — `thing_of_name`;
        глубина ребра — сколько раз вещь назвали, а не сколько кадров на неё смотрели и не каким из слов. Код вещи в ядре
        (`_thing_phases`): названная стоит своими стоячими фазами, неназванная — её НЫНЕШНИЙ вид против виденного до него
        (`view`, проекцией в ширину ядра): альбома видов нет; вид не дан, а узел уже в ядре — освежается он.

        Кого публиковать, решает зовущий (`Vision._recognise`: по праву — слово, имя или памятный кадр; `name_attended`:
        слово, сказанное вслед взгляду). Окно от глаза не сворачивает чанков (`chunk_min=0`); заряда узлам вещи не даётся —
        его читает только ночь чанков."""
        k = str(key or "").strip()
        bc = self.rt.substrate.belief_core
        if not k or bc is None:
            return False
        xi = self._thing_phases(k, view)
        if xi is None:
            return False
        nm = name or self.thing_word(k)[0]
        nph = bc.phases(nm) if nm else None
        items = [(f"вещь:{k}", xi)]
        if nph is not None:
            items.append((nm, nph))
        bc.accrete_window(items, chunk_min=0)                     # вещь ⊕ имя держатся вместе
        if nph is not None and taught:
            bc.plant_edge(xi, nph, durable=(f"вещь:{k}", nm))      # вещь → имя: назвали — надолго
        return True

    def _thing_phases(self, key: "str | None", view=None):
        """Фазы вещи в общем ядре. Названная вещь СТОИТ в ядре своими стоячими фазами — теми, на которых посажены её рёбра
        (`BeliefCore.standing`): имя есть ребро от ЭТОГО кода, а вид от взгляда к взгляду другой (без альбома портрет
        перестал быть средним ямы, и ребро, читаемое с нынешнего вида, жило 1…2 взгляда). Неназванная — её нынешний вид
        против виденного ДО него, проекцией: знакомость, прожившая только этот вид, среднего ещё не имеет — портрет есть сам
        вид (первый названный вид холодного этажа давал ноль, все фазы π). Без вида — фазы узла, если он уже в ядре."""
        import numpy as _np
        k = str(key or "").strip()
        bc = self.rt.substrate.belief_core
        if not k.startswith("t") or not k[1:].isdigit() or bc is None:
            return None
        stand = bc.standing(f"вещь:{k}")
        if stand is not None:
            return stand
        if view is None:
            return bc.phases(f"вещь:{k}")
        from memory.visual import _device_unit
        f = self._familiar()
        v = _device_unit(view)
        pt = v - f._mean if f._n > 1 and f._mean.shape[0] == v.shape[0] else v
        return bc._project(pt) % (2 * _np.pi)

    def thing_word(self, key: "str | None") -> "tuple[str | None, float]":
        """Имя вещи — один направленный шаг по `W_asym` общего ядра от узла вещи (`step_from`) с долей имени от ВЕЩИ,
        P(имя | вещь) (`own`: речь и вторая вещь того же имени его не делят). Шаг идёт от фаз узла: у названной вещи они
        стоячие — те, на которых посажено ребро. → (ключ имени, проекция); без ребра — (None, ≈0). Порог 0.5 — сходимость на
        один аттрактор (как у `causal_completion`), не бар отзыва."""
        bc = self.rt.substrate.belief_core
        k = str(key or "").strip()
        if bc is None or not k:
            return None, 0.0
        xt = bc.phases(f"вещь:{k}")
        if xt is None:
            return None, 0.0
        n, sc = bc.step_from(xt, f"вещь:{k}", kind="имя:", own=True)   # одно чтение «что за чем»
        return (n if n is not None and sc > 0.5 else None), float(sc)

    def name_of_word(self, key) -> "str | None":
        """Имя, о котором звучит слово-волна: то, чьим членом мир её сделал, иначе то, к которому она выступает звуком (бар
        узнавания дома) — неслышанная форма узнаёт имя по основе. Чтение, ничего не пишущее."""
        from house.laws import OUT_OF_ORDINARY
        bc = self.rt.substrate.belief_core
        k = str(key)
        if bc is None:
            return None
        if k.startswith("имя:"):
            return k
        lex = bc.lexeme_of(k)
        ph = bc.phases(k) if lex is None else None
        if ph is not None:
            lex = bc.lexeme_read(ph, sigma_k=OUT_OF_ORDINARY)[0]
        return lex

    def thing_of_name(self, name: "str | None") -> "int | None":
        """Обратная шестерёнка: имя → живой файл вещи с сильнейшим ребром в это имя. Порог 0.5 — тот же, что у `thing_word`."""
        t = self._things
        bc = self.rt.substrate.belief_core
        if not name or t is None or bc is None:
            return None
        xn = bc.phases(str(name))
        if xn is None:
            return None
        alive = set(t.alive().tolist())
        k, sc = bc.step_from(xn, str(name), keys=[f"вещь:t{i}" for i in sorted(alive)], backward=True)   # то же чтение, назад
        return int(k[len("вещь:t"):]) if k is not None and sc > 0.5 else None

    def _attended(self) -> "int | None":
        """Файл, который взгляд потока держит сейчас (`Gaze.hold["well"]`), пока он жив — мир на его месте
        объяснён больше половины, как у `at_well`; иначе None (файл могла снять ночь, этаж — сменить связка)."""
        from house.laws import HALF_SATURATED
        t, w = self._things, self.rt.gaze.hold["well"]
        if t is None or w is None or not 0 <= int(w) < t.trace.size or not t.trace[int(w)] > HALF_SATURATED:
            return None
        return int(w)

    def looking_at(self) -> "tuple[str | None, str | None]":
        """«На что я смотрю и где оно» — чтение для рта (`llm_gateway`) → (слово, сторона). Слово — голос ИМЕНИ вещи, которую
        глаз держит сейчас: имя файла по шестерёнке (`thing_word`), иначе имя, на котором осел осмотр этого файла
        (`Gaze.hold["name"]` — узнанное индексом ⊕ корой, `_read_dug`), если его пропускает порог рта (`Release`, выучен исходом)
        — так рот знает и вещь прошлого круга, у файла которой ребра нет; None — вещь безымянна: безымянное рту не выдумывается. Сторона — `_side`. Глаз ничего не держит —
        (None, None)."""
        w = self._attended()
        if w is None:
            return None, None
        st = self.rt.gaze.hold
        nm = self.thing_word(f"t{w}")[0] or (st["name"] if self.rt.mouth.says(st["conf"]) else None)
        return (self.rt.substrate.belief_core.label(nm) if nm else None), self._side(w)

    def _side(self, w: int) -> "str | None":
        """С какой стороны ТЕЛА вещь `w` — «прямо» · «справа» · «слева» · «сзади»: направление её файла (система головы, вправо — плюс)
        ⊕ где голова стоит на теле (шея закона источника: тело = голова ⊕ шея, обратное `body.on_head`); у источника без шеи
        голова и есть тело. Файл без направления (карточка: осмотр без акта прибытия) стороны не имеет → None."""
        import math
        from vision.eye import EYE_RANGE_DEG
        x = float(self._things.where[w, 0])
        if not math.isfinite(x):
            return None
        vs = self.rt._video_stream
        law = vs._depth_law if vs is not None else None
        az = math.remainder(x + (float(law["neck"]) if law is not None and "neck" in law else 0.0), 2.0 * math.pi)
        # «прямо» — что глаз берёт от оси тела сам, без головы (`EYE_RANGE_DEG`, тот же край, за которым взгляд зовёт шею,
        #   `Wheel._neck_pull`); дальше к вещи поворачивают голову — она сбоку
        if abs(az) <= math.radians(EYE_RANGE_DEG):
            return "прямо"
        if abs(az) > 0.5 * math.pi:
            return "сзади"                      # голова обернулась — вещь позади тела
        return "справа" if az > 0.0 else "слева"

    def name_attended(self, word: str) -> bool:
        """Совместное внимание: слово учителя, сказанное одно, пока глаз держит живой файл, называет ЭТУ вещь — тем же
        путём, что слово при кадре: форма ложится в имя, вид проживается в памяти знакомости имени (`_read_dug`), вещь и имя
        садятся в ядро с долговременным ребром (`publish_thing`). Вид — тот, что поток держит рядом с файлом (`Gaze.hold["view"]`): слово
        приходит между взглядами, а видов этаж не хранит. Зовущий держит `rt._core`, и код слова уже у уха
        (`read_into_field` читает слово до замка) — порядок `recognise_moment`. → названа ли вещь; глаз ничего не держит —
        слово никого не называет."""
        w = self._attended()
        if w is None:
            return False
        st = self.rt.gaze.hold
        view = st["view"]
        if self.thing_word(f"t{w}")[0] is None and st["name"] is not None and self.rt.mouth.says(st["conf"]):
            # ИСХОД ОТЧЁТА: рот назвал эту вещь узнанным — мир сказал своё слово; правый ли отчёт, решает звук слова (к какому
            #   имени волна выступает на баре слияния дома)
            from house.laws import MERGE_K
            ph = self.rt.ear.wave(word)
            heard = self.rt.substrate.belief_core.lexeme_read(ph, sigma_k=MERGE_K)[0] if ph is not None else None
            self.rt.mouth.outcome(st["conf"], heard == st["name"])
        laid = self._read_dug(self._dig_thing([view], label=word, attended=w))
        if laid["name"] is not None:
            # услышанное — событие индекса: эпизод этой вещи помнит, что мир её назвал (сцену и место положил осмотр)
            self.rt.substrate.hippocampus.bind(laid["key"], laid["cells"], None, None, None, None, laid["name"], True,
                                               ts=float(self.rt.loop.ts), felt=float(self.rt.loop.state.valence))
        return laid["name"] is not None and self.publish_thing(laid["key"], name=laid["name"], taught=True, view=view)

    def sleep_things(self) -> dict:
        """Ночь для вещей (`ObjectFiles.night` → `downscaled`): не пережитое снова уходит. → {орган: {pruned, left}} —
        часть ответа `sleep_wave_organs`."""
        out: dict = {}
        t = self._things
        if t is not None:
            gone = t.night()
            out["things"] = {"pruned": len(gone), "left": t.n_wells}
        return out
