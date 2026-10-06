"""Этаж вещи: объектные файлы ⊕ тождества периринальной коры ⊕ шестерёнка «вещь ↔ имя» в общем ядре.
«Та же вещь» — непрерывность файла; «та самая» — индекс гиппокампа (сцена ⊕ код); «как зовут» — кора (`Familiar`;
знакомость градуирована). Имя звучит, когда индекс и кора согласны (`docs/principles.md`, «Согласие двух источников»);
решающего органа нет. Имя — лексема ядра: суперпозиция форм-волн, что мир положил при вещи; текста нет, метка — голос рта.
"""
from __future__ import annotations


class ThingFloor:
    """«Что это» одного дома."""

    def __init__(self, rt):
        self.rt = rt
        self._things = None                # `memory/visual.ObjectFiles`
        self._fam = None                   # `memory/visual.Familiar`

    def _things_core(self):
        """Объектные файлы, лениво; полоса — фовея. Периринальная кора отдельна от места (`docs/brain-map.ru.md`)."""
        t = self._things
        if t is None:
            from vision.eye import default_eye
            from memory.visual import ObjectFiles
            t = self._things = ObjectFiles(band=float(default_eye().thf))
        return t

    def _familiar(self):
        f = self._fam
        if f is None:
            from memory.visual import Familiar
            f = self._fam = Familiar()
        return f

    def _dig_thing(self, views, label: "str | None" = None, at=None, extent: float = 0.0,
                   attended: "int | None" = None) -> "dict | None":
        """Быстрая половина осмотра: файл по непрерывности (`attended` → `at_well` → новый); слово файла не выбирает."""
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
        """Медленная половина: ИМЯ вещи — слово мира (`_name_form`), иначе имя файла, иначе узнанное (`_seen`). Знакомость
        пишут только мир и непрерывность (своё узнавание — нет); днём кора имён не учит — переносит ночь (CLS).
        → {key, name, conf, known, cells — код взгляда, lived — имя дал мир, heard}."""
        self._things_core()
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
                fam.cells(v, learn=True)
        else:
            name = seen
        return {"key": key, "name": name, "conf": float(conf), "known": dug["same"] is not None or name is not None,
                "cells": cells, "lived": lived, "heard": bool(dug["word"])}

    def _depth(self) -> float:
        """Глубина покоя «не знаю», в разбросах; держит ацетилхолин, ось `plasticity` (Hasselmo & Bower 1992: высокий ACh
        глушит припоминание ради записи) — в покое химии (½) бар дома, выше глубже."""
        from chem.state import CHEM_AXES
        from house.laws import HALF_SATURATED, OUT_OF_ORDINARY
        return OUT_OF_ORDINARY * float(self.rt.loop.state.chem[CHEM_AXES.index("plasticity")]) / HALF_SATURATED

    def _seen(self, key: str, cells, scene, toward) -> "tuple[str | None, float]":
        """Узнанное имя — индекс (`recall_thing`; своя встреча себя не вспоминает) и кора (`recognise`) на одной глубине:
        согласны — имя; один молчит — другой; расходятся — никто (сигнал переориентировки, не среднее).
        → (имя | None, уверенность)."""
        depth = self._depth()
        ep, m_ep = self.rt.substrate.hippocampus.recall_thing(cells, scene, toward, besides=key, depth=depth)
        idx = None if ep is None else ep.trace["name"]
        ctx, m_ctx, _u = self._familiar().recognise(cells, depth)
        if idx is not None and ctx is not None:
            return (idx, max(m_ep, m_ctx)) if idx == ctx else (None, 0.0)
        return (idx, m_ep) if idx is not None else (ctx, m_ctx)

    def replay(self) -> dict:
        """Ночь переносит индекс в кору (CLS — McClelland и др. 1995; Dumay & Gaskell 2007): непроигранный эпизод вещи
        ложится в тождество (`Familiar.consolidate`), его имя — ошибкой в связь тождества с именем.
        → {replayed, identities}."""
        fam = self._familiar()
        eps = self.rt.substrate.hippocampus.unslept_things()
        for ep, code in eps:
            fam.consolidate(code, ep.trace["name"], ep.trace["heard"])
            ep.trace["slept"] = True
        return {"replayed": len(eps), "identities": fam.n_units}

    def _name_form(self, key: str, word: str, seen: "str | None") -> "str | None":
        """Мир кладёт форму-волну в имя: имя файла, иначе лексема волны, иначе имя, где сошлись звук (бар слияния дома:
        ошибочное слияние не исправить) и вид `seen`, иначе новое — один звук имён не сливает.
        → ключ имени; None — волны или ядра нет."""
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
        """Вещь ⊕ имя — в одно окно ядра; `taught` сажает долговременное ребро вещь → имя (читают `thing_word`, назад —
        `thing_of_name`): глубина ребра — сколько раз вещь назвали, не сколько кадров на неё смотрели. Кого публиковать,
        решает зовущий; чанков и заряда узлам вещи окно не даёт. → удалось ли."""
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
        bc.accrete_window(items, chunk_min=0)
        if nph is not None and taught:
            bc.plant_edge(xi, nph, durable=(f"вещь:{k}", nm))
        return True

    def _thing_phases(self, key: "str | None", view=None):
        """Фазы вещи в ядре: названная — стоячие (на них её рёбра: имя — ребро от ЭТОГО кода); неназванная — нынешний вид
        минус среднее знакомости, проекцией (альбома видов нет); без вида — фазы узла."""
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
        """Имя вещи — шаг по `W_asym` от узла вещи, P(имя | вещь) (`own`: речь и вторая вещь того же имени его не делят).
        Порог 0.5 — сходимость на один аттрактор, не бар отзыва. → (ключ имени | None, проекция)."""
        bc = self.rt.substrate.belief_core
        k = str(key or "").strip()
        if bc is None or not k:
            return None, 0.0
        xt = bc.phases(f"вещь:{k}")
        if xt is None:
            return None, 0.0
        n, sc = bc.step_from(xt, f"вещь:{k}", kind="имя:", own=True)
        return (n if n is not None and sc > 0.5 else None), float(sc)

    def name_of_word(self, key) -> "str | None":
        """Имя слова-волны: лексема-хозяин, иначе к которой выступает звук (бар узнавания). Только чтение."""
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
        """Имя → живой файл с сильнейшим ребром в него; порог как у `thing_word`."""
        t = self._things
        bc = self.rt.substrate.belief_core
        if not name or t is None or bc is None:
            return None
        xn = bc.phases(str(name))
        if xn is None:
            return None
        alive = set(t.alive().tolist())
        k, sc = bc.step_from(xn, str(name), keys=[f"вещь:t{i}" for i in sorted(alive)], backward=True)
        return int(k[len("вещь:t"):]) if k is not None and sc > 0.5 else None

    def _attended(self) -> "int | None":
        """Файл под взглядом (`Gaze.hold["well"]`), пока мир на нём объяснён больше половины; иначе None."""
        from house.laws import HALF_SATURATED
        t, w = self._things, self.rt.gaze.hold["well"]
        if t is None or w is None or not 0 <= int(w) < t.trace.size or not t.trace[int(w)] > HALF_SATURATED:
            return None
        return int(w)

    def looking_at(self) -> "tuple[str | None, str | None]":
        """Для рта → (слово, сторона): имя файла, иначе узнанное, если его пропускает порог рта (`Release`); безымянное
        не выдумывается; глаз ничего не держит — (None, None)."""
        w = self._attended()
        if w is None:
            return None, None
        st = self.rt.gaze.hold
        nm = self.thing_word(f"t{w}")[0] or (st["name"] if self.rt.mouth.says(st["conf"]) else None)
        return (self.rt.substrate.belief_core.label(nm) if nm else None), self._side(w)

    def _side(self, w: int) -> "str | None":
        """Сторона вещи от ТЕЛА: направление файла (голова, вправо +) ⊕ шея закона источника (без шеи голова и есть тело)
        → «прямо» · «справа» · «слева» · «сзади»; без направления — None."""
        import math
        from vision.eye import EYE_RANGE_DEG
        x = float(self._things.where[w, 0])
        if not math.isfinite(x):
            return None
        vs = self.rt._video_stream
        law = vs._depth_law if vs is not None else None
        az = math.remainder(x + (float(law["neck"]) if law is not None and "neck" in law else 0.0), 2.0 * math.pi)
        # «прямо» — в пределах хода глаза без шеи
        if abs(az) <= math.radians(EYE_RANGE_DEG):
            return "прямо"
        if abs(az) > 0.5 * math.pi:
            return "сзади"
        return "справа" if az > 0.0 else "слева"

    def name_attended(self, word: str) -> bool:
        """Совместное внимание: слово, сказанное пока глаз держит файл, называет ЭТУ вещь — путём слова при кадре. Вид —
        `Gaze.hold["view"]` (видов этаж не хранит). Зовущий держит `rt._core`, код слова уже у уха. → названа ли."""
        w = self._attended()
        if w is None:
            return False
        st = self.rt.gaze.hold
        view = st["view"]
        if self.thing_word(f"t{w}")[0] is None and st["name"] is not None and self.rt.mouth.says(st["conf"]):
            # исход отчёта рта: прав ли, решает звук слова мира
            from house.laws import MERGE_K
            ph = self.rt.ear.wave(word)
            heard = self.rt.substrate.belief_core.lexeme_read(ph, sigma_k=MERGE_K)[0] if ph is not None else None
            self.rt.mouth.outcome(st["conf"], heard == st["name"])
        laid = self._read_dug(self._dig_thing([view], label=word, attended=w))
        if laid["name"] is not None:
            # услышанное — событие индекса: эпизод помнит, что мир назвал вещь
            self.rt.substrate.hippocampus.bind(laid["key"], laid["cells"], None, None, None, None, laid["name"], True,
                                               ts=float(self.rt.loop.ts), felt=float(self.rt.loop.state.valence))
        return laid["name"] is not None and self.publish_thing(laid["key"], name=laid["name"], taught=True, view=view)

    def sleep_things(self) -> dict:
        """Ночь вещей (`ObjectFiles.night`). → {"things": {pruned, left}}."""
        out: dict = {}
        t = self._things
        if t is not None:
            gone = t.night()
            out["things"] = {"pruned": len(gone), "left": t.n_wells}
        return out
