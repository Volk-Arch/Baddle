"""Этаж вещи по ролям (Игорь 10-08: «периринальная — узнавание в общем, гиппокамп — точное»; модель BIC — Diana, Yonelinas
& Ranganath 2007): объектный файл — куда смотрит внимание; ПРЕДМЕТ — вещь среды: узел с волной, которую написала зубчатая,
и сумма периринальных видов фиксаций её встреч, по которой вещь узнаётся (`BeliefCore.see` — прямой путь, тем же законом,
каким имя собирает формы; зубчатая пишет, не узнаёт — Treves & Rolls 1992); КОНТЕКСТ — узел места; СВЯЗЬ — ребро
«место → вещь» осмотренного в визите, которое ложится на границе события — тело ушло из места (Ben-Yakov & Henson 2018):
вернувшись, место вспоминает свои вещи, и тождество — вещь в месте; вещь этого же визита эхом не тянет. Имя
органом не подаётся: слово мира при вещи кладёт ребро «вещь → имя», видимая вещь захватывает имя в среде при резонансе, рот
говорит то, что среда держит. Имя — лексема ядра: суперпозиция форм-волн, что мир положил при вещи; текста нет, метка —
голос рта.
"""
from __future__ import annotations

#: зернистый слой (разделение образов вида): клеток, входов на клетку, активных — ~2 %, как у клеток Кеньона
_GRANULE, _FAN, _ACTIVE = 20000, 6, 400


class ThingFloor:
    """«Что это» одного дома."""

    def __init__(self, rt):
        self.rt = rt
        self._things = None                # `memory/visual.ObjectFiles` — указатели внимания
        self._of: dict = {}                # файл → вещь среды, решённая осмотром
        self._mean = None                  # средний вид глаза — против него волна вида (общая ось видов вне тождества)
        self._n = 0
        self._gran = None                  # входы зернистых клеток (сид — переживает рестарт без сохранения)
        self._wmean = None                 # прожитая средняя волна вида — фон: плато воронки, общее всех видов
        self._wn = 0
        self._enc: dict = {}               # файл → встреча: закрытые фиксации (сумма фазоров, число), открытая, отдана ли
        self._open = None                  # файл открытой фиксации — глаз на нём без саккады
        self._visit = None                 # место, где тело, — визит длится, пока место то же
        self._seen: list = []              # (место, вещь) осмотренного в визите — рёбра ждут границы события
        self._att = None                   # внимание: (файл под глазом, его вид, фиксация взгляда); None — не держит

    def _things_core(self):
        """Объектные файлы, лениво; полоса — фовея."""
        t = self._things
        if t is None:
            from vision.eye import default_eye
            from memory.visual import ObjectFiles
            t = self._things = ObjectFiles(band=float(default_eye().thf))
        return t

    def _dig_thing(self, views, label: "str | None" = None, at=None, extent: float = 0.0,
                   attended: "int | None" = None, saccade: bool = False) -> "dict | None":
        """Быстрая половина осмотра: файл по непрерывности (`attended` → `at_well` → новый); встреча копит ФИКСАЦИИ —
        взгляды на файл без саккады; вид фиксации — фаза суммы их периринальных волн (осмотр меряется возвратами глаза, не
        кадрами); слово файла не выбирает."""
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
        fresh = same is None or saccade
        if self._open is not None and (self._open != w or fresh):
            self._close(self._open)
        self._open = w
        enc = self._enc.get(w)
        if enc is None:
            enc = self._enc[w] = {"F": 0j, "N": 0, "s": 0j, "fix": 0, "given": False}
        if fresh:
            enc["fix"] += 1
        enc["s"] = enc["s"] + self._perirhinal(vs[-1])
        return {"w": int(w), "same": same, "views": vs, "word": str(label or "").strip()}

    def _close(self, w: int) -> None:
        """Фиксация на файле `w` кончилась: её вид — единичная фаза суммы её волн; у осмотренной встречи он ложится в сумму
        её вещи против фона — яма копит виды, пока внимание держит её файл (виды, что внимание держит подряд, — одна вещь:
        Li & DiCarlo 2008); фиксация, легшая с решением, второй раз не ложится."""
        import numpy as np
        e = self._enc[w]
        if not np.any(e["s"]):
            return
        u = np.exp(1j * np.angle(e["s"]))
        key = self._of.get(w)
        if key is not None and not e["given"]:
            self.rt.substrate.belief_core.lay_view(key, u - self._wmean)
        e["F"], e["N"], e["s"], e["given"] = e["F"] + u, e["N"] + 1, 0j, False

    def _perirhinal(self, view):
        """Периринальная волна вида (прямой путь узнавания): вид минус средний вид глаза, прожитый до этого взгляда (пока не
        прожит — вид как есть), сжатый проектором в n фаз → единичные фазоры (широкий код: тот же вид — та же волна);
        прожитая средняя волна — фон, плато воронки. → фазоры (n)."""
        import numpy as np
        import torch
        from house.laws import ADAPTIVE_MIN_SAMPLES
        from house.device import torch_device
        _t, dev = torch_device()
        bc = self.rt.substrate.belief_core
        v = (view.reshape(-1) if hasattr(view, "double") else torch.as_tensor(np.asarray(view, dtype=np.float64))).to(dev)
        v = v.double() / torch.linalg.vector_norm(v.double()).clamp_min(1e-12)
        if self._mean is None or self._mean.shape[0] != v.shape[0]:
            self._mean, self._n = torch.zeros_like(v), 0
        x = v - self._mean if self._n >= ADAPTIVE_MIN_SAMPLES else v
        self._n += 1
        self._mean += (v - self._mean) / self._n
        what = np.exp(1j * np.asarray(bc.project(x), dtype=np.float64))
        if self._wmean is None or self._wmean.shape[0] != what.shape[0]:
            self._wmean, self._wn = np.zeros_like(what), 0
        self._wn += 1
        self._wmean += (what - self._wmean) / self._wn
        return what

    def _dentate(self, lay):
        """Зубчатая ПИШЕТ: волна новой вещи — встреча против фона (`lay`), нормированная (торможение интернейронов оставляет
        отличия — Treves & Rolls 1994), её косинусы и синусы расширены в 20 000 зернистых клеток × 6 входов (в 40 раз шире
        входа, как у клеток Кеньона; активны ~2 % — разделение образов) → проектор → фазы узла. Узнаёт не она: редкое
        случайное расширение множит разброс видов одной вещи (Babadi & Sompolinsky 2014) — вспоминают прямым путём."""
        import numpy as np
        import torch
        from house.device import torch_device
        _t, dev = torch_device()
        bc = self.rt.substrate.belief_core
        diff = torch.as_tensor(np.asarray(lay), dtype=torch.complex128, device=dev)
        diff = diff / torch.linalg.vector_norm(diff).clamp_min(1e-12)
        code = torch.cat([diff.real, diff.imag])
        code = torch.cat([torch.clamp(code, min=0.0), torch.clamp(-code, min=0.0)])
        if self._gran is None:
            self._gran = torch.as_tensor(np.random.default_rng(0).integers(0, code.shape[0], size=(_GRANULE, _FAN)),
                                         device=dev)
        cells = torch.zeros(_GRANULE, dtype=torch.float64, device=dev)
        cells[torch.topk(code[self._gran].sum(dim=1), _ACTIVE, sorted=False).indices] = 1.0
        return bc.project(cells) % (2 * np.pi)

    def _read_dug(self, dug, pk: "str | None", wave) -> dict:
        """Медленная половина: что это — решает ОСМОТРЕННАЯ встреча (взгляд вернулся на неё саккадой — Yarbus 1967; слово
        мира — сразу, совместное внимание): её фиксации против фона — встреча — звучат вещам среды прямым путём
        (`BeliefCore.see`: скатилась в яму вещи своего места или роет новую, волну которой пишет зубчатая), и место
        осмотра связывается с вещью, когда тело из него уходит; до осмотра глаз только
        смотрит. `pk` — место, где тело (между ямами — последнее, где было: контекст непрерывен). ИМЯ — слово мира
        (`_name_form`; `wave` — его волна), иначе ребро вещи к имени (`thing_word`). → {key — вещь среды | None, name, known,
        lived — имя дал мир, heard}."""
        self._things_core()
        bc = self.rt.substrate.belief_core
        # тело ушло из места — граница события: осмотренное в визите связывается с местом (гиппокамп — вещь в месте:
        #   Barker & Warburton 2011)
        if pk != self._visit:
            for k_place, k_thing in self._seen:
                pph, tph = bc.phases(k_place), bc.phases(k_thing)
                if pph is not None and tph is not None:
                    bc.plant_edge(pph, tph, durable=(k_place, k_thing))
            self._visit, self._seen = pk, []
        if dug is None:
            return {"key": None, "name": None, "known": False, "lived": False, "heard": False}
        import numpy as np
        w = int(dug["w"])
        enc = self._enc[w]
        key = self._of.get(w)
        if key is None and (enc["fix"] >= 2 or dug["word"]):
            pph = bc.phases(pk) if pk is not None else None
            # встреча — её фиксации, открытая тоже, против фона: это она кладёт в яму
            held = bool(np.any(enc["s"]))
            S = enc["F"] + (np.exp(1j * np.angle(enc["s"])) if held else 0j)
            lay = S - (enc["N"] + int(held)) * self._wmean
            key = bc.see(lay, self._dentate(lay), place=pk if pph is not None else None)
            enc["given"] = held
            self._of[w] = key
            if pph is not None:
                self._seen.append((pk, key))
        if key is None:
            return {"key": None, "name": None, "known": False, "lived": False, "heard": bool(dug["word"])}
        known = self.thing_word(key)[0]
        name = self._name_form(key, dug["word"], wave, known) if dug["word"] else known
        return {"key": key, "name": name, "known": known is not None, "lived": bool(dug["word"]) and name is not None,
                "heard": bool(dug["word"])}

    def _name_form(self, key: str, word: str, wave, seen: "str | None") -> "str | None":
        """Мир кладёт форму-волну слова `word` (`wave` — её фазы, код уха) в имя: имя вещи, иначе лексема волны, иначе имя,
        где сошлись звук (бар слияния дома: ошибочное слияние не исправить) и вид `seen`, иначе новое — один звук имён не
        сливает.
        → ключ имени; None — волны или ядра нет."""
        from house.laws import MERGE_K
        bc = self.rt.substrate.belief_core
        ph = wave
        if ph is None:
            return None
        member = bc.hear(ph, word)
        lex = self.thing_word(key)[0] or bc.lexeme_of(member)
        if lex is None:
            heard = bc.lexeme_read(ph, sigma_k=MERGE_K)[0]
            lex = heard if heard is not None and heard == seen else None
        return bc.lexeme_learn(lex, member, ph)

    def attend(self, w, view, fixation: int) -> None:
        """Файл вещи под глазом (`w`; None — нет) держит внимание, пока держится фиксация взгляда `fixation`; его вид —
        слову учителя вслед (`name_attended`)."""
        self._att = (w, view if w is not None else None, int(fixation))

    def attended(self, fixation: int) -> "int | None":
        """Файл, который держит внимание, пока держится та же фиксация (`Gaze.fixation`); иначе None."""
        a = self._att
        return a[0] if a is not None and a[2] == int(fixation) else None

    def carry(self, shift_at, dt: float, fixation: int) -> None:
        """Файлы едут с миром (`shift_at`) и гаснут его остатком за `dt` (с мира), кроме следимого — пока держится фиксация
        `fixation`."""
        if self._things is not None:
            self._things.step(shift_at, dt, attended=self.attended(fixation))

    def prepare(self, view) -> None:
        """Проектор вида — вне замка ядра (строить дорого; под замком только читается)."""
        import numpy as np
        self.rt.substrate.belief_core.prepare(int(view.numel()) if hasattr(view, "numel") else int(np.asarray(view).size))

    def moment(self, view, at, saccade: bool, place: "str | None", fixation: int) -> "int | None":
        """Миг вещи под замком ядра: вид под глазом `view`, где она `at` (направление, рад ⊕ протяжённость, рад), была ли
        саккада, место, где тело (`place`); взгляда нет — `at` None. Файл по непрерывности взгляда (`_dig_thing`), что это — в
        этом месте (`_read_dug`), осмотренная вещь звучит среде своей волной (`publish_thing`; Игорь 10-08: зрение — тоже
        волна); файл держит внимание, пока держится фиксация взгляда `fixation`. → файл под глазом | None."""
        dug = self._dig_thing([view], at=None if at is None else (float(at[0]), float(at[1])),
                              extent=0.0 if at is None else float(at[2]), saccade=bool(saccade))
        laid = self._read_dug(dug, place, None)
        if laid["key"] is not None:
            self.publish_thing(laid["key"], name=laid["name"])
        w = None if dug is None else int(dug["w"])
        self.attend(w, view, fixation)
        return w

    def minded(self) -> list:
        """Что держит мысль — глазу: слова и имена окна среды, у которых есть живая вещь (`thing_of_name`), порядком окна,
        сильнейшим вперёд (без вещи слово — просто слово). Раз на миг, до шага мира (зовущий держит `rt._core`).
        → [(файл, вес)]."""
        bc = self.rt.substrate.belief_core
        out = []
        for k, w in sorted(bc.window(), key=lambda t: -t[1]):
            t = self.thing_of_name(self.name_of_word(k)) if str(k).startswith(("слово:", "имя:")) else None
            if t is not None:
                out.append((t, float(w)))
        return out

    def where(self, minded) -> list:
        """Где сейчас вещи, которые держит мысль (`minded`): глаз целит туда, где стоит живой (`trace` > ½) объектный файл,
        силой удержания (Kahneman & Treisman 1992; Pylyshyn 1989); осмотренное, которого мысль не держит, глаз не зовёт —
        возвращает его разрыв продолжения. Раз на миг, после памяти мига. → [(x, y рад, сила 0…1)]."""
        import numpy as np

        from house.laws import HALF_SATURATED
        t = self._things
        if t is None or t.where.shape[0] == 0:
            return []
        out = []
        for w, wgt in minded:
            if w >= t.where.shape[0] or t.trace[w] <= HALF_SATURATED or not np.all(np.isfinite(t.where[w])):
                continue
            out.append((float(t.where[w, 0]), float(t.where[w, 1]), float(min(1.0, max(0.0, wgt)))))
        return out

    def mass(self) -> float:
        """Масса объектных файлов — её спускает ночь."""
        return 0.0 if self._things is None else float(self._things.mass())

    def _thing_key(self, key) -> "str | None":
        """Вещь среды по файлу `t{w}` или по ключу `вещь:…`."""
        k = str(key or "").strip()
        if k.startswith("вещь:"):
            return k
        if k.startswith("t") and k[1:].isdigit():
            return self._of.get(int(k[1:]))
        return None

    def publish_thing(self, key: "str | None", name: "str | None" = None, taught: bool = False) -> bool:
        """Вещь звучит среде своей волной, пока длится кадр (`Runtime.sense`); имя не подаётся — его захватит среда.
        `taught` сажает долговременное ребро вещь → имя: глубина ребра — сколько раз вещь назвали, не сколько кадров на неё
        смотрели. → удалось ли."""
        bc = self.rt.substrate.belief_core
        k = self._thing_key(key)
        xi = bc.phases(k) if k is not None else None
        if xi is None:
            return False
        self.rt.sense([(k, xi)])
        nph = bc.phases(name) if name else None
        if nph is not None and taught:
            bc.plant_edge(xi, nph, durable=(k, name))
        return True

    def thing_word(self, key: "str | None") -> "tuple[str | None, float]":
        """Имя вещи — шаг по «что за чем» от узла вещи, P(имя | вещь) (`own`: речь и вторая вещь того же имени его не
        делят). Порог 0.5 — сходимость на один аттрактор, не бар отзыва. → (ключ имени | None, проекция)."""
        bc = self.rt.substrate.belief_core
        k = self._thing_key(key)
        xt = bc.phases(k) if k is not None else None
        if xt is None:
            return None, 0.0
        n, sc = bc.step_from(xt, k, kind="имя:", own=True)
        return (n if n is not None and sc > 0.5 else None), float(sc)

    def name_of_word(self, key) -> "str | None":
        """Имя слова-волны: лексема-хозяин, иначе к которой выступает звук (бар узнавания). Только чтение."""
        from house.laws import OUT_OF_ORDINARY
        bc = self.rt.substrate.belief_core
        k = str(key)
        if k.startswith("имя:"):
            return k
        lex = bc.lexeme_of(k)
        ph = bc.phases(k) if lex is None else None
        if ph is not None:
            lex = bc.lexeme_read(ph, sigma_k=OUT_OF_ORDINARY)[0]
        return lex

    def thing_of_name(self, name: "str | None") -> "int | None":
        """Имя → живой файл вещи с сильнейшим ребром в него; порог как у `thing_word`."""
        t = self._things
        bc = self.rt.substrate.belief_core
        if not name or t is None:
            return None
        xn = bc.phases(str(name))
        if xn is None:
            return None
        alive = [w for w in t.alive().tolist() if w in self._of]
        keys = sorted({self._of[w] for w in alive})
        k, sc = bc.step_from(xn, str(name), keys=keys, backward=True) if keys else (None, 0.0)
        if k is None or sc <= 0.5:
            return None
        return max((w for w in alive if self._of[w] == k), key=lambda w: float(t.trace[w]))

    def _alive(self, w) -> "int | None":
        """Файл `w`, пока мир на нём объяснён больше половины; иначе None."""
        from house.laws import HALF_SATURATED
        t = self._things
        if t is None or w is None or not 0 <= int(w) < t.trace.size or not t.trace[int(w)] > HALF_SATURATED:
            return None
        return int(w)

    def looking_at(self, fixation: int, law) -> "tuple[str | None, str | None]":
        """Для рта → (слово, сторона): имя вещи под взглядом (внимание фиксации `fixation`), если среда его держит (видимая
        вещь захватила имя при резонансе); безымянное не выдумывается; глаз ничего не держит — (None, None). Сторона — от тела
        по шее закона источника `law`."""
        w = self._alive(self.attended(fixation))
        if w is None:
            return None, None
        bc = self.rt.substrate.belief_core
        nm = self.thing_word(f"t{w}")[0]
        held = nm is not None and nm in set(bc.held_keys())
        return (bc.label(nm) if held else None), self._side(w, law)

    def _side(self, w: int, law) -> "str | None":
        """Сторона вещи от ТЕЛА: направление файла (голова, вправо +) ⊕ шея закона источника (без шеи голова и есть тело)
        → «прямо» · «справа» · «слева» · «сзади»; без направления — None."""
        import math
        from vision.eye import EYE_RANGE_DEG
        x = float(self._things.where[w, 0])
        if not math.isfinite(x):
            return None
        az = math.remainder(x + (float(law["neck"]) if law is not None and "neck" in law else 0.0), 2.0 * math.pi)
        # «прямо» — в пределах хода глаза без шеи
        if abs(az) <= math.radians(EYE_RANGE_DEG):
            return "прямо"
        if abs(az) > 0.5 * math.pi:
            return "сзади"
        return "справа" if az > 0.0 else "слева"

    def name_attended(self, word: str, wave, place: "str | None", fixation: int) -> bool:
        """Совместное внимание: слово `word` (`wave` — его волна, код уха), сказанное, пока внимание держит файл (фиксация
        `fixation`; его вид — тот, что держит внимание), называет ЭТУ вещь в месте, где тело (`place`), — путём слова при
        кадре. Зовущий держит `rt._core`. → названа ли."""
        w = self._alive(self.attended(fixation))
        if w is None:
            return False
        laid = self._read_dug(self._dig_thing([self._att[1]], label=word, attended=w), place, wave)
        return laid["name"] is not None and self.publish_thing(laid["key"], name=laid["name"], taught=True)

    def sleep_things(self, released) -> dict:
        """Ночь вещей: файлы ниже пола уходят (`ObjectFiles.night`), их встречи и вещи — с ними; вещи, которые отпустила
        среда (`released` — её ушедшие ключи), этаж забывает. → {"things": {pruned, left}}."""
        out: dict = {}
        t = self._things
        if t is not None:
            gone = set(t.night())
            released = set(released)
            gone |= {w for w, k in self._of.items() if k in released}
            for w in gone:
                self._of.pop(w, None)
                self._enc.pop(w, None)
            if self._open in gone:
                self._open = None
            if self._att is not None and self._att[0] in gone:
                self._att = None
            self._seen = [(p, k) for p, k in self._seen if k not in released]
            out["things"] = {"pruned": len(gone), "left": t.n_wells}
        return out
