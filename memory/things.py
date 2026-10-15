"""Этаж вещи по ролям (Игорь 10-08: «периринальная — узнавание в общем, гиппокамп — точное»; модель BIC — Diana, Yonelinas
& Ranganath 2007): объектный файл — куда смотрит внимание, указатель, что живёт следом внимания и гаснет сном (Kahneman,
Treisman & Gibbs 1992; Pylyshyn 1989); ПРЕДМЕТ — вещь среды: узел с волной, которую написала зубчатая,
и сумма периринальных видов фиксаций её встреч, по которой вещь узнаётся (`BeliefCore.see` — прямой путь, тем же законом,
каким имя собирает формы; зубчатая пишет, не узнаёт — Treves & Rolls 1992); КОНТЕКСТ — сцена: клетки места, с которых вещь
видели (объект-в-месте — Gaffan 1994; Barker & Warburton 2011): вернувшись туда, где нынешний вид читает её клетки, вещь
вспоминают; вне её сцены — роют. Имя органом не подаётся: слово мира, пришедшее, пока вещь была последним событием
(совместное внимание), растит «что за чем» вещь → форма само (закон зерна среды); рот называет держимую вещь, чей поток
течёт к своему имени. Имя —
лексема ядра: суперпозиция форм-волн, что мир положил при вещи; текста нет, метка — голос рта.
"""
from __future__ import annotations

import numpy as np

from memory.visual import ObjectFiles

#: зернистый слой (разделение образов вида): клеток, входов на клетку, активных — ~2 %, как у клеток Кеньона
_GRANULE, _FAN, _ACTIVE = 20000, 6, 400


class ThingFloor:
    """«Что это» одного дома."""

    def __init__(self, rt):
        self.rt = rt
        from vision.eye import default_eye
        self._things = ObjectFiles(band=float(default_eye().thf))   # указатели внимания; полоса — фовея
        self._of: dict = {}                # файл → вещь среды, решённая осмотром
        self._mean = None                  # средний вид глаза — против него волна вида (общая ось видов вне тождества)
        self._n = 0
        self._gran = None                  # входы зернистых клеток (сид — переживает рестарт без сохранения)
        # прожитая средняя волна вида — фон: плато воронки, общее всех видов; ширина — среды
        self._wmean = np.zeros(rt.substrate.belief_core.n, dtype=complex)
        self._wn = 0
        # файл → встреча, рождается с файлом: закрытые фиксации против их фона (сумма), открытая (сумма волн) и её фон,
        #   число фиксаций, отдана ли
        self._enc: dict = {}
        self._open = None                  # файл открытой фиксации — глаз на нём без саккады
        self._where: dict = {}             # вещь среды → клетки места, с которых её видели (её сцена)
        self._att = None                   # внимание: (файл под глазом, его вид, фиксация взгляда); None — не держит

    def _dig_thing(self, view, label: "str | None" = None, at=None, attended: "int | None" = None,
                   saccade: bool = False) -> "dict | None":
        """Быстрая половина осмотра: файл по непрерывности (`attended` → `at_well` → новый, со своей встречей; `at` — (x, y,
        протяжённость), рад); встреча копит ФИКСАЦИИ — взгляды на файл без саккады; вид фиксации — фаза суммы их
        периринальных волн (осмотр меряется возвратами глаза, не кадрами); слово файла не выбирает. Вида нет — миг без
        взгляда: None."""
        if view is None or not view.any():
            return None
        t = self._things
        same = attended if attended is not None else t.at_well(at)
        if same is None:
            w = t.open(at)
            self._enc[w] = {"F": 0j, "s": 0j, "bg": None, "fix": 0, "given": False}
        else:
            w = int(same)
            t.attend(w, at)
        fresh = same is None or saccade
        if self._open is not None and (self._open != w or fresh):
            self._close(self._open)
        self._open = w
        enc = self._enc[w]
        if fresh:
            enc["fix"] += 1
        if not np.any(enc["s"]):                                 # фиксация открывается: её фон — прожитое до её волн
            enc["bg"] = self._wmean.copy()
        enc["s"] = enc["s"] + self._perirhinal(view)
        return {"w": int(w), "word": str(label or "").strip()}

    def _close(self, w: int) -> None:
        """Фиксация на файле `w` кончилась: её вид — единичная фаза суммы её волн против её фона (прожитое до её первой волны);
        у осмотренной встречи он ложится в сумму её вещи — яма копит виды, пока внимание держит её файл (виды, что внимание
        держит подряд, — одна вещь: Li & DiCarlo 2008); фиксация, легшая с решением, второй раз не ложится."""
        e = self._enc[w]
        if not np.any(e["s"]):
            return
        lay = np.exp(1j * np.angle(e["s"])) - e["bg"]
        key = self._of[w] if w in self._of else None
        if key is not None and not e["given"]:
            self.rt.substrate.belief_core.lay_view(key, lay)
        e["F"], e["s"], e["given"] = e["F"] + lay, 0j, False

    def _perirhinal(self, view):
        """Периринальная волна вида (прямой путь узнавания): вид минус средний вид глаза, прожитый до этого взгляда (пока не
        прожит — вид как есть; он разводит вещи одного места), сжатый проектором в n фаз → единичные фазоры (широкий код: тот
        же вид — та же волна); прожитая средняя волна — плато воронки: фон фиксации — она, какой была ДО фиксации
        (знакомость — ответ против состояния, привыкшего прежде стимула: Xiang & Brown 1998; Grill-Spector, Henson & Martin
        2006). → фазоры (n)."""
        import torch
        from house.laws import ADAPTIVE_MIN_SAMPLES
        from house.device import torch_device
        _t, dev = torch_device()
        bc = self.rt.substrate.belief_core
        v = (view.reshape(-1) if hasattr(view, "double") else torch.as_tensor(np.asarray(view, dtype=np.float64))).to(dev)
        v = v.double() / torch.linalg.vector_norm(v.double()).clamp_min(1e-12)
        if self._mean is None:                                   # ширина — вида источника: рождается первым видом
            self._mean, self._n = torch.zeros_like(v), 0
        x = v - self._mean if self._n >= ADAPTIVE_MIN_SAMPLES else v
        self._n += 1
        self._mean += (v - self._mean) / self._n
        what = np.exp(1j * np.asarray(bc.project(x), dtype=np.float64))
        self._wn += 1
        self._wmean += (what - self._wmean) / self._wn
        return what

    def _dentate(self, lay):
        """Зубчатая ПИШЕТ: волна новой вещи — встреча против фона (`lay`), нормированная (торможение интернейронов оставляет
        отличия — Treves & Rolls 1994), её косинусы и синусы расширены в 20 000 зернистых клеток × 6 входов (в 40 раз шире
        входа, как у клеток Кеньона; активны ~2 % — разделение образов) → проектор → фазы узла. Узнаёт не она: редкое
        случайное расширение множит разброс видов одной вещи (Babadi & Sompolinsky 2014) — вспоминают прямым путём."""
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

    def _read_dug(self, dug, where: tuple, wave) -> dict:
        """Медленная половина: что это — решает ОСМОТРЕННАЯ встреча (взгляд вернулся на неё саккадой — Yarbus 1967; слово
        мира — сразу, совместное внимание): её фиксации против фона — встреча — звучат вещам среды прямым путём
        (`BeliefCore.see`: скатилась в яму вещи своей сцены или роет новую, волну которой пишет зубчатая); до осмотра глаз
        только смотрит. `where` — (клетка места, где тело; сцена — клетки, что читают нынешний вид): вещь зовут те, кого
        видели с клеток сцены, и клетка, где тело, ложится в сцену вещи, пока на неё смотрят. ИМЯ — слово мира (`_name_form`;
        `wave` — его волна), иначе со-удержание вещи со словом (`thing_word`). → {key — вещь среды | None, name}."""
        bc = self.rt.substrate.belief_core
        if dug is None:
            return {"key": None, "name": None}
        here, scene = where
        w = int(dug["w"])
        enc = self._enc[w]
        key = self._of[w] if w in self._of else None
        if key is None and (enc["fix"] >= 2 or dug["word"]):
            # встреча — её фиксации, открытая тоже, каждая против своего фона: это она кладёт в яму
            held = bool(np.any(enc["s"]))
            lay = enc["F"] + (np.exp(1j * np.angle(enc["s"])) - enc["bg"] if held else 0j)
            key = bc.see(lay, self._dentate(lay), among=[k for k, cells in self._where.items() if cells & scene])
            enc["given"] = held
            self._of[w] = key
        if key is None:
            return {"key": None, "name": None}
        if here is not None:
            self._where[key] = (self._where[key] if key in self._where else frozenset()) | {here}
        return {"key": key, "name": self._name_form(key, dug["word"], wave) if dug["word"] else None}

    def _name_form(self, key: str, word: str, wave) -> "str | None":
        """Мир кладёт форму-волну слова `word` (`wave` — её фазы, код уха) в имя: имя вещи, иначе лексема волны, иначе новое —
        один звук имён не сливает. → ключ имени; None — волны нет."""
        bc = self.rt.substrate.belief_core
        ph = wave
        if ph is None:
            return None
        member = bc.hear(ph, word)
        lex = self.thing_word(key)[0] or bc.lexeme_of(member)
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
        self._things.step(shift_at, dt, attended=self.attended(fixation))

    def prepare(self, view) -> None:
        """Проектор вида — вне замка ядра (строить дорого; под замком только читается)."""
        self.rt.substrate.belief_core.prepare(int(view.numel()) if hasattr(view, "numel") else int(np.asarray(view).size))

    def moment(self, view, at, saccade: bool, where: tuple, fixation: int) -> "int | None":
        """Миг вещи под замком ядра: вид под глазом `view`, где она `at` (направление, рад ⊕ протяжённость, рад), была ли
        саккада, где тело (`where` — клетка места ⊕ сцена, `PlaceFloor.where`); взгляда нет — `at` None. Файл по
        непрерывности взгляда (`_dig_thing`), что это — в этой сцене (`_read_dug`), осмотренная вещь держит свой узел
        ключом (`publish_thing`; Игорь 10-08: зрение — тоже волна); файл держит внимание, пока держится фиксация взгляда
        `fixation`. → файл под глазом | None."""
        dug = self._dig_thing(view, at=None if at is None else (float(at[0]), float(at[1]), float(at[2])),
                              saccade=bool(saccade))
        laid = self._read_dug(dug, where, None)
        if laid["key"] is not None:
            self.publish_thing(laid["key"])
        w = None if dug is None else int(dug["w"])
        self.attend(w, view, fixation)
        return w

    def minded(self) -> list:
        """Что держит мысль — глазу: слова и имена окна среды, у которых есть живая вещь (`thing_of_name`), сильнейшим
        вперёд (без вещи слово — просто слово). Раз на миг, до шага мира (зовущий держит `rt._core`).
        → [(файл, вес)]."""
        bc = self.rt.substrate.belief_core
        out = []
        for k, w in bc.window():
            t = self.thing_of_name(self.name_of_word(k)) if str(k).startswith(("слово:", "имя:")) else None
            if t is not None:
                out.append((t, float(w)))
        return out

    def where(self, minded) -> list:
        """Где сейчас вещи, которые держит мысль (`minded`): глаз целит туда, где стоит живой (`trace` > ½) объектный файл,
        силой удержания (Kahneman & Treisman 1992; Pylyshyn 1989); осмотренное, которого мысль не держит, глаз не зовёт —
        возвращает его разрыв продолжения. Раз на миг, после памяти мига; `minded` — файлы этого же хранилища (ночь не
        падает между ними: ей нужна молчащая дверь кадра). → [(x, y рад, сила 0…1)]."""
        from house.laws import HALF_SATURATED
        t = self._things
        return [(float(t.where[w, 0]), float(t.where[w, 1]), float(np.clip(wgt, 0.0, 1.0)))
                for w, wgt in minded if t.trace[w] > HALF_SATURATED]

    def _thing_key(self, key) -> "str | None":
        """Вещь среды по файлу `t{w}` или по ключу `вещь:…`."""
        k = str(key or "").strip()
        if k.startswith("вещь:"):
            return k
        if k.startswith("t") and k[1:].isdigit() and int(k[1:]) in self._of:
            return self._of[int(k[1:])]
        return None

    def publish_thing(self, key: "str | None") -> bool:
        """Вещь держит свой узел ключом, пока длится кадр (`Runtime.sense`; волна узла — его, среде её не подают); имя не
        подаётся — слово, прозвучавшее, пока вещь держалась, растит «что за чем» вещь → форма само. → удалось ли."""
        k = self._thing_key(key)
        if k is None or k not in self.rt.substrate.belief_core:
            return False
        self.rt.sense([(k, None)])
        return True

    def thing_word(self, key: "str | None") -> "tuple[str | None, float]":
        """Имя вещи — лексема, чьи формы появлялись, пока вещь держалась (`lexeme_after`: «что за чем» вещь → форма растёт в
        среде само), P(имя | вещь) среди слов. ½ — сходимость на один аттрактор: доля выше половины; не бар отзыва.
        → (ключ имени | None, доля)."""
        k = self._thing_key(key)
        if k is None:
            return None, 0.0
        name, share = self.rt.substrate.belief_core.lexeme_after(k)
        return (name if share > 0.5 else None), float(share)

    def name_of_word(self, key) -> "str | None":
        """Имя слова-волны: лексема-хозяин, иначе к которой выступает звук (бар узнавания). Только чтение."""
        bc = self.rt.substrate.belief_core
        k = str(key)
        if k.startswith("имя:"):
            return k
        lex = bc.lexeme_of(k)
        ph = bc.phases(k) if lex is None else None
        if ph is not None:
            lex = bc.lexeme_read(ph)[0]
        return lex

    def thing_of_name(self, name: "str | None") -> "int | None":
        """Имя → живой файл вещи, что держалась, когда появлялись формы имени (`holder_of`); порог как у `thing_word`."""
        t = self._things
        bc = self.rt.substrate.belief_core
        if not name:
            return None
        alive = [w for w in t.alive().tolist() if w in self._of]
        keys = sorted({self._of[w] for w in alive})
        k, sc = bc.holder_of(name, keys) if keys else (None, 0.0)
        if k is None or sc <= 0.5:
            return None
        return max((w for w in alive if self._of[w] == k), key=lambda w: float(t.trace[w]))

    def looking_at(self, fixation: int, law) -> "tuple[str | None, str | None]":
        """Для рта → (слово, сторона): имя вещи под взглядом (внимание фиксации `fixation`), если среда держит саму вещь, а
        поток вещи течёт к своему имени (`thing_word`: «что за чем» вещь → форма) — называние вызывает предмет снизу, не победа
        над внутренней речью в прожекторе слов (мерено 10-15: вещь держится, её поток к форме полон, а форму держит слово
        мысли); безымянное не выдумывается; глаз ничего не держит — (None, None). Сторона — от тела по шее закона источника
        `law`. Держимый вниманием файл цел по построению: след полон на его миге и после хода мира."""
        w = self.attended(fixation)
        if w is None:
            return None, None
        bc = self.rt.substrate.belief_core
        nm = self.thing_word(f"t{w}")[0]
        held = nm is not None and self._of[w] in set(bc.held_keys())
        return (bc.label(nm) if held else None), self._side(w, law)

    def _side(self, w: int, law) -> "str | None":
        """Сторона вещи от ТЕЛА: направление файла (голова, вправо +) ⊕ шея закона источника (без шеи голова и есть тело)
        → «прямо» · «справа» · «слева» · «сзади»."""
        import math
        from vision.eye import EYE_RANGE_DEG
        x = float(self._things.where[w, 0])
        az = math.remainder(x + (float(law["neck"]) if law is not None and "neck" in law else 0.0), 2.0 * math.pi)
        # «прямо» — в пределах хода глаза без шеи
        if abs(az) <= math.radians(EYE_RANGE_DEG):
            return "прямо"
        if abs(az) > 0.5 * math.pi:
            return "сзади"
        return "справа" if az > 0.0 else "слева"

    def name_attended(self, word: str, wave, where: tuple, fixation: int) -> bool:
        """Совместное внимание: слово `word` (`wave` — его волна, код уха), сказанное, пока внимание держит файл (фиксация
        `fixation`; его вид — тот, что держит внимание), называет ЭТУ вещь там, где тело (`where`), — путём слова при кадре;
        слово освежает след держимого файла. Зовущий держит `rt._core`. → названа ли."""
        w = self.attended(fixation)
        if w is None:
            return False
        laid = self._read_dug(self._dig_thing(self._att[1], label=word, attended=w), where, wave)
        return laid["name"] is not None and self.publish_thing(laid["key"])

    def sleep_things(self, released) -> dict:
        """Сон гасит указатели внимания — сон не несёт бодрствующей активности (Steriade 2001; Tononi & Cirelli 2014): файлы,
        внимание, открытая фиксация (незаконченная не ложится), встречи; долгая память вещи — узел среды, её сцена — здесь;
        вещи, которые отпустила среда (`released` — её ушедшие ключи), уходят и из сцен. → {"things": {files}}."""
        n = int(self._things.trace.size)
        self._att = self._open = None              # прежде хранилища: глаз везёт файлы вне замка ядра
        self._things = ObjectFiles(band=self._things.band)
        self._of, self._enc = {}, {}
        released = set(released)
        self._where = {k: c for k, c in self._where.items() if k not in released}
        return {"things": {"files": n}}

    def to_dict(self) -> dict:
        """Сцены вещей для связки (вещь — узел среды, её клетки места)."""
        return {"where": {k: sorted(int(c) for c in cells) for k, cells in self._where.items()}}

    def wake(self, d: dict, bc) -> None:
        """Сцены из связки — у вещей, что есть в среде `bc`."""
        self._where = {str(k): frozenset(int(c) for c in cells) for k, cells in d["where"].items() if str(k) in bc}
