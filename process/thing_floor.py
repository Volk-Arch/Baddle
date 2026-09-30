"""Этаж вещи: объектные файлы ⊕ знакомость вида по словам ⊕ шестерёнка «вещь ↔ слово» в общем ядре.

УЗНАВАНИЕ — ЗНАКОМОСТЬ, НЕ АЛЬБОМ: видов вещей этаж не хранит. «Та же вещь» — непрерывность объектного файла или слово
учителя (`adapters/thing_field.ObjectFiles`), «что это» — слово, чьей памяти вид знаком (`Familiar`: зернистый слой ⊕ биты
на слово; узнаёт, а вспомнить не может). Слов здесь нет: узел слова и долговременное ребро «вещь → слово» живут в общем
ядре, звук слова берётся у уха (`LearnedHearing.code`).
"""
from __future__ import annotations


class ThingFloor:
    """«Что это» одного дома: объектные файлы вещей, знакомость их видов по словам и шестерёнка вещь ↔ слово."""

    def __init__(self, rt):
        self.rt = rt
        self._things = None                # объектные файлы (`adapters/thing_field.ObjectFiles`)
        self._fam = None                   # знакомость вида по словам (`adapters/thing_field.Familiar`)

    @property
    def n_things(self) -> int:
        t = self._things
        return int(t.n_wells) if t is not None else 0

    def _things_core(self):
        """Объектные файлы вещей, создаются при первом обращении. Этаж свой, как у места и у слова: периринальная кора
        (непространственная личность) отдельна от парагиппокампальной (место) и сходится с ней в энторинальной
        (`docs/brain-map.ru.md`)."""
        t = self._things
        if t is None:
            from adapters.eye import default_eye
            from adapters.thing_field import ObjectFiles
            t = self._things = ObjectFiles(band=float(default_eye().thf))    # фовея — полоса файла
        return t

    def _familiar(self):
        f = self._fam
        if f is None:
            from adapters.thing_field import Familiar
            f = self._fam = Familiar()
        return f

    def see_thing(self, views, label: "str | None" = None, at=None, extent: float = 0.0) -> dict:
        """Осмотр → объектный файл (`_dig_thing`), затем чтение (`_read_dug`). `at` — акт прибытия осмотра (рад от оси
        источника), `extent` — масштаб его посадки (рад); у карточки их нет. → {key, name, known, n_things, share}:
        сравнение, не вердикт."""
        return self._read_dug(self._dig_thing(views, label, at, extent))

    def _dig_thing(self, views, label: "str | None" = None, at=None, extent: float = 0.0,
                   attended: "int | None" = None) -> "dict | None":
        """Быстрая половина осмотра: взгляд ложится в объектный файл — по слову учителя (`thing_of_word`), иначе по
        непрерывности (живой файл под актом, `at_well`), иначе открывается новый; по сходству — никогда. Слово учителя
        проживает вид в памяти знакомости этого слова. `attended` — файл, который взгляд уже держит (`name_attended`):
        слово, сказанное вслед взгляду, ложится в него самого — файл слова сюда не переезжает, второй рядом не открывается.
        `None` — видов нет."""
        import numpy as _np
        t = self._things_core()
        vs = [v for v in (views or []) if v is not None and bool(v.any())]
        if not vs:
            return None
        word = str(label or "").strip()
        same = attended if attended is not None else (self.thing_of_word(word) if word else t.at_well(at))
        cur = self.rt.place._place_cur                            # место мига — где файл открыт
        if same is None:
            w = t.open(at, extent, place=-1 if cur is None else int(cur))
        else:
            w = int(same)
            t.attend(w, at, extent)
        if word:
            fam = self._familiar()
            for v in vs:
                fam.live(word, v)
        return {"w": int(w), "same": same, "views": vs, "word": word}

    def _read_dug(self, dug) -> dict:
        """Медленная половина осмотра: имя — слово учителя, иначе слово файла по шестерёнке (непрерывность: это та же
        названная вещь — её новый вид проживается в памяти её слова, так копится терпимость к промаху взгляда), иначе —
        слово, чьей памяти вид знаком (`Familiar.read`; без «да» учителя и без непрерывности память НЕ пишется: узнанное
        по сходству отравляло бы её). → {key, name, known, n_things, share}: сравнение, не вердикт."""
        t = self._things_core()
        if dug is None:
            return {"key": None, "name": None, "known": False, "n_things": t.n_wells, "share": 0.0}
        key = f"t{dug['w']}"
        fam = self._familiar()
        name, share = dug["word"] or None, 1.0 if dug["word"] else 0.0
        if not name and dug["same"] is not None:
            name = self.thing_word(key)[0]
            if name:
                share = 1.0
                for v in dug["views"]:
                    fam.live(name, v)
        if not name:
            name, share = fam.read(dug["views"][-1], at=self.rt._clock)   # узнавание — акт органа: знакомость в обычное
        return {"key": key, "name": name, "known": dug["same"] is not None or name is not None,
                "n_things": t.n_wells, "share": float(share)}

    def name_of(self, view) -> "tuple[str | None, float]":
        """Чьей памяти знаком этот вид — чтение без осмотра (ничего не открывает и не пишет)."""
        return self._familiar().read(view)

    def publish_thing(self, key: "str | None", word: "str | None" = None, seen: "str | None" = None, view=None) -> bool:
        """Осевшая вещь садится узлом в общее ядро вместе со словом; → удалось ли.

        Вещь и слово («вещь:k», «слово:w») ложатся в одно окно удержания. Слово — от учителя этой публикации (`word`),
        иначе то, что шестерёнка уже знает. Слово учителя сажает от вещи к слову долговременное направленное ребро
        (`plant_edge(durable=…)`): его читает `thing_word`, обратно — `thing_of_word`; глубина ребра — сколько раз вещь
        назвали, а не сколько кадров на неё смотрели. Код вещи в ядре (`_thing_phases`): названная стоит своими стоячими
        фазами, неназванная — её НЫНЕШНИЙ вид против виденного до него (`view`, проекцией в ширину ядра): альбома видов нет;
        вид не дан, а узел уже в ядре — освежается он.

        `seen` — слово, которым вещь УЗНАНА этим осмотром (`_read_dug`). Узнанное держится вместе с вещью, но
        долговременного ребра не сажает: ребро есть счёт НАЗЫВАНИЙ учителем, а не узнаваний.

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
        taught = str(word or "").strip()
        w = taught or str(seen or "").strip() or (self.thing_word(k)[0] or "")
        items = [(f"вещь:{k}", xi)]
        wph = self._word_phases(w) if w else None
        if wph is not None:
            items.append((f"слово:{w}", wph))
        bc.accrete_window(items, chunk_min=0)                     # вещь ⊕ слово держатся вместе
        if wph is not None and taught:
            bc.plant_edge(xi, wph, durable=(f"вещь:{k}", f"слово:{w}"))   # вещь → слово: назвали — надолго
        return True

    def _thing_phases(self, key: "str | None", view=None):
        """Фазы вещи в общем ядре. Названная вещь СТОИТ в ядре своими стоячими фазами — теми, на которых посажены её рёбра
        (`BeliefCore._base_phases`): имя есть ребро от ЭТОГО кода, а вид от взгляда к взгляду другой (без альбома портрет
        перестал быть средним ямы, и ребро, читаемое с нынешнего вида, жило 1…2 взгляда). Неназванная — её нынешний вид
        против виденного ДО него, проекцией: знакомость, прожившая только этот вид, среднего ещё не имеет — портрет есть сам
        вид (первый названный вид холодного этажа давал ноль, все фазы π). Без вида — фазы узла, если он уже в ядре."""
        import numpy as _np
        k = str(key or "").strip()
        bc = self.rt.substrate.belief_core
        if not k.startswith("t") or not k[1:].isdigit() or bc is None:
            return None
        stand = bc._base_phases(f"вещь:{k}")
        if stand is not None:
            return stand
        if view is None:
            return bc._nodes.get(f"вещь:{k}")
        from adapters.thing_field import _device_unit
        f = self._familiar()
        v = _device_unit(view)
        pt = v - f._mean if f._n > 1 and f._mean.shape[0] == v.shape[0] else v
        return bc._project(pt) % (2 * _np.pi)

    def _word_phases(self, word: str):
        """Фазы слова в общем ядре — код уха его звука (`LearnedHearing.code`; незнакомое слово произносит рот),
        спроецированный в ширину ядра. Нет рта → None: узла слова нет."""
        import numpy as _np
        c = self.rt.ear.hearing.code(word)
        if c is None:
            return None
        return self.rt.substrate.belief_core._project(_np.asarray(c, dtype=float)) % (2 * _np.pi)

    def thing_word(self, key: "str | None") -> "tuple[str | None, float]":
        """Слово вещи — один направленный шаг по `W_asym` общего ядра от узла вещи (`step_from`) с долей имени от ВЕЩИ,
        P(слово | вещь) (`own`: речь и вторая вещь того же слова имени не делят; обратная шестерёнка меряет ту же долю).
        Шаг идёт от фаз узла: у названной вещи они стоячие — те, на которых посажено ребро. → (слово, проекция); без
        ребра — (None, ≈0). Порог 0.5 — сходимость на один аттрактор (как у `causal_completion`), не бар отзыва."""
        bc = self.rt.substrate.belief_core
        k = str(key or "").strip()
        if bc is None or not k:
            return None, 0.0
        xt = bc._nodes.get(f"вещь:{k}")
        if xt is None:
            return None, 0.0
        k, sc = bc.step_from(xt, f"вещь:{k}", kind="слово:", own=True)   # одно чтение «что за чем»
        return (k[len("слово:"):] if k is not None and sc > 0.5 else None), float(sc)

    def thing_of_word(self, word: "str | None") -> "int | None":
        """Обратная шестерёнка: слово учителя → живой файл вещи с сильнейшим ребром в узел слова. Незнакомое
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

    def _attended(self) -> "int | None":
        """Файл, который взгляд потока держит сейчас (`Runtime._gaze_hold["well"]`), пока он жив — мир на его месте
        объяснён больше половины, как у `at_well`; иначе None (файл могла снять ночь, этаж — сменить связка)."""
        from core.suppression_posterior import HALF_SATURATED
        t, w = self._things, self.rt._gaze_hold["well"]
        if t is None or w is None or not 0 <= int(w) < t.trace.size or not t.trace[int(w)] > HALF_SATURATED:
            return None
        return int(w)

    def looking_at(self) -> "tuple[str | None, str | None]":
        """«На что я смотрю и где оно» — чтение для рта (`llm_gateway`) → (слово, сторона). Слово — имя вещи, которую глаз
        держит сейчас, тем чтением, каким её читает осмотр (`_read_dug`): слово файла по шестерёнке (`thing_word`), иначе
        слово, чьей памяти знаком её вид этого мига (`Familiar.read`) — так рот знает и вещь прошлого круга, у файла которой
        ребра нет; None — вещь безымянна: безымянное рту не выдумывается. Сторона — `_side`. Глаз ничего не держит —
        (None, None)."""
        w = self._attended()
        if w is None:
            return None, None
        return self.thing_word(f"t{w}")[0] or self.name_of(self.rt._gaze_hold["view"])[0], self._side(w)

    def _side(self, w: int) -> "str | None":
        """С какой стороны ТЕЛА вещь `w` — «прямо» · «справа» · «слева» · «сзади»: направление её файла (система головы, вправо — плюс)
        ⊕ где голова стоит на теле (шея закона источника: тело = голова ⊕ шея, обратное `body.on_head`); у источника без шеи
        голова и есть тело. Файл без направления (карточка: осмотр без акта прибытия) стороны не имеет → None."""
        import math
        from adapters.eye import EYE_RANGE_DEG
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
        путём, что слово при кадре: вид проживается в памяти знакомости слова (`_dig_thing`), вещь и слово садятся в ядро
        с долговременным ребром (`publish_thing`). Вид — тот, что поток держит рядом с файлом (`_gaze_hold["view"]`): слово
        приходит между взглядами, а видов этаж не хранит. Зовущий держит `rt._core`, и код слова уже у уха
        (`read_into_field` читает слово до замка) — порядок `recognise_moment`. → названа ли вещь; глаз ничего не держит —
        слово никого не называет."""
        w = self._attended()
        if w is None:
            return False
        view = self.rt._gaze_hold["view"]
        dug = self._dig_thing([view], label=word, attended=w)
        return dug is not None and self.publish_thing(f"t{dug['w']}", word=word, view=view)

    def sleep_things(self) -> dict:
        """Ночь для вещей (`ObjectFiles.night` → `downscaled`): не пережитое снова уходит. → {орган: {pruned, left}} —
        часть ответа `sleep_wave_organs`."""
        out: dict = {}
        t = self._things
        if t is not None:
            gone = t.night()
            out["things"] = {"pruned": len(gone), "left": t.n_wells}
        return out
