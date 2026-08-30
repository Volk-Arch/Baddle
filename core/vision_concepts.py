"""Vision concepts as WAVE attractors — узнавание фазовым резонансом, не вектором.

A concept («кошка») is a phase ATTRACTOR in a `belief_core` (the wave neocortex), planted from
the recognition feature projected into phases — exactly as TEXT concepts are planted from their
nomic embedding. Recognition is then phase resonance: the input projects to phases, the field
SETTLES (Hopfield-in-phase), and lands on the nearest attractor — substrate-relative (a clear
winner over the others, no magic cutoff), else None (unrecognised → novelty, not a forced guess).

So vision узнаёт the way text and sound do — by its OWN wave dynamics, not a vector cos sitting
beside the substrate. Признак приходит от ГЛАЗА (`adapters/eye`) и есть модуль спектра его мод по
кольцам; внешнего кодировщика больше нет — DINOv2 снят 08-27 как орган, которого нет в целевой. The recognised concept IS a belief_core node, so
causality, topology and next-view prediction run on it directly — узнавание перестаёт быть
отдельным cos-мостом сбоку от субстрата.
"""
from __future__ import annotations

import numpy as np

from core.belief_core import BeliefCore
from core.dentate import DentateGyrus
from core.phase_memory import adaptive_resonance_threshold

TWO_PI = 2 * np.pi

# A separator needs a POPULATION to keep apart. Below this the set is not one yet, and
# orthogonalising a lone trace only throws its detail away — measured: blanket separation from the
# first prototype halves drawing recall and word reading, the guard restores both.
_SEPARATION_MIN_CONCEPTS = 3
# …and the comparison is answered on at most this many prototypes: it is a mean over pairs, which a
# sample estimates, while comparing all of them is O(V²) on every single grounded word.
_SEPARATION_SAMPLE = 24
# …of which this many are asked the HELD-VIEW question. It is a mean too, and every held view costs
# two projections, while learning pays this on every grounded word.
_SEPARATION_HELD = 12


def _margin(own: float, other) -> float:
    """ЗАПАС ДО БЛИЖАЙШЕГО ЧУЖОГО, В ЕДИНИЦАХ СОБСТВЕННОГО РАЗБРОСА ЧУЖИХ.

    ⚠ Обе половины сделки разделителя мерились в АБСОЛЮТНЫХ косинусах — и они несоизмеримы:
    выигрыш считается по одной популяции (другой вид против всех ям), цена по другой (смесь против
    всех, кроме родителей), у популяций разные масштабы, и вычитание одного из другого сравнивало
    яблоки с грушами. Разделитель вдобавок жмёт ВСЕ косинусы разом, так что абсолютный запас падает
    даже там, где порядок улучшился. Деление на разброс чужих снимает обе беды сразу — и это та же
    безразмерность, которой судит сам `recognize` (медиана ⊕ MAD чужих)."""
    o = np.asarray(other, dtype=float)
    if o.size == 0:
        return float(own) + 1.0
    return float((own - o.max()) / (o.std() + 1e-9))


_VIEW_SEP = "\u0001"          # ключ ямы = слово ⊕ номер вида; наружу выходит только слово


def _word_of(key) -> str:
    """Чьё это понятие — у ямы, вырытой под ОДИН вид."""
    return str(key).split(_VIEW_SEP, 1)[0]


def _unit(feature) -> np.ndarray:
    """Unit-norm the feature — magnitude varies with contrast/scale, the SHAPE is its direction."""
    f = np.asarray(feature, dtype=float)
    n = float(np.linalg.norm(f))
    return f / n if n > 1e-9 else f


class VisionConcepts:
    """Word → phase ATTRACTOR (belief_core), planted from the projected recognition feature."""

    _LONE_BAR = 0.5  # a single concept has no distribution — recognise only on a strong resonance

    def __init__(self, n_units: int = 256, seed: int = 11):
        self._n_units = int(n_units)
        self._seed = int(seed)
        self._bc = BeliefCore(n_units=self._n_units, seed=self._seed)   # the visual wave neocortex
        # PATTERN SEPARATION before the attractor store (core/dentate). Recognition here is a SETTLE,
        # and a settle only finds the right basin while the stored patterns are near-orthogonal —
        # raw sensory features are not (every frame of a room resonates with every other), so the
        # field was landing in mixtures: 20% correct and 80% WRONG NAME on held-out frames, against
        # 60%/40% with the separator. Applied at plant and at settle, both sides, so they match;
        # the WINDOW itself stays in feature space. Seed-deterministic — rebuilt on load.
        self._dg = DentateGyrus(seed=self._seed)
        self._separate = False    # decided per concept set by `_separation_helps`
        # ⭐⭐⭐⭐⭐ ОКНО ВИДОВ ВМЕСТО ПРОТОТИПА, И ЭТО ЗАМЕР, А НЕ ВКУС. Здесь стояла БЕГУЩАЯ СМЕСЬ —
        # `unit(0.85·proto + 0.15·f)`, один вектор и одна яма на слово. Мерено на `object_chunk_probe`
        # (вещь предъявлена тремя ракурсами, спрошена четвёртым, глаз ходит сам):
        #
        #     виды СМЕШАНЫ в прототип — как хранил тракт      10%   ⊗ ровно случайное
        #     виды ВРОЗЬ                                      70%
        #     а через настоящее ОСЕДАНИЕ поля: смесь 40% против 80% у восемнадцати видов врозь
        #
        # ⊙ И причина записана в собственных законах: «суммировать можно СРЕДСТВА, но не ОТВЕТЫ»
        # (`vision-laws.md` §12). Виды вещи суть ответы, и всякая их сумма губит ответ — мерено три
        # раза одним днём: смесь-прототип 10%, привязка `bind` 10%, чанк-суперпозиция окна 30%.
        # Работает ровно то, что держит их ВРОЗЬ и даёт полю ОСЕСТЬ между ними.
        # ⊙ Ёмкость помехой не оказалась: 180 ям на 256 юнитов дали ЛУЧШЕЕ число. Учебниковый предел
        # (~0.14·N) считает СЛУЧАЙНЫЕ образцы, а виды одной вещи не случайны — они углубляют общий
        # бассейн, а не соперничают за место.
        self._views: dict[str, list] = {}         # слово → ОКНО видов, каждый со своей ямой
        self._planted: dict[str, tuple] = {}      # word → (phases, depth) currently dug into W — so one can be re-dug
        self._n: dict[str, int] = {}              # times grounded (confidence)
        self._edges: dict[tuple, float] = {}      # (from, to) → weight — causal followed_by between concepts

    def learn(self, feature, word: str) -> None:
        """Ground `word` to this view — the view gets ITS OWN basin, and repetition DEEPENS the basin
        it already falls into. Прототипа нет: понятие есть НАБОР ЯМ, а не усреднённый вектор.

        ⭐⭐⭐ РАЗМЕР ОКНА НЕ НАЗНАЧЕН, А ВЫВЕДЕН — ТЕМ ЖЕ ОСТАТКОМ, ЧТО ВЕЗДЕ В ДОМЕ. Новая яма
        роется ТОЛЬКО когда поле этого вида ещё не объясняет: спрашиваем у него самого
        (`recognize`), и если оседание уже приводит в это понятие — вид не нов, он лишь УГЛУБЛЯЕТ
        ту яму, в которую и так попал. Отсюда: вещь, у которой один облик, получает одну яму;
        вещь со многими — столько, сколько у неё РАЗНЫХ обликов. Числа нет ни одного."""
        f = _unit(feature)
        w = str(word or "").strip()
        if f.size == 0 or not np.any(f) or not w:
            return
        self._same_eye_or_forget(f.size)
        vs = self._views.setdefault(w, [])
        self._n[w] = self._n.get(w, 0) + 1
        if vs and self.recognize(f)[0] == w:      # поле УЖЕ объясняет этот вид ⇒ ямы не роем
            return
        vs.append(f.copy())
        # ⊙⊙ ONE CONCEPT MOVED, SO ONE WELL IS RE-DUG — not the whole field. Learning re-planted every
        # prototype it had ever known, so grounding a word cost O(everything grounded): measured on
        # the live organ, 1 ms at one concept against 1284 ms at three hundred, while RECOGNISING
        # stayed flat (10 → 13 ms). Seven of these organs run (letters, shapes, colour, texture…), so
        # that was the ceiling on how much a substrate could be taught to see. W is a sum of rank-1
        # wells: the one that changed is subtracted and put back at its new depth, and the rest are
        # untouched. Same field, exactly — only the separator's ANSWER can move every well at once,
        # and that is the one case that still rebuilds.
        sep = self._separation_helps()
        if sep != self._separate:          # the separator changed its mind → every well moves
            self._replant(separate=sep)
        else:
            self._plant_one(w)             # …otherwise only this one did, new or not

    def _same_eye_or_forget(self, width: int) -> None:
        """⚠ ГЛАЗ ПОМЕНЯЛСЯ — ВЫУЧЕННОЕ ПРЕЖНИМ ЧИТАТЬ НЕЧЕМ, и молчать об этом нельзя.

        Признак приходит от органа зрения, и его ширина есть подпись органа. Пока подписи не
        сверялись, смена глаза не ломалась ГРОМКО: `_project` пересевал R под каждую новую ширину,
        прототипы старой и новой ширины проецировались РАЗНЫМИ матрицами, и поле молча заполнялось
        несравнимыми ямами. Тихая порча хуже отказа, поэтому здесь именно отказ: старое зрение
        забывается целиком, и субстрат учится видеть заново — как оно и есть.
        """
        if self._views and next(iter(self._views.values()))[0].size != int(width):
            self._views, self._n, self._planted, self._edges = {}, {}, {}, {}
            self._bc = BeliefCore(n_units=self._n_units, seed=self._seed)
            self._separate = False

    def _plant_one(self, w: str) -> None:
        """Re-dig ONE concept's basins — ОДНА ЯМА НА ВИД, глубиной в подтверждения этого вида.

        ⊙ Ключ ямы есть слово ⊕ номер вида; наружу выходит только слово (`_word_of`). Понятие тем
        самым занимает СТОЛЬКО ям, сколько у вещи РАЗНЫХ обликов.
        ⊗⊗ И ГЛУБИНА-ПО-ЧАСТОТЕ ЗДЕСЬ СНЯТА, А НЕ ПЕРЕНЕСЕНА. Прежде яма углублялась как `1 + ln n`,
        и с окном это стало ловушкой: вещь, чьи виды поле уже объясняет, получает ОДНУ яму и все
        подтверждения в неё — мерено, у первой выученной вещи вышло окно из ОДНОГО вида весом 3.89
        против единицы у прочих, и такая яма становится СТОКОМ, забирающим чужие вопросы (30% против
        45% у того же поля с равными весами). ⇒ **частота живёт в ЧИСЛЕ ЯМ, а не в глубине одной**:
        сколько у вещи разных обликов, столько она и занимает места в поле. Формулы не осталось."""
        for key, old in [(k, v) for k, v in self._planted.items() if _word_of(k) == w]:
            z = np.exp(1j * old[0])
            self._bc.W_sym -= old[1] * np.outer(z, z.conj()) / self._bc.n
            del self._planted[key]
            self._bc._nodes.pop(key, None)
        for i, v in enumerate(self._views.get(w, [])):
            xi = self._bc._project(self._dg(v) if self._separate else v)
            z = np.exp(1j * xi)
            self._bc.W_sym += np.outer(z, z.conj()) / self._bc.n
            key = w if i == 0 else f"{w}{_VIEW_SEP}{i}"
            self._bc._nodes[key] = xi.copy()
            self._planted[key] = (xi.copy(), 1.0)
        np.fill_diagonal(self._bc.W_sym, 0)

    def _replant(self, separate: "bool | None" = None) -> None:
        """Rebuild the wave neocortex from the current prototypes — plant each concept as a phase
        attractor (feature → projection → Hopfield outer-product). Runs on a LOAD and whenever the
        separator's answer flips (which re-projects everything); a single concept's learning takes
        `_plant_one`. Succession is NOT re-laid into the wave — it lives in `_edges` as a Hebbian
        COUNT, the same graph-free prior hearing uses; the wave holds recognition, not what-follows."""
        self._bc = BeliefCore(n_units=self._n_units, seed=self._seed)
        self._separate = self._separation_helps() if separate is None else bool(separate)
        self._planted = {}
        for w in self._views:
            # weight ~ how OFTEN this concept was grounded → a deeper basin for a frequently-lived one
            # (idea 4: the wave carries frequency in DEPTH, as the store did in node multiplicity). A gentle
            # log so a 100×-seen concept doesn't swamp a fresh one; ×1 for a once-seen. Plant ONCE (not N
            # times) — no stale outer-products, the depth is clean.
            self._plant_one(w)

    def _separation_helps(self) -> bool:
        """Does the separator actually spread THIS set apart, right now? Two things, both earned.

        A YOUNG organ must not separate. With one or two prototypes there is no population to be
        orthogonal to, and orthogonalising a lone trace only throws its detail away — the field's
        first attractors are laid in the wrong space and everything after is anchored to them.
        Blanket separation reads 'S2UP2HCH' for 'SHUP2UCH', drops drawing recall to 6/16 from 12/16
        and end-to-end word reading to 1/3 from 3/3; the guard restores all three.

        And past the guard it still has to ASK, per replant, because the answer keeps changing as a
        set fills. The criterion is a COMPARISON, never a bar.

        ⚠ I claimed once that a mature letter organ is simply indifferent and cut this back to the
        guard alone. Two probes went red. The A/B that suggested it compared «rule» against «forced
        off» and found them equal — which says the rule's ANSWER was often no, not that the question
        was idle. Equal outcomes do not mean an idle mechanism.

        ⭐⭐⭐ И ПЕРВЫЙ ЧЛЕН СРАВНЕНИЯ СПРАШИВАЛ НЕ ТО (08-27). Он мерил, дальше ли РАЗВЕДЕНЫ
        ПРОТОТИПЫ ДРУГ ОТ ДРУГА — а разделитель их разводит по устройству, поэтому член почти всегда
        голосовал «за». Чего он не спрашивал никогда: доходит ли ДРУГОЙ ВИД той же вещи до своей
        ямы. Это разные вещи, и вторая — единственная, которой живёт потребитель: разделение
        одновременно РАЗВОДИТ ямы и СУЖАЕТ их, и за узость платит новый вид, которого в сравнении
        не было.
        Мерено на четырёх семьях (`scripts/separator_probe.py`, учим двумя видами, спрашиваем
        третьим): правильный ответ РАЗНЫЙ у каждой — глаз 72.7% без против 57.6% с, буквы банка
        21.2 против 24.2, виды сцены 16.7 против 33.3, те же виды при вдвое большей загрузке
        6.2 против 2.1. Прежний критерий угадывал 1 из 4. Механизм не праздный — вопрос был не тот.
        """
        if len(self._views) < _SEPARATION_MIN_CONCEPTS:
            return False
        # ⊙ ASKED OF A SAMPLE, because the question is a POPULATION one. «Does the separator spread
        # this set apart» is a mean over pairs, and a mean does not need every pair — comparing all
        # of them is O(V²) projections on EVERY grounded word, which is most of what made learning
        # cost the size of what was already learned. A few dozen prototypes answer the same question
        # at constant cost. Deterministic (seeded, sorted keys), so the answer does not flicker.
        keys = sorted(self._views)
        if len(keys) > _SEPARATION_SAMPLE:      # an EVEN stride, not a draw: a sample that re-rolls
            step = len(keys) / float(_SEPARATION_SAMPLE)   # every time would make the answer flicker,
            keys = [keys[int(i * step)] for i in range(_SEPARATION_SAMPLE)]   # and each flip rebuilds

        # ⚠⚠ ГЕЙТ ОБЯЗАН СТРОИТЬ ТУ ЖЕ СТРУКТУРУ, ЧТО И ОРГАН. Он строил поле «ОДНА яма на слово»
        # (по первому виду) и этим решал судьбу поля, где ям СТОЛЬКО, СКОЛЬКО ВИДОВ. Своя копия
        # подсудимого — и она ответила «разделять», когда орган от разделения теряет: мерено
        # 50% → 33% на вопрос «вещь с другого ракурса». Ямы теперь роются как в `_plant_one`.
        # ⊙ Полный набор видов берётся у тех слов, которым задаётся вопрос; прочим довольно первого
        #   вида — гейт есть вопрос ПОПУЛЯЦИОННЫЙ, и цена его не должна расти с окном.
        held_ix = {k: len(self._views[k]) - 1 for k in keys[:_SEPARATION_HELD]
                   if len(self._views.get(k) or ()) >= 2}

        def _wells(fn, drop: bool = False) -> dict:
            out = {}
            for k in keys:
                vs = self._views[k] if k in held_ix else self._views[k][:1]
                for i, v in enumerate(vs):
                    if drop and held_ix.get(k) == i:
                        continue                       # придержанный вид и есть вопрос
                    out[(k, i)] = self._bc._project(fn(v))
            return out

        def hold_margin(fn):
            """ДОХОДИТ ЛИ ДРУГОЙ ВИД ТОЙ ЖЕ ВЕЩИ ДО СВОЕЙ ЯМЫ — вопрос, которым живёт потребитель.
            Свой минус лучший чужой, в тех же косинусах, что и цена ниже. None, когда второго вида
            организм ещё не видел: тогда свидетельства в пользу дорогой операции просто нет."""
            if not held_ix:
                return None                        # второго вида организм ещё не видел
            ph = _wells(fn, drop=True)
            out = []
            for k, i in held_ix.items():
                q = self._bc._project(fn(self._views[k][i]))
                sims = {kk: float(np.cos(q - w).mean()) for kk, w in ph.items()}
                own = [t for (kk, _i), t in sims.items() if kk == k]
                if not own:
                    continue
                out.append(_margin(max(own), [t for (kk, _i), t in sims.items() if kk != k]))
            return float(np.mean(out)) if out else None

        # ⊙⊙⊙ …И ЧЕГО РАЗДЕЛЕНИЕ СТОИТ ТОМУ, ЧТО ЛЕЖИТ МЕЖДУ — вторая половина той же сделки, в той
        # же валюте. Вход МЕЖДУ двумя знакомыми есть ровно тот случай, ради которого существует
        # нисходящий приор.
        # Measured on this organ: a blend sitting at 0.709/0.705 from its two parents and 0.245 from
        # the nearest stranger projects, once the separator is on, to 0.102/0.102 against 0.102 — the
        # margin is GONE, the settle names an unrelated concept, and priming has nothing left to tip
        # (`priming_reach_probe`: works to 32 concepts, silent at 102).
        # So the trade is scored on BOTH sides, in the same currency (cosine) and still as a pure
        # comparison — no bar: separation is kept when what it buys among the knowns exceeds what it
        # costs the in-betweens.
        def blend_margin(fn) -> float:
            ph = _wells(fn)
            out = []
            for i in range(0, len(keys) - 1, 2):          # непересекающиеся пары — каждый прототип раз
                a_k, b_k = keys[i], keys[i + 1]
                mid = _unit(self._views[a_k][0] + self._views[b_k][0])
                mp = self._bc._project(fn(mid))
                sims = {k: float(np.cos(mp - v).mean()) for k, v in ph.items()}
                ba = max(t for (kk, _i), t in sims.items() if kk == a_k)
                bb = max(t for (kk, _i), t in sims.items() if kk == b_k)
                out.append(_margin(min(ba, bb),
                                   [t for (kk, _i), t in sims.items() if kk not in (a_k, b_k)]))
            return float(np.mean(out)) if out else 0.0

        _plain, _sep = hold_margin(lambda p: p), hold_margin(self._dg)
        if _plain is None or _sep is None:
            return False                                   # свидетельства нет — дорогое не делается
        _gain = _sep - _plain                              # + = другой вид стал доходить до своей ямы
        _cost = blend_margin(lambda p: p) - blend_margin(self._dg)   # + = смесь потеряла своих родителей
        return _gain > _cost

    def learn_transition(self, prev_word: str, cur_word: str) -> None:
        """Strengthen the succession prev→cur — a Hebbian COUNT (`_edges`), not a planted wave edge.
        The count is what the route lap already trusts over the belief-settle («the settle drifts to a
        neighbour among similar attractors, but the edge COUNTS are exact»), so views learn what follows
        what the same graph-free way hearing does; `next_after` reads the count, an unexpected transition
        (cat → suddenly dog) is the surprise."""
        a, b = str(prev_word or "").strip(), str(cur_word or "").strip()
        if not a or not b or a == b or a not in self._views or b not in self._views:
            return
        self._edges[(a, b)] = self._edges.get((a, b), 0.0) + 1.0

    def _settle(self, feature, expect: "str | None" = None, mu: float = 0.0) -> "np.ndarray | None":
        """Project a feature into phases and let the field settle into an attractor (the denoise).
        `expect` + `mu` add a top-down expectation pull toward that learned concept (active-inference prior)."""
        if not self._views:
            return None
        f = _unit(feature)
        if f.size == 0 or not np.any(f):
            return None
        if self._views and next(iter(self._views.values()))[0].size != f.size:
            return None            # чужим глазом виденное этим не читается — «не узнал», а не мусор
        target = self._bc._nodes.get(expect) if expect else None
        return self._bc._settle(
            self._bc._project(self._dg(f) if self._separate else f) % TWO_PI, 80,
            target=target, mu=mu)

    def recognize(self, feature, expect: "str | None" = None, mu: float = 0.0) -> "tuple[str | None, float]":
        """Pattern-complete the input onto the nearest visual attractor — phase resonance, not cos.
        Substrate-relative (mean+kσ over the other concepts); None if no clear winner (→ novelty).
        `expect` + `mu` bias the settle toward an EXPECTED concept (top-down prior): an ambiguous view
        tips to the expectation, a clear one overrides it."""
        settled = self._settle(feature, expect=expect, mu=mu)
        if settled is None:
            return None, 0.0
        if getattr(self._bc, "_settled_won", True) is False:
            return None, 0.0        # nothing won the field — seen, not perceived (belief_core §6-7)
        # ⭐⭐ ПОПУЛЯЦИЯ ДЛЯ БАРА ЕСТЬ ПОНЯТИЯ, А НЕ ЯМЫ, И С ОКНОМ ЭТО РАЗНЫЕ ВЕЩИ. Вопрос бара —
        # «выброс ли победитель СРЕДИ ПОНЯТИЙ»; когда у понятия много ям, они все отвечают близко,
        # и популяция ям сжимается в плотное облако: MAD падает, планка уходит вверх, и орган
        # замолкает тем чаще, чем лучше выучен. Мерено на этой самой правке: молчание 90% при
        # 100% верных среди ответивших — то есть бит был, а сказать его орган не мог.
        # ⇒ у каждого понятия спрашивается ЕГО ЛУЧШАЯ яма, и бар строится по этим числам.
        keys = list(self._bc._nodes)
        sims = np.array([float(np.cos(settled - self._bc._nodes[k]).mean()) for k in keys], dtype=float)
        best_by: dict = {}
        for k, sc in zip(keys, sims):
            w = _word_of(k)
            if sc > best_by.get(w, -9.0):
                best_by[w] = float(sc)
        win = max(best_by, key=best_by.get)
        top = float(best_by[win])
        if len(best_by) == 1:
            return (win, top) if top > self._LONE_BAR else (None, top)
        rest = np.array([v for w, v in best_by.items() if w != win], dtype=float)
        # robust (median + k·MAD), not mean + k·σ: with few, densely-clustered concepts the mean+2σ bar
        # inflates past 1.0 > max(cos) → NOTHING is ever recognised (every object stays «объект #N», and
        # learning красный=урон by view silently never fires). Median/MAD isn't dragged by the cluster, so
        # a genuine winner still clears the bar — the outlier-among-concepts criterion, made reachable.
        bar = adaptive_resonance_threshold(rest, hard_floor=0.0, robust=True, sigma_k=2.5)
        return (win, top) if top >= bar else (None, top)

    def prediction_error(self, feature, word: str) -> float:
        """How far this view settles from the concept's attractor ∈ [0,2] — «узнавание = denoise»
        error. 0 = perfectly predicted, 2 = opposite. Unknown word → 2."""
        w = str(word or "").strip()
        node = self._bc._nodes.get(w)
        settled = self._settle(feature)
        if node is None or settled is None:
            return 2.0
        return float(1.0 - np.cos(settled - node).mean())

    def next_after(self, word: str) -> "tuple[str | None, float]":
        """What usually follows `word` — the strongest Hebbian succession COUNT (argmax over `_edges`),
        weighted by how consistently it followed (count / total). Graph-free: NO wave-settle pass, which
        drifts to a neighbour among similar attractors (the route lap found the counts exact instead —
        this unifies views onto the same read). Lets the eye ask «что я жду увидеть дальше» and flag an
        unexpected transition as surprise. (word|None, conf)."""
        a = str(word or "").strip()
        outs = {b: w for (p, b), w in self._edges.items() if p == a}
        if not outs:
            return None, 0.0
        total = sum(outs.values())
        nxt = max(outs, key=outs.get)
        return nxt, float(outs[nxt]) / total if total else 0.0

    def concepts(self) -> dict[str, int]:
        """Grounded concepts → times reinforced (confidence)."""
        return dict(self._n)

    # ── persistence (what was LEARNED must outlive the process) ──────────────────────
    # This organ is not «vision»: letters, object shapes and now heard WORDS are all concepts in it.
    # So one serializer covers every one of them — and the alternative was three. Only the prototypes,
    # their exposure counts and the succession COUNTS (`_edges`, the graph-free Hebbian prior) are
    # stored: the wave field is REBUILT from the prototypes on load (`_replant`), exactly as it is
    # rebuilt after every act of learning. Nothing that can be re-derived is persisted.
    def to_dict(self) -> dict:
        return {
            "n_units": int(self._n_units),
            "seed": int(self._seed),
            "views": {w: [[round(float(x), 5) for x in v] for v in vs]
                      for w, vs in self._views.items()},
            "n": {w: int(c) for w, c in self._n.items()},
            "edges": [[a, b, float(wt)] for (a, b), wt in self._edges.items()],
            # ⊙ Хранится ОТВЕТ, а не свидетельство: держанные виды — вдвое больше прототипов на
            # диске ради числа, которое орган пере-решит, как только увидит вещь снова.
            "separate": bool(self._separate),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "VisionConcepts":
        obj = cls(n_units=int(d.get("n_units", 256)), seed=int(d.get("seed", 11)))
        obj._views = {w: [np.asarray(v, dtype=float) for v in vs]
                      for w, vs in (d.get("views") or {}).items()}
        obj._n = {w: int(c) for w, c in (d.get("n") or {}).items()}
        obj._edges = {(a, b): float(wt) for a, b, wt in (d.get("edges") or [])}
        obj._replant(separate=d.get("separate"))   # the field is grown back from the prototypes,
        #                                            not stored; the separator's ANSWER is
        return obj
