"""Поле мысли — общее ядро дома: узлы (слово, имя, вещь, место, чанк) волнами и их связи, на устройстве.

Состояние — тензоры одной длины (вместилище растёт вдвое): волна узла `Z` (n единичных фазоров), область узла, удержание окна,
усталость, заряд, миг входа в окно, веса рёбер «что за чем» `E`, со-удержания `A`, разворота `C` (чанк и имя → члены; у чанка —
номер члена в предложении, у имени — сколько раз форма в него легла), глубина долговременного бассейна, сумма форм имени. Каждый
факт — в одном носителе: поле «что за чем» не хранится, а выводится из волн и весов, W = Σ E_ab z_b z̄_aᵀ / n.
МИГ МЫСЛИ — одна неветвящаяся функция над этими тензорами (`_moment_body`), записанная графом устройства (`adapters.device`):
шаг от курсора, перенос энергии, усталость, остывание окна. События мира — речь, вид вещи, место, точка предложения, имя, ночь —
пишут в те же буферы между мигами. Адрес узла — ключ органа (`слово:#k`, `вещь:t3`, `место:p7`, `chunk:#k`, `имя:#k`); текст —
метка рта (`label`), тождества не решает.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from core.phase_memory import _ADAPTIVE_MIN_SAMPLES, adaptive_resonance_threshold
from core.primitives import downscaled
from core.suppression_posterior import HALF_SATURATED
from utils.swallow import swallowed

TWO_PI = 2 * np.pi
#: УСТАЛОСТЬ ПРОЙДЕННОГО — что остаётся от неё за миг (`Runtime.MOMENT_S`); присутствие за миг прибавляет единицу. Один закон
#:   на узлы мысли и на акты тела (`process.wheel.Wheel`: ожидание)
FATIGUE_KEEP = 0.99
#: держимое ниже этого окно забывает — и мысль от него не идёт
HOLD_FLOOR = 0.2

# Чанк, сложившийся снова, углубляет свой бассейн; ночь спускает непрожитое (`rem_downscale`) — единственный предел
# вместилища есть употребление.
_DURABLE_CHUNK_DEEPEN = 0.5      # узнан снова → глубина += (LTP)
_DURABLE_CHUNK_INIT = 1.0        # глубина свежего чанка
_DURABLE_REM_FACTOR = 0.7        # ночное ослабление (Tononi SHY), мягкое: углублённое днём переживает ночь
_DURABLE_REM_FLOOR = 0.6         # ниже после ослабления — атрофия (разовый день тонет, прожитое дважды держится)
_DURABLE_ACCEPT_MEMORY = 12      # сколько принятых невязок помнит бассейн; его ширина — их среднее − σ
_DURABLE_OUTLIER_K = 5.0         # строго: ошибочное слияние двух памятей не исправить, ошибочное разделение — можно
_GATE_BLOCK = 256                # контрольных слов на одну стопку у ворот имени (память, не физика)

#: области поля — по префиксу ключа органа; прочее — своя область
_AREAS = ("слово:", "имя:", "вещь:", "место:", "chunk:")
WORD, NAME, THING, PLACE, CHUNK, OTHER = range(6)


def _torch():
    """(torch, устройство): поле мысли живёт там же, где широкие матмулы глаза, — на видеокарте, если она есть."""
    import torch
    from core.primitives import _wide_device
    return torch, (_wide_device() or torch.device("cpu"))


class BeliefCore:
    def __init__(self, n_units: int = 256, gain: float = 0.1, seed: int = 42):
        self.n = int(n_units)
        self.gain = float(gain)
        self._seed = int(seed)
        from core.primitives import Projector
        self._projector = Projector(self.n, self._seed)            # вход → N фаз (одна проекция на дом, по сиду)
        self._row: dict[str, int] = {}                             # адрес → строка
        self._key_at: list = []                                    # строка → адрес (None — свободна)
        self._free: list = []
        self._labels: dict[str, str] = {}                          # голос рта: что сказано об узле
        self._n_words = 0                                          # дорожек, проложенных волнами слов
        self._n_names = 0
        self._n_chunks = 0
        self._accepted: dict[str, list] = {}                       # долговременный чанк → принятые невязки (его ширина)
        self._chunk_names: dict[str, str] = {}                     # долговременный чанк → имя (S2 предлагает, `name_gate` пускает)
        self._chunk_name_ph: dict[str, np.ndarray] = {}            # …и фазы имени (ярус выше сверяет имена с именами)
        self._last_chunk: "str | None" = None                     # чанк последнего предложения — конец цепи «что за чем»
        self._clock = 0.0                                          # счёт входов в окно — порядок, в каком держимое вошло
        self._closure_stale = True
        self._io = None                                            # запись мига (граф устройства)
        self.Z = None                                              # тензоры поля рождаются вместилищем (`_alloc_tensors`)
        self._alloc_tensors(64)

    # ── вместилище ────────────────────────────────────────────────────────────
    def _alloc_tensors(self, cap: int) -> None:
        torch, dev = _torch()
        old = self.Z
        k = 0 if old is None else old.shape[0]
        n = self.n
        new = {"Z": torch.zeros((cap, n), dtype=torch.complex64, device=dev),
               "lex": torch.zeros((cap, n), dtype=torch.complex64, device=dev),
               "area": torch.full((cap,), OTHER, dtype=torch.int64, device=dev),
               "live": torch.zeros(cap, dtype=torch.bool, device=dev)}
        for name in ("hold", "fat", "charge", "entered", "depth", "width"):
            new[name] = torch.zeros(cap, dtype=torch.float32, device=dev)
        for name in ("E", "A", "C", "Cstar"):
            new[name] = torch.zeros((cap, cap), dtype=torch.float32, device=dev)
        if old is not None:
            for name, t in new.items():
                src = getattr(self, name)
                if t.dim() == 2 and name in ("E", "A", "C", "Cstar"):
                    t[:k, :k] = src
                else:
                    t[:k] = src
        for name, t in new.items():
            setattr(self, name, t)
        self._io = None                                            # буферы сменились — запись мига заново

    def _alloc(self, key: str, phases) -> int:
        """Новый узел — строка вместилища с волной `phases`: свободная или следующая (вместилище растёт вдвое)."""
        if self._free:
            r = self._free.pop()
        else:
            r = len(self._key_at)
            if r >= self.Z.shape[0]:
                self._alloc_tensors(2 * self.Z.shape[0])
            self._key_at.append(None)
        self._key_at[r] = key
        self._row[key] = r
        i = key.find(":")
        prefix = key[: i + 1] if i >= 0 else ""
        self.area[r] = _AREAS.index(prefix) if prefix in _AREAS else OTHER
        self.live[r] = True
        self._set_wave(r, phases)
        return r

    def _release(self, rows) -> None:
        """Узлы уходят из поля: строки чистятся и свободны, голос уходит с волной."""
        rows = [int(r) for r in rows]
        if not rows:
            return
        torch, dev = _torch()
        ix = torch.as_tensor(rows, device=dev)
        for name in ("Z", "lex"):
            getattr(self, name)[ix] = 0
        for name in ("hold", "fat", "charge", "entered", "depth", "width"):
            getattr(self, name)[ix] = 0
        for name in ("E", "A", "C", "Cstar"):
            m = getattr(self, name)
            m[ix] = 0
            m[:, ix] = 0
        self.live[ix] = False
        self.area[ix] = OTHER
        for r in rows:
            key = self._key_at[r]
            self._key_at[r] = None
            self._free.append(r)
            if key is not None:
                self._row.pop(key, None)
                self._labels.pop(key, None)
                self._accepted.pop(key, None)
                self._chunk_names.pop(key, None)
                self._chunk_name_ph.pop(key, None)
        self._closure_stale = True

    def _set_wave(self, r: int, phases) -> None:
        torch, dev = _torch()
        xi = np.asarray(phases, dtype=float)[: self.n] % TWO_PI
        self.Z[r] = torch.as_tensor(np.exp(1j * xi), dtype=torch.complex64, device=dev)

    def _z(self, phases):
        """Фазы → волна на устройстве (единичные фазоры)."""
        torch, dev = _torch()
        xi = np.asarray(phases, dtype=float)[: self.n] % TWO_PI
        return torch.as_tensor(np.exp(1j * xi), dtype=torch.complex64, device=dev)

    def _project(self, embedding) -> np.ndarray:
        """Вход → N фаз — проектор дома (`core.primitives.Projector`, по сиду ядра; переживает рестарт без сохранения)."""
        return self._projector.project(embedding)

    @property
    def n_nodes(self) -> int:
        return len(self._row)

    def phases(self, key) -> "np.ndarray | None":
        """Волна узла фазами — или None, узла нет."""
        r = self._row.get(str(key))
        if r is None:
            return None
        return np.angle(self.Z[r].cpu().numpy()).astype(float) % TWO_PI

    def _anchored(self):
        """Узел стоит в поле сам, не окном: у него есть связь (ребро, со-удержание), он — долговременный бассейн или член
        долговременного разворота."""
        held_by = (self.C * (self.depth > 0)[:, None]).sum(0) > 0
        return ((self.E.sum(0) + self.E.sum(1) + self.A.sum(1)) > 0) | (self.depth > 0) | held_by

    def standing(self, key) -> "np.ndarray | None":
        """Стоячая волна узла — если он стоит в поле сам (`_anchored`); узел, которого держит только окно, — None."""
        r = self._row.get(str(key))
        if r is None or not bool(self._anchored()[r]):
            return None
        return self.phases(key)

    def _sweep(self) -> None:
        """Отпущенное окном и ничем не стоящее уходит из поля."""
        gone = (self.live & (self.hold <= 0) & ~self._anchored()).nonzero().flatten().tolist()
        self._release(gone)

    def _closure(self):
        """Разворот на любой глубине: Cstar[c, m] — `m` стоит под `c` через чанки и имена (пересчёт, когда состав сменился)."""
        if self._closure_stale:
            M = (self.C > 0).float()
            S = M.clone()
            for _ in range(8):                                     # глубина разворота — этажи, их немного
                nxt = ((S + S @ M) > 0).float()
                if bool((nxt == S).all()):
                    break
                S = nxt
            self.Cstar.copy_(S)
            self._closure_stale = False
        return self.Cstar

    # ── слово — волна: резонанс или новая дорожка ─────────────────────────────────────
    def _same_wave(self) -> float:
        """Та же волна — перекрытие, отличимое от полного лишь шумом поля: средний cos двух несвязанных узоров на n
        осцилляторах разбросан на 1/√(2n); ближе к единице, чем этот разброс, — одна волна."""
        return 1.0 - 1.0 / np.sqrt(2.0 * self.n)

    def _overlaps(self, z):
        """Средний cos волны `z` со всеми узлами поля."""
        return (self.Z.conj() @ z).real / self.n

    def _nearest_row(self, z, mask):
        o = self._overlaps(z)
        o = o.masked_fill(~(mask & self.live), float("-inf"))
        j = int(o.argmax())
        v = float(o[j])
        return (j, v) if np.isfinite(v) else (-1, -1.0)

    def word_at(self, phases) -> "str | None":
        """Чьей волной звучит это слово — чтение, ничего не прокладывающее: член поля слов, с которым волна совпадает до шума
        поля (`_same_wave`); иначе None."""
        if not self._row:
            return None
        j, o = self._nearest_row(self._z(phases), self.area == WORD)
        return self._key_at[j] if j >= 0 and o >= self._same_wave() else None

    def hear(self, phases, label: "str | None" = None) -> str:
        """Слово-волна входит в поле слов: та же волна, что уже лежит, — тот же узел (резонанс); иначе волна прокладывает новую
        дорожку `слово:#k` и стоит в поле сразу (второе такое же слово того же предложения её найдёт). Метка — что сказал рот,
        тождества не решает. → ключ-адрес."""
        k = self.word_at(phases)
        if k is None:
            k = f"слово:#{self._n_words}"
            self._n_words += 1
            self._alloc(k, phases)
        if label:
            self._labels[k] = str(label)
        return k

    def label(self, key) -> "str | None":
        """Чем узел зовёт рот: слово — тем, что о нём сказано; имя — своей самой частой формой; чанк — именем, если заработал;
        место и вещь слов не имеют (None). Тождества метка не решает — это голос."""
        k = str(key)
        if k.startswith("имя:"):
            r = self._row.get(k)
            if r is None:
                return None
            w = self.C[r]
            return self._labels.get(self._key_at[int(w.argmax())]) if bool((w > 0).any()) else None
        if k.startswith("chunk:"):
            return self._chunk_names.get(k)
        return self._labels.get(k)

    # ── имя — лексема: формы, собранные миром ──────────────────────────────────────────
    def lexeme_read(self, phases, sigma_k: float) -> tuple:
        """Какому имени принадлежит волна — чтение С АМПЛИТУДОЙ: перекрытие с суммой форм каждого имени, взвешенное её
        амплитудой (где формы согласны — основа — там и вес; где расходятся — окончание — веса нет): Re(S̄·z) / Σ|S|. Имя — если
        оно выступает из перекрытий прочих имён на `sigma_k` (бар дома: медиана ⊕ MAD); имён меньше нормы распределения —
        честное «не знаю». → (имя | None, перекрытие)."""
        rows = (self.live & (self.area == NAME)).nonzero().flatten()
        if rows.numel() < 1 + _ADAPTIVE_MIN_SAMPLES:
            return None, 0.0
        S = self.lex[rows]
        sc = ((S.conj() @ self._z(phases)).real / S.abs().sum(1).clamp_min(1e-12)).cpu().numpy()
        j = int(np.argmax(sc))
        bar = adaptive_resonance_threshold(np.delete(sc, j), sigma_k=float(sigma_k), robust=True)
        key = self._key_at[int(rows[j])]
        return (key, float(sc[j])) if sc[j] > bar else (None, float(sc[j]))

    def lexeme_learn(self, lex, member: str, phases, weight: float = 1.0) -> str:
        """Мир кладёт форму в имя: волна формы прибавляется к сумме имени (весом удержания вещи), форма становится членом его
        разворота и стоит в поле долговременно; `lex` None — имя рождается. Имя — долговременный бассейн (ночь спускает непрожитое
        тем же законом, что чанки); его волна — угол суммы, и рёбра, выведенные из волн, идут за ней сами. → ключ имени."""
        r = self._row.get(str(lex)) if lex is not None else None
        if r is None or not str(lex).startswith("имя:"):
            lex = f"имя:#{self._n_names}"
            self._n_names += 1
            r = self._alloc(lex, phases)
            self.depth[r] = _DURABLE_CHUNK_INIT - _DURABLE_CHUNK_DEEPEN
        m = self._row.get(str(member))
        if m is None:
            m = self._alloc(str(member), phases)
        self.lex[r] += float(weight) * self._z(phases)
        self.C[r, m] += float(weight)
        self.depth[r] += _DURABLE_CHUNK_DEEPEN
        self.Z[r] = self.lex[r] / self.lex[r].abs().clamp_min(1e-12)
        self._closure_stale = True
        return str(lex)

    def lexeme_of(self, key) -> "str | None":
        """Имя, в разворот которого форма уже легла (собрал мир), — то, где она весит больше; None — форма ничьей не стала."""
        r = self._row.get(str(key))
        if r is None:
            return None
        w = self.C[:, r] * (self.area == NAME)
        return self._key_at[int(w.argmax())] if bool((w > 0).any()) else None

    # ── посадка ───────────────────────────────────────────────────────────────
    def _ensure(self, key: str, phases) -> int:
        """Узел для связи: есть — как есть (его волна не переписывается связью), нет — встаёт с этой волной."""
        r = self._row.get(key)
        return r if r is not None else self._alloc(key, phases)

    def plant_edge(self, from_phases, to_phases, weight: float = 1.0, durable: "tuple[str, str] | None" = None) -> None:
        """Ребро from→to («что за чем») — долговременное, по ключам `durable=(from, to)`: повтор пары углубляет его, ночь
        спускает. Поле «что за чем» из него выводится (W = Σ E z_b z̄_aᵀ / n). Без `durable` ничего не пишется."""
        if durable is None:
            return
        a = self._ensure(str(durable[0]), from_phases)
        b = self._ensure(str(durable[1]), to_phases)
        self.E[a, b] += float(weight)

    def plant_assoc(self, a_phases, b_phases, weight: float = 1.0, durable: "tuple[str, str] | None" = None) -> None:
        """Со-удержание a↔b — звезда слова: слова одного предложения знают друг друга весами пар; `clustering` выдаёт хаб по
        топологии. Долговременно: повтор углубляет, ночь спускает тем же законом, что рёбра. Без `durable` ничего не пишется."""
        if durable is None:
            return
        a = self._ensure(str(durable[0]), a_phases)
        b = self._ensure(str(durable[1]), b_phases)
        self.A[a, b] += float(weight)
        self.A[b, a] += float(weight)

    def clustering(self, key, among=None) -> float:
        """Доля связанных пар среди соседей узла по со-удержанию (в `among`, если дано); 1 при менее чем двух.
        Служебное слово стоит в каждом предложении, и его соседи друг с другом не встречаются (низкая); содержательное
        живёт в своей звезде (высокая) — хаб выдаёт себя топологией, без списка стоп-слов."""
        r = self._row.get(str(key))
        if r is None:
            return 1.0
        nb = self.A[r] > 0
        if among is not None:
            sel = self._mask_keys(among)
            nb = nb & sel
        n = int(nb.sum())
        if n < 2:
            return 1.0
        idx = nb.nonzero().flatten()
        sub = (self.A[idx][:, idx] > 0).float()
        linked = int(sub.sum()) // 2
        return linked / (n * (n - 1) // 2)

    def _mask_keys(self, keys):
        torch, dev = _torch()
        m = torch.zeros(self.Z.shape[0], dtype=torch.bool, device=dev)
        rows = [self._row[str(k)] for k in keys if str(k) in self._row]
        if rows:
            m[torch.as_tensor(rows, device=dev)] = True
        return m

    def _mask(self, kind=None, not_kind=None, keys=None):
        m = self.live.clone()
        if kind is not None:
            m &= self.area == _AREAS.index(kind)
        if not_kind is not None:
            m &= self.area != _AREAS.index(not_kind)
        if keys is not None:
            m &= self._mask_keys(keys)
        return m

    # ── чтение «что за чем» ────────────────────────────────────────────────────
    def _awake(self):
        """Бодрость узла ∈ [HALF_SATURATED, 1] — подавление повтора: самый уставший тянет вполовину, нетронутый целиком."""
        f = self.fat
        return HALF_SATURATED + (1.0 - HALF_SATURATED) * (1.0 - f / (f.max() + 1e-12))

    def _carry(self, z, backward: bool):
        """Один шаг волны по полю «что за чем», выведенному из волн и весов: W z = Σ E_ab z_b (z̄_a·z) / n (назад — Wᴴ)."""
        c = self.Z.conj() @ z
        Et = self.E if backward else self.E.T
        u = Et @ c.real + 1j * (Et @ c.imag)
        return (self.Z.T @ u.to(self.Z.dtype)) / self.n

    def _spec(self, r, backward: bool, own: bool):
        """Ребро несёт информацию, а не вес: вперёд — доля входящего веса узла, пришедшая из `r`; назад — доля исходящего,
        ведущая в `r`. Хаб делится на свою звезду. Узел без ребра от `r` — 0: «что за чем» есть свойство рёбер, не созвучия
        кодов. `own` — доля собственного веса `r`: так читается ИМЯ, P(имя | вещь), — у мысли хаб делится, у имени нет."""
        num = self.E[:, r] if backward else self.E[r]
        if own:
            den = num.sum().expand_as(num)
        else:
            den = self.E.sum(1) if backward else self.E.sum(0)
        return (num / den.clamp_min(1e-12)) * (den > 0)

    def step_from(self, x_from, start: "str | None", kind: "str | None" = None, not_kind: "str | None" = None,
                  keys=None, backward: bool = False, adapt: bool = False, own: bool = False) -> tuple:
        """Один направленный шаг по полю «что за чем» от узора `x_from` и чтение среди популяции — рода `kind`, не рода
        `not_kind`, среди `keys`: единственное чтение «что за чем» в доме (слово → слово, чанк → чанк, причина и следствие,
        место → место, вещь ↔ имя). Проекция × бодрость × специфичность ребра; сам `start` и чанк без ребра порядка — не
        преемники. `adapt` — победитель устаёт; `own` — специфичность долей собственного веса `start`. → (ключ | None, проекция)."""
        r = self._row.get(str(start)) if start is not None else None
        if not self._row or r is None:
            return None, 0.0
        v = self._carry(self._z(x_from), backward)
        o = self._overlaps(v) * self._awake() * self._spec(r, backward, own)
        m = self._mask(kind, not_kind, keys)
        m &= ~((self.area == CHUNK) & ((self.E.sum(0) + self.E.sum(1)) <= 0))
        m[r] = False
        o = o.masked_fill(~m, float("-inf"))
        i = int(o.argmax())
        val = float(o[i])
        if not np.isfinite(val) or val <= 0.0:                    # ни одно ребро не несёт ничего — шага нет
            return None, 0.0
        if adapt:
            self.fat.mul_(FATIGUE_KEEP)
            self.fat[i] += 1.0
        return self._key_at[i], val

    def _predicted_next(self, from_phases, backward: bool = False) -> tuple:
        """Следующий узел (вперёд — следствие, назад — причина): где вход (плотное чтение), затем шаг по полю. Читается только
        направленная часть — фазовый двойник без ребра причинный ответ не перехватит. → (фазы, ключ, проекция): фазы
        прочитанного узла или сырая проекция с ключом None и нулём — пробел."""
        z = self._z(from_phases)
        j, _ = self._nearest_row(z, self.live)
        start = self._key_at[j] if j >= 0 else None
        pred = np.angle(self._carry(z, backward).cpu().numpy()).astype(float) % TWO_PI
        k, ov = self.step_from(from_phases, start, not_kind="chunk:", backward=backward)
        if k is None:
            return pred, None, 0.0
        return self.phases(k), k, ov

    def next_of(self, key, backward: bool = False, adapt: bool = True) -> tuple:
        """Что обычно следует за известным узлом (`backward` — что ему предшествует): шаг от его волны среди своей популяции —
        слово среди слов, чанк среди чанков. `adapt` — шаг утомляет победителя; чтение — нет. → (ключ | None, проекция)."""
        xi = self.phases(key)
        if xi is None:
            return None, 0.0
        if str(key).startswith("chunk:"):
            return self.step_from(xi, str(key), kind="chunk:", backward=backward, adapt=adapt)
        return self.step_from(xi, str(key), not_kind="chunk:", backward=backward, adapt=adapt)

    def causal_completion(self, phases, bar: float = 0.5) -> dict:
        """Причина (назад по рёбрам) и следствие (вперёд) высказывания → {'here', 'cause': (ключ, перекрытие) | None,
        'effect': … | None, 'cause_ov', 'effect_ov'}. Пустая сторона — зерно вопроса: нет причины → «почему?», нет
        следствия → «к чему?». `bar` постоянный: одно перекрытие против одного достигнутого аттрактора."""
        j, _ = self._nearest_row(self._z(phases), self.live) if self._row else (-1, -1.0)
        here = self._key_at[j] if j >= 0 else None
        _f, fwd_key, fwd_ov = self._predicted_next(phases, backward=False)
        _b, bwd_key, bwd_ov = self._predicted_next(phases, backward=True)
        effect = (fwd_key, fwd_ov) if (fwd_key != here and fwd_ov > bar) else None
        cause = (bwd_key, bwd_ov) if (bwd_key != here and bwd_ov > bar) else None
        return {"here": here, "cause": cause, "effect": effect, "cause_ov": float(bwd_ov), "effect_ov": float(fwd_ov)}

    def surprise(self, from_phases, actual_to_phases) -> float:
        """Причинная ошибка ∈ [0, 1]: предсказанное от `from_phases` против того, что последовало."""
        predicted, _, _ = self._predicted_next(from_phases)
        actual = np.asarray(actual_to_phases, dtype=float) % TWO_PI
        return float((1.0 - np.cos(actual - predicted).mean()) / 2.0)

    def superpose(self, keys, weights=None):
        """Суперпозиция Σ wₖ·e^{iξₖ} → (фазы, амплитуда); амплитуда ≈ 0, где узлы гасят друг друга. Неизвестные ключи
        пропускаются."""
        keys = list(keys)
        weights = [1.0] * len(keys) if weights is None else list(weights)
        rows = [(self._row[str(k)], float(w)) for k, w in zip(keys, weights) if str(k) in self._row]
        composite = np.zeros(self.n, dtype=complex)
        for r, w in rows:
            composite += w * self.Z[r].cpu().numpy()
        return np.angle(composite) % TWO_PI, np.abs(composite)

    # ── окно ──────────────────────────────────────────────────────────────────
    def held_keys(self) -> list:
        """Держимое окна по убыванию удержания («что держится в уме»)."""
        h = self.hold.cpu().numpy()
        rows = np.flatnonzero(h > 0)
        return [self._key_at[r] for r in rows[np.argsort(-h[rows], kind="stable")]]

    def window(self) -> list:
        """Держимое окна в порядке входа: [(ключ, удержание)] — от давно вошедшего к последнему."""
        h = self.hold.cpu().numpy()
        e = self.entered.cpu().numpy()
        rows = np.flatnonzero(h > 0)
        return [(self._key_at[r], float(h[r])) for r in rows[np.argsort(e[rows], kind="stable")]]

    def _hold_row(self, r: int, w: float) -> None:
        """Удержание строки — до `w`, если меньше; вошедшее заново получает свой миг входа."""
        if float(self.hold[r]) <= 0.0:
            self._clock += 1.0
            self.entered[r] = self._clock
        self.hold[r] = max(float(self.hold[r]), float(w))

    def touch(self, key: str) -> bool:
        """Восприятие держит узел в окне: удержание — до полного, без пересадки, углубления и заряда (продолжение того же
        перцепта, не вход). False — узла в окне нет: нужен вход (`accrete_window`)."""
        r = self._row.get(str(key))
        if r is None or float(self.hold[r]) <= 0.0:
            return False
        self.hold[r] = 1.0
        return True

    def accrete_window(self, items, fray: float = 1.0, decay: float = 0.85, drop: float = HOLD_FLOOR,
                       capacity: int = 7, chunk_min: int = 3, charge: float = 0.0) -> None:
        """Рабочая память копит портрет, а не сбрасывается на вход. `items` — (ключ, фазы[, удержание]): вход освежает
        удержание до полного, шаг мысли несёт энергию, с которой пришёл; волна узла — та, с которой он вошёл. Новое вытесняет
        держимое — × decay^(fray · доля нового во входе): связное продолжение почти не осыпает, скачок темы — быстро. Ниже
        `drop` — забыто. Состарившийся связный избыток сверх `capacity` сворачивается в чанк — широта держится абстракцией, а
        не отбрасыванием. `charge` — значимость момента (событие мира): заряжает весь портрет в меру удержания."""
        if not items:
            return
        rows = []
        for it in items:
            key = str(it[0])
            r = self._row.get(key)
            rows.append(r if r is not None else self._alloc(key, it[1]))
        new = sum(1 for r in rows if float(self.hold[r]) <= 0.0)
        f = max(0.0, float(fray)) * new / len(items)
        if f > 0.0:
            self.hold.mul_(float(decay) ** f)
        for it, r in zip(items, rows):
            self._set_wave(r, it[1])
            self._hold_row(r, float(it[2]) if len(it) > 2 else 1.0)   # энергия переносится по ребру, не создаётся им
        self.hold.masked_fill_((self.hold > 0) & (self.hold < float(drop)), 0.0)
        if float(charge) > 0.0:
            self.charge.add_(float(charge) * self.hold)
        self._chunk_aged(capacity, chunk_min)
        self._sweep()

    def _held(self) -> dict:
        """Держимое окна: {ключ: удержание}."""
        h = self.hold.cpu().numpy()
        return {self._key_at[r]: float(h[r]) for r in np.flatnonzero(h > 0)}

    def _drop(self, key: str) -> None:
        r = self._row.get(str(key))
        if r is not None:
            self.hold[r] = 0.0

    # ── чанки: абстракция — суперпозиция членов, читается разворотом к ним ──
    def chunk_members(self, key) -> list:
        """Ключи, свёрнутые в чанк или имя, — один уровень разворота, в порядке предложения; пусто для конкретного."""
        r = self._row.get(str(key))
        if r is None:
            return []
        w = self.C[r].cpu().numpy()
        rows = np.flatnonzero(w > 0)
        return [self._key_at[i] for i in rows[np.argsort(w[rows], kind="stable")]]

    def concrete_members(self, key, _seen=None) -> set:
        """Конкретные ключи под чанком (рекурсивно; конкретный отдаёт себя) — чтобы уже свёрнутое не сворачивать снова."""
        _seen = set() if _seen is None else _seen
        k = str(key)
        if k in _seen:
            return set()
        _seen.add(k)
        members = self.chunk_members(k) if k.startswith(("chunk:", "имя:")) else []
        if not members:
            return {k}
        out: set = set()
        for m in members:
            out |= self.concrete_members(m, _seen)
        return out

    def _chunk_aged(self, capacity: int, chunk_min: int) -> None:
        """Состарившийся избыток окна (сверх `capacity` по удержанию) сворачивается в чанк-суперпозицию; чанк сам может войти в
        следующий — абстракция над абстракцией. Отбор — само со-удержание: что пережило остывание вместе, то и есть со-активный
        набор."""
        if chunk_min <= 0:
            return                                               # окно без абстракции: держится и осыпается, не сворачивается
        assoc = bool((self.A > 0).any())
        for _ in range(self.n):
            held = self._held()
            concretes = sorted(((w, k) for k, w in held.items()), reverse=True)
            if len(concretes) <= capacity:
                return
            aged = [k for _, k in concretes[capacity:]]
            if len(aged) < chunk_min:
                return
            if len(aged) == 1 and str(aged[0]).startswith("chunk:"):
                return                                           # чанк из одного чанка ничего не абстрагирует
            if assoc:
                # у органа со-удержания хвост — слова последнего предложения и прежние чанки: чужой чанк входит в новую
                # абстракцию, только если его члены стоят рядом с новыми словами
                held_chunks = [k for k in held if str(k).startswith("chunk:")]
                aged_c = [k for k in aged if not str(k).startswith("chunk:")]
                covered_all: set = set()
                for ck in held_chunks:
                    mem = self.concrete_members(ck)
                    again = [k for k in aged_c if k in mem]
                    if again and len(again) >= 0.5 * len(mem):
                        # повтор держит чанк, а состарившиеся члены отпускаются без углубления: повтор узнаётся на точке
                        self.hold[self._row[ck]] = max(held[ck], max(held[k] for k in again))
                    covered_all |= set(again)
                if covered_all:
                    for k in sorted(covered_all):
                        self._drop(k)
                    continue
                fresh_c = [k for k in aged if not str(k).startswith("chunk:")]
                # хаб (служебное слово) стоит рядом со всем: связь считается только между не-хабами
                cl = {k: self.clustering(k) for k in fresh_c}
                bar = float(np.mean(list(cl.values()))) if cl else 1.0
                fresh_nh = [k for k in fresh_c if cl[k] >= bar]
                kept = []
                for k in aged:
                    if str(k).startswith("chunk:"):
                        members = [m for m in self.concrete_members(k) if self.clustering(m) >= bar]
                        if not any(self._assoc_between(m, c) for m in members for c in fresh_nh):
                            continue
                    kept.append(k)
                aged = kept
                if len(fresh_c) < chunk_min:
                    return
            # конкретное, уже покрытое чанком того же хвоста, избыточно — отпускается, а не заворачивается ещё раз
            covered: set = set()
            for k in aged:
                if str(k).startswith("chunk:"):
                    covered |= self.concrete_members(k)
            redundant = [k for k in aged if not str(k).startswith("chunk:") and k in covered]
            if redundant:
                for k in redundant:
                    self._drop(k)
                continue
            self._lay_chunk(aged, [self.phases(k) for k in aged])

    def _assoc_between(self, a, b) -> bool:
        ra, rb = self._row.get(str(a)), self._row.get(str(b))
        return ra is not None and rb is not None and float(self.A[ra, rb]) > 0.0

    def _lay_chunk(self, mkeys, phs) -> str:
        """Положить чанк — суперпозицию членов — в окно (члены уходят из удержания, чанк держит их весом сильнейшего). Тот же
        чанк — тождество набора: доля общих конкретных членов больше половины (Jaccard), никогда созвучие суперпозиций (у
        словаря коррелированные коды сливали всё); узнанный углубляется и держится сам, иначе ложится новый долговременный.
        → ключ чанка."""
        held = self._held()
        chunk_w = max(held.get(str(k), 0.0) for k in mkeys)
        mine: set = set()
        for k in mkeys:
            mine |= self.concrete_members(k)
        for k in mkeys:
            self._drop(k)
        best, best_res = None, 0.5
        for r in (self.live & (self.area == CHUNK) & (self.depth > 0)).nonzero().flatten().tolist():
            theirs = {m for m in self.chunk_members(self._key_at[r]) if not str(m).startswith("chunk:")}
            if not theirs or not mine:
                continue
            j = len(mine & theirs) / len(mine | theirs)
            if j > best_res:
                best, best_res = self._key_at[r], j
        if best is not None:
            # узнан → бассейн углубляется; волна и члены стабильны (иначе копится вложенность), ширина — среднее − σ принятых
            # невязок: хорошие слияния стягивают её, одиночный выброс не раскрывает навсегда
            r = self._row[best]
            self.depth[r] += _DURABLE_CHUNK_DEEPEN
            acc = self._accepted.setdefault(best, [])
            acc.append(best_res)
            del acc[:-_DURABLE_ACCEPT_MEMORY]
            a = np.asarray(acc, dtype=float)
            self.width[r] = float(a.mean() - a.std())
            self._hold_row(r, chunk_w)
            return best
        composite = np.sum([np.exp(1j * np.asarray(p, dtype=float)) for p in phs], axis=0)
        ck = f"chunk:#{self._n_chunks}"
        self._n_chunks += 1
        r = self._alloc(ck, np.angle(composite) % TWO_PI)
        cph = np.angle(composite)
        own = min(float(np.cos(cph - np.asarray(p, dtype=float)).mean()) for p in phs)
        for i, k in enumerate(mkeys):
            m = self._row.get(str(k))
            if m is None:
                m = self._alloc(str(k), phs[i])
            self.C[r, m] = float(i + 1)                           # номер члена — порядок разворота
        self.depth[r] = _DURABLE_CHUNK_INIT
        self.width[r] = own
        self._accepted[ck] = [own]
        self._hold_row(r, chunk_w)
        self._closure_stale = True
        return ck

    def close_sentence(self, items) -> "str | None":
        """Точка кладёт предложение чанком — суперпозицией его слов — тут же: слова остаются в окне, чанк держит их сверху.
        От чанка прошлого предложения к этому ложится «что за чем» тем же законом, что между словами — по нему мысль ходит
        между предложениями и читается тема разговора (`chunk_chain`). Одно слово чанком не бывает."""
        keys, phs = [], []
        for key, ph in items:
            key = str(key)
            if key in keys:
                continue
            keys.append(key)
            phs.append(np.asarray(ph, dtype=float) % TWO_PI)
        if len(keys) < 2:
            return None
        ck = self._lay_chunk(keys, phs)
        for key in keys:                                         # внутренность остаётся горячей
            self._hold_row(self._row[key], 1.0)
        prev = self._last_chunk
        if prev is not None and prev != ck and prev in self._row:
            self.E[self._row[prev], self._row[ck]] += 1.0
        self._last_chunk = ck
        return ck

    def chunk_chain(self, depth: int = 24) -> list:
        """Цепь предложений — от последнего чанка назад по «что за чем» среди чанков, в порядке разговора. Чтение, не ход:
        начинается со свежего поля и усталости после себя не оставляет, но внутри чтения пройденное устаёт — от повторённого
        чанка назад ведут два ребра, и обход достаёт обе ветви."""
        saved = self.fat.clone()
        self.fat.zero_()
        cur, out = self._last_chunk, []
        while cur is not None and cur in self._row and len(out) < int(depth):
            out.append(cur)
            cur, _ = self.next_of(cur, backward=True, adapt=True)
        self.fat.copy_(saved)
        seen: set = set()
        chain = []
        for c in reversed(out):
            if c not in seen:
                seen.add(c)
                chain.append(c)
        return chain

    def depth_of(self, key) -> float:
        """Глубина узла — сколько его проживали: вес долговременного бассейна (чанк, имя), 0 для прочих."""
        r = self._row.get(str(key))
        return 0.0 if r is None else float(self.depth[r])

    def chunk_name(self, key: str) -> "str | None":
        """Имя, заработанное долговременным чанком, или None: названный чанк входит в суперпозицию яруса выше одним словом."""
        return self._chunk_names.get(str(key))

    def unnamed_held_chunks(self) -> list:
        """Долговременные чанки, которые окно держит, а имени у них нет, — кого назвать."""
        held = set(self.held_keys())
        return [k for k in held if str(k).startswith("chunk:") and k not in self._chunk_names
                and float(self.depth[self._row[k]]) > 0.0]

    def name_gate(self, chunk_key: str, name_phases, sigma_k: float = 1.5, n_rand: int = 48) -> "tuple[bool, float, float]":
        """Волновые ворота имени, предложенного S2: имя принимается, если оно ложится на членов чанка выше, чем типичное
        знакомое слово (бар — среднее + kσ по контрольным узлам поля без членов этого чанка на любой глубине; случайные фазы —
        лишь на холодном старте). Резонанс — с членами, не с размытой суперпозицией. → (принято, резонанс, бар)."""
        members = self.chunk_members(chunk_key)
        if not members:
            return False, 0.0, 0.0
        # член представлен тем, что он есть в поле: названный подчанк — фазами имени, прочий — своей волной
        MP = np.stack([np.asarray(self._chunk_name_ph.get(str(m), self.phases(m)), dtype=float) for m in members])
        nph = np.asarray(name_phases, dtype=float)[: self.n] % TWO_PI

        def fit(ph):                                          # средний резонанс с членами; `ph` — (n,) или стопка (k, n)
            ph = np.asarray(ph, dtype=float)
            if ph.ndim == 1:
                return float(np.cos(ph - MP).mean(axis=-1).mean())
            return np.concatenate([np.cos(ph[s:s + _GATE_BLOCK, None, :] - MP).mean(axis=-1).mean(axis=-1)
                                   for s in range(0, len(ph), _GATE_BLOCK)])

        res = fit(nph)
        excluded = self.concrete_members(str(chunk_key)) | set(members)
        anchored = self._anchored().cpu().numpy()
        ctrl = [r for r, k in enumerate(self._key_at) if k is not None and anchored[r] and k not in excluded]
        if len(ctrl) >= 3:
            a = fit(np.angle(self.Z[ctrl].cpu().numpy()) % TWO_PI)
        else:
            a = fit(np.random.default_rng(self._seed).uniform(0, TWO_PI, (n_rand, self.n)))
        bar = float(a.mean() + sigma_k * a.std())
        return res > bar and res > 0.0, res, bar

    def name_chunk(self, key: str, name: str, name_phases, sigma_k: float = 1.0) -> bool:
        """Дать долговременному чанку имя, если оно проходит `name_gate`; имя — прочитанная метка, ключ чанка остаётся
        адресом членов. → принято ли."""
        fits, _res, _bar = self.name_gate(key, name_phases, sigma_k=sigma_k)
        r = self._row.get(str(key))
        if fits and r is not None and float(self.depth[r]) > 0.0:
            self._chunk_names[str(key)] = name
            self._chunk_name_ph[str(key)] = np.asarray(name_phases, dtype=float)[: self.n] % TWO_PI
        return fits

    # ── миг мысли — граф устройства ─────────────────────────────────────────────
    def _moment_body(self, io):
        """ОДИН МИГ МЫСЛИ без ветвлений: от курсора боя — шаг вбок по полю «что за чем» среди своей популяции (слово среди слов,
        чанк среди чанков), вниз — к свежему члену (чанк, имя) или вверх — в свежий контейнер (слово); между ярусами решает
        свежесть (проекция и перекрытие — разные единицы); в тупике поле напоминает, что лежит рядом с держимым (выброс над
        своим распределением, глубокое — первым). Шаг несёт энергию курсора, остывшую мигом и давлением сна; пройденный устаёт,
        всякая усталость отдыхает; окно остывает; ниже порога — забыто. «Шага нет» — множитель ноль, не ветка. → [строка шага
        или −1, энергия, забыто ли что-то]."""
        import torch
        args = io.args
        cur = args[0].long()
        open_ = args[1] > 0
        decay = args[2].float()
        pressure = args[3].float()
        cap = self.Z.shape[0]
        ar = io.ar
        valid = open_ & (cur >= 0)
        c = cur.clamp(min=0)
        at = lambda t, i: t.index_select(0, i.view(1)).squeeze(0)   # индекс на устройстве — без остановки хоста
        h = torch.where(valid, at(self.hold, c), torch.zeros_like(self.hold[0]))
        go = h >= HOLD_FLOOR
        awake = HALF_SATURATED + (1.0 - HALF_SATURATED) * (1.0 - self.fat / (self.fat.max() + 1e-12))
        z = at(self.Z, c)
        area_c = at(self.area, c)
        is_cont = (area_c == CHUNK) | (area_c == NAME)
        in_w, out_w = self.E.sum(0), self.E.sum(1)
        neg = torch.full((cap,), float("-inf"), device=self.Z.device)
        # вбок — по полю «что за чем», выведенному из волн и весов
        cz = self.Z.conj() @ z
        u = self.E.T @ cz.real + 1j * (self.E.T @ cz.imag)
        v = (self.Z.T @ u.to(self.Z.dtype)) / self.n
        proj = (self.Z.conj() @ v).real / self.n
        spec = torch.where(in_w > 0, at(self.E, c) / in_w.clamp_min(1e-12), torch.zeros_like(in_w))
        pop = torch.where(area_c == CHUNK, self.area == CHUNK, self.area != CHUNK)
        m_lat = self.live & pop & ~((self.area == CHUNK) & ((in_w + out_w) <= 0)) & (ar != c)
        s_lat = torch.where(m_lat, proj * awake * spec, neg)
        lat = s_lat.argmax()
        lat_ok = at(s_lat, lat) > 0
        # вниз — среди членов; вверх — среди контейнеров на любой глубине
        ov = (self.Z.conj() @ z).real / self.n * awake
        m_ver = self.live & torch.where(is_cont, at(self.C, c) > 0, at(self.Cstar.T, c) > 0)
        s_ver = torch.where(m_ver, ov, neg)
        ver = s_ver.argmax()
        ver_ok = at(s_ver, ver) > 0
        take_lat = lat_ok & (~ver_ok | (at(awake, lat) >= at(awake, ver)))
        take_ver = ~take_lat & ver_ok
        # в тупике — что лежит рядом с держимым (слова, имена, чанки)
        kinds = (self.area == WORD) | (self.area == NAME) | (self.area == CHUNK)
        held_k = self.live & (self.hold > 0) & kinds
        cue_sum = (self.Z * held_k[:, None]).sum(0)
        cue = cue_sum / cue_sum.abs().clamp_min(1e-12)
        o = (self.Z.conj() @ cue).real / self.n
        keep = self.live & ~held_k
        cnt = keep.sum()
        ok_v = torch.where(keep, o, torch.full_like(o, float("nan")))
        med = torch.nanmedian(ok_v)
        mad = torch.nanmedian((ok_v - med).abs())
        bar = torch.where(cnt >= _ADAPTIVE_MIN_SAMPLES, med + mad, torch.zeros_like(med))
        rank = torch.where(keep & (o >= bar), o * (1.0 + torch.log1p(self.depth)), neg)
        top_v, top_i = torch.topk(rank, 5)
        elig = torch.isfinite(top_v) & kinds[top_i]
        pick = torch.argmax(elig.float() * torch.arange(5, 0, -1, device=self.Z.device, dtype=torch.float32))
        rem = at(top_i, pick)
        rem_ok = elig.any() & held_k.any()
        minus = torch.full_like(cur, -1)
        nxt = torch.where(go & take_lat, lat, torch.where(go & take_ver, ver, torch.where(go & rem_ok, rem, minus)))
        stepped = nxt >= 0
        hit = (ar == nxt) & stepped
        # усталость: пройденный устаёт, всякая отдыхает
        self.fat.mul_(FATIGUE_KEEP).add_(hit.float())
        energy = torch.where(stepped, h * decay / (1.0 + pressure), torch.zeros_like(h))
        # окно остывает мигом; шаг входит в окно своей энергией
        self.hold.mul_(decay)
        fresh = hit & (self.hold <= 0)
        self.entered.copy_(torch.where(fresh, io.clock, self.entered))
        self.hold.copy_(torch.where(hit, torch.maximum(self.hold, energy), self.hold))
        dropped = (self.hold > 0) & (self.hold < HOLD_FLOOR)
        self.hold.masked_fill_(dropped, 0.0)
        return torch.stack([nxt.float(), energy.float(), dropped.any().float()])

    def moment(self, cursor: "str | None", open_: bool, decay: float, pressure: float) -> tuple:
        """Миг мысли — повтор записи (`adapters.device`): курсор и часы кладутся в буферы записи, запись повторяется, назад едет
        одна строка. Без видеокарты — тот же шаг прямо. → (шаг — ключ | None, энергия)."""
        torch, dev = _torch()
        self._closure()
        io = self._io
        if io is None:
            from adapters.device import capture
            cuda = dev.type == "cuda"
            io = SimpleNamespace(args=torch.zeros(4, dtype=torch.float64, device=dev),
                                 host=torch.zeros(4, dtype=torch.float64, pin_memory=cuda),
                                 clock=torch.zeros((), dtype=torch.float32, device=dev),
                                 ar=torch.arange(self.Z.shape[0], device=dev), out=None, graph=None,
                                 body=self._moment_body)
            capture(io, self._moment_body, (self.fat, self.hold, self.entered))
            self._io = io
        r = self._row.get(str(cursor)) if cursor is not None else None
        io.host.numpy()[:] = (-1 if r is None else r, 1.0 if open_ else 0.0, float(decay), float(pressure))
        io.args.copy_(io.host, non_blocking=True)
        self._clock += 1.0
        io.clock.fill_(self._clock)
        from adapters.device import replay
        got = replay(io).cpu().numpy()
        nxt = int(got[0])
        if got[2] > 0:
            self._sweep()
        return (self._key_at[nxt] if nxt >= 0 else None), float(got[1])

    # ── ночь ──────────────────────────────────────────────────────────────────
    def rem_downscale(self, factor: float = _DURABLE_REM_FACTOR, floor: float = _DURABLE_REM_FLOOR) -> list:
        """Ночь (Tononi SHY): каждый долговременный бассейн и каждая связь слабеют законом глубины (`downscaled`: глубокое
        распадается медленнее); заряженное у порога добирается (решает исход ровно у порога), ниже `floor` — атрофия. Узел без
        связи и не держимый уходит. → ушедшее."""
        import torch
        pruned: list = []
        fl = max(float(floor), 1e-9)
        d = self.depth.cpu().numpy().astype(float)
        q = self.charge.cpu().numpy().astype(float)
        for r in np.flatnonzero(d > 0):
            nd = float(downscaled(d[r], factor, floor))
            if q[r] > 0.0:
                nd += q[r] * fl * max(0.0, 1.0 - abs(nd - fl) / fl)   # добор пиком у порога, не «чем слабее, тем больше»
            d[r] = nd
            if nd < float(floor):
                key = self._key_at[r]
                d[r] = 0.0
                self.C[r] = 0
                self.lex[r] = 0
                self._chunk_names.pop(key, None)                 # ушедший чанк теряет имя
                self._chunk_name_ph.pop(key, None)
                pruned.append(key)
        self.depth.copy_(torch.as_tensor(d, dtype=torch.float32, device=self.depth.device))
        self.charge.mul_(float(factor))                           # заряд и сам тает за ночь
        for M, arrow in ((self.E, "→"), (self.A, "↔")):          # связи — тем же законом
            W = M.cpu().numpy().astype(float)
            ij = np.argwhere(W > 0)
            if arrow == "↔":
                ij = ij[ij[:, 0] < ij[:, 1]]
            for i, j in ij:
                w = float(downscaled(W[i, j], factor, floor))
                if w < float(floor):
                    w = 0.0
                    pruned.append(f"{self._key_at[i]}{arrow}{self._key_at[j]}")
                W[i, j] = w
                if arrow == "↔":
                    W[j, i] = w
            M.copy_(torch.as_tensor(W, dtype=torch.float32, device=M.device))
        self._closure_stale = True
        self._sweep()
        return pruned

    def forget(self, keys) -> None:
        """Узлы ушли из мира (умерла яма места): их рёбра уходят с ними, связанные только ими — тоже."""
        rows = [self._row[str(k)] for k in keys if str(k) in self._row]
        for r in rows:
            self.E[r] = 0
            self.E[:, r] = 0
        self._sweep()

    def mass(self) -> float:
        """Сумма всего, что ночь спускает: рёбра, звёзды, бассейны — доля ядра в давлении сна."""
        return float(self.E.sum() + 0.5 * self.A.sum() + self.depth.sum())

    # ── связка: сохраняется то, что стоит в поле само (`_anchored`); окно — нет ──
    def to_dict(self) -> dict:
        anchored = self._anchored().cpu().numpy()
        rows = [r for r, k in enumerate(self._key_at) if k is not None and anchored[r]]
        keep = set(rows)
        ph = np.angle(self.Z.cpu().numpy())
        E, A, C = (m.cpu().numpy() for m in (self.E, self.A, self.C))
        depth, width = self.depth.cpu().numpy(), self.width.cpu().numpy()
        lex = self.lex.cpu().numpy()
        key = self._key_at
        return {
            "n_units": self.n, "gain": self.gain, "seed": self._seed,
            "nodes": {key[r]: np.round(ph[r] % TWO_PI, 6).tolist() for r in rows},
            "edges": [[key[i], key[j], float(E[i, j])] for i, j in np.argwhere(E > 0) if i in keep and j in keep],
            "assoc": [[key[i], key[j], float(A[i, j])] for i, j in np.argwhere(A > 0) if i < j and i in keep and j in keep],
            "unfold": [[key[i], key[j], float(C[i, j])] for i, j in np.argwhere(C > 0) if i in keep and j in keep],
            "basins": {key[r]: [float(depth[r]), float(width[r]), list(self._accepted.get(key[r], []))]
                       for r in rows if depth[r] > 0},
            "names": {key[r]: [np.real(lex[r]).tolist(), np.imag(lex[r]).tolist()] for r in rows if key[r].startswith("имя:")},
            "labels": {k: v for k, v in self._labels.items() if k in self._row and self._row[k] in keep},
            "chunk_names": dict(self._chunk_names),
            "chunk_name_ph": {k: np.asarray(v).tolist() for k, v in self._chunk_name_ph.items()},
            "counters": [int(self._n_words), int(self._n_names), int(self._n_chunks)],
            "last_chunk": self._last_chunk if self._last_chunk in self._row else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BeliefCore":
        inst = cls(n_units=int(d["n_units"]), gain=float(d["gain"]), seed=int(d["seed"]))
        try:
            torch, dev = _torch()
            for k, ph in d["nodes"].items():
                inst._alloc(str(k), ph)
            for name, triples in (("E", d["edges"]), ("A", d["assoc"]), ("C", d["unfold"])):
                M = getattr(inst, name)
                for a, b, w in triples:
                    i, j = inst._row[str(a)], inst._row[str(b)]
                    M[i, j] = float(w)
                    if name == "A":
                        M[j, i] = float(w)
            for k, (dep, wid, acc) in d["basins"].items():
                r = inst._row[str(k)]
                inst.depth[r], inst.width[r] = float(dep), float(wid)
                inst._accepted[str(k)] = [float(x) for x in acc]
            for k, (re, im) in d["names"].items():
                inst.lex[inst._row[str(k)]] = torch.as_tensor(np.asarray(re) + 1j * np.asarray(im), dtype=torch.complex64,
                                                              device=dev)
            inst._labels = {str(k): str(v) for k, v in d["labels"].items()}
            inst._chunk_names = {str(k): str(v) for k, v in d["chunk_names"].items() if str(k) in inst._row}
            inst._chunk_name_ph = {str(k): np.asarray(v, dtype=float) for k, v in d["chunk_name_ph"].items()
                                   if str(k) in inst._row}
            inst._n_words, inst._n_names, inst._n_chunks = (int(x) for x in d["counters"])
            inst._last_chunk = d["last_chunk"]
            inst._closure_stale = True
        except Exception:
            swallowed()                                          # битая или старая связка → пустое ядро, учится заново
            return cls(n_units=int(d["n_units"]), gain=float(d["gain"]), seed=int(d["seed"]))
        return inst

