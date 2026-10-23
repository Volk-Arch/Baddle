"""Среда мысли — состояние и ОДНА запись органов (законы — `memory/core`, чтения — снимок `memory/readings.Now`). Строка поля —
СБОРКА (слово, имя, вещь, место, целое); её сумма — впитанное событиями, что оказались ею. Вход мира (`input`) — событие:
тождество решает закон среды (L3: знакомость — доля, припомнилась — отклик над шансом ⊕ аттрактор достроился с контекстом),
место приносит своё тождество ключом (клетка узнаёт вид своими афферентами). Новая сборка помечена и падает, пока её не
захватит второй вход (Frey & Morris 1997); вид — всегда новое событие, сборка-ребёнок ближайшей известной; кончился вход и
ведущая припомнилась — ребёнок вливается в неё, его ключ говорит её именем.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from house.device import torch_device
from house.laws import HALF_SATURATED, TWO_PI
from memory.core import (_AREAS, BODY, CHUNK, GRAIN_S, LADDER, NAME, OTHER, PLACE, TAU_S, THING, WORD, Core,  # noqa: F401
                         grain_of)

#: состояние строки — вещественные · комплексные (n) · матрицы строк
_ROWS = ("x", "u", "f", "dep", "trace", "ctx", "ign", "pull", "lvl", "span", "tag", "last", "wt")
_WAVES = ("Z", "lex")
_LINKS = ("E", "A", "C", "P")
#: глубокие сосуды синапсов «раньше» и со-удержания (первый — сами E и A)
_DEEP = ("Edeep", "Adeep")
#: активность — гаснет при пробуждении; прочее — память
_ACTIVE = ("x", "u", "f", "dep", "trace", "ctx", "ign", "pull")


class BeliefCore(Core):

    def __init__(self, n_units: int = 256, seed: int = 42):
        self.n, self._seed = int(n_units), int(seed)
        self._row: dict[str, int] = {}                             # ключ → строка
        self._key_at: list = []                                    # строка → ключ (None — свободна)
        self._free: list = []
        self._labels: dict[str, str] = {}
        self._alias: dict[str, str] = {}                           # ключ влившейся сборки → ключ той, в которую влилась
        self.link: dict[str, tuple] = {}                           # сборка → (что её объясняет, доля)
        self._born = 0
        self._k = 0                                                # зёрен прожито
        self._src: list = []                                       # входы мира: [строка, начало, конец, волна | None]
        self._aff: list = []                                       # входы тела: [строка, начало, конец, сила]
        self._last: dict = {}                                      # область → сборка последнего входа мира
        self._stale, self._ax, self._geo, self._law = True, None, None, None
        self.Z = None
        self._alloc_tensors(64)
        torch, dev = torch_device()
        self.H = torch.zeros(self.n, dtype=torch.complex64, device=dev)

    # ── запись: вход мира, тело, ключ мира ──
    def input(self, area: int, wave, t0: float, t1: float, onset: bool = True, key: "str | None" = None,
              label: "str | None" = None, naming: bool = False) -> str:
        """ВХОД МИРА с `t0` до `t1` — одна запись органов (`wave` — фазы входа; None — волна сборки). НАЧАЛО входа (`onset`) —
        событие: ключ органа (`key`) — его тождество (место узнаёт вид раскладкой само; ключа ещё нет — сборка рождается под
        ним; новое место — `key` None); иначе тождество — законом среды (L3): слово — точным кодом, узнанное — та же сборка,
        вид — всегда новое событие, сборка-ребёнок ближайшей известной. Начало вида кончает прежний вход вида: ведущая
        припомнилась — прежний вливается в неё. Пока вход длится (не `onset`), он несёт вид, что предъявляет сейчас, и впитанное объясняется
        снова каждый миг — узнают, подержав. `label` — сказанное о слове; `naming` — СОВМЕСТНОЕ ВНИМАНИЕ (Baldwin 1993; Yu &
        Smith 2007): слово собеседника одним словом реплики, пока глаз ведёт вещь, ложится в её собственное имя. → сборка."""
        now = self._driving(area)
        if not onset and now is not None:
            k = now
            if area == THING:
                self._absorbed(k, False)
        else:
            if area == THING and area in self._last and self._last[area] in self:
                self._absorbed(self._last[area], True)
            if key is None and area != PLACE:
                k = self._meet(area, wave, 0 if area == WORD else None, area != WORD)
            else:
                if key is None:
                    k = self._recruit(_AREAS[area], wave)
                elif key in self:
                    k = self._key(key)
                else:
                    k = key
                    self._alloc(k, wave)
                self.tag[self._row[k]] = 0.0
            if label:
                self._labels[k] = str(label)
            if naming:
                self._name(k, wave)
            self._last[area] = k
        self._sound(k, wave, t0, t1)
        return k

    def feel(self, key: str, wave, t0: float, t1: float, a: float) -> None:
        """Вход тела: `a` полов среды (∈ [0, √n]) с `t0` до `t1` — тянет её волну к резонансу a·x_min, за вычетом того, что
        поле уже держит (предсказанное не тянет); резонанс не держит, синапсов не растит."""
        r = self._r(key) if key in self else self._alloc(str(key), wave)
        k0 = max(self._k, int(round(float(t0) / GRAIN_S)))
        self._aff.append([r, k0, max(k0 + 1, int(round(float(t1) / GRAIN_S))),
                          min(float(np.sqrt(self.n)), max(0.0, float(a)))])

    def wrap(self, floor: int) -> "str | None":
        """КЛЮЧ МИРА этажа `floor` (точка, абзац, реплика) — АБСТРАКЦИЯ: звучит суперпозиция речи ниже, что ещё в следе (весом
        следа); тождество целого — законом среды (L3): узнано или новое, ребёнок ближайшего; оно разворачивается в эти части. →
        целое | None."""
        parts = (self._speech() & (self.lvl < float(floor)) & (self.trace > 0.0)).nonzero().flatten()
        if parts.numel() == 0:
            return None
        self.tag[parts] = 0.0
        if parts.numel() == 1:
            return self._key_at[int(parts[0])]
        w = self.trace[parts]
        ph = np.angle((w.to(self.Z.dtype)[:, None] * self.Z[parts]).sum(0).cpu().numpy()).astype(float) % TWO_PI
        key = self._meet(CHUNK, ph, floor, False)
        r = self._row[key]
        self.lvl[r] = float(floor)
        self.C[r, parts] += w
        if not float(self.span[r]) > 0.0:
            self.span[r] = self.span[parts].sum()
        self._restructure()
        self._input(r, ph, self._k, self._k + 1)
        return key

    def wake_at(self, t: float, slept: float = 0.0) -> None:
        """Пробуждение в час мира `t` после `slept` с сна: часы сна проходят по лестнице синапсов (L11); активность и входы
        погасли."""
        if slept > 0.0:
            self._sleep(slept)
        self._k = grain_of(t)
        self._src, self._aff, self._last = [], [], {}
        self.H.zero_()
        for name in _ACTIVE:
            getattr(self, name).zero_()
        self.last.fill_(-1.0)

    def now(self):
        """Снимок мига — всё, что органы, рот и судьи берут у среды (`memory/readings.Now`)."""
        from memory.readings import Now
        return Now(self)

    # ── законы входа ──
    def _meet(self, area: int, phases, floor, live: bool) -> str:
        """Начало входа объясняется (L3): припомнившийся точный код — та же сборка (захвачена); иначе — и всякий вид (`live`)
        — новая, ребёнок ведущей своей долей. → сборка."""
        lead, e, known = self.explain(area, phases, floor, live)
        if lead is not None and known and not live:
            self.tag[self._r(lead)] = 0.0
            return lead
        key = self._recruit(_AREAS[area], phases)
        if lead is not None:
            self.link[key] = (lead, e)
        return key

    def _absorbed(self, key, ended: bool) -> None:
        """Впитанное сборкой `key` объясняется снова среди прочих (L3, в живую, без своего входа в контексте): связь «как
        ведущая» и её доля; кончился вход и ведущая припомнилась — сборка вливается в неё (та же вещь)."""
        k = self._key(key)
        r = self._row[k]
        cue = self.lex[r] if bool((self.lex[r].abs() > 0).any()) else self.Z[r]
        lead, e, same = self.explain(int(self.area[r]), cue, None, True, (k,))
        if lead is None:
            return
        self.link[k] = (lead, e)
        if ended and same:
            self._merge(r, self._r(lead))

    def _name(self, form: str, wave) -> None:
        """Совместное внимание: форма ложится в СОБСТВЕННОЕ имя вещи под глазом (имя, текущее по связи, — чтение рту, не
        учёба: иначе имя родни сливалось бы с её), у безымянной — в имя, членом которого форма уже была, иначе в новое;
        названная вещь захвачена; глаз ни на чём — ничего."""
        now = self.now()
        thing = now.driven(THING)
        if thing is None:
            return
        self.tag[self._r(thing)] = 0.0
        own, share = now.name_after(thing)
        lex = own if share > HALF_SATURATED else now.lexeme_of(form)
        r = self._r(lex) if lex is not None else self._row[self._recruit("имя:", wave)]
        m = self._r(form)
        self.lvl[r] = max(float(self.lvl[r]), 1.0 + float(self.lvl[m]))
        self.lex[r] += self._z(wave)
        self.wt[r] += 1.0
        self.Z[r] = self.lex[r] / self.lex[r].abs().clamp_min(1e-12)
        self.C[r, m] += 1.0
        self.tag[r] = self.tag[m] = 0.0
        self._restructure()

    def _merge(self, c: int, g: int) -> None:
        """Сборка `c` вливается в `g`: сумма и вес — ей, синапсы — ей, держимое — большим из
        двух, входы мира — ей; ключ `c` говорит её именем, объяснявшиеся `c` — объясняются ею."""
        torch, _dev = torch_device()
        kc, kg = self._key_at[c], self._key_at[g]
        for M in (self.E, self.A, self.C):
            M[g] += M[c]
            M[:, g] += M[:, c]
            M[g, g] = 0.0
        for D in (self.Edeep, self.Adeep):
            D[:, g] += D[:, c]
            D[:, :, g] += D[:, :, c]
            D[:, g, g] = 0.0
        self.lex[g] += self.lex[c]
        self.wt[g] += self.wt[c]
        if float(self.wt[g]) > 0.0:
            self.Z[g] = self.lex[g] / self.lex[g].abs().clamp_min(1e-12)
        for name in _ACTIVE + ("last",):
            t = getattr(self, name)
            t[g] = torch.maximum(t[g], t[c])
        self.tag[g] = 0.0
        for s in self._src:
            if s[0] == c:
                s[0] = g
        self.link = {k: ((kg if v[0] == kc else v[0]), v[1]) for k, v in self.link.items() if k != kc}
        self._alias[kc] = kg
        self._last = {a: (kg if k == kc else k) for a, k in self._last.items()}
        self._release([c])

    def _sound(self, key: str, phases, t0: float, t1: float) -> None:
        """Вход мира сборки звучит с `t0` до `t1`: продолжение длит его и несёт вид, что он предъявляет сейчас; новый — новое
        событие; `phases` None — её волна."""
        r = self._r(key)
        k0 = max(self._k, int(round(float(t0) / GRAIN_S)))
        k1 = max(k0 + 1, int(round(float(t1) / GRAIN_S)))
        for s in self._src:
            if s[0] == r and s[1] <= k0 <= s[2]:
                s[2] = max(s[2], k1)
                if phases is not None and s[3] is not None:
                    s[3] = self._z(phases)
                return
        self._input(r, phases, k0, k1)

    def _input(self, r: int, phases, k0: int, k1: int) -> None:
        if not float(self.span[r]) > 0.0:
            self.span[r] = (k1 - k0) * GRAIN_S
        self._src = [s for s in self._src if s[0] != r or s[2] >= self._k]
        self._src.append([r, k0, k1, None if phases is None else self._z(phases)])

    def _driving(self, area: int) -> "str | None":
        """Вход мира области, что идёт сейчас или кончился, но держится; нет — None."""
        k = self._last[area] if area in self._last else None
        if k is None or k not in self:
            return None
        r = self._r(k)
        return k if any(s[0] == r and s[1] <= self._k and (self._k <= s[2] or float(self.x[r]) > 0.0) for s in self._src) else None

    # ── строение ──
    def _alloc_tensors(self, cap: int) -> None:
        torch, dev = torch_device()
        k = 0 if self.Z is None else self.Z.shape[0]
        new = {name: torch.zeros(cap, dtype=torch.float32, device=dev) for name in _ROWS}
        new["last"].fill_(-1.0)
        new.update({name: torch.zeros((cap, self.n), dtype=torch.complex64, device=dev) for name in _WAVES})
        new.update({name: torch.zeros((cap, cap), dtype=torch.float32, device=dev) for name in _LINKS})
        new.update({name: torch.zeros((LADDER - 1, cap, cap), dtype=torch.float32, device=dev) for name in _DEEP})
        new["area"] = torch.full((cap,), OTHER, dtype=torch.int64, device=dev)
        new["live"] = torch.zeros(cap, dtype=torch.bool, device=dev)
        for name, t in new.items():
            if k:
                src = getattr(self, name)
                if name in _LINKS:
                    t[:k, :k] = src
                elif name in _DEEP:
                    t[:, :k, :k] = src
                else:
                    t[:k] = src
            setattr(self, name, t)
        self._restructure()

    def _alloc(self, key: str, phases) -> int:
        """Новая строка с волной `phases`; тело — этаж −1."""
        if self._free:
            r = self._free.pop()
        else:
            r = len(self._key_at)
            if r >= self.Z.shape[0]:
                self._alloc_tensors(2 * self.Z.shape[0])
            self._key_at.append(None)
        self._key_at[r], self._row[key] = key, r
        prefix = key[: key.find(":") + 1] if ":" in key else ""
        self.area[r] = _AREAS.index(prefix) if prefix in _AREAS else OTHER
        self.lvl[r] = -1.0 if prefix == "тело:" else 0.0
        self.live[r] = True
        self.Z[r] = self._z(phases)
        self._restructure()
        return r

    def _key(self, key) -> str:
        """Ключ сборки — влившаяся говорит именем той, в которую влилась."""
        k = str(key)
        while k in self._alias:
            k = self._alias[k]
        return k

    def _r(self, key) -> int:
        return self._row[self._key(key)]

    def __contains__(self, key) -> bool:
        return key is not None and self._key(key) in self._row

    def _release(self, rows) -> None:
        """Строки уходят — с ними связи, метки и псевдонимы; кого ушедшая объясняла, того объясняет то, что объясняло её
        (долей через неё) — сирот нет."""
        torch, dev = torch_device()
        rows = sorted(set(int(r) for r in rows))
        if not rows:
            return
        ix = torch.as_tensor(rows, device=dev)
        for name in _ROWS + _WAVES:
            getattr(self, name)[ix] = 0
        self.last[ix] = -1.0
        for name in _LINKS:
            getattr(self, name)[ix] = 0
            getattr(self, name)[:, ix] = 0
        for name in _DEEP:
            getattr(self, name)[:, ix] = 0
            getattr(self, name)[:, :, ix] = 0
        self.live[ix], self.area[ix] = False, OTHER
        gone = {}
        for r in rows:
            key, self._key_at[r] = self._key_at[r], None
            self._free.append(r)
            self._row.pop(key)
            if key in self._labels:
                self._labels.pop(key)
            gone[key] = self.link[key] if key in self.link else None
        for _ in range(len(gone)):                                 # объяснявшая ушла — объясняет её объяснявшая
            self.link = {k: (v if v[0] not in gone or gone[v[0]] is None else (gone[v[0]][0], v[1] * gone[v[0]][1]))
                         for k, v in self.link.items()}
        self.link = {k: v for k, v in self.link.items() if k in self._row and v[0] in self._row and v[0] != k}
        self._alias = {k: v for k, v in self._alias.items() if self._key(v) in self._row}
        self._last = {a: k for a, k in self._last.items() if k in self}
        self._restructure()

    def _restructure(self) -> None:
        self._stale, self._ax = True, None

    def _recruit(self, kind: str, phases) -> str:
        """Новая сборка, помеченная, — падает, пока её не захватит второй вход."""
        key = f"{kind}#{self._born}"
        self._born += 1
        r = self._alloc(key, phases)                       # вместилище может вырасти — строку берём до метки
        self.tag[r] = 1.0
        return key

    def _sweep(self) -> None:
        """Помеченная сборка падает, когда не держится, не в следе и мир её не звучит."""
        torch, dev = torch_device()
        busy = (self.x > 0) | (self.trace > 0)
        if self._src:
            busy[torch.as_tensor([s[0] for s in self._src], device=dev)] = True
        self._release((self.live & (self.tag > 0) & ~busy).nonzero().flatten().tolist())

    def _flow(self) -> None:
        """Строение под потоком: перекрытия кодов своего этажа против оси, целые и части, пары этажа, окна этажей."""
        if not self._stale:
            return
        torch, _dev = torch_device()
        V = (self.C > 0).to(self.E.dtype)
        live = self.live.to(self.x.dtype)
        Zc = (self.Z - self._axes()) * live[:, None]
        floor = self.lvl[:, None] == self.lvl[None, :]
        G = ((Zc.conj() @ Zc.T).real / self.n).clamp(min=0.0) * floor
        G.fill_diagonal_(0.0)
        whole = V + torch.diag(V.amax(1))
        same = (floor & self.live[:, None] & self.live[None, :]).to(self.E.dtype)
        same.fill_diagonal_(0.0)
        own, above = self._windows()
        geo = dict(live=live, Zc=Zc, G=G, V=V, whole=whole, whole_n=whole.sum(0).clamp_min(1.0), same=same,
                   ckeep=torch.exp(-GRAIN_S / own), tkeep=torch.exp(-GRAIN_S / above))
        old = self._geo
        if old is None or any(getattr(old, k).shape != v.shape for k, v in geo.items()):
            self._geo, self._law = SimpleNamespace(**geo), None
        else:
            for k, v in geo.items():
                getattr(old, k).copy_(v)
        self._stale = False

    def _windows(self):
        """Этажи времени: окно этажа — `TAU_S` во столько раз дольше, во сколько прожитая длина звука его речи длиннее
        слова; не короче окна под ним (Hasson et al. 2008). → (окно своего этажа, окно этажа над), с."""
        torch, dev = torch_device()
        lv = self.lvl.round().long()
        lo, hi = int(lv.min()), int(lv.max()) + 1
        has = (self._speech() & (self.span > 0)).to(self.span.dtype)
        mean = []
        for f in range(lo, hi + 1):
            sel = has * (lv == f).to(has.dtype)
            n = float(sel.sum())
            mean.append(float((self.span * sel).sum()) / n if n > 0 else None)
        s0 = mean[-lo]
        tau = [TAU_S * max(1.0, s / s0) if s is not None and s0 is not None else TAU_S for s in mean]
        for i in range(1, len(tau)):
            tau[i] = max(tau[i], tau[i - 1])
        tau = torch.as_tensor(tau, dtype=self.span.dtype, device=dev)
        return tau[lv - lo], tau[(lv - lo + 1).clamp(max=hi - lo)]

    def _speech(self):
        """Речь — живые слова и их целые (вид и место целого не складывают)."""
        return self.live & ((self.area == WORD) | (self.area == CHUNK))

    def _heft(self, rows):
        """Сила звука входа: длина его звука против средней своей популяции (служебное короче — толкает меньше)."""
        torch, _dev = torch_device()
        pop = (self.live & (self.span > 0)).to(self.span.dtype)
        same = ((self.area[None, :] == self.area[rows][:, None])
                & (self.lvl[None, :] == self.lvl[rows][:, None])).to(self.span.dtype) * pop[None, :]
        mean = (same @ self.span) / same.sum(1).clamp_min(1.0)
        return torch.where(mean > 0, self.span[rows] / mean.clamp_min(1e-12), torch.ones_like(mean))

    def _inside(self, area: int):
        """Что держит поток (мысль), а не вход мира."""
        torch, dev = torch_device()
        m = self.live & (self.area == area) & (self.x > 0)
        on = [s[0] for s in self._src if s[1] <= self._k]
        if on:
            m[torch.as_tensor(on, device=dev)] = False
        return m.nonzero().flatten()

    @property
    def x_min(self) -> float:
        """Пол слышимости: флуктуация n осцилляторов, 1/√n."""
        return 1.0 / float(np.sqrt(self.n))

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def lived_to(self) -> float:
        return self._k * GRAIN_S

    # ── связка ──
    _MATS = (("edges", "E"), ("assoc", "A"), ("unfold", "C"))
    _VECS = (("floors", "lvl"), ("weights", "wt"), ("spans", "span"))

    def to_dict(self) -> dict:
        rows = [r for r, k in enumerate(self._key_at) if k is not None]
        keep, key = set(rows), self._key_at
        ph, lex, tag = np.angle(self.Z.cpu().numpy()), self.lex.cpu().numpy(), self.tag.cpu().numpy()
        out = {"n_units": self.n, "seed": self._seed,
               "nodes": {key[r]: np.round(ph[r] % TWO_PI, 6).tolist() for r in rows},
               "sums": {key[r]: [np.real(lex[r]).tolist(), np.imag(lex[r]).tolist()] for r in rows if np.any(lex[r])},
               "tagged": [key[r] for r in rows if tag[r] > 0],
               "labels": {k: v for k, v in self._labels.items() if k in self._row},
               "aliases": dict(self._alias),
               "links": [[k, v[0], float(v[1])] for k, v in self.link.items()],
               "born": int(self._born)}
        for name, attr in self._MATS:
            M = getattr(self, attr).cpu().numpy()
            out[name] = [[key[i], key[j], float(M[i, j])] for i, j in np.argwhere(M > 0)
                         if i in keep and j in keep and (attr != "A" or i < j)]
        for name, attr in self._VECS:
            v = getattr(self, attr).cpu().numpy()
            out[name] = {key[r]: (int(v[r]) if attr == "lvl" else float(v[r])) for r in rows if v[r] > 0}
        out["deep"] = {}
        for attr in _DEEP:
            D = getattr(self, attr).cpu().numpy()
            out["deep"][attr] = [[key[i], key[j], int(s), float(D[s, i, j])] for s, i, j in np.argwhere(D > 0)
                                 if i in keep and j in keep and (attr != "Adeep" or i < j)]
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "BeliefCore":
        inst = cls(n_units=int(d["n_units"]), seed=int(d["seed"]))
        torch, dev = torch_device()
        for k, ph in d["nodes"].items():
            inst._alloc(str(k), ph)
        row = inst._row
        for name, attr in cls._MATS:
            M = getattr(inst, attr)
            for a, b, w in d[name]:
                M[row[str(a)], row[str(b)]] = float(w)
                if attr == "A":
                    M[row[str(b)], row[str(a)]] = float(w)
        for attr in _DEEP:
            D = getattr(inst, attr)
            for a, b, s, w in d["deep"][attr]:
                D[int(s), row[str(a)], row[str(b)]] = float(w)
                if attr == "Adeep":
                    D[int(s), row[str(b)], row[str(a)]] = float(w)
        for name, attr in cls._VECS:
            for k, v in d[name].items():
                getattr(inst, attr)[row[str(k)]] = float(v)
        for k, (re, im) in d["sums"].items():
            inst.lex[row[str(k)]] = torch.as_tensor(np.asarray(re) + 1j * np.asarray(im), dtype=torch.complex64, device=dev)
        for k in d["tagged"]:
            inst.tag[row[str(k)]] = 1.0
        inst._labels = {str(k): str(v) for k, v in d["labels"].items()}
        inst._alias = {str(k): str(v) for k, v in d["aliases"].items()}
        inst.link = {str(k): (str(lead), float(e)) for k, lead, e in d["links"]}
        inst._born = int(d["born"])
        inst._restructure()
        return inst
