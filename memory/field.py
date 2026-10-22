"""Среда — состояние ядра (`memory/core`: волна входа, объяснение, шаг поля и рост синапсов, ночь), записи органов (вход мира
и тела, слово, имя, целое) и чтения (что держится, что за чем, имя вещи, тема) — над одним законом.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from house.device import torch_device
from house.laws import HALF_SATURATED, TWO_PI
from memory.core import (_AREAS, BODY, CHUNK, GRAIN_S, NAME, OTHER, PLACE, RING, TAU_S, THING, WORD, Core,  # noqa: F401
                         grain_of)


class BeliefCore(Core):

    def __init__(self, n_units: int = 256, seed: int = 42):
        self.n = int(n_units)
        self._seed = int(seed)
        self._row: dict[str, int] = {}                             # адрес → строка
        self._key_at: list = []                                    # строка → адрес (None — свободна)
        self._free: list = []
        self._labels: dict[str, str] = {}
        self.link: dict[str, tuple] = {}                           # сборка → (что её объясняет, узнана ли тою же)
        self._born = 0                                             # завербовано сборок за жизнь — номер ключа
        self._k = 0                                                # зёрен прожито: время среды k·GRAIN_S
        self._src: list = []                                       # входы мира: [строка, зерно начала, конца, волна | None]
        self._aff: list = []                                       # входы тела: [строка, зерно начала, конца, сила]
        self._stale = True                                         # строение сменилось — строение заново
        self._ax = None                                            # общие оси популяций на этом строении (`_axes`)
        self._geo = None                                           # строение среды под потоком (`_flow`)
        self._law = None                                           # запись зерна на этом строении (`_grain_law`)
        self.Z = None
        self._alloc_tensors(64)
        torch, dev = torch_device()
        self.H = torch.zeros(self.n, dtype=torch.complex64, device=dev)   # СРЕДА: волна поля — её состояние

    # ── строение: вместилище, метка, этажи ──
    def _alloc_tensors(self, cap: int) -> None:
        torch, dev = torch_device()
        old = self.Z
        k = 0 if old is None else old.shape[0]
        n = self.n
        new = {"Z": torch.zeros((cap, n), dtype=torch.complex64, device=dev),
               "lex": torch.zeros((cap, n), dtype=torch.complex64, device=dev),
               "area": torch.full((cap,), OTHER, dtype=torch.int64, device=dev),
               "live": torch.zeros(cap, dtype=torch.bool, device=dev)}
        for name in ("x", "u", "f", "dep", "trace", "ctx", "ign", "pull", "lvl", "span", "tag"):
            new[name] = torch.zeros(cap, dtype=torch.float32, device=dev)
        new["last"] = torch.full((cap,), -float(RING), dtype=torch.float32, device=dev)   # зерно последнего события
        for name in ("E", "Ed", "A", "C", "P"):
            new[name] = torch.zeros((cap, cap), dtype=torch.float32, device=dev)
        for name in ("out_ring", "ign_ring"):                    # отпущенное за кольцо зёрен — задержкам синапсов
            new[name] = torch.zeros((RING, cap), dtype=torch.float32, device=dev)
        if old is not None:
            for name, t in new.items():
                src = getattr(self, name)
                if name in ("E", "Ed", "A", "C", "P"):
                    t[:k, :k] = src
                elif name in ("out_ring", "ign_ring"):
                    t[:, :k] = src
                else:
                    t[:k] = src
        for name, t in new.items():
            setattr(self, name, t)
        self._restructure()

    def _alloc(self, key: str, phases) -> int:
        """Новый узел с волной `phases` на своём этаже: тело — интероцепция под словами, свой этаж −1 (слов не гасит, синапсов
        не растит: событий у него нет); прочее — 0, пока не целое; вместилище растёт вдвое."""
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
        self.lvl[r] = -1.0 if prefix == "тело:" else 0.0
        self.live[r] = True
        self.Z[r] = self._z(phases)
        self._restructure()                                        # новый узел — строение
        return r

    def _release(self, rows) -> None:
        """Узлы уходят: строки свободны, метка уходит с волной."""
        rows = [int(r) for r in rows]
        if not rows:
            return
        torch, dev = torch_device()
        ix = torch.as_tensor(rows, device=dev)
        for name in ("Z", "lex", "x", "u", "f", "dep", "trace", "ctx", "ign", "pull", "lvl", "span", "tag"):
            getattr(self, name)[ix] = 0
        for name in ("E", "Ed", "A", "C"):
            m = getattr(self, name)
            m[ix] = 0
            m[:, ix] = 0
        self.last[ix] = -float(RING)
        self.out_ring[:, ix] = 0
        self.ign_ring[:, ix] = 0
        self.live[ix] = False
        self.area[ix] = OTHER
        for r in rows:
            key = self._key_at[r]
            self._key_at[r] = None
            self._free.append(r)
            if key is not None:
                self._row.pop(key)
                if key in self._labels:
                    self._labels.pop(key)
        self.link = {k: v for k, v in self.link.items() if k in self._row and v[0] in self._row}
        self._restructure()

    def _restructure(self) -> None:
        """Строение сменилось — узлы, их коды или этажи: строение под потоком и общие оси — заново."""
        self._stale, self._ax = True, None

    def _recruit(self, kind: str, phases) -> str:
        """ВЕРБОВКА: вход, которого не узнала ни одна сборка, берёт свободную (новая дорожка — так рождается и слово, и вещь, и
        целое этажом выше); сборка ПОМЕЧЕНА — ранняя метка: падает, когда уйдёт из присутствия и следа (`_sweep`), пока её не
        захватит второй вход (`_capture`). → ключ."""
        key = f"{kind}#{self._born}"
        self._born += 1
        r = self._alloc(key, phases)
        self.tag[r] = 1.0
        return key

    def _capture(self, rows) -> None:
        """ЗАХВАТ метки: сборку снова ведёт отдельный вход — узнана снова, названа, её целое прозвучало — она стоит (synaptic
        tagging and capture — Frey & Morris 1997; хрупкая память до захвата — Sligte et al. 2008)."""
        self.tag[rows] = 0.0

    def _sweep(self) -> None:
        """Помеченная и не захваченная сборка падает, когда её нет ни в присутствии, ни в следе событий своего этажа (контекст
        — тоже присутствие, Howard & Kahana 2002) и мир её не звучит."""
        torch, dev = torch_device()
        busy = torch.zeros_like(self.live)
        if self._src:
            busy[torch.as_tensor([s[0] for s in self._src], device=dev)] = True
        fell = self.live & (self.tag > 0) & (self.x <= 0) & (self.trace <= 0) & ~busy
        self._release(fell.nonzero().flatten().tolist())

    def _flow(self) -> None:
        """СТРОЕНИЕ среды (на смене узлов, разворота или волны узла; синапсы растут в зерне и строения не меняют): живые,
        перекрытия их кодов против общей оси (`_axes`) внутри этажа, целые и их части, пары одного этажа, чьи синапсы растут,
        окна этажей (`_windows`): сколько держится след событий. Этаж узла — его свойство, написанное при рождении (`_alloc`,
        `wrap`, `lexeme_learn`): подавление читает внутри этажа."""
        if not self._stale:
            return
        torch, _dev = torch_device()
        V = (self.C > 0).to(self.E.dtype)
        live = self.live.to(self.x.dtype)
        Zc = (self.Z - self._axes()) * live[:, None]
        floor = self.lvl[:, None] == self.lvl[None, :]
        G = ((Zc.conj() @ Zc.T).real / self.n).clamp(min=0.0) * floor
        G.fill_diagonal_(0.0)
        whole = V + torch.diag(V.amax(1))                          # целое — и само часть своего целого
        same = (floor & self.live[:, None] & self.live[None, :]).to(self.E.dtype)
        same.fill_diagonal_(0.0)
        own, above = self._windows()
        geo = dict(live=live, live_n=live.sum().clamp_min(1.0), Zc=Zc, G=G, V=V, whole=whole,
                   whole_n=whole.sum(0).clamp_min(1.0), same=same, ckeep=torch.exp(-GRAIN_S / own),
                   tkeep=torch.exp(-GRAIN_S / above))
        old = self._geo
        if old is None or any(getattr(old, k).shape != v.shape for k, v in geo.items()):
            self._geo, self._law = SimpleNamespace(**geo), None       # новый размер — новая запись зерна
        else:
            for k, v in geo.items():                                   # строение то же по размеру — на месте, запись живёт
                getattr(old, k).copy_(v)
        self._stale = False

    def _windows(self):
        """ЭТАЖИ ВРЕМЕНИ: целое держит свои части столько, сколько длится вход, который оно копит, — временное окно этажа
        (иерархия окон интеграции — Hasson et al. 2008; Lerner et al. 2011; Chaudhuri et al. 2015): окно этажа — `TAU_S` во
        столько раз дольше, во сколько прожитая длина звука его сборок (средняя) длиннее, чем у слов; окна не короче, чем
        под ними (вершина держит дольше всех, не `TAU_S`). Длину звука несёт речь (`_speech`): вид и место окна этажей не
        тянут — иначе окно, копящее их в целом, само себя удлиняло бы. Окна держат СЛЕД событий, не энергию поля
        (`rejected.md`, «τ чанка как сумма τ членов»). → (окно своего этажа, окно этажа над строкой), с."""
        torch, dev = torch_device()
        lv = self.lvl.round().long()
        lo, hi = int(lv.min()), int(lv.max()) + 1
        has = (self._speech() & (self.span > 0)).to(self.span.dtype)
        mean = []
        for f in range(lo, hi + 1):
            sel = has * (lv == f).to(has.dtype)
            n = float(sel.sum())
            mean.append(float((self.span * sel).sum()) / n if n > 0 else None)
        s0 = mean[-lo]                                             # слова
        tau = [TAU_S * max(1.0, s / s0) if s is not None and s0 is not None else TAU_S for s in mean]
        for i in range(1, len(tau)):
            tau[i] = max(tau[i], tau[i - 1])
        tau = torch.as_tensor(tau, dtype=self.span.dtype, device=dev)
        at = lv - lo
        return tau[at], tau[(at + 1).clamp(max=hi - lo)]

    def _speech(self):
        """РЕЧЬ — живые слова и их целые: то, что складывают ключи мира (точка, абзац, реплика); вид вещи и место —
        присутствие без своего ключа: целого не складывают (эпизод — из чего предложение сложено, `docs/principles.md`).
        → маска строк."""
        return self.live & ((self.area == WORD) | (self.area == CHUNK))

    def _heft(self, rows):
        """СИЛА ВХОДА — его звук (Shi, Werker & Morgan 1999: служебное слово короткое и безударное — толкает меньше): держит
        сборку вход столько, сколько звучит (`sound`), а учит — событием весом длины звука сборки (`span` — первого
        предъявления; у целого — сумма частей) против прожитой средней длины её популяции (область ⊕ этаж): обычный вход
        своей популяции — единица; популяции без прожитой длины — единица. → по строкам `rows`."""
        torch, _dev = torch_device()
        pop = (self.live & (self.span > 0)).to(self.span.dtype)
        same = ((self.area[None, :] == self.area[rows][:, None])
                & (self.lvl[None, :] == self.lvl[rows][:, None])).to(self.span.dtype) * pop[None, :]
        mean = (same @ self.span) / same.sum(1).clamp_min(1.0)
        return torch.where(mean > 0, self.span[rows] / mean.clamp_min(1e-12), torch.ones_like(mean))

    @property
    def x_min(self) -> float:
        """Пол слышимости сборки: флуктуация n осцилляторов в покое, 1/√n."""
        return 1.0 / float(np.sqrt(self.n))

    # ── записи органов: входы мира и тела ──
    def meet(self, area: int, phases, floor: "int | None" = None, basin: "float | None" = HALF_SATURATED) -> str:
        """НАЧАЛО ВХОДА МИРА — звук слова, взгляд на вещь, вид места — звучит популяции области `area` законом объяснения
        (`explain`; `basin` — бассейн тождества): узнана — та же сборка, и отдельный вход её захватывает; не узнал никто — новая
        дорожка волной входа, помеченная (`_recruit`): падает, если её не захватит второй вход, — СВЯЗАННАЯ с тем, что её
        объясняет («как она»: `link`). Волну сборки копит её сумма, пока вход звучит (`sound`). → ключ."""
        lead, _v, known = self.explain(area, phases, floor, basin)
        if lead is not None and known:
            self._capture(self._row[lead])
            return lead
        key = self._recruit(_AREAS[area], phases)
        if lead is not None:
            self.link[key] = (lead, False)
        return key

    def absorbed(self, key) -> None:
        """ВПИТАННОЕ ОБЪЯСНЯЕТСЯ: вход сборки `key` кончился — её сумма (`lex`: что вход накопил присутствием, все его виды)
        звучит её популяции, кроме неё самой, законом объяснения (`explain`): узнана ведущая — сборка и есть она (связь
        тождества: имя течёт по ней); нет — сборка «как» ведущая. Узнают, подержав и впитав (Игорь 10-22: «пару секунд
        подержать на объекте и впитывать»), не с одного взгляда."""
        r = self._row[str(key)]
        lead, _v, known = self.explain(int(self.area[r]), self.lex[r], None, None, (str(key),))
        if lead is not None:
            self.link[str(key)] = (lead, known)

    def recruit(self, area: int, phases) -> str:
        """Новая дорожка области `area` волной `phases` — там, где новизну решил орган своим ответом (клетка места: `read`
        `PlaceFloor`); помечена, пока вход её не захватит. → ключ."""
        return self._recruit(_AREAS[area], phases)

    def capture(self, key) -> None:
        """Сборку `key` захватил вход органа: вещь назвали, новая земля завербовала клетку места (новизна захватывает —
        Moncada & Viola 2007; Wang, Redondo & Morris 2010)."""
        self._capture(self._row[str(key)])

    def hear(self, phases, label: "str | None" = None) -> str:
        """Слово: начало его звука — вход популяции форм (`meet`, этаж 0): формы одного звука — примеры одной сборки, её волна
        — угол их суммы; новая — в поле сразу (повтор в том же предложении её найдёт). Метка — сказанное о ней последним.
        → ключ."""
        key = self.meet(WORD, phases, 0)
        if label:
            self._labels[key] = str(label)
        return key

    def lexeme_learn(self, lex, member: str, phases) -> str:
        """Форма в имя: волна — в сумму, форма — член разворота; волна имени — угол суммы; названное
        захвачено — и имя, и форма; `lex` None — имя рождается. → ключ имени."""
        if lex is not None and str(lex) in self._row and str(lex).startswith("имя:"):
            r = self._row[str(lex)]
        else:
            lex = self._recruit("имя:", phases)
            r = self._row[lex]
        m = self._row[str(member)] if str(member) in self._row else self._alloc(str(member), phases)
        self.lvl[r] = max(float(self.lvl[r]), 1.0 + float(self.lvl[m]))   # этаж над формой (Levelt, Roelofs & Meyer 1999)
        self._lay(r, self._z(phases))
        self.C[r, m] += 1.0
        self._capture([r, m])
        return str(lex)

    def _lay(self, r: int, cue) -> None:
        """Вход ложится в сумму сборки `r`; волна — угол суммы."""
        self.lex[r] += cue
        self.Z[r] = self.lex[r] / self.lex[r].abs().clamp_min(1e-12)
        self._restructure()

    def wrap(self, floor: int) -> "str | None":
        """АБСТРАКЦИЯ — один закон на всяком этаже: ключ мира (точка — этаж 1, конец абзаца — 2, конец реплики — 3) звучит
        суперпозицией частей речи этажа ниже (`_speech`: вид и место, что держались рядом, частями не становятся — их след
        ключ речи не закрывает), что ещё в СЛЕДЕ событий с закрытия его цепи (контекст — Howard & Kahana 2002), весом следа;
        она ложится тем же законом тождества (`recall` среди целых этажа `floor`): узнано — захвачено; нет — вербует целое.
        Части — члены (`C` растёт их следом), их снова ведёт целое — захвачены; длина целого — сумма длин частей; целое
        звучит зерно уха волной суперпозиции — его сумма копит её (`_instar`), его событие закрывает цепь частей. Частей нет —
        None. → ключ."""
        parts = (self._speech() & (self.lvl < float(floor)) & (self.trace > 0.0)).nonzero().flatten()
        if parts.numel() == 0:
            return None
        if parts.numel() == 1:                                     # суперпозиция одной части — она сама: двойника нет
            self._capture(parts)
            return self._key_at[int(parts[0])]
        w = self.trace[parts]
        cue = (w.to(self.Z.dtype)[:, None] * self.Z[parts]).sum(0)
        ph = np.angle(cue.cpu().numpy()).astype(float) % TWO_PI
        key, _v = self.recall(CHUNK, cue, floor)
        if key is None:
            key = self._recruit("chunk:", ph)
            self.lvl[self._row[key]] = float(floor)
        else:
            self._capture(self._row[key])
        r = self._row[key]
        self.C[r, parts] += w
        self._capture(parts)
        self.span[r] = self.span[parts].sum()
        self._restructure()
        self.sound(key, ph, self.lived_to, self.lived_to + GRAIN_S)
        return key

    def sound(self, key: str, phases, t0: float, t1: float) -> None:
        """Вход мира — сила во времени: сборка `key` полна с `t0` до `t1` (с мира, на зерне уха; не раньше прожитого);
        `phases` — волна входа (её копит сумма сборки, пока звучит, — `_instar`; None — своя волна сборки); продолжение того же
        входа длит его, не начинает заново, и копит его волну — фиксация несёт сумму своих видов. Длина звука сборки — первого
        предъявления (у целого — сумма частей, `wrap`)."""
        k = str(key)
        if k in self._row:
            r = self._row[k]
        elif phases is None:
            raise KeyError(f"узла {k} нет — звучать нечему")
        else:
            r = self._alloc(k, phases)
        k0 = max(self._k, int(round(float(t0) / GRAIN_S)))
        k1 = max(k0 + 1, int(round(float(t1) / GRAIN_S)))
        for s in self._src:
            if s[0] == r and s[1] <= k0 <= s[2]:
                s[2] = max(s[2], k1)
                if phases is not None and s[3] is not None:
                    s[3] = self._z(phases)                         # что вход предъявляет сейчас
                return
        if not float(self.span[r]) > 0.0:
            self.span[r] = (k1 - k0) * GRAIN_S
        self._src = [s for s in self._src if s[0] != r or s[2] >= self._k]     # кончившийся вход сборки сменён новым
        self._src.append([r, k0, k1, None if phases is None else self._z(phases)])

    def afferent(self, key: str, phases, t0: float, t1: float, a: float) -> None:
        """Вход тела (`body/heart`): сборка `key` тянет подачу с `t0` до `t1` (с мира) афферентной силой в `a` раз громче
        пола среды (J0 — её собственная флуктуация, `_grain_law`), `a` ∈ [0, √n]: на √n — как отпуск полной сборки, весь
        размах среды; в меру неожиданности своей волны; резонанс не держит, как вход мира, — тонет в мысли, что тянет громче, и
        слышна в тишине (Petzschner et al. 2019; Feinstein et al. 2018); синапсов тело не растит — учёбу открывает лишь
        удивительный вход мира."""
        r = self._row[str(key)] if str(key) in self._row else self._alloc(str(key), phases)
        k0 = max(self._k, int(round(float(t0) / GRAIN_S)))
        a = min(float(np.sqrt(self.n)), max(0.0, float(a)))
        self._aff.append([r, k0, max(k0 + 1, int(round(float(t1) / GRAIN_S))), a])

    def wake_at(self, t: float, slept: float = 0.0) -> None:
        """Среда просыпается в час мира `t` (с) после `slept` с сна: ночь понизила синапсы (`_night`), быстрое отдохнуло до
        покоя; зёрна до `t` не живутся, активность и след событий погасли, недозвучавшие входы мира и тела кончились."""
        if slept > 0.0:
            self._night()
        self._k = grain_of(t)
        self._src, self._aff = [], []
        self.H.zero_()
        for name in ("x", "u", "f", "dep", "trace", "ctx", "ign", "pull", "out_ring", "ign_ring"):
            getattr(self, name).zero_()
        self.last.fill_(-float(RING))

    # ── чтения ──
    def recall(self, area: int, cue, floor: "int | None" = None, basin: "float | None" = HALF_SATURATED) -> tuple:
        """Тождество (`explain`): узнанная сборка | None. Только чтение. → (ключ | None, присутствие ведущей)."""
        lead, v, known = self.explain(area, cue, floor, basin)
        return (lead if known else None), v

    def identity(self, key) -> str:
        """Чем сборка `key` узнана впитанным (`absorbed`) — та, что её объяснила и узнана тою же; иначе она сама."""
        k = str(key)
        return self.link[k][0] if k in self.link and self.link[k][1] else k

    def surfaced(self, cue, floor: int, besides=()) -> list:
        """ЧТО ВСПЛЫЛО — целые этажа `floor`, выжившие под подсказкой `cue` тем же подавлением (`_settle`), кроме `besides` —
        самой подсказки: сколько выжило, столько и всплыло (Rolls 2013; Hasselmo 2002). → [(ключ, присутствие)] по убыванию."""
        torch, dev = torch_device()
        pop = self.live & (self.area == CHUNK) & (self.lvl == float(floor))
        own = [self._row[str(k)] for k in besides if str(k) in self._row]
        if own:
            pop[torch.as_tensor(own, device=dev)] = False
        rows, _b, _c, _u, a = self._settle(pop.nonzero().flatten(), self._cue(cue))
        got = [(self._key_at[r], v) for r, v in zip(rows.tolist(), a.tolist()) if v > 0.0]
        return sorted(got, key=lambda kv: -kv[1])

    def phases(self, key) -> "np.ndarray | None":
        """→ фазы узла | None."""
        k = str(key)
        if k not in self._row:
            return None
        return np.angle(self.Z[self._row[k]].cpu().numpy()).astype(float) % TWO_PI

    def __contains__(self, key) -> bool:
        return str(key) in self._row

    def label(self, key) -> "str | None":
        """Голос: слово — сказанное о нём, имя — его форма, что присутствует сейчас поверх выученного (`_present_of`), прочее
        (целое, вещь, место, тело) — None."""
        k = str(key)
        if k.startswith("имя:"):
            if k not in self._row:
                return None
            w = self._present_of(self.C[self._row[k]])
            m = self._key_at[int(w.argmax())] if bool((w > 0).any()) else None
            return self._labels[m] if m in self._labels else None
        return self._labels[k] if k in self._labels else None

    def _present_of(self, w):
        """Вес выбора среди членов `w` — что присутствует сейчас поверх выученного: покой — пол слышимости, подъём —
        присутствие (Dell 1986: частота задаёт покой, контекст — подъём)."""
        return w * (self.x + self.x_min)

    def lexeme_of(self, key) -> "str | None":
        """Имя формы — то, что присутствует сейчас поверх выученного (`_present_of`); имени нет — None."""
        k = str(key)
        if k not in self._row:
            return None
        w = self._present_of(self.C[:, self._row[k]] * (self.area == NAME))
        return self._key_at[int(w.argmax())] if bool((w > 0).any()) else None

    def lexeme_after(self, key) -> tuple:
        """Имя того, что держалось (`key`), — лексема, чьи формы появлялись, пока оно держалось («что за чем» от него к
        словам, формы одного имени — вместе), и её доля среди всех слов, что появлялись при нём — P(имя | вещь): ни речь, где
        слово звучит, ни вторая вещь того же имени её не делят. → (имя | None, доля)."""
        if str(key) not in self._row:
            return None, 0.0
        e = self.E[self._row[str(key)]] * (self.area == WORD)
        tot = float(e.sum())
        if not tot > 0.0:
            return None, 0.0
        names = (self.live & (self.area == NAME)).nonzero().flatten()
        if names.numel() == 0:
            return None, 0.0
        sc = (self.C[names] > 0).to(e.dtype) @ e
        j = int(sc.argmax())
        return self._key_at[int(names[j])], float(sc[j]) / tot

    def after(self, key, area: int) -> list:
        """ЧТО ЗА НИМ — сборки области `area`, к которым ведёт «что за чем» от `key` (предшествование прожитого: Blum & Abbott
        1996; Foster & Wilson 2007), долей его синапсов среди них. → [(ключ, доля)]; некуда — пусто."""
        if str(key) not in self._row:
            return []
        e = self.E[self._row[str(key)]] * (self.live & (self.area == area))
        tot = float(e.sum())
        if not tot > 0.0:
            return []
        idx = e.nonzero().flatten()
        return [(self._key_at[i], float(w) / tot) for i, w in zip(idx.tolist(), e[idx].tolist())]

    def driven(self, area: int) -> "str | None":
        """Чей вход мира в области `area` ведёт её сейчас — начавшийся последним из тех, что идут (прожитое зерно внутри) или
        кончились, а сборка ещё держится: непрерывность — присутствие (Mongillo, Barak & Tsodyks 2008), кадр глаза — выборка
        непрерывного входа, и щель между кадрами вещь и место не обрывает; на что смотрит глаз, где тело; равные начала — тот,
        что прозвучал позже (два взгляда на одном часе мира); никого — None."""
        if not self._src:
            return None
        torch, dev = torch_device()
        ix = torch.as_tensor([s[0] for s in self._src], device=dev)
        ar, x = torch.stack((self.area[ix].to(self.x.dtype), self.x[ix])).cpu().numpy()   # одно чтение с устройства
        on = [s for s, a, xs in zip(self._src, ar, x) if int(a) == area and s[1] <= self._k and (self._k <= s[2] or xs > 0.0)]
        return self._key_at[max(reversed(on), key=lambda s: s[1])[0]] if on else None

    def _inside(self, area: int):
        """Строки области `area`, что держит ПОТОК (мысль: имя, место, своё), а не вход мира: вход, что начался, держит свою
        сборку, пока длится и пока она держится после (`driven` — один закон непрерывности): ушедшее из-под глаза — след
        взгляда, не мысль."""
        torch, dev = torch_device()
        m = self.live & (self.area == area) & (self.x > 0)
        on = [s[0] for s in self._src if s[1] <= self._k]
        if on:
            m[torch.as_tensor(on, device=dev)] = False
        return m.nonzero().flatten()

    def tuned(self, area: int, cues) -> np.ndarray:
        """НАСТРОЙ — шаблон внимания по признаку, смещённое соревнование (Desimone & Duncan 1995; Treue & Martinez-Trujillo
        1999): резонанс `r` каждой подсказки `cues` (фазы) с тем, что держит мысль в области `area` (`_inside`), —
        суперпозицией их кодов против общей оси весом присутствия (косинус, противофаза — ноль); смещение — в меру того, как
        крепко мысль держит: `s = 1 − Π(1 − x)` по держимым, усиление `1 − s·(1 − r)`. Мысль ничего не держит — единицы:
        поле не смещено. → (k,) ∈ [0, 1]."""
        torch, _dev = torch_device()
        rows = self._inside(area)
        if rows.numel() == 0 or not len(cues):
            return np.ones(len(cues))
        ax = self._axes()[rows]
        T = (self.x[rows].to(self.Z.dtype)[:, None] * (self.Z[rows] - ax)).sum(0)
        C = torch.exp(1j * torch.as_tensor(cues, device=self.Z.device).double()).to(self.Z.dtype) - ax[0][None, :]
        g = (C.conj() @ T).real / (torch.linalg.vector_norm(C, dim=1) * torch.linalg.vector_norm(T)).clamp_min(1e-12)
        s = 1.0 - torch.prod(1.0 - self.x[rows].clamp(0.0, 1.0))
        return (1.0 - s * (1.0 - g.clamp(0.0, 1.0))).cpu().numpy().astype(float)

    def star(self) -> list:
        """ЗВЕЗДА — роль слова формой его соседства со-удержания (Steyvers & Tenenbaum 2005; взвешенная кластеризация —
        Onnela et al. 2005): связь между его соседями (пара, взятая его же связями) против связи его с ними — два чтения
        одного `A`. Со-удержание растёт внутри целого (`_grain_law`), так что у слов одного предложения соседи знают друг
        друга — около половины; у хаба, чьи соседи из разных целых незнакомы, — к нулю; без пары соседей роли нет — ноль.
        Соседство — среди речи (`_speech`): со-удержание слова с видом и местом рядом — эпизод, не форма целого (вещь в
        поле зрения через много предложений иначе стала бы общим соседом всех слов). Вес — роль × держимое и его КОНТЕКСТ:
        присутствие ⊕ след событий (временной контекст разговора — сумма услышанного весом давности, Howard & Kahana 2002;
        окно этажа — сколько он держит), спущенные по развороту к частям (поток идёт от целого к частям): тема — о чём шла
        речь, не только что звучит сейчас; и × сила звука слова (`_heft`): служебное короткое и безударное (Shi, Werker & Morgan
        1999) — форма соседства одна его не отделяет. → [(ключ слова, вес)] по убыванию; нулевые — вне."""
        V = (self.C > 0).to(self.x.dtype)
        held = self.x + self.trace
        h = held.clone()
        for _ in range(max(1, int(self.lvl.max()))):                 # этажей над словами — столько шагов спуска
            h = held + V.T @ h
        rows = (self.live & (self.area == WORD) & (h > 0)).nonzero().flatten()
        if rows.numel() == 0:
            return []
        sp = self._speech().to(self.A.dtype)
        A = self.A * sp[:, None] * sp[None, :]
        Ar = A[rows]
        Ah = Ar / Ar.sum(1, keepdim=True).clamp_min(1e-12)           # его связи — доли по соседям
        among = ((Ah @ A) * Ah).sum(1)
        around = (Ah * Ar).sum(1)
        w = h[rows] * among / (among + around).clamp_min(1e-12) * self._heft(rows)
        got = [(self._key_at[r], v) for r, v in zip(rows.tolist(), w.tolist()) if v > 0.0]
        return sorted(got, key=lambda kv: -kv[1])

    def window(self) -> list:
        """Держимое — присутствие, пережившее подавление, — по убыванию (равные — порядком строк): [(ключ, присутствие)]."""
        rows = (self.x > 0).nonzero().flatten().cpu().numpy()
        x = self.x.cpu().numpy()
        return [(self._key_at[r], float(x[r])) for r in rows[np.argsort(-x[rows], kind="stable")]]

    def held_keys(self) -> list:
        """Держимое по убыванию присутствия."""
        return [k for k, _x in self.window()]

    def chunk_members(self, key) -> list:
        """Один уровень разворота в том порядке, в каком части звучали: раньше та, чей след при закрытии целого слабее
        (членство `C` пишет закон следом событий на ключе мира, `wrap`: недавнее полнее — Howard & Kahana 2002; «что за чем»
        `E` копится по всем фразам и знакомые слова путает); пусто для конкретного."""
        if str(key) not in self._row:
            return []
        w = self.C[self._row[str(key)]]
        rows = (w > 0).nonzero().flatten()
        if rows.numel() == 0:
            return []
        pos = w[rows].cpu().numpy()
        rows = rows.cpu().numpy()
        return [self._key_at[i] for i in rows[np.argsort(pos, kind="stable")]]

    def concrete_members(self, key, _seen=None):
        """Конкретные ключи под целым на любой глубине, в порядке разворота (вид множества); конкретный отдаёт себя."""
        _seen = set() if _seen is None else _seen
        k = str(key)
        if k in _seen:
            return {}.keys()
        _seen.add(k)
        members = self.chunk_members(k) if k.startswith(("chunk:", "имя:")) else []
        if not members:
            return {k: None}.keys()
        out: dict = {}
        for m in members:
            out.update(dict.fromkeys(self.concrete_members(m, _seen)))
        return out.keys()

    def mass(self) -> float:
        """Синаптическая масса среды — «что за чем» и со-удержание (SHY: то, что день потенцирует, а ночь снимает)."""
        return float(self.E.sum() + self.A.sum())

    @property
    def seed(self) -> int:
        """Сид дома: проекция входов и шум зёрен — по нему."""
        return self._seed

    @property
    def lived_to(self) -> float:
        """Докуда среда прожита, с мира (`k·GRAIN_S`)."""
        return self._k * GRAIN_S

    # ── связка: все живые; среда оседает заново ──
    def to_dict(self) -> dict:
        rows = [r for r, k in enumerate(self._key_at) if k is not None]
        keep = set(rows)
        ph = np.angle(self.Z.cpu().numpy())
        E, Ed, A, C = (m.cpu().numpy() for m in (self.E, self.Ed, self.A, self.C))
        lvl, span, tag = (v.cpu().numpy() for v in (self.lvl, self.span, self.tag))
        lex = self.lex.cpu().numpy()
        key = self._key_at
        return {
            "n_units": self.n, "seed": self._seed,
            "nodes": {key[r]: np.round(ph[r] % TWO_PI, 6).tolist() for r in rows},
            "edges": [[key[i], key[j], float(E[i, j])] for i, j in np.argwhere(E > 0) if i in keep and j in keep],
            "delays": [[key[i], key[j], float(Ed[i, j])] for i, j in np.argwhere(E > 0) if i in keep and j in keep],
            "assoc": [[key[i], key[j], float(A[i, j])] for i, j in np.argwhere(A > 0) if i < j and i in keep and j in keep],
            "unfold": [[key[i], key[j], float(C[i, j])] for i, j in np.argwhere(C > 0) if i in keep and j in keep],
            "floors": {key[r]: int(lvl[r]) for r in rows if lvl[r] > 0},
            "sums": {key[r]: [np.real(lex[r]).tolist(), np.imag(lex[r]).tolist()] for r in rows if np.any(lex[r])},
            "spans": {key[r]: float(span[r]) for r in rows if span[r] > 0},
            "tagged": [key[r] for r in rows if tag[r] > 0],
            "labels": {k: v for k, v in self._labels.items() if k in self._row},
            "links": [[k, v[0], bool(v[1])] for k, v in self.link.items()],
            "born": int(self._born),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BeliefCore":
        inst = cls(n_units=int(d["n_units"]), seed=int(d["seed"]))
        torch, dev = torch_device()
        for k, ph in d["nodes"].items():
            inst._alloc(str(k), ph)
        for name, triples in (("E", d["edges"]), ("Ed", d["delays"]), ("A", d["assoc"]), ("C", d["unfold"])):
            M = getattr(inst, name)
            for a, b, w in triples:
                i, j = inst._row[str(a)], inst._row[str(b)]
                M[i, j] = float(w)
                if name == "A":
                    M[j, i] = float(w)
        for k, fl in d["floors"].items():
            inst.lvl[inst._row[str(k)]] = float(fl)
        for k, (re, im) in d["sums"].items():
            inst.lex[inst._row[str(k)]] = torch.as_tensor(np.asarray(re) + 1j * np.asarray(im), dtype=torch.complex64,
                                                          device=dev)
        for k, s in d["spans"].items():
            inst.span[inst._row[str(k)]] = float(s)
        for k in d["tagged"]:
            inst.tag[inst._row[str(k)]] = 1.0
        inst._labels = {str(k): str(v) for k, v in d["labels"].items()}
        inst.link = {str(k): (str(lead), bool(known)) for k, lead, known in d["links"]}
        inst._born = int(d["born"])
        inst._restructure()
        return inst
