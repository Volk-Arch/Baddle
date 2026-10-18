"""Поле мысли — СРЕДА (Игорь 10-07: «поле — среда, которую волны звука и зрения возмущают, интерферируют; релаксирует оно
потому, что само такое, а не функциями на нём»; «поле было построено на подавлении, а не на активации»). Состояние — волна
поля `H` (n осцилляторов): вход мира держит резонанс волны своего узла полным, пока длится, и течёт — соседнее
захватывается при резонансе; всё отпускает за τ; синапс «что за чем» `E`, со-удержание `A` и разворот целого `C` несут
отпущенное к приёмникам; след событий этажа держится окном этажа над ним (этажи времени — `_windows`). Узел (слово, имя,
вещь, место, целое) — СБОРКА: её волна `Z` — угол её суммы `lex` (инстар того, что в неё вошло, — Grossberg 1976), пока
суммы нет — волна рождения. ОДИН ЗАКОН ТОЖДЕСТВА
(`recall`, вход мира — `meet`): подсказка звучит популяции (область ⊕ этаж) тем же подавлением, что держит присутствие (LCA
— Rozell et al. 2008); узнана сборка, что выжила и ведёт мембрану, держа подсказку в своём бассейне; не узнан никто —
ВЕРБОВКА свободной, сборка помечена и падает, пока её не захватит второй вход (Frey & Morris 1997). Вход органа — вид вещи,
раскладка места — сила, как звук слова; чей вход идёт сейчас (`driven`), то и держит внимание и «где я»; что держит сама
мысль, не вход мира (`_inside`), то и зовёт взгляд шаблоном (`tuned`). СИНАПСЫ ЖИВУТ В ЗАКОНЕ ЗЕРНА: удивительное
появление входа мира — силой своего звука — связывается со следом прежних событий своего этажа («что за чем») и с частями
того же складывающегося целого (со-удержание — звезда целого; её форма — роль слова в теме, `star`); масштабирование тянет
синаптическую массу сборки к её сумме, вес, дошедший до нуля, обрезан — отдельной ночи нет (Turrigiano 2008; Tononi &
Cirelli 2014). Мысль — зажигания потока (`memory/thought`). Адрес узла — ключ органа; текст — метка рта.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from house.device import torch_device
from house.laws import FATIGUE_KEEP, HALF_SATURATED, MOMENT_S, OUT_OF_ORDINARY, TWO_PI, out_of_ordinary

#: релаксация сборки, с — синаптическая фасилитация (Mongillo, Barak & Tsodyks 2008: τ_F = 1.5 с), названа биологией до
#:   замера; окно этажа над словами — дольше в меру прожитой длины своих целых (`_windows`)
TAU_S = 1.5
#: зерно среды, с — зерно уха (три кадра улитки по 10 мс: тоньше ухо не различает); на нём и начала входов
GRAIN_S = 0.03
#: восстановление ресурса сборки, с — депрессия синапса (Tsodyks & Markram 1997: 0.45…0.8 с); миг присутствия тратит
#:   долю U = ½ ресурса (среднее U_SE ≈ 0.5) — состояние кончается за 0.3…0.7 с (Mazzucato et al. 2015: 0.3…0.7 с)
TAU_REC_S = 0.8
#: мембрана сборки, с (Dayan & Abbott 2001: 10…20 мс) — успевает осесть за зерно; шаг её Эйлера — четверть мембраны
TAU_M_S = 0.01
_M_STEPS = int(round(GRAIN_S / (0.25 * TAU_M_S)))
#: что остаётся от синапса за ночь — сон уменьшает синапсы на ~18 % (площадь контакта аксон–шипик: de Vivo et al. 2017;
#:   SHY — Tononi & Cirelli 2014)
NIGHT_KEEP = 0.82
#: проекции входа в фазы среды — матрица на (n, сид, ширина входа), одна на процесс
_R: dict = {}

#: области поля — по префиксу ключа органа; прочее — своя область
_AREAS = ("слово:", "имя:", "вещь:", "chunk:", "тело:", "место:")
WORD, NAME, THING, CHUNK, BODY, PLACE, OTHER = range(7)


class BeliefCore:
    def __init__(self, n_units: int = 256, seed: int = 42):
        self.n = int(n_units)
        self._seed = int(seed)
        self._row: dict[str, int] = {}                             # адрес → строка
        self._key_at: list = []                                    # строка → адрес (None — свободна)
        self._free: list = []
        self._labels: dict[str, str] = {}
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

    # ── вместилище ──
    def _alloc_tensors(self, cap: int) -> None:
        torch, dev = torch_device()
        old = self.Z
        k = 0 if old is None else old.shape[0]
        n = self.n
        new = {"Z": torch.zeros((cap, n), dtype=torch.complex64, device=dev),
               "lex": torch.zeros((cap, n), dtype=torch.complex64, device=dev),
               "area": torch.full((cap,), OTHER, dtype=torch.int64, device=dev),
               "live": torch.zeros(cap, dtype=torch.bool, device=dev)}
        for name in ("x", "u", "f", "dep", "trace", "ctx", "ign", "thru", "pull", "lvl", "span", "tag"):
            new[name] = torch.zeros(cap, dtype=torch.float32, device=dev)
        for name in ("E", "A", "C", "P"):
            new[name] = torch.zeros((cap, cap), dtype=torch.float32, device=dev)
        if old is not None:
            for name, t in new.items():
                src = getattr(self, name)
                if t.dim() == 2 and name in ("E", "A", "C", "P"):
                    t[:k, :k] = src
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
        for name in ("Z", "lex", "x", "u", "f", "dep", "trace", "ctx", "ign", "thru", "pull", "lvl", "span", "tag"):
            getattr(self, name)[ix] = 0
        for name in ("E", "A", "C"):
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
                self._row.pop(key)
                if key in self._labels:
                    self._labels.pop(key)
        self._restructure()

    def _z(self, phases):
        """Фазы → единичные фазоры на устройстве."""
        torch, dev = torch_device()
        xi = np.asarray(phases, dtype=float)[: self.n] % TWO_PI
        return torch.as_tensor(np.exp(1j * xi), dtype=torch.complex64, device=dev)

    def prepare(self, size: int):
        """Проекция входа ширины `size` — матрица по сиду среды (на видеокарте, если есть); строить дорого: вне замка ядра,
        под ним только читается. → матрица."""
        key = (self.n, self._seed, int(size))
        if key not in _R:
            R = np.random.default_rng(self._seed + 1).standard_normal((self.n, int(size))).astype(np.float32)
            torch, dev = torch_device()
            _R[key] = torch.as_tensor(R, device=dev) if dev.type == "cuda" else R
        return _R[key]

    def project(self, e) -> np.ndarray:
        """Вход (массив хоста или тензор устройства) → N фаз ∈ [0, 2π) — вход всякой волны в среду: слово, вид, место.
        Проекция принадлежит принимающей среде, по её сиду (переживает рестарт без сохранения): случайная проекция входа в
        популяцию (Dasgupta, Stevens & Navlakha 2017); единичный вход, `R @ e ~ N(0,1)`, tanh на размах
        (недомасштабированный вход свалил бы фазы в π)."""
        torch, _dev = torch_device()
        if isinstance(e, np.ndarray) or not hasattr(e, "numel"):
            e = np.asarray(e, dtype=np.float32)
            e = e / (np.linalg.norm(e) + 1e-9)
        else:
            e = e.reshape(-1).float()
            e = e / (torch.linalg.vector_norm(e) + 1e-9)
        R = self.prepare(e.shape[0])
        if isinstance(R, np.ndarray):
            y = R @ (e if isinstance(e, np.ndarray) else e.cpu().numpy())
        else:
            y = (R @ torch.as_tensor(e, device=R.device)).cpu().numpy()
        return ((np.tanh(y) + 1.0) * np.pi).astype(float)

    def project_rows(self, E):
        """Входы строками (k, D) → фазы (k, n) — тот же закон, что `project`, одной матрицей."""
        torch, _dev = torch_device()
        E = torch.as_tensor(E).float()
        E = E / torch.linalg.vector_norm(E, dim=1, keepdim=True).clamp_min(1e-9)
        R = self.prepare(E.shape[1])
        R = torch.as_tensor(R, device=E.device) if isinstance(R, np.ndarray) else R
        Y = E.to(R.device) @ R.T
        return (torch.tanh(Y) + 1.0) * float(np.pi)

    def __contains__(self, key) -> bool:
        return str(key) in self._row

    def phases(self, key) -> "np.ndarray | None":
        """→ фазы узла | None."""
        k = str(key)
        if k not in self._row:
            return None
        return np.angle(self.Z[self._row[k]].cpu().numpy()).astype(float) % TWO_PI

    def _restructure(self) -> None:
        """Строение сменилось — узлы, их коды или этажи: строение под потоком и общие оси — заново."""
        self._stale, self._ax = True, None

    # ── вербовка и захват ──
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

    def capture(self, key) -> None:
        """Сборку `key` захватил вход органа: вещь назвали, новая земля завербовала клетку места (новизна захватывает —
        Moncada & Viola 2007; Wang, Redondo & Morris 2010)."""
        self._capture(self._row[str(key)])

    def _sweep(self) -> None:
        """Помеченная и не захваченная сборка падает, когда её нет ни в присутствии, ни в следе событий своего этажа (контекст
        — тоже присутствие, Howard & Kahana 2002) и мир её не звучит."""
        torch, dev = torch_device()
        busy = torch.zeros_like(self.live)
        if self._src:
            busy[torch.as_tensor([s[0] for s in self._src], device=dev)] = True
        fell = self.live & (self.tag > 0) & (self.x <= 0) & (self.trace <= 0) & ~busy
        self._release(fell.nonzero().flatten().tolist())

    # ── тождество — один закон: присутствие под подсказкой ──
    def _axes(self):
        """Общая ось кодов СВОЕЙ популяции (область ⊕ этаж — тот же пул, где идёт подавление): средняя волна её живых,
        сжатая к нулю на шум своей выборки (James & Stein 1961: среднее N единичных фазоров несёт шум n/N; ось, не стоящая
        над ним, — ноль); у одиночной популяции (сердце) оси нет; общее тождества не несёт, и у каждой популяции оно своё
        (слова делят мало, целые — направление своих частей); живёт, пока строение то же (`_restructure`). → (строк, n):
        ось строки."""
        if self._ax is not None:
            return self._ax
        torch, _dev = torch_device()
        pop = torch.stack([self.area, self.lvl.round().long()], 1)
        uniq, inv = torch.unique(pop, dim=0, return_inverse=True)
        live = self.live.to(self.x.dtype)
        N = torch.zeros(uniq.shape[0], dtype=self.x.dtype, device=self.Z.device).index_add_(0, inv, live)
        m = torch.zeros((uniq.shape[0], self.n), dtype=self.Z.dtype, device=self.Z.device).index_add_(
            0, inv, self.Z * live[:, None].to(self.Z.dtype)) / N.clamp_min(1.0)[:, None]
        shrink = (1.0 - (self.n / N.clamp_min(1.0)) / m.abs().pow(2).sum(1).clamp_min(1e-12)).clamp(min=0.0)
        self._ax = (m * shrink[:, None])[inv] * live[:, None].to(self.Z.dtype)
        return self._ax

    def _lca(self, b, G, lam, u):
        """LCA — разреженное объяснение (Rozell, Johnson, Baraniuk & Olshausen 2008): мембрана `u` тянется к отклику `b` за
        вычетом торможения выживших в меру ПОЛОЖИТЕЛЬНОГО перекрытия их волн `G` (закон Дейла — King, Zylberberg & DeWeese
        2013); выживает выступившее над `lam` и держит свою амплитуду до насыщения; оседает за зерно (`TAU_M_S`). →
        (мембрана, присутствие ∈ [0, 1])."""
        torch, _dev = torch_device()
        a = torch.where(u > lam, u.clamp(max=1.0), torch.zeros_like(u))
        for _ in range(_M_STEPS):
            u = u + 0.25 * ((b - G @ a) - u)
            a = torch.where(u > lam, u.clamp(max=1.0), torch.zeros_like(u))
        return u, a

    def _cue(self, cue):
        """Подсказка — волна (комплексная) или фазы (единичными фазорами) — мощностью одной полной сборки (|c|²/n = 1)."""
        torch, dev = torch_device()
        if hasattr(cue, "numel"):
            c = cue.to(dev) if cue.is_complex() else torch.exp(1j * cue.to(dev).double()).to(torch.complex64)
        else:
            c = np.asarray(cue)
            c = (torch.as_tensor(c, dtype=torch.complex64, device=dev) if np.iscomplexobj(c) else self._z(c))
        c = c.to(torch.complex64)
        return c * (float(np.sqrt(self.n)) / torch.linalg.vector_norm(c).clamp_min(1e-12))

    def _settle(self, rows, c, live: bool = False):
        """Подсказка `c` звучит популяции `rows` тем же подавлением, что держит присутствие (`_presence`: коды против своей
        оси, бар — шум суперпозиции 2σ и пол слышимости 1/√n): с покоя или — `live` — в ЖИВУЮ популяцию, где к отклику
        прибавлен КОНТЕКСТ — поток одного зерна от того, что держат входы мира (место, только что виденное и услышанное), к
        сборке, кроме неё самой (вещь, с которой глаз ушёл, держится собой, а не контекстом); не мысль: блуждая, она подняла бы
        родню из чужого места (вещь в месте — Gaffan 1994); кто не выступил над баром, не выступит и в подавлении
        (торможение только тормозит). → (строки выступивших, их отклик на подсказку, их контекст над рядом популяции, мембрана,
        присутствие)."""
        torch, _dev = torch_device()
        Zc = self.Z[rows] - self._axes()[rows]
        b = (Zc.conj() @ c).real / self.n
        if live:                                                   # контекст — что предъявляет мир: держимое входов мира
            xw = torch.zeros_like(self.x)
            if self._src:
                src = torch.as_tensor(sorted({s[0] for s in self._src}), device=self.x.device)
                xw[src] = self.x[src]
            ctx = (self.P.T @ xw)[rows] - self.P[rows, rows] * xw[rows]
        else:
            ctx = torch.zeros_like(b)
        drive = b + ctx - self.f[rows] if live else b             # живая — с током адаптации: пройденное только что устало
        lam = max((OUT_OF_ORDINARY / 1.4826) / float(np.sqrt(2.0 * self.n)), self.x_min)
        on = drive > lam
        ord_ctx = out_of_ordinary(ctx.cpu().numpy()) if live and ctx.numel() else 0.0
        rows, Zc, b, ctx, drive = rows[on], Zc[on], b[on], ctx[on], drive[on]
        if rows.numel() == 0:
            return rows, b, ctx - ord_ctx, b, b
        G = ((Zc.conj() @ Zc.T).real / self.n).clamp(min=0.0)
        G.fill_diagonal_(0.0)
        u, a = self._lca(drive, G, lam, torch.zeros_like(drive))
        return rows, b, ctx - ord_ctx, u, a

    def _population(self, area: int, floor: "int | None"):
        m = self.live & (self.area == area)
        if floor is not None:
            m &= self.lvl == float(floor)
        return m.nonzero().flatten()

    def recall(self, area: int, cue, floor: "int | None" = None, basin: "float | None" = HALF_SATURATED,
               besides=(), scene: bool = True) -> tuple:
        """ТОЖДЕСТВО — один закон для слова, имени, вещи, места и целого: подсказка `cue` звучит популяции области `area` (на
        этаже `floor`) подавлением присутствия (`_settle`), и узнана сборка, что выжила и ведёт мембрану; иначе «никто» — вход
        вербует свою: узнавание, которое всегда что-то узнаёт, — не узнавание. Первые сборки этажа узнаются как всякие.
        Чем узнана — от рода входа. ТОЧНЫЙ код (слово двери текста, целое: тот же звук — тот же код) держит подсказку в своём
        БАССЕЙНЕ — присутствие выше `basin` (½ — сходимость на один аттрактор): «ток» не «кот». ГРАДУИРОВАННЫЙ вход (`basin`
        None — вид вещи, форма имени: тот же предмет в другой раз, та же лексема в другой форме похожи лишь отчасти) звучит в
        ЖИВУЮ популяцию, и ведущий узнан, если сама подсказка стоит над экстремумом шанса N кодов популяции (σ·√(2 ln N),
        σ = 1/√(2n) — Gumbel 1958; не ниже бара дома); вход, что живёт в СЦЕНЕ (`scene`: вид вещи — она в месте, Gaffan 1994;
        Komorowski et al. 2009), зовёт второго свидетеля — контекст, поток от того, что держат входы мира, выносит ведущего из
        ряда популяции (`out_of_ordinary`): вид родню не различает (V·60), вне контекста встреча роет новую (b1c83c4e); форму
        имени слышат вне сцены — второй свидетель там ОТЛИЧИЕ: подсказка у ведущего выступает из ряда остальных кодов
        популяции (бар дома без него — Hampel 1974): звук основы (Marslen-Wilson et al. 1994), а не общие фонемы — коды слов
        не случайны, и шанс N случайных кодов для них низок. Что держит продолжающийся вход (`besides`), — настоящее, не
        память. Только чтение. → (ключ | None, присутствие ведущей)."""
        pop = self._population(area, floor)
        if besides:
            own = {self._row[str(k)] for k in besides if str(k) in self._row}
            pop = pop[[int(r) not in own for r in pop.tolist()]]
        rows, b, ctx, u, a = self._settle(pop, self._cue(cue), live=basin is None)
        if rows.numel() == 0:
            return None, 0.0
        j = int(u.argmax())
        v = float(a[j])
        if basin is None:
            n_pop = max(2, int(pop.numel()))
            bar = max(OUT_OF_ORDINARY / 1.4826, float(np.sqrt(2.0 * np.log(n_pop)))) / float(np.sqrt(2.0 * self.n))
            if scene:
                second = float(ctx[j]) > 0.0
            else:
                b_all = ((self.Z[pop] - self._axes()[pop]).conj() @ self._cue(cue)).real / self.n
                rest = b_all[pop != rows[j]].cpu().numpy()
                second = rest.size > 0 and float(b[j]) > out_of_ordinary(rest)
            return (self._key_at[int(rows[j])], v) if float(b[j]) > bar and second else (None, v)
        return (self._key_at[int(rows[j])], v) if v > float(basin) else (None, v)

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

    def _lay(self, r: int, cue) -> None:
        """Вход ложится в сумму сборки `r`; волна — угол суммы."""
        self.lex[r] += cue
        self.Z[r] = self.lex[r] / self.lex[r].abs().clamp_min(1e-12)
        self._restructure()

    # ── вход мира в популяцию ──
    def meet(self, area: int, phases, floor: "int | None" = None, basin: "float | None" = HALF_SATURATED,
             besides=()) -> str:
        """НАЧАЛО ВХОДА МИРА — звук слова, взгляд на вещь, вид места — звучит популяции области `area` законом тождества
        (`recall`; `basin` — его бассейн): узнана — та же сборка, и отдельный вход её захватывает; не узнал никто — новая
        дорожка волной входа, помеченная (`_recruit`): падает, если её не захватит второй вход. Волну сборки копит её сумма,
        пока вход звучит (`sound`). → ключ."""
        key, _v = self.recall(area, phases, floor, basin, besides)
        if key is None:
            return self._recruit(_AREAS[area], phases)
        self._capture(self._row[key])
        return key

    def recruit(self, area: int, phases) -> str:
        """Новая дорожка области `area` волной `phases` — там, где новизну решил орган своим ответом (клетка места: `read`
        `PlaceFloor`); помечена, пока вход её не захватит. → ключ."""
        return self._recruit(_AREAS[area], phases)

    # ── слово ──
    def hear(self, phases, label: "str | None" = None) -> str:
        """Слово: начало его звука — вход популяции форм (`meet`, этаж 0): формы одного звука — примеры одной сборки, её волна
        — угол их суммы; новая — в поле сразу (повтор в том же предложении её найдёт). Метка — сказанное о ней последним.
        → ключ."""
        key = self.meet(WORD, phases, 0)
        if label:
            self._labels[key] = str(label)
        return key

    def _present_of(self, w):
        """Вес выбора среди членов `w` — что присутствует сейчас поверх выученного: покой — пол слышимости, подъём —
        присутствие (Dell 1986: частота задаёт покой, контекст — подъём)."""
        return w * (self.x + self.x_min)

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

    # ── имя — лексема: формы, собранные миром ──
    def lexeme_learn(self, lex, member: str, phases, weight: float = 1.0) -> str:
        """Форма в имя: волна (весом удержания вещи) — в сумму, форма — член разворота; волна имени — угол суммы; названное
        захвачено — и имя, и форма; `lex` None — имя рождается. → ключ имени."""
        if lex is not None and str(lex) in self._row and str(lex).startswith("имя:"):
            r = self._row[str(lex)]
        else:
            lex = self._recruit("имя:", phases)
            r = self._row[lex]
        m = self._row[str(member)] if str(member) in self._row else self._alloc(str(member), phases)
        self.lvl[r] = max(float(self.lvl[r]), 1.0 + float(self.lvl[m]))   # этаж над формой (Levelt, Roelofs & Meyer 1999)
        self._lay(r, float(weight) * self._z(phases))
        self.C[r, m] += float(weight)
        self._capture([r, m])
        return str(lex)

    def lexeme_of_sound(self, phases) -> "str | None":
        """Имя по звуку формы — чтение: та лексема, чьи формы звучат с ней (`recall` градуированно, вне сцены), — неслышанная
        форма узнаётся основой. Называние им не пользуется: один звук имён не сливает. → ключ имени | None."""
        return self.recall(NAME, phases, basin=None, scene=False)[0]

    def lexeme_of(self, key) -> "str | None":
        """Имя формы — то, что присутствует сейчас поверх выученного (`_present_of`); имени нет — None."""
        k = str(key)
        if k not in self._row:
            return None
        w = self._present_of(self.C[:, self._row[k]] * (self.area == NAME))
        return self._key_at[int(w.argmax())] if bool((w > 0).any()) else None

    # ── вход и держимое области ──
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

    # ── среда: входы мира и закон ──
    @property
    def x_min(self) -> float:
        """Пол слышимости сборки: флуктуация n осцилляторов в покое, 1/√n."""
        return 1.0 / float(np.sqrt(self.n))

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
                    s[3] = s[3] + self._z(phases)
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

    @property
    def seed(self) -> int:
        """Сид дома: проекция входов и шум зёрен — по нему."""
        return self._seed

    @property
    def lived_to(self) -> float:
        """Докуда среда прожита, с мира (`k·GRAIN_S`)."""
        return self._k * GRAIN_S

    def wake_at(self, t: float, slept: float = 0.0) -> None:
        """Среда просыпается в час мира `t` (с) после `slept` с сна: ночь понизила синапсы (`_night`), быстрое отдохнуло до
        покоя; зёрна до `t` не живутся, активность и след событий погасли, недозвучавшие входы мира и тела кончились."""
        if slept > 0.0:
            self._night()
        self._k = int(np.floor(float(t) / GRAIN_S + 1e-6))
        self._src, self._aff = [], []
        self.H.zero_()
        for name in ("x", "u", "f", "dep", "trace", "ctx", "ign", "thru", "pull"):
            getattr(self, name).zero_()

    def _speech(self):
        """РЕЧЬ — живые слова и их целые: то, что складывают ключи мира (точка, абзац, реплика); вид вещи и место —
        присутствие без своего ключа: целого не складывают (эпизод — из чего предложение сложено, `docs/principles.md`).
        → маска строк."""
        return self.live & ((self.area == WORD) | (self.area == CHUNK))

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

    def _flow(self) -> None:
        """СТРОЕНИЕ среды (на смене узлов, разворота или волны узла; синапсы растут в зерне и строения не меняют): живые,
        перекрытия их кодов против общей оси (`_axis`) внутри этажа, целые и их части, пары одного этажа, чьи синапсы растут,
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

    def _presence(self, H):
        """Присутствие — РАЗРЕЖЕННОЕ ОБЪЯСНЕНИЕ волны сборками, подавлением (`docs/fep-subtractive-derivation.ru.md`: паттерн
        — то, что не подавлено; `_lca`): мембрана `u` сборки тянется к её резонансу с волной за вычетом торможения выживших
        соседей СВОЕГО ЭТАЖА — слово объясняется среди слов, целое среди целых; этаж этажа не гасит (предиктивное кодирование,
        ART — Rao & Ballard 1999, Grossberg 2013); общая ось кодов вне конкуренции; выживает выступившее над шумом
        суперпозиции 2σ(|H|) и над полом слышимости 1/√n; усталость пройденного `f` — ток адаптации мембраны. Конкуренция —
        одна, это она. → присутствие ∈ [0, 1]."""
        torch, _dev = torch_device()
        geo = self._geo
        b = (geo.Zc.conj() @ H).real / self.n
        noise = H.abs().pow(2).sum().sqrt() / (self.n * float(np.sqrt(2.0)))
        lam = torch.clamp((OUT_OF_ORDINARY / 1.4826) * noise, min=self.x_min)
        u, a = self._lca(b - self.f, geo.G, lam, self.u)
        self.u.copy_(u * geo.live)
        return a * geo.live

    def _grain_law(self):
        """Закон зерна среды. Состояние — волна поля `H`: отпускает за τ; присутствие — её разреженное объяснение сборками
        (`_presence`) — окно держимого: оно осыпается само, и новая тема его рассыпает. Отпущенное тянет получателей по синапсам
        (вбок, вниз и вверх по этажам, к со-удержанным), тело — своей афферентной силой (`afferent`), в меру места (полная
        сборка не берёт) и РЕСУРСА: быстрого — депрессия, кончающая состояние за доли секунды (`TAU_REC_S`), и медленного —
        усталость пройденного (`FATIGUE_KEEP` за миг: отдых ~20 с), что делит тягу средней усталостью популяции (адаптация
        уравнивает средние ответы — Benucci, Saleem & Carandini 2013). Мысль, что держит себя сама, кончается усталостью
        ЦЕЛОГО: его тратит каждая пройденная часть сполна, и уставшее целое гасит своих — и отдачу, и приём (общий порог
        единицы — Russo & Treves 2012; медленный калиевый ток UP-состояния — Compte et al. 2003). Получатели соревнуются только
        в присутствии — подавлением (`_presence`): второго закона конкуренции нет. ПОТОК — по трём синапсам на каждом зерне:
        «что за чем» `E`, разворот `C` в обе стороны и со-удержание `A`; синапс — в квадрате своей специфичности: вход `k`
        делится на всех, кто в него ведёт, — хаб берёт мало; строка — на единицу. ПЛАСТИЧНОСТЬ — свойство среды (Хебб 1949;
        STDP — Bi & Poo 1998): СОБЫТИЕ — вход, что мир предъявил с этого зерна, весом своей неожиданности `1 − u` (чего
        мембрана до прихода не предсказала: предсказание — предактивация, Rao & Ballard 1999; ожиданное не учит — Rescorla &
        Wagner 1972) и силы своего звука (`_heft`); «что за чем» — от СЛЕДА прежних событий своего этажа к нему (контекст
        тает за окно этажа над ним — Howard & Kahana 2002; `_windows`); целое, прозвучав, закрывает цепь своих частей;
        со-удержание — ЗВЕЗДА ЦЕЛОГО: с тем, что в следе цепи, — частями того же складывающегося целого (предмет не становится
        хабом от со-присутствия всего этажа) и видом и местом рядом (их след ключ речи не закрывает — `_speech`), единица на
        событие, деленная в меру их следа (гетеросинаптическая норма — Chistiakova et al. 2014); своя мысль и тело синапсов
        не растят. Среда — НАКАЧКА (Игорь 10-08: «мысли в тихой комнате не
        затухают»): мощность постоянна, одна полная сборка (|H|²/n = 1 — Raichle & Mintun 2006); когерентна её доля
        s = ΣJ²/(ΣJ² + J0²) (нормировка с полунасыщением на полу слышимости — Carandini & Heeger 2012), прочее — флуктуация n
        осцилляторов (Mazzucato et al. 2015). ЗАЖИГАНИЕ — сборка, пересёкшая порог подавления в этом зерне не входом мира (Dehaene &
        Changeux 2011); зажжённое невосприимчиво, пока след его зажигания не упал под пол слышимости (ресурс
        восстанавливается за `TAU_REC_S`; рефрактерность после зажигания — Raymond, Shapiro & Arnell 1992); ПРОДОЛЖАЕТ
        прежние зажигания, если подача, пришедшая к нему через них, стоит над случайным толчком флуктуации (2σ — бар дома):
        два чтения одной накачки. Зерно — запись (`house.device`): до входа мира и после — два графа на строение среды. →
        (до, после)."""
        from house.device import capture
        torch, dev = torch_device()
        cap = self.x.shape[0]
        keep = float(np.exp(-GRAIN_S / TAU_S))
        J0 = self.x_min * (1.0 - keep) / GRAIN_S                    # тяга сборки на полу слышимости по полному синапсу
        rec = float(np.exp(-GRAIN_S / TAU_REC_S))
        a = SimpleNamespace(free=torch.zeros(cap, dtype=self.x.dtype, device=dev), aff=torch.zeros(cap, dtype=self.x.dtype,
                            device=dev), aff_at=(), p=torch.zeros((), dtype=torch.float64, device=dev),
                            rand=torch.zeros(self.n, dtype=torch.float64, device=dev), out=None, graph=None)
        b = SimpleNamespace(H=torch.zeros_like(self.H), alpha=torch.zeros(cap, dtype=self.x.dtype, device=dev),
                            xs=torch.zeros(cap, dtype=self.x.dtype, device=dev), out=None, graph=None)

        def before(io):
            x0 = self.x.clone()
            geo = self._geo
            S = self.E + self.A + geo.V + geo.V.T
            w = S * S / S.sum(0).clamp_min(1e-12)[None, :]
            self.P.copy_(w / w.sum(1, keepdim=True).clamp_min(1e-12))
            awake = 1.0 - (geo.whole.T @ self.f) / geo.whole_n         # бодрость целого, где узел — часть
            out = x0 * ((1.0 - keep) / GRAIN_S) * awake
            o = (self.Z.conj() @ self.H).real / self.n
            fm = (self.f * geo.live).sum() / geo.live_n                # гомеостаз популяции: средняя тянет вполовину,
            homeo = torch.where(self.f > 0, fm / (fm + self.f).clamp_min(1e-12), torch.ones_like(self.f))   # отдохнувший — вся
            gate = io.free * (1.0 - x0) * (1.0 - self.dep) * homeo * awake / (1.0 + io.p)
            J = (self.P.T @ out + io.aff * J0 * (1.0 - o).clamp(min=0.0)) * gate
            through = (self.P.T @ (out * self.ign)) * gate             # тяга через прежние зажигания
            jj = (J * J).sum()
            s = jj / (jj + J0 * J0)
            D = self.Z.T @ (J * GRAIN_S).to(self.Z.dtype)
            kH = self.H * keep
            dd = D.abs().pow(2).sum()
            bb = (kH.conj() * D).real.sum()
            room = self.n * (1.0 - keep * keep)    # подача: столько, сколько отпускает одна полная сборка (|H|²/n = 1)
            g = torch.where(dd > 0, (torch.sqrt(bb * bb + dd * room * s) - bb) / dd.clamp_min(1e-30), torch.zeros_like(dd))
            # флуктуация — остаток накачки волной случайных фаз; её толчок по коду сборки — σ = √((1 − s)·room)/(n√2)
            xi = torch.exp(1j * TWO_PI * io.rand)
            # подача через прежние зажигания за зерно и стационарный толчок флуктуации на код (2σ — бар дома): приёмник
            #   копит обе с утечкой волны — когерентное складывается, случайное — блужданием, σ/√(1 − keep²)
            bar = (OUT_OF_ORDINARY / 1.4826) * torch.sqrt((1.0 - s) * room / 2.0) / self.n / float(np.sqrt(1.0 - keep * keep))
            return x0, through * (GRAIN_S * g), J * (GRAIN_S * g), bar, kH + D * g + (
                xi * torch.sqrt((1.0 - s) * room / self.n).double()).to(self.H.dtype)

        def after(io):
            x0, drive, total, bar, _H = a.out
            self.H.copy_(io.H)
            u0 = self.u.clone()                                        # предсказание — мембрана до прихода
            x = self._presence(io.H)
            self.x.copy_(x)
            geo = self._geo
            # ресурс сборки: быстрый — депрессия (миг присутствия тратит долю U = ½, восстановление за `TAU_REC_S`);
            #   медленный — один закон узлов мысли и актов тела (`FATIGUE_KEEP` за миг: отдых ~20 с); целое тратит каждая его
            #   пройденная часть сполна (часть тратит целое — Rabinovich et al. 2014)
            moments = GRAIN_S / MOMENT_S
            self.dep.copy_((self.dep + HALF_SATURATED * x * (1.0 - self.dep) * moments
                            - self.dep * (GRAIN_S / TAU_REC_S)).clamp(0.0, 1.0))
            spent = (x + geo.V @ x).clamp(max=1.0)
            self.f.copy_((self.f * FATIGUE_KEEP ** moments + spent * moments * (1.0 - FATIGUE_KEEP)).clamp(max=1.0))
            # пластичность: удивительное появление входа мира. «Что за чем» — от КОНТЕКСТА событий своего этажа: он тает за
            #   окно своего этажа и сдвигается каждым событием этажа в меру его неожиданности (TCM — Howard & Kahana 2002).
            #   Со-удержание — ЧЛЕНСТВО в складывающемся целом: след держится окном этажа над ним, пока целое не прозвучит и не
            #   закроет цепь своих частей; единица события делится между частями в меру их следа (звезда предложения).
            #   Звучащий вход сам себе контекст: его след полон, пока он звучит (место — всё время визита)
            alpha = io.alpha * (1.0 - u0.clamp(0.0, 1.0))
            born = (x - x0).clamp(min=0.0) * alpha
            ev = (alpha > 0.0).to(x.dtype)
            sounding = (1.0 - a.free) * geo.live
            self.E.add_(self.ctx[:, None] * geo.same * alpha[None, :])
            co = self.trace[:, None] * geo.same
            dA = co * (born / co.sum(0).clamp_min(1e-12))[None, :]
            self.A.add_(dA + dA.T)
            drift = (geo.same @ alpha).clamp(max=1.0)                  # события своего этажа сдвигают контекст
            closed = (geo.V.T @ ev).clamp(max=1.0)                     # прозвучавшее целое закрывает цепь своих частей
            cx = self.ctx * geo.ckeep * (1.0 - drift) * (1.0 - closed)
            cx = cx * (cx >= self.x_min)
            self.ctx.copy_(torch.maximum(cx + ev * (1.0 - cx), sounding))
            tr = self.trace * geo.tkeep * (1.0 - closed)
            tr = tr * (tr >= self.x_min)                               # след ниже пола слышимости — вне контекста
            self.trace.copy_(torch.maximum(tr + ev * (1.0 - tr), sounding))
            io.xs.add_(x)                                              # присутствие звучащих — инстару отрезка (`_instar`)
            # зажигание: порог подавления пересечён не входом мира, след прежнего зажигания угас; продолжает — подача через
            #   прежние зажигания над толчком флуктуации
            # зажигание читается трижды из одной накачки: ПРОДОЛЖАЕТ — подача через прежние зажигания стоит над толчком
            #   флуктуации; ВЕДОМО — вся подача стоит над ним, но пришла не через бой (тело, вход мира: внимание захвачено);
            #   ИСКРА — ни то ни другое
            self.thru.copy_(self.thru * keep + drive)
            self.pull.copy_(self.pull * keep + total)
            lit = (x0 <= 0.0) & (x > 0.0) & (a.free > 0.0) & (self.ign < self.x_min)
            go = lit & (self.thru > bar)
            led = lit & ~go & (self.pull > bar)
            self.ign.copy_(torch.where(lit, torch.ones_like(x), self.ign * rec))
            return lit.to(torch.int8) + go.to(torch.int8) + 2 * led.to(torch.int8)

        a.body, b.body = before, after
        capture(a, before, (self.P,))
        capture(b, after, (self.H, self.u, self.x, self.dep, self.f, self.E, self.A, self.trace, self.ctx, self.ign,
                           self.thru, self.pull, b.xs))
        return a, b

    def _instar(self, on, xs) -> None:
        """ИНСТАР (Grossberg 1976): сумма звучавшей сборки копит вход мира в меру своего присутствия — средним присутствием
        за предъявление (`xs` — сумма присутствия по зёрнам отрезка, делённая на зёрна всего входа): единица суммы — одно
        полное предъявление, у слова, вещи и целого (вход, что длился, — фазой суммы своих волн); волна — угол суммы
        (переписывается, лишь когда вход — не её волна)."""
        for r, k0, k1, zin in on:
            w = float(xs[r]) / (k1 - k0)
            if not w > 0.0:
                continue
            z = self.Z[r] if zin is None else zin / zin.abs().clamp_min(1e-12)
            self.lex[r] += w * z
            if zin is not None and self._k >= k1 and float((z - self.Z[r]).abs().max()) > 1e-3:
                self.Z[r] = self.lex[r] / self.lex[r].abs().clamp_min(1e-12)
                self._restructure()

    def _night(self) -> None:
        """НОЧЬ — понижение синапсов во сне (SHY — Tononi & Cirelli 2014): всё слабеет пропорционально (`NIGHT_KEEP` — de Vivo
        et al. 2017). Последовательности прожитого («что за чем») сон проигрывает и хранит (реплей — Wilson & McNaughton 1994;
        Ji & Wilson 2007): они стоят в своих долях. Со-удержание отбирается вниз: ставшее слабее одного полного события —
        то, что выстроило одно случайное событие, — обрезано; повторённое стоит (down-selection)."""
        self.E.mul_(NIGHT_KEEP)
        self.A.mul_(NIGHT_KEEP)
        self.A.masked_fill_(self.A < 1.0, 0.0)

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

    def live_to(self, t: float, pressure: float = 0.0) -> list:
        """Среда живёт до `t` с мира зёрнами; входы мира держат свои сборки, сумма звучавших копит вход (`_instar`); приём
        потока делится на 1 + давление сна дома `pressure` (насыщенные синапсы хуже различают — SHY, Tononi & Cirelli
        2014); масштабирование — член закона зерна; помеченное и упавшее уходит (`_sweep`). → [(с мира, [(ключ, чтение)])] —
        зажигания по зёрнам: 1 — искра, 2 — продолжает, 3 — ведомо."""
        torch, dev = torch_device()
        k_to = int(np.floor(float(t) / GRAIN_S + 1e-6))
        if k_to <= self._k:
            return []
        from house.device import replay
        self._flow()
        if self._law is None:
            self._law = self._grain_law()
        before, after = self._law
        before.p.fill_(float(pressure))
        root_n = float(np.sqrt(self.n))
        k_first, lit = self._k, []
        while self._k < k_to:
            world = {b for s in self._src + self._aff for b in (s[1], s[2])}
            k_next = min([b for b in world if self._k < b < k_to], default=k_to)
            on = [s for s in self._src if s[1] <= self._k < s[2]]
            clamp = torch.zeros_like(self.live)
            if on:
                clamp[torch.as_tensor([s[0] for s in on], device=dev)] = True
            free = (~clamp & self.live).float()
            ci = clamp.nonzero().flatten()
            Zs = self.Z[ci]                                       # вход мира отрезка: его коды и обратные перекрытия
            starts = {s[0] for s in self._src if s[1] == self._k}
            new = torch.as_tensor([int(r) in starts for r in ci.tolist()], dtype=after.alpha.dtype, device=dev)
            new = new * self._heft(ci)                            # событие — силой своего звука
            Gi = torch.linalg.pinv((Zs.conj() @ Zs.T).real / self.n, hermitian=True)
            body: dict = {}
            for r, k0, k1, a in self._aff:                     # строку тянут все её входы разом, до размаха среды
                if k0 <= self._k < k1:
                    body[r] = (body[r] if r in body else 0.0) + a
            held = tuple(sorted((r, min(root_n, a)) for r, a in body.items()))
            if held != before.aff_at:                          # афферент ложится в запись, лишь когда сменился
                v = np.zeros(before.aff.shape[0], dtype=np.float32)
                for r, a in held:
                    v[r] = a
                before.aff.copy_(torch.from_numpy(v))
                before.aff_at = held
            before.free.copy_(free)
            after.xs.zero_()
            k_seg = self._k
            for k in range(self._k, k_next):
                t_k = (k + 1) * GRAIN_S
                # флуктуация: зерно мира и сид дома задают её фазы (нарезка времени её не меняет)
                gen = torch.Generator(device=dev).manual_seed(self._seed * 1_000_003 + int(round(float(t_k) / GRAIN_S)))
                before.rand.copy_(torch.rand(self.n, generator=gen, device=dev, dtype=torch.float64))
                H = replay(before)[-1]
                o = (Zs.conj() @ H).real / self.n                      # вход мира: резонанс своих узлов — единица, всех разом
                after.H.copy_(H + Zs.T @ (Gi @ (1.0 - o)).to(self.Z.dtype))
                after.alpha.zero_()                                     # событие — вход, что мир предъявил с этого зерна
                if k == k_seg:
                    after.alpha[ci] = new
                lit.append(replay(after).clone())
            self._k = k_next
            self._instar(on, after.xs)
            if k_next in world:                                        # граница входа — час мира: упавшее уходит, волны сумм
                self._sweep()                                          #   кончившихся входов переписаны инстаром
            self._flow()
        # вход, кончившийся сейчас, продолжит следующий кадр; кончившийся раньше держится, пока держится его сборка (`driven`)
        x = self.x.cpu().numpy()
        self._src = [s for s in self._src if s[2] >= self._k or x[s[0]] > 0.0]
        self._aff = [s for s in self._aff if s[2] > self._k]
        codes = torch.stack(lit).cpu().numpy()
        out = [((k_first + i + 1) * GRAIN_S, [(self._key_at[j], int(row[j])) for j in np.flatnonzero(row)])
               for i, row in enumerate(codes)]
        return out

    # ── держимое — чтение среды ──
    def window(self) -> list:
        """Держимое — присутствие, пережившее подавление, — по убыванию (равные — порядком строк): [(ключ, присутствие)]."""
        rows = (self.x > 0).nonzero().flatten().cpu().numpy()
        x = self.x.cpu().numpy()
        return [(self._key_at[r], float(x[r])) for r in rows[np.argsort(-x[rows], kind="stable")]]

    def held_keys(self) -> list:
        """Держимое по убыванию присутствия."""
        return [k for k, _x in self.window()]

    # ── абстракция ──
    def chunk_members(self, key) -> list:
        """Один уровень разворота в порядке цепи «что за чем»: раньше тот, кому меньше членов предшествует (сумма `E` от членов
        к нему); пусто для конкретного."""
        if str(key) not in self._row:
            return []
        rows = (self.C[self._row[str(key)]] > 0).nonzero().flatten()
        if rows.numel() == 0:
            return []
        pos = self.E[rows][:, rows].sum(0).cpu().numpy()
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

    def mass(self) -> float:
        """Синаптическая масса среды — «что за чем» и со-удержание (SHY: то, что день потенцирует, а ночь снимает)."""
        return float(self.E.sum() + self.A.sum())

    # ── связка: все живые; среда оседает заново ──
    def to_dict(self) -> dict:
        rows = [r for r, k in enumerate(self._key_at) if k is not None]
        keep = set(rows)
        ph = np.angle(self.Z.cpu().numpy())
        E, A, C = (m.cpu().numpy() for m in (self.E, self.A, self.C))
        lvl, span, tag = (v.cpu().numpy() for v in (self.lvl, self.span, self.tag))
        lex = self.lex.cpu().numpy()
        key = self._key_at
        return {
            "n_units": self.n, "seed": self._seed,
            "nodes": {key[r]: np.round(ph[r] % TWO_PI, 6).tolist() for r in rows},
            "edges": [[key[i], key[j], float(E[i, j])] for i, j in np.argwhere(E > 0) if i in keep and j in keep],
            "assoc": [[key[i], key[j], float(A[i, j])] for i, j in np.argwhere(A > 0) if i < j and i in keep and j in keep],
            "unfold": [[key[i], key[j], float(C[i, j])] for i, j in np.argwhere(C > 0) if i in keep and j in keep],
            "floors": {key[r]: int(lvl[r]) for r in rows if lvl[r] > 0},
            "sums": {key[r]: [np.real(lex[r]).tolist(), np.imag(lex[r]).tolist()] for r in rows if np.any(lex[r])},
            "spans": {key[r]: float(span[r]) for r in rows if span[r] > 0},
            "tagged": [key[r] for r in rows if tag[r] > 0],
            "labels": {k: v for k, v in self._labels.items() if k in self._row},
            "born": int(self._born),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BeliefCore":
        inst = cls(n_units=int(d["n_units"]), seed=int(d["seed"]))
        torch, dev = torch_device()
        for k, ph in d["nodes"].items():
            inst._alloc(str(k), ph)
        for name, triples in (("E", d["edges"]), ("A", d["assoc"]), ("C", d["unfold"])):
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
        inst._born = int(d["born"])
        inst._restructure()
        return inst
