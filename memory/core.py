"""Поле мысли — СРЕДА (Игорь 10-07: «поле — среда, которую волны звука и зрения возмущают, интерферируют; релаксирует оно
потому, что само такое, а не функциями на нём»). ЯДРО — волна, три закона и одно отношение; всё прочее — записи органов и
чтения (как ядро goldlab: одна формула мира и одно отношение, Игорь 10-22).

    волна входа    z = exp(iπ(1 + tanh(R·ê)))                       R ~ N(0, 1) по сиду среды (`project`)
    объяснение     b = Re⟨Z − ā, c⟩/n;   u ← u + ¼(b + ctx − f − G·a − u),   a = [u > λ]·min(u, 1)       (LCA, `_settle`)
                   ведущая ОБЪЯСНЯЕТ вход всегда, если выжил хоть кто-то; она и есть вход, если b > √(2 ln N)/√(2n) и
                   контекст мира выносит её из ряда (`explain`); присутствие — тот же закон на волне поля (`_presence`)
    шаг поля       H′ = κH + g·Σ J·Z + ξ·√((1 − s)·room/n),   κ = e^(−Δ/τ);   вход мира держит свой резонанс единицей
                   J = gate·Pᵀ(x(1 − κ)/Δ),   P = строки (W∘W / Σ_вход W),   W = E + A + C + Cᵀ          (`_grain_law`)
    рост синапсов  на появлении входа мира (событие α = неожиданность · сила звука):
                   E_ij += ctx_i·α_j — что за чем, с ЗАДЕРЖКОЙ d_ij — средним интервалом его событий;   A — звезда целого
    поток          подача «что за чем» приходит через d_ij: J_j = Σ_i P_ij·[out_i(t − d_ij)·e_ij + out_i(t)·(1 − e_ij)],
                   e = E/W — доля «что за чем» в синапсе (со-удержание и разворот — сразу)
    сумма сборки   S += x·z·Δ/τ — вид, что вход предъявляет сейчас, весом присутствия × времени; Z = ∠S на конце входа
    ночь           E, A × 0.82;   A < 1 — обрезано                                                         (`_night`)

ОТНОШЕНИЕ: j объясняет k — j вёл подавление под подсказкой k (между ними никого). Необъяснённое сиротой не живёт (Игорь
10-22): вход, которого не узнал никто, — новая сборка, связанная с тем, что её объясняет, а её впитанное, когда вход кончился,
объясняется снова — узнанная ведущая и есть она.
Узел (слово, имя, вещь, место, целое) — СБОРКА: её волна
`Z` — угол её суммы `lex` (инстар — Grossberg 1976). Новая сборка помечена и падает, пока её не захватит второй вход (Frey &
Morris 1997). Мысль — зажигания потока (`memory/thought`). Адрес узла — ключ органа; текст — метка рта.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from house.device import torch_device
from house.laws import FATIGUE_KEEP, HALF_SATURATED, MOMENT_S, TWO_PI, TWO_SIGMA, out_of_ordinary, stein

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
#: память отпущенного для задержек синапса, зёрен — 4τ: контекст слова падает под пол слышимости за ~3τ, дальше синапс не растёт
RING = int(np.ceil(4.0 * TAU_S / GRAIN_S))
#: что остаётся от синапса за ночь — сон уменьшает синапсы на ~18 % (площадь контакта аксон–шипик: de Vivo et al. 2017;
#:   SHY — Tononi & Cirelli 2014)
NIGHT_KEEP = 0.82
#: проекции входа в фазы среды — матрица на (n, сид, ширина входа), одна на процесс
_R: dict = {}


def grain_of(t: float) -> int:
    """Час мира `t` (с) → зерно, в котором он лежит: до него среда живёт (`live_to`) и в нём просыпается. Вход мира и тела
    звучит от ближайшей границы зерна до ближайшей (`sound`, `afferent`)."""
    return int(np.floor(float(t) / GRAIN_S + 1e-6))

#: области поля — по префиксу ключа органа; прочее — своя область
_AREAS = ("слово:", "имя:", "вещь:", "chunk:", "тело:", "место:")
WORD, NAME, THING, CHUNK, BODY, PLACE, OTHER = range(7)


class Core:
    """ЯДРО среды — его законы; состояние и чтения — у среды (`memory/field.BeliefCore`)."""

    # ── ЯДРО · волна входа ──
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
        return self.project_rows(e.reshape(1, -1) if hasattr(e, "numel") else np.asarray(e, dtype=np.float32).reshape(1, -1)
                                 )[0].cpu().numpy().astype(float)

    def project_rows(self, E):
        """Входы строками (k, D) → фазы (k, n), одной матрицей — закон `project` (вход вещи под взглядом и кандидаты шаблона
        читаются одним путём)."""
        torch, _dev = torch_device()
        E = torch.as_tensor(E).float()
        E = E / torch.linalg.vector_norm(E, dim=1, keepdim=True).clamp_min(1e-9)
        R = self.prepare(E.shape[1])
        R = torch.as_tensor(R, device=E.device) if isinstance(R, np.ndarray) else R
        Y = E.to(R.device) @ R.T
        return (torch.tanh(Y) + 1.0) * float(np.pi)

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

    # ── ЯДРО · объяснение — один закон: присутствие под подсказкой ──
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
        shrink = stein(self.n / N.clamp_min(1.0), m.abs().pow(2).sum(1).clamp_min(1e-12))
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
        lam = max(TWO_SIGMA / float(np.sqrt(2.0 * self.n)), self.x_min)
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

    def explain(self, area: int, cue, floor: "int | None" = None, basin: "float | None" = HALF_SATURATED,
                besides=()) -> tuple:
        """ОБЪЯСНЕНИЕ И ТОЖДЕСТВО — один закон для слова, имени, вещи, места и целого: подсказка `cue` звучит популяции области
        `area` (на этаже `floor`, кроме `besides`) подавлением присутствия (`_settle`) — ведущая сборка, что выжила и ведёт
        мембрану, ОБЪЯСНЯЕТ вход всегда, если выжил хоть кто-то («примерно знаю, что это» — периринальная кора отвечает всегда;
        Игорь 10-22), и вход — она сама, если узнана: узнавание, которое всегда что-то узнаёт, — не узнавание. Первые сборки
        этажа узнаются как всякие. Чем узнана — от рода входа. ТОЧНЫЙ код (слово двери текста, целое: тот же звук — тот же
        код) держит подсказку в своём БАССЕЙНЕ — присутствие выше `basin` (½ — сходимость на один аттрактор): «ток» не «кот».
        ГРАДУИРОВАННЫЙ вход (`basin` None — вид вещи, форма имени: тот же предмет в другой раз, та же лексема в другой форме
        похожи лишь отчасти) звучит в ЖИВУЮ популяцию, и ведущий узнан, если сама подсказка стоит над экстремумом шанса N кодов
        популяции (σ·√(2 ln N), σ = 1/√(2n) — Gumbel 1958; не ниже бара дома); вход живёт в СЦЕНЕ (вид вещи — она в месте,
        Gaffan 1994; Komorowski et al. 2009) и зовёт второго свидетеля — контекст, поток от того, что держат входы мира,
        выносит ведущего из ряда популяции (`out_of_ordinary`): вид родню не различает (V·60). Только чтение. → (ведущая |
        None, её присутствие, узнана ли)."""
        pop = self._population(area, floor)
        if besides:
            own = {self._row[str(k)] for k in besides if str(k) in self._row}
            pop = pop[[int(r) not in own for r in pop.tolist()]]
        rows, b, ctx, u, a = self._settle(pop, self._cue(cue), live=basin is None)
        if rows.numel() == 0:
            return None, 0.0, False
        j = int(u.argmax())
        v = float(a[j])
        lead = self._key_at[int(rows[j])]
        if basin is None:
            n_pop = max(2, int(pop.numel()))
            bar = max(TWO_SIGMA, float(np.sqrt(2.0 * np.log(n_pop)))) / float(np.sqrt(2.0 * self.n))
            return lead, v, float(b[j]) > bar and float(ctx[j]) > 0.0
        return lead, v, v > float(basin)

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
        lam = torch.clamp(TWO_SIGMA * noise, min=self.x_min)
        u, a = self._lca(b - self.f, geo.G, lam, self.u)
        self.u.copy_(u * geo.live)
        return a * geo.live

    # ── ЯДРО · шаг поля и рост синапсов ──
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
                            rand=torch.zeros(self.n, dtype=torch.float64, device=dev), k=torch.zeros((), dtype=torch.float32,
                            device=dev), ring=torch.zeros((), dtype=torch.int64, device=dev), out=None, graph=None)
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
            # отпущенное помнится кольцом; подача «что за чем» приходит через задержку своего синапса, прочее — сразу
            self.out_ring.index_copy_(0, io.ring.view(1), out[None, :])
            self.ign_ring.index_copy_(0, io.ring.view(1), (out * self.ign)[None, :])
            lag = torch.remainder(io.ring - self.Ed.round().long(), RING)
            Pe = self.P * (self.E / S.clamp_min(1e-12))
            Pn = self.P - Pe

            def supply(now, ring):
                return Pn.T @ now + (Pe * torch.gather(ring.T, 1, lag)).sum(0)
            J = (supply(out, self.out_ring) + io.aff * J0 * (1.0 - o).clamp(min=0.0)) * gate
            through = supply(out * self.ign, self.ign_ring) * gate     # тяга через прежние зажигания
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
            bar = TWO_SIGMA * torch.sqrt((1.0 - s) * room / 2.0) / self.n / float(np.sqrt(1.0 - keep * keep))
            return x0, 2.0 * through >= J, J * (GRAIN_S * g), bar, kH + D * g + (
                xi * torch.sqrt((1.0 - s) * room / self.n).double()).to(self.H.dtype)

        def after(io):
            x0, share, total, bar, _H = a.out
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
            # «что за чем» растёт событием от контекста — и помнит интервал (зёрна от события контекста до этого), средним
            #   весом событий, на которых рос
            w = self.ctx[:, None] * geo.same * alpha[None, :]
            gap = (a.k - self.last).clamp(0.0, float(RING - 1))[:, None]
            grown = self.E + w
            self.Ed.copy_(torch.where(w > 0.0, (self.E * self.Ed + w * gap) / grown.clamp_min(1e-12), self.Ed))
            self.E.copy_(grown)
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
            #   флуктуации; ВЕДОМО — вся подача стоит над ним, но пришла не через зажигания последних ~2 с (держимое: вход
            #   мира, тело, давняя мысль — 10-21: в тишине у большинства ведомых зёрен нет ни входа, ни тела); ИСКРА — ни
            #   то ни другое
            self.pull.copy_(self.pull * keep + total)
            lit = (x0 <= 0.0) & (x > 0.0) & (a.free > 0.0) & (self.ign < self.x_min)
            heard = lit & (self.pull > bar)
            go = heard & share
            led = heard & ~share
            self.ign.copy_(torch.where(lit, torch.ones_like(x), self.ign * rec))
            self.last.copy_(torch.where(ev > 0.0, a.k.expand_as(self.last), self.last))   # зерно последнего события
            return lit.to(torch.int8) + go.to(torch.int8) + 2 * led.to(torch.int8)

        a.body, b.body = before, after
        capture(a, before, (self.P, self.out_ring, self.ign_ring))
        capture(b, after, (self.H, self.u, self.x, self.dep, self.f, self.E, self.Ed, self.A, self.trace, self.ctx, self.ign,
                           self.pull, self.last, b.xs))
        return a, b

    def _instar(self, on, xs) -> None:
        """ИНСТАР (Grossberg 1976) — СУММА ВПИТЫВАЕТ ВО ВРЕМЕНИ (Игорь 10-22: «подержать на объекте и впитывать»): звучащая
        сборка копит вид, который вход предъявляет сейчас, весом присутствия × прожитого времени (`xs` — сумма присутствия
        по зёрнам отрезка, × Δ/τ): дольше держал — больше впитал, как часто приходят кадры — не важно. Вход своей же волной
        (место) суммы не копит. Волна — угол суммы, на зерне конца входа (переписывается, лишь если сумма ушла от волны)."""
        for r, _k0, k1, zin in on:
            if zin is None:
                continue
            w = float(xs[r]) * GRAIN_S / TAU_S
            if w > 0.0:
                self.lex[r] += w * zin
            z = self.lex[r] / self.lex[r].abs().clamp_min(1e-12)
            if self._k >= k1 and bool((self.lex[r].abs() > 0).any()) and float((z - self.Z[r]).abs().max()) > 1e-3:
                self.Z[r] = z
                self._restructure()

    def live_to(self, t: float, pressure: float = 0.0) -> list:
        """Среда живёт до `t` с мира зёрнами; входы мира держат свои сборки, сумма звучавших копит вход (`_instar`); приём
        потока делится на 1 + давление сна дома `pressure` (насыщенные синапсы хуже различают — SHY, Tononi & Cirelli
        2014); помеченное и упавшее уходит (`_sweep`). → [(с мира, [(ключ, чтение)])] —
        зажигания по зёрнам: 1 — искра, 2 — продолжает, 3 — ведомо."""
        torch, dev = torch_device()
        k_to = grain_of(t)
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
        holds = torch.ones_like(self.live)                       # кончившийся вход держится, пока его сборка ни на зерно не гасла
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
            for s in self._src:                                  # вход, кончившийся на этой границе, держится с неё
                if s[2] == k_seg:
                    holds[s[0]] = True
            for k in range(self._k, k_next):
                # флуктуация: зерно мира и сид дома задают её фазы (нарезка времени её не меняет)
                gen = torch.Generator(device=dev).manual_seed(self._seed * 1_000_003 + k + 1)
                before.rand.copy_(torch.rand(self.n, generator=gen, device=dev, dtype=torch.float64))
                before.k.fill_(float(k))                               # час зерна — задержкам синапсов
                before.ring.fill_(k % RING)
                H = replay(before)[-1]
                o = (Zs.conj() @ H).real / self.n                      # вход мира: резонанс своих узлов — единица, всех разом
                after.H.copy_(H + Zs.T @ (Gi @ (1.0 - o)).to(self.Z.dtype))
                after.alpha.zero_()                                     # событие — вход, что мир предъявил с этого зерна
                if k == k_seg:
                    after.alpha[ci] = new
                lit.append(replay(after).clone())
                holds &= self.x > 0.0
            self._k = k_next
            self._instar(on, after.xs)
            # вход, кончившийся сейчас, продолжит следующий кадр; кончившийся раньше держится, пока держится его сборка
            #   (`driven`) — зерно за зерном: как часто зовут среду, держимого миром не меняет
            h = holds.cpu().numpy()
            self._src = [s for s in self._src if s[2] >= self._k or h[s[0]]]
            self._aff = [s for s in self._aff if s[2] > self._k]
            if k_next in world:                                        # граница входа — час мира: упавшее уходит
                self._sweep()
            self._flow()
        codes = torch.stack(lit).cpu().numpy()
        out = [((k_first + i + 1) * GRAIN_S, [(self._key_at[j], int(row[j])) for j in np.flatnonzero(row)])
               for i, row in enumerate(codes)]
        return out

    # ── ЯДРО · ночь ──
    def _night(self) -> None:
        """НОЧЬ — понижение синапсов во сне (SHY — Tononi & Cirelli 2014): всё слабеет пропорционально (`NIGHT_KEEP` — de Vivo
        et al. 2017). Последовательности прожитого («что за чем») сон проигрывает и хранит (реплей — Wilson & McNaughton 1994;
        Ji & Wilson 2007): они стоят в своих долях. Со-удержание отбирается вниз: ставшее слабее одного полного события —
        то, что выстроило одно случайное событие, — обрезано; повторённое стоит (down-selection)."""
        self.E.mul_(NIGHT_KEEP)
        self.A.mul_(NIGHT_KEEP)
        self.A.masked_fill_(self.A < 1.0, 0.0)
